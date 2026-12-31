# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The duplex rollout strategy: real duplex sessions in the rollout server.

Selected by ``engine_kwargs.vllm_omni.output_mode="duplex"``. Reuses the AR
strategy's config handling (the generated deploy config comes from the same
rollout-adapter stage topology) but serves no ``generate``: duplex rollout is
session-only. The server builds the duplex engine client through the same
engine-args path as ``AsyncOmni``; :meth:`DuplexStrategy.run_duplex_episode`
drives one engine-resident session per episode next to the engine process,
server-side so the unit submits stay off verl's cross-process transport:

- the session opens with the adapter's ``session_config`` under the driver's
  own keys (``action_capture``, the episode's derived seed and
  ``extra_body.auto_response``: one unit per append);
- the user track is fed chunk-by-chunk at the run spec's unit cadence, paced
  by the wall clock — a submit that misses the unit deadline lets the
  runtime's silence-continuation clock inject an unscheduled unit;
- ``response.speak`` keys interruption injection to the policy's own speak
  onset (the harness never cancels model output), and the fed-chunk indices
  bracketing the interrupting speech are reported for the trainer's anchors;
- no in-flight collects: the engine spills every sealed scope into a terminal
  cache before the next seal, so the driver drains that cache after close
  until it answers ``action_capture_not_retained`` and re-sorts the scopes
  by ``(epoch, turn_id, emission_ns)``;
- every session closes before the episode returns, so the engine's
  weight-sync fence (``weight_sync_sessions_open``) is never tripped;
- concurrently open sessions per worker process are bounded when
  ``engine_kwargs.vllm_omni.duplex_session.max_open_sessions_per_worker`` (or
  its environment fallback) is set; keep ``workers x bound`` at or below the
  deploy's ``duplex_session.max_sessions`` so a gathered batch waits for an
  open slot instead of racing ``capacity_exhausted``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import numbers
import os
import struct
from collections.abc import Mapping
from typing import Any

import numpy as np

from verl_omni.workers.rollout.vllm.ar_strategy import ARStrategy

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

#: Bound on ``collect_action_records`` draining after close (the terminal cache).
_TERMINAL_DRAIN_TIMEOUT_S = 10.0
#: Safety bound on the scopes one episode's terminal cache may hold; a longer
#: drain means the engine ignores ``action_capture_not_retained``.
_TERMINAL_DRAIN_MAX_SCOPES = 64
#: ``open_session`` slot retry: batch waves transiently exceed one engine's
#: session slots; retry ``capacity_exhausted`` opens instead of failing episodes.
_DUPLEX_OPEN_RETRY_S = 2.0
_DUPLEX_OPEN_WAIT_S = 180.0
#: Environment fallback for ``duplex_session.max_open_sessions_per_worker``,
#: the per-process cap on concurrently open duplex sessions.
_DUPLEX_OPEN_BOUND_ENV = "VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER"

__all__ = ["DuplexEpisodeError", "DuplexStrategy", "speak_wait_seconds"]


class DuplexEpisodeError(RuntimeError):
    """A duplex episode failed; the episode is a rollout failure, not data."""


def speak_wait_seconds(run_spec: Mapping[str, Any]) -> float:
    """Seconds to wait for the policy's first speak: the feed plus its tail, capped by the horizon."""
    requested = float(run_spec["speak_wait_horizon_s"])
    chunks = list(run_spec.get("chunks") or [])
    chunks.extend(run_spec.get("lead_in_chunks") or [])
    feed_s = len(chunks) * _framing(run_spec)[2]
    return min(requested, feed_s + float(run_spec["tail_horizon_s"]))


def _framing(run_spec: Mapping[str, Any]) -> tuple[int, int, float]:
    """The run spec's ``(sample_rate_hz, unit_samples, unit_seconds)``.

    Raises:
        ValueError: When either framing field is not a positive integer.
    """
    sample_rate_hz, unit_samples = run_spec["sample_rate_hz"], run_spec["unit_samples"]
    for name, value in (("sample_rate_hz", sample_rate_hz), ("unit_samples", unit_samples)):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError(
                f"duplex run spec {run_spec.get('episode_id')!r}: {name} must be a positive integer, got {value!r}"
            )
    return int(sample_rate_hz), int(unit_samples), unit_samples / sample_rate_hz


def _pcm_f32le_bytes(samples: Any) -> bytes:
    """Little-endian float32 PCM bytes of one chunk (list or ndarray)."""
    return struct.pack(f"<{len(samples)}f", *[float(value) for value in samples])


def _silence_chunk(unit_samples: int) -> np.ndarray:
    return np.zeros(unit_samples, dtype=np.float32)


def _record_sort_key(wire: Mapping[str, Any]) -> tuple[int, int, int]:
    """Chronological key of one record-set wire: ``(epoch, turn_id, emission_ns)``.

    ``emission_ns`` is the scope's first stamped unit emission (scopes are
    single-turn, so the first emission orders scopes within an epoch); a
    scope with no stamps sorts first.
    """
    emissions = [int(value) for value in (wire.get("emission_ns") or ()) if value is not None]
    return (int(wire.get("epoch") or 0), int(wire.get("turn_id") or 0), emissions[0] if emissions else -1)


class DuplexStrategy(ARStrategy):
    """Session-driven duplex rollout mode (see module docstring)."""

    #: The duplex engine patches nothing on the model runner.
    patches_model_runner = False

    def __init__(self, server: Any) -> None:
        super().__init__(server)
        # Created on first use: a Semaphore binds to the running loop.
        self._open_slot_gate: asyncio.Semaphore | None = None
        self._open_slot_gate_loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    def engine_client_factory() -> type:
        """The server's duplex engine client, imported lazily (the server module imports this one)."""
        from verl_omni.workers.rollout.vllm.async_server import _RolloutDuplexOmni

        return _RolloutDuplexOmni

    def preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
        """Drop the trainer-only keys once the deploy config has consumed them."""
        pg_tokens = engine_kwargs.get("duplex_pg_tokens")
        if pg_tokens is not None and pg_tokens not in ("control", "all"):
            raise ValueError(f"engine_kwargs.vllm_omni.duplex_pg_tokens must be 'control' or 'all', got {pg_tokens!r}.")
        super().preprocess_engine_kwargs(engine_kwargs)
        engine_kwargs.pop("duplex_pg_tokens", None)
        engine_kwargs.pop("duplex_session", None)

    def preprocess_input(self, request, sampling_params, lora_request):
        raise RuntimeError(
            "duplex rollout is session-only: generate() is not served. The duplex "
            "agent loop drives sessions through run_duplex_episode()."
        )

    async def run_generation(self, prompt, params, request_id, lora_request, priority):
        raise RuntimeError("duplex rollout is session-only; use run_duplex_episode().")

    def process_output(self, final_res, params, sampling_params):
        raise RuntimeError("duplex rollout is session-only; use run_duplex_episode().")

    async def run_duplex_episode(self, run_spec: Mapping[str, Any]) -> dict[str, Any]:
        """Drive one duplex session and return its captured record sets.

        Args:
            run_spec: One episode, as the duplex agent loop's ``duplex_run_spec``
                builds it: ``episode_id``, ``axis``, ``seed``, ``temperature``,
                ``chunks`` (``{"pcm": [floats or ndarray], "is_speech": bool}`` in
                feed order), ``event`` (the episode-relative annotation),
                ``sample_rate_hz`` and ``unit_samples`` (the session's audio
                framing — the rollout adapter's declarations), ``tail_horizon_s``
                and ``session_config`` (the adapter-owned ``open_session``
                fields). Optional: ``top_p`` / ``top_k`` (absent keeps the
                plugin's defaults), ``commit`` (ride the commit on the last
                speech chunk's unit window), ``lead_in_chunks`` plus ``inject``
                (``{"delay_s", "tail_silence_chunks"}``, with
                ``speak_wait_horizon_s`` — interruption episodes inject their
                speech chunks relative to the observed speak onset).

        Returns:
            ``{"episode_id", "session_id", "status", "record_sets": [wire],
            "event": {...}, "client_chunks": [[float], ...],
            "speech_chunk_start_index", "speech_chunk_end_index"}`` — the drained
            scopes in chronological order plus every chunk the driver fed; the
            two indices are 1-based in fed order (interruption episodes only,
            else ``None``): the interrupting clip's first speech-carrying chunk
            and its last chunk.

        Raises:
            ValueError: When the run spec lacks a required field, its framing is
                not a positive integer pair, or its session config is malformed
                (a non-mapping ``extra_body``, an uncastable ``seed`` or
                ``temperature``); nothing has been opened then.
            DuplexEpisodeError: On capture failures (``action_capture_*``),
                slot-wait deadlines, or engine errors; the session is closed
                either way.
        """
        missing = [
            key
            for key in ("episode_id", "axis", "seed", "temperature", "sample_rate_hz", "unit_samples", "tail_horizon_s")
            if key not in run_spec
        ]
        inject = run_spec.get("inject")
        if inject is not None:
            missing += [f"inject.{key}" for key in ("delay_s", "tail_silence_chunks") if key not in inject]
            if "speak_wait_horizon_s" not in run_spec:
                missing.append("speak_wait_horizon_s")
        if missing:
            raise ValueError(f"duplex run spec is missing required fields {missing}")
        _framing(run_spec)
        session_config = self._session_config(run_spec)
        # A bad bound is a misconfiguration, not an episode failure: fail fast, before the re-drive path.
        open_bound = self._max_open_sessions_per_worker()
        episode_id = str(run_spec["episode_id"])
        try:
            session_id, record_wires, fed_chunks, speech_chunk_span = await self._drive_session(
                self._require_duplex_client(), run_spec, session_config, open_bound
            )
        except Exception as error:
            raise DuplexEpisodeError(f"duplex episode {episode_id} failed: {error}") from error
        if not record_wires:
            raise DuplexEpisodeError(
                f"duplex episode {episode_id} produced no action-record scopes; capture must be on"
            )
        start_index, end_index = speech_chunk_span or (None, None)
        return {
            "episode_id": episode_id,
            "session_id": session_id,
            "status": record_wires[-1].get("status", "unknown"),
            "record_sets": record_wires,
            "event": dict(run_spec.get("event") or {}),
            "client_chunks": fed_chunks,
            "speech_chunk_start_index": start_index,
            "speech_chunk_end_index": end_index,
        }

    def _session_config(self, run_spec: Mapping[str, Any]) -> dict[str, Any]:
        """The ``open_session`` config: the adapter's fields under the driver's own.

        The driver owns ``action_capture``, ``seed``, ``temperature`` and
        ``extra_body.auto_response``; ``modalities`` stays the adapter's (or
        omitted so vLLM-Omni applies the deployment's default output
        modalities), and a nested ``extra_body`` merges key-wise so the
        adapter's plugin keys survive. ``instructions`` is the adapter's to
        send — whether a text prompt changes the plugin's turn behaviour is its
        call — and the replay context owns the system text.
        """
        adapter_config = dict(run_spec.get("session_config") or {})
        adapter_extra_body = adapter_config.get("extra_body") or {}
        if not isinstance(adapter_extra_body, Mapping):
            raise ValueError(
                f"duplex run spec session_config.extra_body must be a mapping, got {type(adapter_extra_body).__name__}"
            )
        session_config: dict[str, Any] = {
            **adapter_config,
            "action_capture": True,
            "seed": int(run_spec["seed"]),
            "temperature": float(run_spec["temperature"]),
            "extra_body": {**adapter_extra_body, "auto_response": True},
        }
        for key, cast in (("top_p", float), ("top_k", int)):
            if run_spec.get(key) is not None:
                session_config[key] = cast(run_spec[key])
        return session_config

    async def _drive_session(
        self,
        duplex_omni: Any,
        run_spec: Mapping[str, Any],
        session_config: Mapping[str, Any],
        open_bound: int | None,
    ) -> tuple[str, list[dict[str, Any]], list[list[float]], tuple[int, int] | None]:
        """Open, feed, close and drain one session under an open-slot lease.

        Returns:
            ``(session_id, record_wires, fed_chunks, speech_chunk_span)``.

        Raises:
            Exception: Whatever the session, the feed or the event consumer
                raised; the session is closed, both child tasks are stopped and
                the slot released on every exit path, cancellation included.
        """
        episode_id = str(run_spec["episode_id"])
        record_wires: list[dict[str, Any]] = []
        speech_chunk_span: tuple[int, int] | None = None
        session = None
        consumer: asyncio.Task | None = None
        feed_task: asyncio.Task | None = None
        fed_chunks: list[list[float]] = []
        slot_held = False
        drain_started = False
        try:
            await self._acquire_open_slot(episode_id, open_bound)
            slot_held = True
            session = await self._open_session_with_slot_wait(duplex_omni, session_config)
            speak_onset: dict[str, float] = {}
            consumer = asyncio.create_task(self._consume_events(session, speak_onset, episode_id))
            feed_task = asyncio.create_task(self._feed_episode(session, run_spec, speak_onset, fed_chunks))
            await asyncio.wait({feed_task, consumer}, return_when=asyncio.FIRST_COMPLETED)
            # The consumer's engine error is the one the caller must see; the
            # still-running feed is stopped by the cleanup below.
            cause = consumer.exception() if consumer.done() else None
            if cause is not None:
                raise cause
            try:
                speech_chunk_span = await feed_task
            except Exception as feed_error:
                if not consumer.done():
                    await asyncio.wait({consumer}, timeout=1.0)
                cause = consumer.exception() if consumer.done() else None
                if cause is not None:
                    raise cause from feed_error
                raise
            # Let the tail play out; the consumer stops at close.
            await asyncio.sleep(float(run_spec["tail_horizon_s"]))
            await session.close(reason="client_close")
            await asyncio.wait_for(consumer, timeout=_TERMINAL_DRAIN_TIMEOUT_S)
            # The engine spills every sealed scope into the terminal cache before the next seal and drains
            # it after close, most recent first; nothing is collected in-flight, so the scopes re-sort.
            drain_started = True
            record_wires.extend(await asyncio.to_thread(self._drain_terminal, duplex_omni, session.session_id))
            record_wires.sort(key=_record_sort_key)
        finally:
            try:
                # Child tasks before the close: a feed still running would append
                # to a closed session; both are awaited so nothing outlives the episode.
                for task in (feed_task, consumer):
                    if task is not None and not task.done():
                        task.cancel()
                for task in (feed_task, consumer):
                    if task is not None:
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                if session is not None and not getattr(session, "closed", True):
                    try:
                        await session.close(reason="rollout_error")
                    except Exception:
                        logger.exception("duplex episode %s: session close failed", episode_id)
                # A failure before the success-path drain must still collect sealed
                # sets, or the engine expires them while the slot stays taken. A drain
                # that was interrupted is not repeated: its thread may still be collecting.
                if session is not None and not drain_started and not record_wires:
                    try:
                        await asyncio.to_thread(self._drain_terminal, duplex_omni, session.session_id)
                    except Exception:
                        logger.exception("duplex episode %s: terminal drain failed", episode_id)
            finally:
                if slot_held:
                    self._release_open_slot()
        return session.session_id, record_wires, fed_chunks, speech_chunk_span

    def _require_duplex_client(self) -> Any:
        """The server's engine client, checked for the session surface it serves."""
        engine = getattr(self.server, "engine", None)
        if engine is None or not callable(getattr(engine, "open_session", None)):
            raise DuplexEpisodeError(
                "the rollout server did not build a duplex engine client; duplex rollout "
                "requires output_mode=duplex from engine start"
            )
        return engine

    def _max_open_sessions_per_worker(self) -> int | None:
        """Per-process cap on concurrently open duplex sessions, or ``None`` when unbounded.

        ``engine_kwargs.vllm_omni.duplex_session.max_open_sessions_per_worker`` wins; unset,
        :data:`_DUPLEX_OPEN_BOUND_ENV` applies.

        Raises:
            ValueError: When the configured or exported value is not an integer ``>= 1``.
        """
        session_kwargs = self._omni_engine_kwargs().get("duplex_session") or {}
        raw = session_kwargs.get("max_open_sessions_per_worker")
        if raw is None:
            raw = os.environ.get(_DUPLEX_OPEN_BOUND_ENV, "").strip() or None
        if raw is None:
            return None
        try:
            bound = int(str(raw).strip())
        except ValueError:
            bound = 0
        if bound < 1:
            raise ValueError(
                "duplex_session.max_open_sessions_per_worker (or "
                f"{_DUPLEX_OPEN_BOUND_ENV}) must be an integer >= 1, got {raw!r}"
            )
        return bound

    async def _acquire_open_slot(self, episode_id: str, bound: int | None) -> None:
        """Wait for one open-session slot when the per-worker bound is set.

        Args:
            episode_id: The episode waiting, for the log line.
            bound: :meth:`_max_open_sessions_per_worker`, validated by the caller.
        """
        if bound is None:
            return
        loop = asyncio.get_running_loop()
        gate = self._open_slot_gate
        if gate is None or self._open_slot_gate_loop is not loop:
            gate = asyncio.Semaphore(bound)
            self._open_slot_gate = gate
            self._open_slot_gate_loop = loop
        if gate.locked():
            logger.debug("duplex episode %s: waiting for an open-session slot (bound %d)", episode_id, bound)
        await gate.acquire()

    def _release_open_slot(self) -> None:
        """Release the open-session slot this episode held."""
        if self._open_slot_gate is not None:
            self._open_slot_gate.release()

    async def _open_session_with_slot_wait(self, duplex_omni: Any, config: Mapping[str, Any]) -> Any:
        """Open a session, retrying ``capacity_exhausted`` until the deadline.

        Batch waves transiently exceed one engine's session slots; the open
        is retried every :data:`_DUPLEX_OPEN_RETRY_S` up to
        :data:`_DUPLEX_OPEN_WAIT_S` and any other error (or the deadline)
        raises into the episode failure path. Only the first retry logs at
        INFO; a full engine would otherwise log every waiting worker every
        retry.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _DUPLEX_OPEN_WAIT_S
        retries = 0
        while True:
            try:
                return await duplex_omni.open_session(dict(config))
            except Exception as error:
                code = str(getattr(error, "code", "") or "")
                if "capacity_exhausted" not in code and "capacity_exhausted" not in str(error):
                    raise
                if loop.time() >= deadline:
                    raise
                retries += 1
                log = logger.info if retries == 1 else logger.debug
                log(
                    "duplex open: engine session slots exhausted; retrying every %.0fs for up to %.0fs",
                    _DUPLEX_OPEN_RETRY_S,
                    _DUPLEX_OPEN_WAIT_S,
                )
                await asyncio.sleep(_DUPLEX_OPEN_RETRY_S)

    async def _consume_events(
        self,
        session: Any,
        speak_onset: dict[str, float],
        episode_id: str,
    ) -> None:
        """Watch the session's events: the speak onset + engine errors.

        No collection happens here: retention spills every sealed scope into
        the engine's terminal cache before the next seal, so any
        in-flight collect is structurally racy and the driver drains
        post-close instead. The onset is stored in absolute event-loop
        time — the same clock the ``_feed_episode`` schedules run on.
        """
        loop = asyncio.get_running_loop()
        try:
            async for event in session.events():
                event_type = getattr(event, "type", "") or ""
                if event_type in {"response.speak", "response.output_audio.delta"} and "at" not in speak_onset:
                    speak_onset["at"] = loop.time()
                if event_type == "error":
                    raise DuplexEpisodeError(
                        f"duplex episode {episode_id} engine error: {getattr(event, 'code', event)}"
                    )
        except DuplexEpisodeError:
            raise
        except Exception as error:
            raise DuplexEpisodeError(f"duplex episode {episode_id} event stream failed: {error}") from error

    async def _feed_episode(
        self,
        session: Any,
        run_spec: Mapping[str, Any],
        speak_onset: dict[str, float],
        fed_chunks: list[list[float]],
    ) -> tuple[int, int] | None:
        """Feed the episode's chunks at the run spec's unit cadence.

        Pause/turn episodes feed their user-track window straight through. An
        interruption episode feeds its ``lead_in_chunks`` (a completed turn, no
        commit) first, then silence at the unit cadence until the policy
        speaks — the engine emits that decision only after the unit's audio is
        appended, so an unfed wait cannot observe a floor-take — then waits
        ``inject.delay_s`` and feeds the clip (a clip whose inject instant
        expired while the lead-in was fed starts at the next live deadline,
        still one unit per append); the commit rides its last speech chunk. A
        model that never speaks within the horizon still gets the speech fed.

        Returns:
            For interruption episodes, ``(start, end)``: the 1-based indices,
            in fed order, of the interrupting clip's first speech-carrying
            chunk and of its last chunk — the i-th index maps onto the i-th
            client-origin unit decision, where the trainer re-anchors the
            yield reward's onset and end. ``None`` otherwise.
        """
        _, unit_samples, unit_seconds = _framing(run_spec)
        chunks = list(run_spec.get("chunks") or [])
        inject = run_spec.get("inject")
        loop = asyncio.get_running_loop()
        schedule = loop.time() + unit_seconds
        speech_chunk_span: tuple[int, int] | None = None
        # Each paced append is its own input unit, so a commit sent after the
        # whole feed is dropped as silence: it rides the last speech chunk.
        commit = bool(run_spec.get("commit", False))
        speech_indices = [index for index, chunk in enumerate(chunks) if bool(chunk.get("is_speech", True))]
        last_speech_index = speech_indices[-1] if speech_indices else None

        async def _feed_chunks(feed_chunks: list[dict[str, Any]], *, do_commit: bool) -> None:
            nonlocal schedule
            speech_at = [index for index, chunk in enumerate(feed_chunks) if bool(chunk.get("is_speech", True))]
            last_speech = speech_at[-1] if speech_at else None
            for index, chunk in enumerate(feed_chunks):
                await self._submit_at(session, chunk, schedule, run_spec, fed_chunks)
                if do_commit and index == last_speech:
                    await session.commit(final=True, create_response=True)
                schedule += unit_seconds

        lead_in = list(run_spec.get("lead_in_chunks") or [])
        if lead_in:
            await _feed_chunks(lead_in, do_commit=False)
        if inject is None:
            await _feed_chunks(chunks, do_commit=commit)
        else:
            if last_speech_index is None:
                raise DuplexEpisodeError(
                    f"duplex episode {run_spec['episode_id']}: the interrupting clip carries no "
                    "is_speech chunk; the mined window must overlap the user's words"
                )
            delay = float(inject["delay_s"])
            clock = [schedule]
            try:
                onset = await self._feed_silence_until_speak(session, speak_onset, run_spec, fed_chunks, clock)
            except DuplexEpisodeError:
                logger.warning(
                    "duplex episode %s: no speak onset within the horizon; feeding the "
                    "interrupting speech without overlap",
                    run_spec["episode_id"],
                )
                onset = loop.time()
            schedule = clock[0]
            # A slot past the inject instant is dropped. The clip starts at
            # the onset plus the requested delay.
            inject_at = onset + delay
            if schedule > inject_at:
                # A policy that spoke during the lead-in leaves the inject instant in the
                # past once the lead-in ends: the clip starts now, at a live deadline, so its
                # appends keep the unit cadence instead of running back-to-back.
                if inject_at < loop.time():
                    logger.warning(
                        "duplex episode %s: the inject instant (%.2fs after the speak onset) passed before the "
                        "lead-in ended; starting the interrupting clip now",
                        run_spec["episode_id"],
                        delay,
                    )
                schedule = max(inject_at, loop.time())
            else:
                while schedule < inject_at - unit_seconds / 2:
                    await self._submit_at(
                        session,
                        {"pcm": _silence_chunk(unit_samples), "is_speech": False},
                        schedule,
                        run_spec,
                        fed_chunks,
                    )
                    schedule += unit_seconds
                    schedule = max(schedule, loop.time())
                schedule = max(schedule, inject_at)
            # Both anchors ride the fed-chunk index: the clip's first and last
            # speech-carrying chunks open and close the speech (the tail is silence).
            speech_chunk_span = (len(fed_chunks) + speech_indices[0] + 1, len(fed_chunks) + last_speech_index + 1)
            await _feed_chunks(chunks, do_commit=commit)
            for _ in range(int(inject["tail_silence_chunks"])):
                await self._submit_at(
                    session, {"pcm": _silence_chunk(unit_samples), "is_speech": False}, schedule, run_spec, fed_chunks
                )
                schedule += unit_seconds
        return speech_chunk_span

    async def _feed_silence_until_speak(
        self,
        session: Any,
        speak_onset: dict[str, float],
        run_spec: Mapping[str, Any],
        fed_chunks: list[list[float]],
        clock: list[float],
    ) -> float:
        """Feed silence on each due slot until the policy speaks, or the horizon ends.

        The speak decision for a unit is emitted only after that unit's audio
        has been appended. An unfed wait cannot observe a floor-take that
        happens on the first silent unit after the lead-in.
        """
        loop = asyncio.get_running_loop()
        unit_samples, unit_seconds = _framing(run_spec)[1:]
        onset_poll_s = unit_seconds / 20
        deadline = loop.time() + speak_wait_seconds(run_spec)
        while "at" not in speak_onset:
            now = loop.time()
            if now >= deadline:
                raise DuplexEpisodeError(
                    f"duplex episode {run_spec['episode_id']} never spoke within "
                    f"{speak_wait_seconds(run_spec)}s; cannot key interruption injection to a speak onset"
                )
            if now >= clock[0]:
                await self._submit_at(
                    session, {"pcm": _silence_chunk(unit_samples), "is_speech": False}, clock[0], run_spec, fed_chunks
                )
                # append_audio queues the speak. Yield before the next slot is
                # reserved, or the clip waits out a chunk the onset already closed.
                await asyncio.sleep(0)
                clock[0] += unit_seconds
                continue
            await asyncio.sleep(min(onset_poll_s, clock[0] - now, deadline - now))
        return float(speak_onset["at"])

    async def _submit_at(
        self,
        session: Any,
        chunk: Mapping[str, Any],
        schedule: float,
        run_spec: Mapping[str, Any],
        fed_chunks: list,
    ) -> None:
        """Submit one chunk on the unit schedule, warning when a deadline slips.

        ``pcm`` may be a numpy array (the dataset emits ndarray chunks);
        truth-testing one is ambiguous, so it is normalized by identity.
        """
        sample_rate_hz, _, unit_seconds = _framing(run_spec)
        now = asyncio.get_running_loop().time()
        if schedule > now:
            await asyncio.sleep(schedule - now)
        elif now - schedule > unit_seconds / 4:
            logger.warning(
                "duplex episode %s: chunk submit %.2fs past the unit deadline",
                run_spec["episode_id"],
                now - schedule,
            )
        pcm = chunk.get("pcm")
        samples = np.asarray([] if pcm is None else pcm, dtype=np.float32)
        await session.append_audio(
            _pcm_f32le_bytes(samples),
            format="pcm_f32le",
            sample_rate_hz=sample_rate_hz,
            is_speech=bool(chunk.get("is_speech", True)),
        )
        fed_chunks.append(samples.tolist())

    def _drain_terminal(self, duplex_omni: Any, session_id: str) -> list[dict[str, Any]]:
        """Drain the post-close terminal cache (bounded by its own deadline).

        The cache hands scopes back most recent first and stops with the
        ``action_capture_not_retained`` status once drained; a longer drain
        means the engine never answers ``not_retained`` and the episode
        fails loudly rather than silently dropping scopes.
        """
        wires: list[dict[str, Any]] = []
        while True:
            try:
                record_set = duplex_omni.collect_action_records(session_id, timeout=_TERMINAL_DRAIN_TIMEOUT_S)
            except Exception as error:
                if "not_retained" in str(error) or getattr(error, "code", "") == "action_capture_not_retained":
                    break
                raise
            # One more retained set than the bound means the cache never ends; exactly the
            # bound is fine, the next collect answers not_retained.
            if len(wires) >= _TERMINAL_DRAIN_MAX_SCOPES:
                raise DuplexEpisodeError(
                    f"duplex session {session_id}: the terminal cache never answered "
                    f"action_capture_not_retained within {_TERMINAL_DRAIN_MAX_SCOPES} retained scopes"
                )
            wires.append(record_set.to_wire())
        return wires
