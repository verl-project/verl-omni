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
"""The duplex trajectory: what the trainer owns on top of the engine's records.

A rollout episode is a real duplex session in vLLM-Omni. The engine seals one
:class:`DuplexActionRecordSet` per response or listening scope;
:class:`DuplexTrajectory` assembles those scopes in order and adds the
trainer's own view: the raw media it fed (one PCM chunk per client unit), the
episode's event annotation (which timing axis the segment exercises), and the
derived per-unit decision timeline the rule rewards and telemetry read.

Input embeddings are *not* captured engine-side; the replay re-derives them
from the chunk PCM through the prompt-parity discipline, on the audio clock
:func:`trajectory_audio_intervals` reconstructs from the model's audio
geometry. Engine-injected silent units (``origin=engine``) are part of the
replayed input sequence — the trainer did not feed them, and only the engine
knows they happened. The module also owns the episode-window contract the
agent loop and the turn-taking reward share: when an engine-injected unit
voids an episode (:func:`pacing_corrupted`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import numpy as np

from verl_omni.utils.duplex.records import (
    ACTION_REEMIT,
    ACTION_SAMPLED,
    ORIGIN_CLIENT,
    ORIGIN_ENGINE,
    STATUS_TRUNCATED_INTERRUPTION,
    DuplexActionRecordSet,
    PartialCaptureError,
    RecordSetError,
    validate_record_sets,
)

__all__ = [
    "AXIS_INTERRUPTION",
    "AXIS_PAUSE",
    "AXIS_TURN",
    "TURN_DEADLINE_S",
    "YIELD_DEADLINE_S",
    "DuplexEpisodeEvent",
    "DuplexTrajectory",
    "DuplexUnitDecision",
    "interval_overlap_s",
    "pacing_corrupted",
    "pause_window_overlaps_unit",
    "reanchor_interruption",
    "trajectory_audio_intervals",
]

#: Event axes of the replayed two-track corpus.
AXIS_PAUSE = "pause"
AXIS_TURN = "turn"
AXIS_INTERRUPTION = "interruption"
_EVENT_AXES = frozenset({AXIS_PAUSE, AXIS_TURN, AXIS_INTERRUPTION})

#: Seconds after the user's turn end that bound the scored turn window: the
#: turn reward's deadline and the span an engine-injected unit voids.
TURN_DEADLINE_S = 3.0
#: Seconds after the interrupting speech onset that bound the scored interruption
#: window: the yield reward's deadline and the span an engine-injected unit voids.
YIELD_DEADLINE_S = 3.0


@dataclass(frozen=True, slots=True)
class DuplexEpisodeEvent:
    """One mined segment's annotation: the axis and its timing windows.

    Times are seconds relative to the episode start (the first fed chunk);
    windows are half-open ``[start, end)``.
    """

    axis: str
    #: Pause axis: the user's intra-utterance silence the model must sit through.
    pause_window_s: tuple[float, float] | None = None
    #: Turn axis: when the user's utterance ends (the model should take the floor).
    user_turn_end_s: float | None = None
    #: Interruption axis: when the interrupting speech starts (the model
    #: should fall silent promptly after this; the yield latency's anchor) and
    #: when it ends.
    interrupt_speech_onset_s: float | None = None
    interrupt_speech_end_s: float | None = None
    #: Free-form provenance (corpus id, dialogue index, mining parameters).
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.axis not in _EVENT_AXES:
            raise ValueError(f"unknown duplex event axis {self.axis!r}; expected one of {sorted(_EVENT_AXES)}")
        if self.axis == AXIS_PAUSE and self.pause_window_s is None:
            raise ValueError("pause episodes require pause_window_s")
        if self.axis == AXIS_TURN and self.user_turn_end_s is None:
            raise ValueError("turn episodes require user_turn_end_s")
        if self.axis == AXIS_INTERRUPTION and self.interrupt_speech_onset_s is None:
            raise ValueError("interruption episodes require interrupt_speech_onset_s")
        if self.axis == AXIS_INTERRUPTION and self.interrupt_speech_end_s is None:
            raise ValueError("interruption episodes require interrupt_speech_end_s")
        for name, value in (
            ("pause_window_s", self.pause_window_s),
            ("user_turn_end_s", self.user_turn_end_s),
            ("interrupt_speech_onset_s", self.interrupt_speech_onset_s),
            ("interrupt_speech_end_s", self.interrupt_speech_end_s),
        ):
            for item in _anchor_seconds(value):
                try:
                    finite_non_negative = math.isfinite(item) and item >= 0
                except TypeError as exc:
                    raise ValueError(f"duplex event {name} must hold finite seconds >= 0, got {item!r}") from exc
                if not finite_non_negative:
                    raise ValueError(f"duplex event {name} must hold finite seconds >= 0, got {item!r}")
        # Windows are ordered whenever both ends are carried, on any axis.
        if self.pause_window_s is not None and not self.pause_window_s[0] < self.pause_window_s[1]:
            raise ValueError(f"duplex event pause_window_s must be ordered [start, end), got {self.pause_window_s!r}")
        if (
            self.interrupt_speech_onset_s is not None
            and self.interrupt_speech_end_s is not None
            and not self.interrupt_speech_onset_s < self.interrupt_speech_end_s
        ):
            raise ValueError(
                "duplex event interrupting speech must start before it ends, got "
                f"onset {self.interrupt_speech_onset_s!r} and end {self.interrupt_speech_end_s!r}"
            )

    @classmethod
    def from_mapping(cls, event: Mapping[str, Any]) -> DuplexEpisodeEvent:
        """Rebuild the annotation from its stored / wire mapping.

        Accepts the episode spec's parquet ``event`` struct and the replay
        payload's ``event`` dict alike (numpy scalars included); a malformed
        annotation raises the same ``ValueError`` the constructor does.

        Args:
            event: ``{"axis", "pause_window_s", "user_turn_end_s",
            "interrupt_speech_onset_s", "interrupt_speech_end_s"}`` — the
            axis-specific anchors may be absent or ``None`` off their axis.
            ``provenance``, when carried, must be a mapping.

        Returns:
            The validated event, provenance included.
        """
        pause_window = event.get("pause_window_s")
        provenance = event.get("provenance")
        if provenance is not None and not isinstance(provenance, Mapping):
            raise ValueError(f"duplex event provenance must be a mapping, got {type(provenance).__name__}")
        return cls(
            axis=str(event["axis"]),
            pause_window_s=_optional_pair(pause_window),
            user_turn_end_s=_optional_float(event.get("user_turn_end_s")),
            interrupt_speech_onset_s=_optional_float(event.get("interrupt_speech_onset_s")),
            interrupt_speech_end_s=_optional_float(event.get("interrupt_speech_end_s")),
            provenance=dict(provenance) if provenance is not None else {},
        )


def _anchor_seconds(value: float | tuple[float, float] | None) -> tuple[float, ...]:
    """The seconds an anchor carries: both ends of a window, one scalar, or none."""
    if value is None:
        return ()
    return value if isinstance(value, tuple) else (value,)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_pair(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    values = [float(item) for item in value]
    if len(values) != 2:
        raise ValueError(f"a time window must be a [start, end] pair, got {value!r}")
    return (values[0], values[1])


@dataclass(frozen=True, slots=True)
class DuplexUnitDecision:
    """One unit's policy decision on the episode timeline.

    A record is one engine unit and may carry several decode steps' actions
    (``action_token_ids``); ``action_token_id`` / ``action_kind`` /
    ``logprob`` are the first action's values — the unit's decision.
    """

    unit_index: int
    action_token_id: int
    action_kind: str
    #: Engine emission clock, seconds from the episode's first stamped unit;
    #: ``None`` when the engine stamped this unit with no emission time.
    time_s: float | None
    #: The input chunk's origin (``client`` / ``engine``-injected silence).
    origin: str
    #: True when the unit's decision action is a speak decision.
    speaking: bool
    scope_index: int
    logprob: float | None
    #: The unit's non-``reemit`` actions in order.
    action_token_ids: tuple[int, ...]
    action_kinds: tuple[str, ...]
    logprobs: tuple[float | None, ...]


@dataclass(slots=True)
class DuplexTrajectory:
    """One duplex episode: sealed record scopes + trainer-owned context.

    Built by :meth:`DuplexTrajectory.assemble` at rollout time; consumed by
    the replay collator, the rule rewards, and the telemetry trip-wires.
    """

    session_id: str
    seed: int
    event: DuplexEpisodeEvent
    record_sets: tuple[DuplexActionRecordSet, ...]
    #: PCM chunks the driver fed, in feed order (float32 mono at the session's
    #: sample rate, one chunk per client unit).
    client_audio_chunks: tuple[np.ndarray, ...]
    #: Per-token flat action stream across scopes, in order.
    token_ids: tuple[int, ...] = ()
    logprobs: tuple[float | None, ...] = ()
    action_kinds: tuple[str, ...] = ()
    #: Validity mask over the action stream: 1 for sampled actions, 0 for
    #: forced and re-emitted ones (excluded from loss and importance ratios).
    action_mask: tuple[int, ...] = ()
    #: Which scope each action token belongs to.
    token_scope_indices: tuple[int, ...] = ()
    #: Cumulative unit index of each action token across scopes.
    token_unit_indices: tuple[int, ...] = ()

    @property
    def status(self) -> str:
        """The episode-level status: the last scope's seal status."""
        return self.record_sets[-1].status

    @property
    def barge_in(self) -> bool:
        """True when the episode ended through a barge-in truncation."""
        return any(record_set.status == STATUS_TRUNCATED_INTERRUPTION for record_set in self.record_sets)

    def unit_decisions(self, *, silence_token_ids: frozenset[int]) -> list[DuplexUnitDecision]:
        """The per-unit decision timeline, ordered by unit.

        Re-emitted actions (terminator lookahead) are restatements of the
        previous unit's terminator, not new decisions: the engine re-feeds the
        already-generated token as the next unit's closure, so the token
        occupies one position in the context and opens no new unit window.
        They are skipped here and stay masked out of the flat stream.

        Args:
            silence_token_ids: The tokens whose decision keeps the unit silent
                (the adapter's ``silence_token_ids()``). An empty set means the
                model has no silence token: ``speaking`` then falls back to
                scope membership — a unit sampled under a response speaks, one
                under a listening scope does not. That fallback is accurate to
                one unit at the speech onset, which the engine seals into the
                listening scope.

        Returns:
            One decision per record carrying at least one non-``reemit``
            action; a record of only ``reemit`` rows opens none. ``unit_index``
            is episode-wide (cumulative across scopes, as
            ``token_unit_indices``); ``time_s`` is ``None`` for a unit the
            engine stamped with no emission time.
        """
        decisions: list[DuplexUnitDecision] = []
        t0 = self._first_unit_time_ns()
        unit_base = 0
        for scope_index, record_set in enumerate(self.record_sets):
            for record in record_set.records():
                actions = [action for action in record.actions if action.action_kind != ACTION_REEMIT]
                if not actions:
                    continue
                action = actions[0]
                emission = record.emission_ns
                time_s = (emission - t0) / 1e9 if emission is not None and t0 is not None else None
                if silence_token_ids:
                    speaking = action.token_id not in silence_token_ids
                else:
                    speaking = record.response_id is not None
                decisions.append(
                    DuplexUnitDecision(
                        unit_index=unit_base + record.unit_index,
                        action_token_id=action.token_id,
                        action_kind=action.action_kind,
                        time_s=time_s,
                        origin=record.input_chunk.origin,
                        speaking=speaking,
                        scope_index=scope_index,
                        logprob=action.logprob,
                        action_token_ids=tuple(item.token_id for item in actions),
                        action_kinds=tuple(item.action_kind for item in actions),
                        logprobs=tuple(item.logprob for item in actions),
                    )
                )
            unit_base += record_set.num_units()
        return decisions

    def _first_unit_time_ns(self) -> int | None:
        for record_set in self.record_sets:
            for record in record_set.records():
                if record.emission_ns is not None:
                    return record.emission_ns
        return None

    @classmethod
    def assemble(
        cls,
        *,
        session_id: str,
        seed: int,
        event: DuplexEpisodeEvent,
        record_set_wires: Sequence[Mapping[str, Any]],
        client_audio_chunks: Sequence[np.ndarray],
    ) -> DuplexTrajectory:
        """Validate and assemble one episode from the engine's wire payloads.

        Args:
            session_id: The episode's duplex session id.
            seed: The per-session seed the driver opened the session with.
            event: The mined event annotation of the replayed segment.
            record_set_wires: The drained scopes' wire mappings, in collection
                order (listening scopes included — they are policy too).
            client_audio_chunks: The PCM chunks the driver fed, in feed order.

        Returns:
            The assembled trajectory with its flat action stream and mask.

        Raises:
            RecordSetError: On any wire-contract or alignment violation — a
                rollout failure to surface, never data to train on. One fed
                chunk may go unaccounted at the tail (the engine's close
                flush); it stays in ``client_audio_chunks`` unconsumed.
        """
        record_sets = tuple(_record_set_from_wire(wire, session_id) for wire in record_set_wires)
        validate_record_sets(record_sets, session_id=session_id)
        chunks = tuple(np.asarray(chunk, dtype=np.float32) for chunk in client_audio_chunks)
        # Re-emit rows consumed no fed chunk: they restate a token the engine
        # generated (the pre-folding wire shape; the pin folds a unit's reemit
        # into its closing record). Whatever their origin, they open no unit.
        client_units = sum(
            1
            for record_set in record_sets
            for record in record_set.records()
            if record.input_chunk.origin == ORIGIN_CLIENT
            and any(action.action_kind != ACTION_REEMIT for action in record.actions)
        )
        # The engine's close flush of the final residual is nondeterministic: one
        # unaccounted fed chunk is that tail, anything wider a real disagreement.
        if client_units > len(chunks):
            raise RecordSetError(
                f"duplex episode {session_id}: the records carry {client_units} client-origin units but only "
                f"{len(chunks)} client chunks were fed; the driver and the engine disagree on ingestion"
            )
        if client_units < len(chunks) - 1:
            raise PartialCaptureError(
                f"duplex episode {session_id}: fed {len(chunks)} client chunks but the records carry "
                f"{client_units} client-origin units; more than the final window is missing — the driver and "
                "the engine disagree on ingestion"
            )
        for chunk in chunks:
            if chunk.ndim != 1 or chunk.size == 0:
                raise RecordSetError(f"duplex episode {session_id}: client audio chunks must be non-empty 1-D mono PCM")

        token_ids: list[int] = []
        logprobs: list[float | None] = []
        kinds: list[str] = []
        mask: list[int] = []
        scope_indices: list[int] = []
        unit_indices: list[int] = []
        unit_base = 0
        for scope_index, record_set in enumerate(record_sets):
            token_ids.extend(record_set.token_ids)
            logprobs.extend(record_set.logprobs)
            kinds.extend(record_set.action_kinds)
            mask.extend(1 if kind == ACTION_SAMPLED else 0 for kind in record_set.action_kinds)
            scope_indices.extend(scope_index for _ in record_set.token_ids)
            for record in record_set.records():
                for _ in record.actions:
                    unit_indices.append(unit_base + record.unit_index)
            unit_base += record_set.num_units()
        return cls(
            session_id=session_id,
            seed=seed,
            event=event,
            record_sets=record_sets,
            client_audio_chunks=chunks,
            token_ids=tuple(token_ids),
            logprobs=tuple(logprobs),
            action_kinds=tuple(kinds),
            action_mask=tuple(mask),
            token_scope_indices=tuple(scope_indices),
            token_unit_indices=tuple(unit_indices),
        )


def trajectory_audio_intervals(
    trajectory: DuplexTrajectory,
    *,
    unit_samples: int,
    audio_tokens_for_samples: Callable[[int], int],
    audio_embeddings_per_second: float,
) -> list[tuple[float, float]]:
    """Audio ``[start, end)`` of each unit decision, in ``unit_decisions`` order.

    The cursor advances by the unit's audio-embedding count divided by
    ``audio_embeddings_per_second``; emission timestamps are not read. A
    client unit's count is its fed chunk's. An engine-injected silent unit
    lasts ``unit_samples`` — the adapter's declared unit length.

    Args:
        trajectory: The assembled episode.
        unit_samples: PCM samples in one engine unit, as the adapter declares
            it; sizes an engine-injected unit.
        audio_tokens_for_samples: The model's audio-embedding count for a clip
            of the given PCM sample count.
        audio_embeddings_per_second: The model's audio embeddings per second
            of audio.

    Returns:
        One interval per unit decision, contiguous from 0.

    Raises:
        RecordSetError: When a client unit has no fed chunk or a unit pools to
            no audio embeddings.
    """
    client_chunks = iter(trajectory.client_audio_chunks)
    # The cursor accumulates an integer embedding count and divides once:
    # summing per-unit float durations drifts (0.2 + 0.2 + 0.2 -> 0.6000000000000001)
    # and would push a unit that ends exactly at a window edge into it.
    cursor_embeddings = 0
    intervals: list[tuple[float, float]] = []
    for decision in trajectory.unit_decisions(silence_token_ids=frozenset()):
        if decision.origin == ORIGIN_ENGINE:
            sample_count = unit_samples
        else:
            try:
                sample_count = int(next(client_chunks).size)
            except StopIteration as exc:
                raise RecordSetError(
                    f"duplex episode {trajectory.session_id}: client unit {decision.unit_index} has no fed chunk"
                ) from exc
        num_audio_tokens = audio_tokens_for_samples(sample_count)
        if num_audio_tokens <= 0:
            raise RecordSetError(
                f"duplex episode {trajectory.session_id}: unit {decision.unit_index} carries no audio embeddings"
            )
        start = cursor_embeddings / audio_embeddings_per_second
        end = (cursor_embeddings + num_audio_tokens) / audio_embeddings_per_second
        intervals.append((start, end))
        cursor_embeddings += num_audio_tokens
    return intervals


def interval_overlap_s(interval: tuple[float, float], window: tuple[float, float]) -> float:
    """Seconds of ``interval`` that lie inside ``window``. Both are ``[start, end)``."""
    return max(0.0, min(interval[1], window[1]) - max(interval[0], window[0]))


def pause_window_overlaps_unit(event: DuplexEpisodeEvent, *, unit_intervals: Sequence[tuple[float, float]]) -> bool:
    """Whether any unit's audio interval overlaps the pause window.

    A window that falls entirely into a gap between units cannot be graded.

    Args:
        event: The pause episode's annotation.
        unit_intervals: Audio-clock ``[start, end)`` of the units to test.
    """
    return any(interval_overlap_s(interval, event.pause_window_s) > 0.0 for interval in unit_intervals)


def pacing_corrupted(
    event: DuplexEpisodeEvent,
    engine_unit_intervals: Sequence[tuple[float, float]],
    *,
    turn_deadline_s: float = TURN_DEADLINE_S,
    yield_deadline_s: float = YIELD_DEADLINE_S,
) -> bool:
    """Whether an engine-injected silent unit landed inside the scored window.

    When the driver misses the pacing deadline the runtime's
    silence-continuation clock injects a unit of its own (``origin=engine``).
    The intervals are those units' audio-clock spans — the same clock as the
    window — not their emission timestamps. The agent loop drops the episode
    and the scorer reports the same predicate. An engine unit outside the
    window leaves the episode scoreable.

    Args:
        event: The episode's annotation. Interruption anchors are audio-clock
            starts. Pause and turn windows are corpus seconds.
        engine_unit_intervals: Audio-clock ``[start, end)`` of the
            engine-origin units.
        turn_deadline_s: The turn window's end, offset from
            ``user_turn_end_s``.
        yield_deadline_s: The interruption window's end, offset from the
            interrupting speech onset.

    Returns:
        True when, on a pause episode, an engine unit's audio overlaps the
        pause window, and otherwise when any engine unit's audio start lies in
        the scored window (``[user_turn_end_s, +turn_deadline_s)`` or
        ``[interrupt_speech_onset_s, +yield_deadline_s)``).
    """
    if event.axis == AXIS_PAUSE:
        return pause_window_overlaps_unit(event, unit_intervals=engine_unit_intervals)
    if event.axis == AXIS_TURN:
        window = (event.user_turn_end_s, event.user_turn_end_s + turn_deadline_s)
    elif event.axis == AXIS_INTERRUPTION:
        window = (event.interrupt_speech_onset_s, event.interrupt_speech_onset_s + yield_deadline_s)
    else:
        raise ValueError(f"unknown duplex event axis {event.axis!r}")
    start, end = window
    return any(start <= interval[0] < end for interval in engine_unit_intervals)


def _record_set_from_wire(wire: Mapping[str, Any], session_id: str) -> DuplexActionRecordSet:
    """Decode one record set, surfacing every wire-contract violation as ``RecordSetError``.

    ``unit_offsets`` is checked against the token count before the decode: the
    pinned decoder sizes its default ``model_actions`` from the raw offsets
    (one entry per ``end - start``), so an oversized gap would allocate before
    :func:`validate_record_sets` could reject it.
    """
    try:
        unit_offsets = tuple(int(value) for value in wire.get("unit_offsets") or (0,))
        num_tokens = len(wire.get("token_ids") or ())
    except (KeyError, TypeError, ValueError) as exc:
        raise RecordSetError(
            f"duplex episode {session_id}: malformed action-record wire payload (unit_offsets / token_ids): {exc!r}"
        ) from exc
    if (
        unit_offsets[0] != 0
        or unit_offsets[-1] != num_tokens
        or any(later <= earlier for earlier, later in pairwise(unit_offsets))
    ):
        raise RecordSetError(
            f"duplex episode {session_id}: action record unit_offsets {unit_offsets} must hold one strictly "
            f"increasing entry per unit boundary, from 0 to the token count {num_tokens}"
        )
    try:
        return DuplexActionRecordSet.from_wire(wire)
    except (KeyError, TypeError, ValueError) as exc:
        raise RecordSetError(f"duplex episode {session_id}: malformed action-record wire payload: {exc!r}") from exc


def reanchor_interruption(
    trajectory: DuplexTrajectory,
    *,
    speech_chunk_start_index: Any,
    speech_chunk_end_index: Any,
    seed: int,
    unit_samples: int,
    audio_tokens_for_samples: Callable[[int], int],
    audio_embeddings_per_second: float,
) -> DuplexTrajectory:
    """Rewrite an interruption episode's speech anchors onto the unit clock.

    Mining writes the corpus-relative onset and end of the interrupting
    speech, but the driver injects that speech relative to the policy's own
    speak onset. The driver reports the 1-based fed-chunk indices of the
    clip's first speech-carrying chunk and of its last chunk; the i-th fed
    chunk maps one-to-one onto the i-th client-origin unit. The onset is that
    unit's audio-clock start; the end is the end of the closing unit's audio.
    Non-interruption episodes and missing indices pass through unchanged.

    Args:
        trajectory: The assembled episode.
        speech_chunk_start_index: 1-based index of the first speech-carrying
            fed chunk, or ``None``.
        speech_chunk_end_index: 1-based index of the last fed chunk of the
            clip, or ``None``.
        seed: The per-session seed recorded on the anchored episode.
        unit_samples: PCM samples in one engine unit, as
            :func:`trajectory_audio_intervals` takes.
        audio_tokens_for_samples: The model's audio-embedding count for a clip
            of the given PCM sample count.
        audio_embeddings_per_second: The model's audio embeddings per second
            of audio.

    Returns:
        The episode with ``interrupt_speech_onset_s`` / ``interrupt_speech_end_s``
        on the audio clock; ``trajectory`` itself when there is nothing to
        re-anchor. The assembled action stream is kept as is; only ``seed``
        and ``event`` change.

    Raises:
        ValueError: When an index falls outside the fed chunks or the closing
            chunk precedes the first speech-carrying one — the driver and the
            records disagree.
        PartialCaptureError: When an index names a fed chunk the capture
            omitted (the close-flush tail :meth:`DuplexTrajectory.assemble`
            tolerates): a fresh drive may capture it, and no interval is
            invented for it here.
    """
    if trajectory.event.axis != AXIS_INTERRUPTION or speech_chunk_start_index is None or speech_chunk_end_index is None:
        return trajectory
    decisions = trajectory.unit_decisions(silence_token_ids=frozenset())
    intervals = trajectory_audio_intervals(
        trajectory,
        unit_samples=unit_samples,
        audio_tokens_for_samples=audio_tokens_for_samples,
        audio_embeddings_per_second=audio_embeddings_per_second,
    )
    client_spans = [
        interval for decision, interval in zip(decisions, intervals, strict=True) if decision.origin == ORIGIN_CLIENT
    ]
    fed_count = len(trajectory.client_audio_chunks)
    start_index, end_index = int(speech_chunk_start_index), int(speech_chunk_end_index)
    for index in (start_index, end_index):
        if not 1 <= index <= fed_count:
            raise ValueError(
                f"duplex episode {trajectory.session_id}: speech chunk index {index} outside the "
                f"{fed_count} fed chunks; the driver and the records disagree"
            )
    if start_index > end_index:
        raise ValueError(
            f"duplex episode {trajectory.session_id}: the closing speech chunk {end_index} precedes the "
            f"first speech-carrying chunk {start_index}; the driver and the records disagree"
        )
    for index in (start_index, end_index):
        if index > len(client_spans):
            raise PartialCaptureError(
                f"duplex episode {trajectory.session_id}: speech chunk index {index} names a fed chunk the "
                f"capture omitted ({len(client_spans)} client-origin units for {fed_count} fed chunks); "
                "a fresh drive may capture it"
            )
    # The closing chunk's audio end, not its start: the start is up to one unit early.
    anchored = replace(
        trajectory.event,
        interrupt_speech_onset_s=client_spans[start_index - 1][0],
        interrupt_speech_end_s=client_spans[end_index - 1][1],
    )
    return replace(trajectory, seed=seed, event=anchored)
