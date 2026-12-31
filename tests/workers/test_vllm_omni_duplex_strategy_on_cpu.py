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
"""CPU tests for the duplex episode driver against a fake duplex engine client.

The fake mirrors the engine contract the driver consumes: open/close, paced
appends, events, the commit-affecting unit windows, and the post-close
terminal cache (retention spills every sealed scope there; the driver makes
no in-flight collects). No vLLM-Omni duplex symbols are instantiated, so the
suite runs without an accelerator. The fixture framing is 16 kHz with
160-sample units (10 ms), so a paced episode finishes in milliseconds.
"""

from __future__ import annotations

import asyncio
import logging
import struct
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import LISTEN_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID, record_set_wire
from verl_omni.workers.rollout.vllm import duplex_strategy as strategy_module
from verl_omni.workers.rollout.vllm.duplex_strategy import (
    DuplexEpisodeError,
    DuplexStrategy,
    speak_wait_seconds,
)

SAMPLE_RATE_HZ = 16000
UNIT_SAMPLES = 160


def interruption_event(*, onset_s: float = 2.0, end_s: float = 5.0) -> dict[str, Any]:
    """An interruption episode's event mapping: the interrupting speech's onset and end."""
    return {"axis": "interruption", "interrupt_speech_onset_s": onset_s, "interrupt_speech_end_s": end_s}


@dataclass
class _Event:
    type: str
    code: str | None = None


class _SessionError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class FakeHandle:
    """A duplex session handle fake with a scriptable event timeline."""

    def __init__(self, engine: FakeDuplexOmni, session_id: str, *, script: list):
        self.session_id = session_id
        self._engine = engine
        self._script = list(script)
        self._queue: asyncio.Queue = asyncio.Queue()
        self._after_append: list[tuple[int, _Event]] = []
        self.closed = False
        self.appends: list[tuple[bytes, bool]] = []
        self.append_times: list[float] = []
        self.event_times: dict[str, float] = {}
        self.commits = 0
        #: Appends completed before each commit (commit ordering).
        self.commit_log: list[int] = []
        #: In-flight collection attempts — the driver must make none.
        self.collect_calls = 0
        for item in self._script:
            if isinstance(item, tuple) and item and item[0] == "after_append":
                _, count, event_type = item
                self._after_append.append((int(count), _Event(str(event_type))))
            else:
                self._queue.put_nowait(item if isinstance(item, _Event) else _Event(item))

    async def submit(self, command):
        return None

    async def append_audio(self, audio: bytes, *, format: str, sample_rate_hz: int, is_speech=None, **kwargs):
        if self.closed:
            raise _SessionError(f"duplex session {self.session_id} is closed")
        assert format == "pcm_f32le" and sample_rate_hz == SAMPLE_RATE_HZ
        self.appends.append((audio, bool(is_speech)))
        self.append_times.append(asyncio.get_running_loop().time())
        due = [event for count, event in self._after_append if count == len(self.appends)]
        self._after_append = [(count, event) for count, event in self._after_append if count != len(self.appends)]
        for event in due:
            self._queue.put_nowait(event)

    async def commit(self, **kwargs):
        self.commits += 1
        self.commit_log.append(len(self.appends))

    async def collect_action_records(self, response_id=None, **kwargs):
        self.collect_calls += 1
        raise _SessionError("action_capture_not_retained")

    async def close(self, *, reason: str = "client_close", **kwargs):
        if self.closed:
            return
        self.closed = True
        self.close_reason = reason
        self._engine.concurrent_opens -= 1
        self._queue.put_nowait(_Event("session.closed"))

    async def events(self):
        while True:
            event = await self._queue.get()
            if event.type == "error":
                self.closed = True
            self.event_times[event.type] = asyncio.get_running_loop().time()
            yield event
            if event.type == "session.closed":
                return


@dataclass
class _RecordSet:
    wire: dict

    @property
    def status(self):
        return self.wire.get("status")

    def to_wire(self):
        return self.wire


class FakeDuplexOmni:
    """Engine fake: opens scripted sessions; the terminal cache drains post-close.

    ``terminal_wires`` is the template copied into each session's cache at
    open. ``open_errors`` replays one error per ``open_session`` call
    (``None`` entries open normally).
    """

    def __init__(
        self,
        *,
        script: list[str],
        terminal_wires: list[dict] | None = None,
        open_errors: list[Exception | None] | None = None,
    ):
        self.script = script
        if terminal_wires is None:
            # One sealed scope by default, like the engine's drain after close.
            terminal_wires = [record_set_wire(session_id="duplex-0", response_id="resp-1")]
        self.terminal_wires = list(terminal_wires)
        self.open_errors = list(open_errors) if open_errors is not None else []
        self.handles: list[FakeHandle] = []
        self.open_configs: list[dict] = []
        self.terminal_caches: dict[str, list[dict]] = {}
        #: ``(session_id, session_closed_at_call)`` per terminal-cache collect.
        self.terminal_collect_log: list[tuple[str, bool]] = []
        self.concurrent_opens = 0
        self.max_concurrent_opens = 0

    async def open_session(self, config, **kwargs):
        if self.open_errors:
            error = self.open_errors.pop(0)
            if error is not None:
                raise error
        self.open_configs.append(dict(config))
        handle = FakeHandle(self, f"duplex-{len(self.handles)}", script=self.script)
        self.handles.append(handle)
        self.terminal_caches[handle.session_id] = [dict(wire) for wire in self.terminal_wires]
        self.concurrent_opens += 1
        self.max_concurrent_opens = max(self.max_concurrent_opens, self.concurrent_opens)
        return handle

    def collect_action_records(self, session_id, response_id=None, **kwargs):
        handle = next((item for item in self.handles if item.session_id == session_id), None)
        self.terminal_collect_log.append((session_id, bool(handle is not None and handle.closed)))
        if handle is None or not handle.closed:
            raise AssertionError("terminal-cache collect before the session closed")
        cache = self.terminal_caches.get(session_id) or []
        if not cache:
            raise _SessionError("action_capture_not_retained")
        wire = dict(cache.pop(0))
        wire["session_id"] = session_id
        return _RecordSet(wire)


def _server(engine, *, duplex_session: dict | None = None) -> SimpleNamespace:
    vllm_omni: dict[str, Any] = {}
    if duplex_session is not None:
        vllm_omni["duplex_session"] = duplex_session
    return SimpleNamespace(engine=engine, config=SimpleNamespace(engine_kwargs={"vllm_omni": vllm_omni}))


def _strategy(fake_engine, *, duplex_session: dict | None = None) -> DuplexStrategy:
    return DuplexStrategy(_server(fake_engine, duplex_session=duplex_session))


def _chunks(count: int, *, speech_from: int | None = None, speech_to: int | None = None) -> list[dict]:
    """``speech_from``/``speech_to`` bracket the speech-carrying chunks (half-open), as a mined clip does."""
    return [
        {
            "pcm": [0.01] * UNIT_SAMPLES,
            "is_speech": speech_from is not None and speech_from <= index < (speech_to or count),
        }
        for index in range(count)
    ]


def _run_spec(**overrides) -> dict:
    spec: dict[str, Any] = {
        "episode_id": "ep-1",
        "axis": "turn",
        "seed": 11,
        "temperature": 0.7,
        "chunks": _chunks(3, speech_from=0),
        "event": {"axis": "turn", "user_turn_end_s": 1.0},
        "tail_horizon_s": 0.0,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "unit_samples": UNIT_SAMPLES,
        "session_config": {},
    }
    spec.update(overrides)
    return spec


def _interruption_spec(**overrides) -> dict:
    spec = _run_spec(
        axis="interruption",
        event=interruption_event(),
        chunks=_chunks(3, speech_from=1),  # a non-speech lead chunk ahead of the speech
        inject={"delay_s": 0.0, "tail_silence_chunks": 1},
        speak_wait_horizon_s=2.0,
    )
    spec.update(overrides)
    return spec


@pytest.mark.asyncio
async def test_turn_episode_feeds_chunks_and_drains_records():
    engine = FakeDuplexOmni(
        script=["response.done", "session.closed"],
        terminal_wires=[record_set_wire(session_id="duplex-0", response_id="resp-1")],
    )
    result = await _strategy(engine).run_duplex_episode(_run_spec())
    handle = engine.handles[0]
    assert len(handle.appends) == 3
    assert engine.open_configs[0]["action_capture"] is True
    assert engine.open_configs[0]["seed"] == 11
    assert "modalities" not in engine.open_configs[0]
    # The scopes arrive through the post-close terminal drain only.
    assert handle.collect_calls == 0
    assert [closed for _, closed in engine.terminal_collect_log] == [True, True]
    assert len(result["record_sets"]) == 1
    assert all(wire["session_id"] == handle.session_id for wire in result["record_sets"])
    # The fed chunks ride the result for trajectory assembly.
    assert len(result["client_chunks"]) == 3
    assert handle.closed


@pytest.mark.parametrize(
    ("session_config", "sampling", "expected_merged"),
    [
        pytest.param(
            {
                "idle_timeout_s": 30.0,
                "modalities": ["text"],
                "ref_audio": "data:audio/wav;base64,AAAA",
                "extra_body": {"plugin_option": "on"},
            },
            {"top_p": 0.9, "top_k": 50},
            {
                "extra_body": {"plugin_option": "on", "auto_response": True},
                "idle_timeout_s": 30.0,
                "modalities": ["text"],
                "ref_audio": "data:audio/wav;base64,AAAA",
            },
            id="override",
        ),
        pytest.param({}, {"top_p": None, "top_k": None}, {"extra_body": {"auto_response": True}}, id="absent"),
    ],
)
@pytest.mark.asyncio
async def test_session_config_merges_the_adapter_s_fields_under_the_driver_s_own(
    session_config, sampling, expected_merged
):
    engine = FakeDuplexOmni(script=["session.closed"])
    await _strategy(engine).run_duplex_episode(_run_spec(session_config=session_config, **sampling))
    config = engine.open_configs[0]
    # The adapter's keys survive and the driver's auto_response is added; either
    # shallow merge would silently drop one of the two.
    for key, expected in expected_merged.items():
        assert config[key] == expected
    assert config["action_capture"] is True and config["seed"] == 11 and config["temperature"] == 0.7
    # Sampling knobs ride in only when set; absent ones must not pin defaults.
    if sampling["top_p"] is None:
        assert "top_p" not in config and "top_k" not in config
    else:
        assert (config["top_p"], config["top_k"]) == (sampling["top_p"], sampling["top_k"])
    assert "instructions" not in config


@pytest.mark.parametrize("missing", ["sample_rate_hz", "unit_samples"])
@pytest.mark.asyncio
async def test_spec_without_framing_fails_fast(missing):
    engine = FakeDuplexOmni(script=["session.closed"])
    spec = _run_spec()
    del spec[missing]
    with pytest.raises(ValueError, match=missing):
        await _strategy(engine).run_duplex_episode(spec)
    assert engine.open_configs == []  # nothing opened


@pytest.mark.asyncio
async def test_spec_without_a_required_knob_fails_fast():
    engine = FakeDuplexOmni(script=["session.closed"])
    spec = _interruption_spec()
    del spec["speak_wait_horizon_s"]
    del spec["inject"]["tail_silence_chunks"]
    with pytest.raises(ValueError, match=r"\['inject.tail_silence_chunks', 'speak_wait_horizon_s'\]"):
        await _strategy(engine).run_duplex_episode(spec)
    assert engine.open_configs == []


@pytest.mark.asyncio
async def test_spec_with_a_non_mapping_extra_body_fails_fast():
    engine = FakeDuplexOmni(script=["session.closed"])
    with pytest.raises(ValueError, match="extra_body must be a mapping"):
        await _strategy(engine).run_duplex_episode(_run_spec(session_config={"extra_body": "on"}))
    assert engine.open_configs == []


@pytest.mark.asyncio
async def test_speech_hints_reach_the_appends():
    engine = FakeDuplexOmni(script=["session.closed"])
    await _strategy(engine).run_duplex_episode(_run_spec())
    speech_flags = [is_speech for _, is_speech in engine.handles[0].appends]
    assert speech_flags == [True, True, True]
    pcm = struct.unpack(f"<{UNIT_SAMPLES}f", engine.handles[0].appends[0][0])
    assert pcm[0] == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_silence_chunks_are_one_unit_of_the_spec_s_framing():
    engine = FakeDuplexOmni(script=["session.closed"])
    await _strategy(engine).run_duplex_episode(_interruption_spec())
    silences = [audio for audio, is_speech in engine.handles[0].appends if not is_speech]
    assert silences and all(len(audio) == UNIT_SAMPLES * 4 for audio in silences)


@pytest.mark.asyncio
async def test_interruption_injection_waits_for_the_speak_onset():
    script = ["response.speak", "response.done", "session.closed"]
    engine = FakeDuplexOmni(script=script)
    result = await _strategy(engine).run_duplex_episode(_interruption_spec())
    appends = engine.handles[0].appends
    # Speech + tail silence, all fed after the onset event.
    assert len(appends) == 3 + 1
    assert [is_speech for _, is_speech in appends] == [False, True, True, False]
    assert result["client_chunks"]
    # 1-based fed-chunk indices: the clip's first speech-carrying chunk and
    # its last chunk (the tail silence is not part of the clip).
    assert (result["speech_chunk_start_index"], result["speech_chunk_end_index"]) == (2, 3)


@pytest.mark.asyncio
async def test_audio_delta_keys_the_interruption_onset(caplog):
    engine = FakeDuplexOmni(script=["response.output_audio.delta", "session.closed"])
    with caplog.at_level(logging.WARNING):
        result = await _strategy(engine).run_duplex_episode(
            _interruption_spec(chunks=_chunks(2, speech_from=0), inject={"delay_s": 0.0, "tail_silence_chunks": 0})
        )
    assert "no speak onset" not in caplog.text
    assert (result["speech_chunk_start_index"], result["speech_chunk_end_index"]) == (1, 2)


@pytest.mark.asyncio
async def test_speak_after_the_lead_in_is_observed_while_silence_is_fed(caplog):
    # The speak event exists only after the third append. An unfed wait never
    # reaches that append and logs the onset warning.
    engine = FakeDuplexOmni(script=[("after_append", 3, "response.speak")])
    with caplog.at_level(logging.WARNING):
        await _strategy(engine).run_duplex_episode(
            _interruption_spec(
                lead_in_chunks=_chunks(2, speech_from=0), inject={"delay_s": 0.0, "tail_silence_chunks": 0}
            )
        )
    flags = [is_speech for _, is_speech in engine.handles[0].appends]
    assert flags[:2] == [True, True]
    assert False in flags[2:]
    assert any(flags[flags.index(False) + 1 :])
    assert "no speak onset" not in caplog.text


@pytest.mark.asyncio
async def test_clip_starts_at_onset_plus_delay_at_the_unit_cadence(caplog):
    engine = FakeDuplexOmni(script=[("after_append", 3, "response.speak")])
    spec = _interruption_spec(
        chunks=_chunks(2, speech_from=0),
        lead_in_chunks=_chunks(2, speech_from=0),
        inject={"delay_s": 0.6, "tail_silence_chunks": 0},
        speak_wait_horizon_s=8.0,
        unit_samples=SAMPLE_RATE_HZ,  # one-second units: the delay is a fraction of a unit
    )
    with caplog.at_level(logging.WARNING):
        await _strategy(engine).run_duplex_episode(spec)
    handle = engine.handles[0]
    assert [is_speech for _, is_speech in handle.appends] == [True, True, False, True, True]
    onset = handle.event_times["response.speak"]
    assert handle.append_times[3] == pytest.approx(onset + 0.6, abs=0.05)
    assert "no speak onset" not in caplog.text


@pytest.mark.asyncio
async def test_clip_appends_keep_the_unit_cadence_when_the_policy_spoke_during_the_lead_in(caplog):
    # The speak event lands after the first lead-in unit, so the inject instant
    # (onset + delay) has expired by the time the lead-in ends. The clip must
    # start at a live deadline and stay one unit per append, not run back-to-
    # back against the expired one.
    engine = FakeDuplexOmni(script=[("after_append", 1, "response.speak")])
    unit_seconds = UNIT_SAMPLES / SAMPLE_RATE_HZ
    spec = _interruption_spec(
        lead_in_chunks=_chunks(10, speech_from=0),
        chunks=_chunks(3, speech_from=0),
        inject={"delay_s": 0.6 * unit_seconds, "tail_silence_chunks": 0},
        speak_wait_horizon_s=8.0,
    )
    with caplog.at_level(logging.WARNING):
        await _strategy(engine).run_duplex_episode(spec)
    times = engine.handles[0].append_times
    assert len(times) == 13  # the lead-in, then the clip, no tail
    clip = times[10:]
    assert all(later - earlier >= unit_seconds / 2 for earlier, later in zip(clip, clip[1:], strict=False))
    assert clip[0] >= times[9]  # never before the lead-in's last append
    assert "past the unit deadline" not in caplog.text  # no append ran against an expired schedule
    assert "inject instant" in caplog.text and "starting the interrupting clip now" in caplog.text


@pytest.mark.asyncio
async def test_interruption_lead_in_is_fed_before_the_clip_and_does_not_commit():
    engine = FakeDuplexOmni(script=["response.speak", "response.done", "session.closed"])
    result = await _strategy(engine).run_duplex_episode(
        _interruption_spec(
            commit=True,
            chunks=_chunks(2, speech_from=0),
            lead_in_chunks=_chunks(2, speech_from=0),
            inject={"delay_s": 0.0, "tail_silence_chunks": 0},
        )
    )
    handle = engine.handles[0]
    assert [is_speech for _, is_speech in handle.appends] == [True, True, True, True]
    # The lead-in is the first two chunks. The one commit is the clip's last speech chunk.
    assert handle.commit_log == [4]
    assert (result["speech_chunk_start_index"], result["speech_chunk_end_index"]) == (3, 4)


@pytest.mark.asyncio
async def test_interruption_without_a_speech_chunk_fails_the_episode():
    engine = FakeDuplexOmni(script=["response.speak", "session.closed"])
    spec = _interruption_spec(
        chunks=[{"pcm": [0.0] * UNIT_SAMPLES, "is_speech": False} for _ in range(2)],
        inject={"delay_s": 0.0, "tail_silence_chunks": 0},
    )
    with pytest.raises(DuplexEpisodeError, match="no is_speech chunk"):
        await _strategy(engine).run_duplex_episode(spec)
    assert engine.handles[0].appends == []  # nothing fed before the failure


@pytest.mark.asyncio
async def test_interruption_delay_reanchors_to_the_speak_onset():
    # delay_s > 0: the driver feeds pre-onset silence on the session's input
    # clock and injects the interrupting speech only after onset + delay.
    # The onset rides absolute event-loop time — the same base the feed
    # schedules run on; an episode-relative onset would skip the silence
    # phase and inject immediately.
    engine = FakeDuplexOmni(script=["response.speak", "session.closed"])
    result = await _strategy(engine).run_duplex_episode(
        _interruption_spec(
            chunks=_chunks(3, speech_from=0, speech_to=2),  # a trailing silence chunk inside the clip
            inject={"delay_s": 0.15, "tail_silence_chunks": 1},
        )
    )
    handle = engine.handles[0]
    onset_time = handle.event_times["response.speak"]
    first_speech_time = next(
        time for time, (_, is_speech) in zip(handle.append_times, handle.appends, strict=False) if is_speech
    )
    # Only the silences before the first speech append are the pre-onset feed.
    silence_times = [
        time
        for time, (_, is_speech) in zip(handle.append_times, handle.appends, strict=False)
        if not is_speech and time < first_speech_time
    ]
    # ~delay/unit pre-onset silences, plus any silence the onset wait itself
    # fed so the engine could emit the speak. Zero would be the clock-base mixup.
    assert 5 <= len(silence_times) <= 24
    # The interrupting speech starts no earlier than onset + delay.
    assert first_speech_time - onset_time >= 0.1
    # The end index is the clip's last speech-carrying chunk: the clip's own
    # trailing silence chunk and the injected tail both follow it.
    assert result["speech_chunk_end_index"] == len(result["client_chunks"]) - 2
    assert result["speech_chunk_start_index"] == result["speech_chunk_end_index"] - 1


@pytest.mark.asyncio
async def test_non_interruption_episodes_report_no_speech_indices():
    engine = FakeDuplexOmni(script=["session.closed"])
    result = await _strategy(engine).run_duplex_episode(_run_spec())
    assert result["speech_chunk_start_index"] is None and result["speech_chunk_end_index"] is None


@pytest.mark.parametrize(
    ("chunks", "expected_commit_log"),
    [
        pytest.param(_chunks(3, speech_from=0, speech_to=2), [2], id="tail-silence"),
        pytest.param(_chunks(3, speech_from=0), [3], id="all-speech"),
        pytest.param(_chunks(2), [], id="no-speech"),
    ],
)
@pytest.mark.asyncio
async def test_commit_rides_the_last_speech_chunk(chunks, expected_commit_log):
    # Each paced append is its own input unit, so a commit after the whole
    # feed lands in the engine's silent-commit drop. It must fire while the
    # last speech-carrying chunk's unit window is still open — never on the
    # non-speech tail — and a speech-free episode commits nothing at all.
    engine = FakeDuplexOmni(script=["session.closed"])
    await _strategy(engine).run_duplex_episode(_run_spec(chunks=chunks, commit=True))
    handle = engine.handles[0]
    assert handle.commit_log == expected_commit_log
    assert len(handle.appends) == len(chunks)  # the non-speech tail is still fed


@pytest.mark.asyncio
async def test_ndarray_chunks_feed_the_full_pcm_stream():
    # The dataset emits ndarray chunks; truth-testing one raises, so the
    # driver normalizes by identity and feeds the whole buffer as f32 bytes.
    engine = FakeDuplexOmni(script=["session.closed"])
    chunks = [{"pcm": np.zeros(SAMPLE_RATE_HZ, dtype=np.float32), "is_speech": True} for _ in range(2)]
    result = await _strategy(engine).run_duplex_episode(_run_spec(chunks=chunks))
    handle = engine.handles[0]
    assert all(len(audio) == SAMPLE_RATE_HZ * 4 for audio, _ in handle.appends)
    assert len(result["client_chunks"]) == 2
    assert len(result["client_chunks"][0]) == SAMPLE_RATE_HZ


@pytest.mark.asyncio
async def test_open_session_retries_capacity_exhausted(monkeypatch):
    monkeypatch.setattr(strategy_module, "_DUPLEX_OPEN_RETRY_S", 0.001)
    engine = FakeDuplexOmni(script=["session.closed"], open_errors=[_SessionError("capacity_exhausted")])
    result = await _strategy(engine).run_duplex_episode(_run_spec())
    assert len(engine.handles) == 1  # the retried open succeeded
    assert result["session_id"] == engine.handles[0].session_id


@pytest.mark.asyncio
async def test_open_session_deadline_raises(monkeypatch):
    monkeypatch.setattr(strategy_module, "_DUPLEX_OPEN_RETRY_S", 0.001)
    monkeypatch.setattr(strategy_module, "_DUPLEX_OPEN_WAIT_S", 0.05)
    engine = FakeDuplexOmni(script=["session.closed"], open_errors=[_SessionError("capacity_exhausted")] * 50)
    with pytest.raises(DuplexEpisodeError, match="capacity_exhausted"):
        await _strategy(engine).run_duplex_episode(_run_spec())


@pytest.mark.asyncio
async def test_engine_error_cancels_the_feed_and_surfaces_once():
    # Many chunks: without cancelling the feed, later appends would raise
    # "session is closed" and hide the engine's output_backpressure.
    engine = FakeDuplexOmni(script=[_Event("error", code="output_backpressure")])
    with pytest.raises(DuplexEpisodeError, match="output_backpressure"):
        await _strategy(engine).run_duplex_episode(_run_spec(chunks=_chunks(20, speech_from=0)))
    handle = engine.handles[0]
    assert handle.closed
    assert len(handle.appends) < 20
    # The failure path still drains the sealed cache after close.
    assert engine.terminal_caches[handle.session_id] == []
    assert engine.terminal_collect_log
    assert all(closed for _, closed in engine.terminal_collect_log)


@pytest.mark.asyncio
async def test_no_records_is_a_rollout_failure():
    engine = FakeDuplexOmni(script=["session.closed"], terminal_wires=[])
    with pytest.raises(DuplexEpisodeError, match="no action-record scopes"):
        await _strategy(engine).run_duplex_episode(_run_spec())


@pytest.mark.asyncio
async def test_generate_hooks_refuse():
    strategy = _strategy(None)
    with pytest.raises(RuntimeError, match="session-only"):
        strategy.preprocess_input(None, {}, None)
    with pytest.raises(RuntimeError, match="session-only"):
        await strategy.run_generation(None, None, "r", None, 0)
    with pytest.raises(RuntimeError, match="session-only"):
        strategy.process_output(None, None, {})


def test_requires_a_duplex_engine_client():
    strategy = _strategy(None)
    # The validator raises synchronously; no event loop is needed (or leaked).
    with pytest.raises(DuplexEpisodeError, match="did not build a duplex engine client"):
        strategy._require_duplex_client()


def test_strategy_selector_routes_duplex():
    from verl_omni.workers.rollout.vllm.ar_strategy import ARStrategy
    from verl_omni.workers.rollout.vllm.async_server import resolve_output_mode_strategy
    from verl_omni.workers.rollout.vllm.diffusion_strategy import DiffusionStrategy

    assert resolve_output_mode_strategy("duplex") is DuplexStrategy
    assert resolve_output_mode_strategy("ar") is ARStrategy
    assert resolve_output_mode_strategy("diffusion") is DiffusionStrategy
    assert resolve_output_mode_strategy("unknown") is DiffusionStrategy


def test_engine_client_is_duplex_omni_with_bounded_scheduler_rpcs():
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    from verl_omni.workers.rollout.vllm import async_server as server_module
    from verl_omni.workers.rollout.vllm.ar_strategy import ARStrategy

    duplex_client = DuplexStrategy.engine_client_factory()
    assert duplex_client is server_module._RolloutDuplexOmni
    assert list(duplex_client.__mro__[1:3]) == [server_module._BoundedSchedulerRPCMixin, DuplexOmni]
    assert not issubclass(duplex_client, server_module._RolloutAsyncOmni)
    assert duplex_client.collective_rpc is server_module._BoundedSchedulerRPCMixin.collective_rpc
    # AR and diffusion keep the server's default client and the model-runner patch.
    assert ARStrategy.engine_client_factory is None
    assert ARStrategy.patches_model_runner is True and DuplexStrategy.patches_model_runner is False
    assert issubclass(server_module._RolloutAsyncOmni, server_module._BoundedSchedulerRPCMixin)


def test_preprocess_engine_kwargs_drops_the_trainer_only_keys(monkeypatch):
    strategy = DuplexStrategy(SimpleNamespace(model_config=SimpleNamespace(true_on_policy=False)))
    kwargs = {"duplex_pg_tokens": "control", "duplex_session": {"max_sessions_per_worker": 4}, "output_mode": "duplex"}
    strategy.preprocess_engine_kwargs(kwargs)
    assert kwargs == {}
    with pytest.raises(ValueError, match="duplex_pg_tokens"):
        DuplexStrategy(SimpleNamespace(model_config=SimpleNamespace(true_on_policy=False))).preprocess_engine_kwargs(
            {"duplex_pg_tokens": "tokens"}
        )


def _terminal_wire(*, response_id, epoch, turn_id, status, token_id, logprob, emission_ns):
    """One sealed scope's wire with a single sampled unit, pinned to the driver's session."""
    return record_set_wire(
        session_id="duplex-0",
        response_id=response_id,
        epoch=epoch,
        turn_id=turn_id,
        status=status,
        units=[{"action": (token_id, "sampled", logprob), "emission_ns": emission_ns}],
    )


@pytest.mark.parametrize(
    ("script", "terminal_wires", "expected_order"),
    [
        pytest.param(
            ["response.speak", "audio.cancelled", "response.done", "session.closed"],
            [
                _terminal_wire(
                    response_id="resp-late",
                    epoch=1,
                    turn_id=2,
                    status="completed",
                    token_id=SPEAK_CONTENT_TOKEN_ID,
                    logprob=-1.0,
                    emission_ns=9_000_000_000,
                ),
                _terminal_wire(
                    response_id=None,
                    epoch=1,
                    turn_id=1,
                    status="truncated_interruption",
                    token_id=LISTEN_TOKEN_ID,
                    logprob=-0.2,
                    emission_ns=3_000_000_000,
                ),
            ],
            [("response_id", [None, "resp-late"]), ("status", ["truncated_interruption", "completed"])],
            id="chronological",
        ),
        # Epoch 0 carries the larger turn id and emission time, so only the epoch
        # member of the sort key places it first: a key without epoch returns [1, 0].
        pytest.param(
            ["session.closed"],
            [
                _terminal_wire(
                    response_id="resp-1",
                    epoch=1,
                    turn_id=1,
                    status="completed",
                    token_id=SPEAK_CONTENT_TOKEN_ID,
                    logprob=-1.0,
                    emission_ns=1_000_000_000,
                ),
                _terminal_wire(
                    response_id="resp-0",
                    epoch=0,
                    turn_id=2,
                    status="completed",
                    token_id=LISTEN_TOKEN_ID,
                    logprob=-0.1,
                    emission_ns=9_000_000_000,
                ),
            ],
            [("epoch", [0, 1])],
            id="epoch-overrides-turn-and-time",
        ),
    ],
)
@pytest.mark.asyncio
async def test_collection_drains_after_close_and_in_chronological_order(script, terminal_wires, expected_order):
    # speak/cancelled/done seal scopes engine-side; retention spills every
    # sealed scope into the terminal cache before the next seal, so the
    # driver collects nothing in-flight — everything drains post-close and
    # re-sorts chronologically (earlier epoch first) even though the cache
    # hands scopes back most-recent-first.
    engine = FakeDuplexOmni(script=script, terminal_wires=terminal_wires)
    result = await _strategy(engine).run_duplex_episode(_run_spec())
    handle = engine.handles[0]
    assert handle.collect_calls == 0  # no in-flight collection
    assert all(closed for _, closed in engine.terminal_collect_log)
    for field, values in expected_order:
        assert [wire[field] for wire in result["record_sets"]] == values
    assert result["status"] == "completed"


def test_speak_wait_is_the_episode_horizon():
    framing = {"sample_rate_hz": SAMPLE_RATE_HZ, "unit_samples": SAMPLE_RATE_HZ, "tail_horizon_s": 8.0}
    # Five 1 s chunks plus the 8 s tail, under the 30 s request.
    assert speak_wait_seconds({**framing, "chunks": [None] * 5, "speak_wait_horizon_s": 30.0}) == pytest.approx(13.0)
    assert speak_wait_seconds({**framing, "chunks": [None] * 5, "speak_wait_horizon_s": 2.0}) == pytest.approx(2.0)
    assert speak_wait_seconds(
        {**framing, "chunks": [None] * 5, "lead_in_chunks": [None] * 2, "speak_wait_horizon_s": 30.0}
    ) == pytest.approx(15.0)
    # The feed length is measured in the spec's own units, not in seconds per chunk.
    assert speak_wait_seconds(
        {**framing, "unit_samples": 160, "chunks": [None] * 5, "speak_wait_horizon_s": 30.0}
    ) == pytest.approx(8.05)


@pytest.mark.asyncio
async def test_unbounded_terminal_cache_fails_loudly():
    # A cache that never answers action_capture_not_retained must not spin
    # the drain forever; the episode fails instead of silently dropping or
    # hanging.
    wires = [record_set_wire(session_id="duplex-0", response_id=f"resp-{index}") for index in range(64)]
    engine = FakeDuplexOmni(script=["session.closed"], terminal_wires=wires + [wires[0]] * 10)
    with pytest.raises(DuplexEpisodeError, match="never answered"):
        await _strategy(engine).run_duplex_episode(_run_spec())


@pytest.mark.parametrize(
    ("env_bound", "duplex_session", "expected_opens"),
    [
        pytest.param("2", None, 2, id="env-bound"),
        pytest.param("5", {"max_open_sessions_per_worker": 2}, 2, id="config-bound"),
        pytest.param(None, None, 6, id="unbound"),
    ],
)
@pytest.mark.asyncio
async def test_open_slot_bound_waves_the_episodes(monkeypatch, env_bound, duplex_session, expected_opens):
    if env_bound is None:
        monkeypatch.delenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", raising=False)
    else:
        monkeypatch.setenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", env_bound)
    engine = FakeDuplexOmni(script=["session.closed"])
    strategy = _strategy(engine, duplex_session=duplex_session)
    results = await asyncio.gather(
        *[strategy.run_duplex_episode(_run_spec(episode_id=f"ep-{index}")) for index in range(6)]
    )
    assert len(results) == 6
    assert engine.max_concurrent_opens == expected_opens


@pytest.mark.asyncio
async def test_open_slot_bound_releases_on_episode_failure(monkeypatch):
    monkeypatch.setenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", "1")
    engine = FakeDuplexOmni(script=["session.closed"])
    strategy = _strategy(engine)
    bad_spec = _interruption_spec(
        episode_id="ep-bad",
        chunks=[{"pcm": [0.0] * UNIT_SAMPLES, "is_speech": False} for _ in range(2)],
        inject={"delay_s": 0.0, "tail_silence_chunks": 0},
    )
    outcomes = await asyncio.gather(
        strategy.run_duplex_episode(bad_spec),
        strategy.run_duplex_episode(_run_spec(episode_id="ep-good")),
        return_exceptions=True,
    )
    assert isinstance(outcomes[0], DuplexEpisodeError)
    assert isinstance(outcomes[1], dict)
    assert engine.max_concurrent_opens == 1


@pytest.mark.asyncio
async def test_terminal_cache_of_exactly_the_bound_drains():
    # Sixty-four retained scopes end with not_retained on the next collect: a full
    # cache drains; only a cache that keeps handing back sets fails.
    wires = [record_set_wire(session_id="duplex-0", response_id=f"resp-{index}") for index in range(64)]
    engine = FakeDuplexOmni(script=["session.closed"], terminal_wires=wires)
    result = await _strategy(engine).run_duplex_episode(_run_spec())
    assert len(result["record_sets"]) == 64


@pytest.mark.parametrize("bound", ["two", "0", pytest.param("-1", id="negative")])
@pytest.mark.asyncio
async def test_invalid_open_bound_fails_the_episode_call_before_any_session(monkeypatch, bound):
    # A misconfigured bound is a ValueError the caller sees at once, not a retryable episode failure.
    monkeypatch.setenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", bound)
    engine = FakeDuplexOmni(script=["session.closed"])
    with pytest.raises(ValueError, match="max_open_sessions_per_worker"):
        await _strategy(engine).run_duplex_episode(_run_spec())
    assert engine.handles == []


class _StalledSession(FakeHandle):
    """A session whose first append never returns: the episode task can only end by cancellation."""

    async def append_audio(self, audio: bytes, **kwargs):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_cancelling_the_drive_closes_the_session_and_releases_the_slot(monkeypatch):
    monkeypatch.setenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", "1")
    engine = FakeDuplexOmni(script=["session.closed"])
    stalled_opens = 1

    async def _stalling_first_open(config, **kwargs):
        nonlocal stalled_opens
        if stalled_opens:
            stalled_opens -= 1
            handle = _StalledSession(engine, f"duplex-{len(engine.handles)}", script=[])
            engine.handles.append(handle)
            engine.terminal_caches[handle.session_id] = [dict(wire) for wire in engine.terminal_wires]
            engine.concurrent_opens += 1
            return handle
        return await FakeDuplexOmni.open_session(engine, config, **kwargs)

    engine.open_session = _stalling_first_open
    strategy = _strategy(engine)
    task = asyncio.create_task(strategy.run_duplex_episode(_run_spec()))
    await asyncio.sleep(0.05)
    assert engine.handles and not engine.handles[0].closed
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The session was closed under the cleanup path, and the permit is back: the
    # same bound-1 strategy admits the next episode without waiting.
    assert engine.handles[0].closed and engine.handles[0].close_reason == "rollout_error"
    assert strategy._open_slot_gate is not None and not strategy._open_slot_gate.locked()
    assert isinstance(await asyncio.wait_for(strategy.run_duplex_episode(_run_spec()), 5), dict)


def _server_with_strategy(strategy):
    from verl_omni.workers.rollout.vllm.async_server import vLLMOmniHttpServer

    server = vLLMOmniHttpServer.__new__(vLLMOmniHttpServer)
    server._generate_strategy = strategy
    server._submission_paused = False
    server._rejecting = False
    server._resume_event = asyncio.Event()
    server._active_generations = 0
    return server


def _recording_strategy(record: dict[str, Any]) -> DuplexStrategy:
    """A duplex strategy whose episode records the server's active count while it runs."""

    class _Recording(DuplexStrategy):
        async def run_duplex_episode(self, run_spec):
            record["active"].append(record["server"]._active_generations)
            record["calls"] += 1
            await asyncio.sleep(0.01)
            return {"ok": True}

    return _Recording(None)


@pytest.mark.asyncio
async def test_server_admits_episodes_through_the_generation_gate():
    from verl_omni.workers.rollout.vllm.async_server import DuplexEpisodeError

    record: dict[str, Any] = {"active": [], "calls": 0}
    server = _server_with_strategy(_recording_strategy(record))
    record["server"] = server
    server._submission_paused = True
    task = asyncio.create_task(server.run_duplex_episode({"episode_id": "ep-1"}))
    await asyncio.sleep(0.02)
    # Paused admission holds the episode: nothing ran, nothing counts as active.
    assert record["calls"] == 0 and server._active_generations == 0
    # resume_generation reopens admission and wakes the waiters together.
    server._submission_paused = False
    server._resume_event.set()
    assert await task == {"ok": True}
    # The episode ran while counted as one active generation; the count is back to zero.
    assert record["active"] == [1] and record["calls"] == 1 and server._active_generations == 0
    server._submission_paused = True
    server._rejecting = True
    with pytest.raises(DuplexEpisodeError, match="rejecting new work"):
        await server.run_duplex_episode({"episode_id": "ep-2"})
    assert record["calls"] == 1 and server._active_generations == 0


@pytest.mark.asyncio
async def test_server_parked_episode_fails_fast_once_the_gate_turns_rejecting(monkeypatch):
    from verl_omni.workers.rollout.vllm import async_server as server_module
    from verl_omni.workers.rollout.vllm.async_server import DuplexEpisodeError

    # abort_all_requests(reject_request=True) flips _rejecting and clears an already-clear
    # resume event (the lifecycle suite pins it clear): a waiter parked under the earlier,
    # non-rejecting pause is woken by nobody and would wait out the admission timeout.
    monkeypatch.setattr(server_module, "_ADMISSION_RECHECK_S", 0.05)
    record: dict[str, Any] = {"active": [], "calls": 0}
    server = _server_with_strategy(_recording_strategy(record))
    record["server"] = server
    server._submission_paused = True
    parked = asyncio.create_task(server.run_duplex_episode({"episode_id": "ep-1"}))
    await asyncio.sleep(0.02)
    assert record["calls"] == 0 and not server._resume_event.is_set()
    server._rejecting = True  # the rejecting transition, resume event left clear
    with pytest.raises(DuplexEpisodeError, match="rejecting new work"):
        await asyncio.wait_for(parked, 1)
    assert record["calls"] == 0 and server._active_generations == 0
    # A paused, non-rejecting gate still parks: the admission timeout bounds it, nothing is admitted.
    server._rejecting = False
    monkeypatch.setenv("VERL_OMNI_ADMISSION_TIMEOUT_S", "0.2")
    parked = asyncio.create_task(server.run_duplex_episode({"episode_id": "ep-2"}))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(parked, 2)
    assert record["calls"] == 0 and server._active_generations == 0
