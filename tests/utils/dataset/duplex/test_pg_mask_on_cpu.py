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
"""CPU tests for the replay's policy-gradient gate (``pg_mask``)."""

import numpy as np
import pytest

from tests.utils.dataset.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    SPEAK_CONTENT_TOKEN_ID,
    listen_unit,
    record_set_wire,
    spoken_unit,
)
from tests.utils.dataset.duplex.test_replay_on_cpu import FakeTokenizer
from verl_omni.utils.dataset.duplex.records import RecordSetError
from verl_omni.utils.dataset.duplex.replay import (
    DuplexReplay,
    _check_audio_clock,
    build_replay,
    resolve_duplex_vocabulary,
)
from verl_omni.utils.dataset.duplex.telemetry import pause_window_overlaps_unit
from verl_omni.utils.dataset.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
)

_UNIT_NS = 1_000_000_000


def _replay(
    event: DuplexEpisodeEvent,
    *,
    engine_silence_at: int | None = None,
    unit_times: tuple[float, ...] = (0, 1, 2, 3, 4),
    pg_tokens: str = "all",
) -> DuplexReplay:
    """Replay units listening at the first three ``unit_times`` and speaking at the last two (one scope).

    ``engine_silence_at`` appends an engine-injected forced listen unit at that time.
    """
    units = [listen_unit(emission_ns=int((time_s + 1) * _UNIT_NS)) for time_s in unit_times[:3]]
    units += [spoken_unit(emission_ns=int((time_s + 1) * _UNIT_NS)) for time_s in unit_times[3:]]
    if engine_silence_at is not None:
        units.append(
            listen_unit(
                origin="engine",
                kind="forced",
                reason="force_listen",
                emission_ns=(engine_silence_at + 1) * _UNIT_NS,
            )
        )
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=event,
        record_set_wires=[record_set_wire(units=units)],
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in range(5)],
    )
    return build_replay(trajectory, resolve_duplex_vocabulary(FakeTokenizer()), pg_tokens=pg_tokens)


def _unit_positions(replay: DuplexReplay, time_s: float) -> list[int]:
    return [
        position for layout in replay.unit_layouts if layout.time_s == time_s for position in layout.action_positions
    ]


def test_pause_episode_keeps_only_the_units_overlapping_the_window():
    replay = _replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(2.0, 3.0)))
    assert [layout.time_s for layout in replay.unit_layouts] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # The two listen units that ended before the window opened and the two speak
    # units that start after it closed are gated; the unit covering the window keeps its token.
    gated = [position for time_s in (0.0, 1.0, 3.0, 4.0) for position in _unit_positions(replay, time_s)]
    kept = _unit_positions(replay, 2.0)
    assert all(replay.response_mask[position] == 1 and replay.pg_mask[position] == 0 for position in gated)
    assert [replay.pg_mask[position] for position in kept] == [1]
    assert sum(replay.response_mask) == 9 and sum(replay.pg_mask) == 1
    # A window straddling two units keeps both.
    later = _replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(2.5, 3.5)))
    assert sum(later.pg_mask) == 1 + 3  # the listen unit at 2 and the first spoken unit
    assert sum(_replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(3.5, 4.5))).pg_mask) == 6


def test_pause_window_inside_a_unit_keeps_the_covering_unit_gradient():
    # No unit starts inside [2.2, 2.8), but the unit at t = 2 covers it: it decides the reward.
    replay = _replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(2.2, 2.8)))
    assert [replay.pg_mask[position] for position in _unit_positions(replay, 2.0)] == [1]
    assert sum(replay.pg_mask) == 1


@pytest.mark.parametrize(
    "window",
    [(0.0, 1.0), (0.4, 0.6), (1.5, 2.5), (2.0, 3.0), (2.9, 4.2), (3.2, 3.8), (4.0, 6.0)],
)
def test_pause_gate_keeps_exactly_the_units_the_reward_measures(window):
    event = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=window)
    replay = _replay(event)
    for layout in replay.unit_layouts:
        kept = any(replay.pg_mask[position] for position in layout.action_positions)
        assert kept == pause_window_overlaps_unit(event, unit_times=[layout.time_s])


def test_an_emission_gap_does_not_open_an_audio_gap():
    # Emission times jump from 2 s to 4 s. The fed chunks are still five
    # contiguous seconds, so the window [3.2, 3.8) covers the fourth unit.
    event = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(3.2, 3.8))
    replay = _replay(event, unit_times=(0, 1, 2, 4, 5))
    assert [layout.audio_start_s for layout in replay.unit_layouts] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert [layout.time_s for layout in replay.unit_layouts] == [0.0, 1.0, 2.0, 4.0, 5.0]
    assert sum(replay.pg_mask) == 3  # the spoken unit whose audio is [3, 4)
    past = _replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(6.0, 7.0)))
    assert sum(past.pg_mask) == 0
    assert sum(past.response_mask) > 0


def test_compressed_emission_clock_does_not_move_the_gate():
    event = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(2.0, 3.0))
    steady = _replay(event)
    compressed = _replay(event, unit_times=(0.0, 0.02, 0.04, 0.06, 0.08))
    assert compressed.pg_mask == steady.pg_mask
    assert [layout.audio_start_s for layout in compressed.unit_layouts] == [
        layout.audio_start_s for layout in steady.unit_layouts
    ]
    assert compressed.unit_layouts[4].time_s == pytest.approx(0.08)


def test_control_mode_keeps_only_decision_tokens():
    from tests.utils.dataset.duplex._duplex_fixtures import (
        LISTEN_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        TURN_EOS_TOKEN_ID,
        listen_unit,
        record_set_wire,
        spoken_unit,
    )

    speak_id = 151667
    units = [
        listen_unit(emission_ns=_UNIT_NS),
        spoken_unit(token_ids=[speak_id, TURN_EOS_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID]),
    ]
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=0.0),
        record_set_wires=[record_set_wire(units=units)],
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in units],
    )
    replay = build_replay(trajectory, resolve_duplex_vocabulary(FakeTokenizer()), pg_tokens="control")
    decision_ids = {LISTEN_TOKEN_ID, speak_id, TURN_EOS_TOKEN_ID, CHUNK_EOS_TOKEN_ID}
    kept = {
        replay.response_ids[position]
        for layout in replay.unit_layouts
        for position in layout.action_positions
        if replay.pg_mask[position]
    }
    assert kept == decision_ids
    content_positions = [
        position
        for layout in replay.unit_layouts
        for position in layout.action_positions
        if replay.response_ids[position] == SPEAK_CONTENT_TOKEN_ID
    ]
    assert content_positions and all(replay.pg_mask[position] == 0 for position in content_positions)
    with pytest.raises(RecordSetError, match="pg_tokens"):
        _replay(DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=0.0), pg_tokens="text")


def test_interruption_pacing_uses_the_audio_interval_not_the_emission_stamp():
    from verl_omni.utils.dataset.duplex.telemetry import pacing_corrupted

    event = DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=5.0, interrupt_speech_end_s=6.0)
    replay = _replay(event, engine_silence_at=0)
    engine = next(layout for layout in replay.unit_layouts if layout.origin == "engine")
    assert engine.time_s == pytest.approx(0.0)
    assert engine.audio_start_s == pytest.approx(5.0)
    assert pacing_corrupted(event, [engine.audio_start_s]) is True
    assert pacing_corrupted(event, [engine.time_s]) is False


def test_reward_ignores_a_compressed_emission_clock():
    from verl_omni.utils.reward_score.duplex_turn_taking import compute_score_duplex_turn_taking

    event = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(2.0, 3.0))

    def score(replay: DuplexReplay) -> dict:
        return compute_score_duplex_turn_taking(
            "dailytalk",
            "",
            "",
            extra_info={"duplex_replay": replay.to_extra_fields(include_pcm=False)},
        )

    steady = score(_replay(event))
    compressed = score(_replay(event, unit_times=(0.0, 0.01, 0.02, 0.03, 0.04)))
    assert compressed["score"] == steady["score"]
    assert steady["duplex_clock_skew"] == pytest.approx(1.0)
    assert compressed["duplex_clock_skew"] == pytest.approx(4.0 / 0.04)


def test_audio_clock_rejects_a_chunk_whose_embeddings_disagree():
    with pytest.raises(RecordSetError, match="one embedding"):
        _check_audio_clock(16000, 16000, 40, session_id="duplex-abc", unit_index=1)


def test_interruption_episode_gates_units_before_the_speech_onset():
    replay = _replay(
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=3.0, interrupt_speech_end_s=4.0)
    )
    gated = [position for time_s in (0.0, 1.0, 2.0) for position in _unit_positions(replay, time_s)]
    kept = [position for layout in replay.unit_layouts[3:] for position in layout.action_positions]
    assert all(replay.response_mask[position] == 1 and replay.pg_mask[position] == 0 for position in gated)
    # From the onset on, the full mask: the yield decision is what the episode scores.
    assert [replay.pg_mask[position] for position in kept] == [1, 1, 1, 1, 1, 1]
    assert [replay.response_ids[position] for position in kept[:3]] == [SPEAK_CONTENT_TOKEN_ID] * 2 + [
        CHUNK_EOS_TOKEN_ID
    ]


def test_control_mode_interruption_keeps_decision_tokens_from_the_audio_onset():
    replay = _replay(
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=3.0, interrupt_speech_end_s=4.0),
        pg_tokens="control",
    )
    pre_onset = [position for time_s in (0.0, 1.0, 2.0) for position in _unit_positions(replay, time_s)]
    assert pre_onset and all(replay.pg_mask[position] == 0 for position in pre_onset)
    post = [position for layout in replay.unit_layouts[3:] for position in layout.action_positions]
    content = [position for position in post if replay.response_ids[position] == SPEAK_CONTENT_TOKEN_ID]
    decisions = [position for position in post if replay.response_ids[position] == CHUNK_EOS_TOKEN_ID]
    assert content and all(replay.pg_mask[position] == 0 for position in content)
    assert any(replay.pg_mask[position] == 1 for position in decisions)


def test_interruption_onset_inside_a_unit_keeps_the_covering_unit():
    replay = _replay(
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=2.5, interrupt_speech_end_s=4.0)
    )
    assert [replay.pg_mask[position] for position in _unit_positions(replay, 2.0)] == [1]
    assert all(replay.pg_mask[position] == 0 for time_s in (0.0, 1.0) for position in _unit_positions(replay, time_s))
    assert sum(replay.pg_mask) == 1 + 6


def test_turn_episode_keeps_the_full_mask():
    replay = _replay(DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=3.0))
    # An early floor-take is scored on this axis and sits before the turn end, so those units stay in the mask.
    assert replay.pg_mask == replay.response_mask


def test_framing_positions_and_forced_tokens_stay_zero_on_every_axis():
    events = [
        DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(0.0, 10.0)),
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=0.0, interrupt_speech_end_s=1.0),
        DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=0.0),
    ]
    for event in events:
        replay = _replay(event, engine_silence_at=5)
        assert [layout.time_s for layout in replay.unit_layouts] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        assert len(replay.pg_mask) == len(replay.response_mask) == len(replay.response_ids)
        # <unit>, its placeholders and </unit> are never loss positions, and the
        # engine-injected forced listen at t = 5 is masked out even ungated.
        assert all(pg <= mask for pg, mask in zip(replay.pg_mask, replay.response_mask, strict=True))
        assert replay.response_mask[_unit_positions(replay, 5.0)[0]] == 0
        assert replay.pg_mask[_unit_positions(replay, 5.0)[0]] == 0
        assert sum(replay.pg_mask) == 9  # nothing outside the scored window on any of the three events


def test_pg_mask_rides_the_payload_beside_response_mask():
    replay = _replay(DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(3.0, 4.0)))
    payload = replay.to_extra_fields(include_pcm=False)
    assert list(payload).index("pg_mask") == list(payload).index("response_mask") + 1
    assert payload["pg_mask"] == replay.pg_mask
    restored = DuplexReplay.from_extra_fields(payload)
    assert restored.pg_mask == replay.pg_mask
    assert restored.pg_mask != restored.response_mask
    del payload["pg_mask"]
    with pytest.raises(KeyError):
        DuplexReplay.from_extra_fields(payload)
