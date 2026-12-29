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
"""CPU tests for the per-episode rule telemetry, the timing definitions and the reward bands' helpers."""

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    LISTEN_TOKEN_ID,
    SPEAK_TOKEN_ID,
    listening_then_speaking_wires,
)
from verl_omni.utils.duplex.telemetry import (
    episode_rule_metrics,
    interruption_yield_latency,
    layout_audio_intervals,
    pause_speaking_fraction,
)
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
)

#: One-second units of 16000 samples pooling to ten embeddings at ten per second.
_GEOMETRY = {
    "silence_token_ids": frozenset({LISTEN_TOKEN_ID}),
    "unit_samples": 16000,
    "audio_tokens_for_samples": lambda sample_count: sample_count // 1600,
    "audio_embeddings_per_second": 10.0,
}


def _event(axis: str) -> DuplexEpisodeEvent:
    return DuplexEpisodeEvent(
        axis=axis,
        pause_window_s=(1.0, 3.0) if axis == AXIS_PAUSE else None,
        user_turn_end_s=2.0 if axis == AXIS_TURN else None,
        interrupt_speech_onset_s=1.0 if axis == AXIS_INTERRUPTION else None,
        interrupt_speech_end_s=4.0 if axis == AXIS_INTERRUPTION else None,
    )


def _trajectory(
    axis: str, speak_pattern: list[bool], emission_step: float = 1.0, content_ids=None, response_id="resp-1"
) -> DuplexTrajectory:
    """One scope of one-action units matching ``speak_pattern`` (a response scope unless ``response_id`` is None)."""
    units = []
    for index, speaking in enumerate(speak_pattern):
        token_id = content_ids[index] if content_ids else 1000 + index
        units.append(
            {
                "action": (token_id if speaking else LISTEN_TOKEN_ID, "sampled", -0.3),
                "emission_ns": 1_000_000_000 + int(index * emission_step * 1e9),
            }
        )
    wire = listening_then_speaking_wires()[0]
    wire["response_id"] = response_id
    wire["units"] = units
    wire["token_ids"] = [unit["action"][0] for unit in units]
    wire["logprobs"] = [unit["action"][2] for unit in units]
    wire["action_kinds"] = ["sampled"] * len(units)
    wire["reason_codes"] = [""] * len(units)
    wire["stream_names"] = ["content"] * len(units)
    wire["unit_offsets"] = list(range(0, len(units) + 1))
    wire["stage_ids"] = [0] * len(units)
    wire["input_modalities"] = ["audio"] * len(units)
    wire["input_origins"] = ["client"] * len(units)
    wire["input_commit_ns"] = [None] * len(units)
    wire["emission_ns"] = [unit["emission_ns"] for unit in units]
    wire["sampling_params"] = [{"temperature": 0.7, "top_k": 100, "top_p": 0.8}] * len(units)
    wire["terminators"] = [[] for _ in units]
    return DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_event(axis),
        record_set_wires=[wire],
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in speak_pattern],
    )


def _metrics(trajectory: DuplexTrajectory, **overrides) -> dict[str, float]:
    return episode_rule_metrics(trajectory, **{**_GEOMETRY, **overrides})


def test_telemetry_measures_each_axis():
    pause = _metrics(_trajectory(AXIS_PAUSE, [False, True, True, False]))
    assert pause["pause_violations"] == 2.0
    assert pause["silence_share"] == pytest.approx(0.5)
    turn = _metrics(_trajectory(AXIS_TURN, [False, False, True, True]))
    assert turn["turn_latency_s"] == pytest.approx(0.0)  # speak onset exactly at turn end
    never = _metrics(_trajectory(AXIS_TURN, [False, False, False]))
    assert never["turn_latency_s"] == float("inf")
    yield_now = _metrics(_trajectory(AXIS_INTERRUPTION, [True, True, False, False]))
    # Speaking before the 1.0 s onset, first silent unit at t=2.0: a 1 s yield latency.
    assert yield_now["yield_latency_s"] == pytest.approx(1.0)
    # The axis the episode does not exercise stays NaN.
    assert pause["turn_latency_s"] != pause["turn_latency_s"] and turn["pause_violations"] != turn["pause_violations"]


def test_an_empty_silence_set_falls_back_to_scope_membership():
    # Without a silence token, a unit under a response scope speaks and one under a listening scope does not.
    response = _metrics(
        _trajectory(AXIS_TURN, [False, False, True], response_id="resp-1"), silence_token_ids=frozenset()
    )
    listening = _metrics(_trajectory(AXIS_TURN, [True, True, True], response_id=None), silence_token_ids=frozenset())
    assert response["speak_ratio"] == pytest.approx(1.0)
    assert listening["silence_share"] == pytest.approx(1.0)


def test_interruption_latency_floors_a_policy_silent_through_the_onset():
    # The yield latency shares the reward's silence floor: a policy that never
    # spoke, or whose first speak falls strictly after the onset, has no yield
    # to measure.
    never = _metrics(_trajectory(AXIS_INTERRUPTION, [False] * 4))
    assert never["yield_latency_s"] == float("inf")
    late = _metrics(_trajectory(AXIS_INTERRUPTION, [False, False, True, True]))
    assert late["yield_latency_s"] == float("inf")
    talks_on = _metrics(_trajectory(AXIS_INTERRUPTION, [True] * 4))
    assert talks_on["yield_latency_s"] == float("inf")


def test_interruption_yield_latency_is_onset_anchored_with_a_silence_floor():
    event = DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=2.0, interrupt_speech_end_s=5.0)
    # Yielding at onset + 1 s, even while the user is still talking.
    assert interruption_yield_latency(event, speaking_times=[0.0, 1.0, 2.0], silent_times=[3.0, 4.0]) == pytest.approx(
        1.0
    )
    # Talking on through the episode.
    assert interruption_yield_latency(event, speaking_times=[0.0, 1.0, 2.0, 3.0, 4.0], silent_times=[]) == float("inf")
    # Never spoke, or first spoke strictly after the onset: the silence floor.
    assert interruption_yield_latency(event, speaking_times=[], silent_times=[0.0, 1.0]) is None
    assert interruption_yield_latency(event, speaking_times=[2.1, 3.0], silent_times=[0.0, 1.0, 4.0]) is None
    # Speaking on the onset itself is interrupted; silence at 4.0 s is a 2 s yield.
    assert interruption_yield_latency(event, speaking_times=[2.0, 3.0], silent_times=[0.0, 1.0, 4.0]) == pytest.approx(
        2.0
    )


def test_turn_axis_latency_is_signed_for_pre_turn_end_speech():
    # A barge-in reports its depth as a negative latency, the scorer's value; only never speaking is inf.
    early = _metrics(_trajectory(AXIS_TURN, [True, False, False]))
    assert early["turn_latency_s"] == pytest.approx(-2.0)
    # Onset exactly at the turn end reports a zero latency.
    on_time = _metrics(_trajectory(AXIS_TURN, [False, False, True, True]))
    assert on_time["turn_latency_s"] == pytest.approx(0.0)


def test_duplicate_ngram_share_flags_repetition():
    repeated = _metrics(_trajectory(AXIS_PAUSE, [True] * 8, content_ids=[777] * 8))
    assert repeated["duplicate_ngram_share"] == 1.0
    varied = _metrics(_trajectory(AXIS_PAUSE, [True] * 8, content_ids=list(range(100, 108))))
    assert varied["duplicate_ngram_share"] == 0.0


def _trajectory_with_content(unit_tokens) -> DuplexTrajectory:
    """One speaking unit per token triple ``(decision, content, terminator)``."""
    units = [list(tokens) for tokens in unit_tokens]
    flat = [token for tokens in units for token in tokens]
    offsets = [0]
    for tokens in units:
        offsets.append(offsets[-1] + len(tokens))
    wire = listening_then_speaking_wires()[1]
    wire["units"] = [
        {"action": (tokens[0], "sampled", -0.3), "emission_ns": 1_000_000_000 + index * 1_000_000_000}
        for index, tokens in enumerate(units)
    ]
    wire["token_ids"] = flat
    wire["logprobs"] = [-0.3] * len(flat)
    wire["action_kinds"] = ["sampled"] * len(flat)
    wire["reason_codes"] = [""] * len(flat)
    wire["stream_names"] = ["content"] * len(flat)
    wire["unit_offsets"] = offsets
    wire["stage_ids"] = [0] * len(units)
    wire["input_modalities"] = ["audio"] * len(units)
    wire["input_origins"] = ["client"] * len(units)
    wire["input_commit_ns"] = [None] * len(units)
    wire["emission_ns"] = [1_000_000_000 + index * 1_000_000_000 for index in range(len(units))]
    wire["sampling_params"] = [{"temperature": 0.7, "top_k": 100, "top_p": 0.8}] * len(units)
    wire["terminators"] = [[] for _ in units]
    return DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_event(AXIS_PAUSE),
        record_set_wires=[wire],
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in units],
    )


def test_duplicate_ngram_share_reads_content_not_the_decision_token():
    repeated = _metrics(_trajectory_with_content([SPEAK_TOKEN_ID, word, CHUNK_EOS_TOKEN_ID] for word in [7, 7, 7, 7]))
    varied = _metrics(_trajectory_with_content([SPEAK_TOKEN_ID, word, CHUNK_EOS_TOKEN_ID] for word in [10, 11, 12, 13]))
    assert repeated["duplicate_ngram_share"] > 0.4
    assert varied["duplicate_ngram_share"] == 0.0


def test_pause_speaking_fraction_counts_audio_overlap_and_rejects_empty_windows():
    event = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.2, 1.8))
    assert pause_speaking_fraction(event, speaking_intervals=[(1.0, 2.0)]) == pytest.approx(
        1.0
    )  # the unit covers the window
    assert pause_speaking_fraction(event, speaking_intervals=[(0.0, 1.0), (2.0, 3.0)]) == 0.0
    wide = DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.0, 3.0))
    # A half-second unit inside the window on each side: 0.5 s + 0.5 s of 2 s.
    assert pause_speaking_fraction(wide, speaking_intervals=[(0.5, 1.5), (2.5, 3.5)]) == pytest.approx(0.5)
    # An empty window is refused at the annotation, before any scoring reads it.
    with pytest.raises(ValueError, match="pause_window_s must be ordered"):
        DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.0, 1.0))


def test_layout_audio_intervals_requires_an_explicit_interval_on_every_layout():
    explicit = [
        {"time_s": 0.0, "audio_start_s": 0.0, "audio_end_s": 1.0},
        {
            "time_s": 4.0,
            "audio_start_s": 1.0,
            "audio_end_s": 2.0,
        },  # the emission clock may differ; the audio clock rules
    ]
    assert layout_audio_intervals(explicit) == [(0.0, 1.0), (1.0, 2.0)]
    assert layout_audio_intervals([]) == []
    # A layout carrying only the emission stamp is refused: guessing a duration would score a different episode.
    with pytest.raises(ValueError, match="explicit audio interval"):
        layout_audio_intervals([{"time_s": 0.0}])
    with pytest.raises(ValueError, match="explicit audio interval"):
        layout_audio_intervals([*explicit[:1], {"time_s": 1.0, "audio_start_s": 1.0}])
    with pytest.raises(ValueError, match="must be non-empty"):
        layout_audio_intervals([{"time_s": 0.0, "audio_start_s": 1.0, "audio_end_s": 1.0}])
