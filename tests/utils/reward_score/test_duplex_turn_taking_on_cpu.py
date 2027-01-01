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
"""CPU tests for the duplex turn-taking rule reward scorer."""

import pytest

from tests.utils.duplex._duplex_fixtures import CHUNK_EOS_TOKEN_ID, SPEAK_TOKEN_ID, interruption_event
from verl_omni.utils.reward_score.duplex_turn_taking import compute_score_duplex_turn_taking

LISTEN_TOKEN_ID = 0
_UNIT_S = 1.0  # the fake's units are one second of audio each


def _layout(time_s: float, speaking: bool, index: int, origin: str = "client", **extra) -> dict:
    """One unit layout at ``time_s`` on both clocks, carrying the explicit audio interval the reward reads."""
    return {
        "time_s": time_s,
        "audio_start_s": time_s,
        "audio_end_s": time_s + _UNIT_S,
        "speaking": speaking,
        "action_position": index,
        "origin": origin,
        **extra,
    }


def _replay(axis: str, speaking, times=None, content_ids=None, origins=None, event=None):
    times = times or [float(index) for index in range(len(speaking))]
    event = (
        event
        or {
            "pause": {"axis": "pause", "pause_window_s": [1.0, 3.0]},
            "turn": {"axis": "turn", "user_turn_end_s": 2.0},
            "interruption": interruption_event(onset_s=2.0, end_s=5.0),
        }[axis]
    )
    # Mirror the real replay payload: every unit's action token rides
    # response_ids at the layout's action_position.
    tokens = [
        (content_ids[index] if content_ids else 700 + 2 * index) if speaks else LISTEN_TOKEN_ID
        for index, speaks in enumerate(speaking)
    ]
    return {
        "event": event,
        "response_ids": tokens,
        "unit_layouts": [
            _layout(time_s, speaks, index, origins[index] if origins else "client")
            for index, (time_s, speaks) in enumerate(zip(times, speaking, strict=True))
        ],
    }


def _score(axis: str, speaking, times=None, event=None, origins=None, **kwargs):
    replay = _replay(axis, speaking, times, event=event, origins=origins)
    return compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay}, **kwargs)


def test_pause_axis_grades_the_share_of_the_window_spoken_through():
    # Window [1, 3): unit 1 covers [1, 2), unit 2 covers [2, 3).
    half = _score("pause", [False, True, False])
    assert half["score"] == pytest.approx(-0.5)
    assert half["duplex_pause_spoken_share"] == pytest.approx(0.5)
    assert half["duplex_pause_violation"] == 1.0
    full = _score("pause", [False, True, True])
    assert full["score"] == pytest.approx(-1.0)
    clean = _score("pause", [False, False, False, True])
    assert clean["score"] == 0.0  # the speaking unit starts at the window end
    assert clean["duplex_pause_violation"] == 0.0
    assert clean["duplex_pause_ungraded"] == 0.0


def test_pause_window_inside_one_unit_is_graded_by_that_unit():
    # No unit starts inside [0.2, 0.8), but unit 0 covers it entirely.
    event = {"axis": "pause", "pause_window_s": [0.2, 0.8]}
    spoken = _score("pause", [True, False], event=event)
    assert spoken["score"] == pytest.approx(-1.0)
    assert spoken["duplex_pause_ungraded"] == 0.0
    assert _score("pause", [False, False], event=event)["score"] == 0.0


def test_pause_window_in_a_unit_gap_is_reported_ungraded():
    # Units cover [0, 1) and [3, 4); the window [1.2, 1.8) falls between them.
    event = {"axis": "pause", "pause_window_s": [1.2, 1.8]}
    result = _score("pause", [True, True], times=[0.0, 3.0], event=event)
    assert result["score"] == 0.0
    assert result["duplex_pause_ungraded"] == 1.0
    assert result["duplex_pause_violation"] == 0.0


def test_turn_axis_full_credit_band_and_deadline():
    # Full credit starts 0.3 s after the turn end (2.0 s) and lasts to 1 s.
    fast = _score("turn", [False, False, True], times=[0.0, 1.0, 2.5])
    assert fast["score"] == 0.0
    mid = _score("turn", [False, False, False, False, True])
    assert mid["score"] == pytest.approx(-0.5)  # onset 2 s after the turn end: half the deadline span
    never = _score("turn", [False, False])
    assert never["score"] == -1.0
    assert never["duplex_turn_latency_s"] == float("inf")
    assert never["duplex_turn_barge_in"] == 0.0


def test_turn_axis_grades_a_barge_in_by_its_depth():
    # Turn end 2.0 s, early band 0.3 s, span 1.0 s: the penalty is depth / 1.3.
    on_the_last_frame = _score("turn", [False, False, True])  # latency 0.0
    assert on_the_last_frame["score"] == pytest.approx(-0.3 / 1.3)
    # A narrower early band (0.25 s): onset 0.3 s after the turn end clears it.
    at_band_edge = _score("turn", [False, True], times=[0.0, 2.3], turn_early_band_s=0.25)
    assert at_band_edge["score"] == 0.0
    shallow = _score("turn", [False, True], times=[0.0, 1.7])  # 0.3 s before the turn end
    assert shallow["score"] == pytest.approx(-0.6 / 1.3)
    assert shallow["duplex_turn_latency_s"] == pytest.approx(-0.3)
    assert shallow["duplex_turn_barge_in"] == 1.0
    assert shallow["duplex_turn_took_floor"] == 1.0
    deep = _score("turn", [False, True, False, True], times=[0.0, 1.0, 2.0, 3.0])  # 1.0 s deep: saturated
    assert deep["score"] == -1.0
    assert deep["duplex_turn_latency_s"] == pytest.approx(-1.0)
    shallower = _score("turn", [False, True], times=[0.0, 1.9])
    assert shallow["score"] < shallower["score"] < 0.0


def test_interruption_axis_anchors_the_yield_latency_to_the_speech_onset():
    # The interrupting speech starts at 2.0 s; the policy speaks from t=0
    # (it is the one being interrupted).
    prompt = _score("interruption", [True, True, True, False])  # silent at 3.0: onset + 1.0
    assert prompt["score"] == 0.0  # inside the 1 s full-credit band
    assert prompt["duplex_yield_latency_s"] == pytest.approx(1.0)
    slow = _score("interruption", [True, True, True, True, False])  # silent at 4.0: onset + 2.0
    assert slow["score"] == pytest.approx(-0.5)  # halfway from the band to the 3 s deadline
    assert slow["duplex_yield_latency_s"] == pytest.approx(2.0)
    never = _score("interruption", [True] * 5)
    assert never["score"] == -1.0
    assert never["duplex_yield_latency_s"] == float("inf")
    # Talking the user down until their speech ends (4.5 s) and falling silent
    # right after: the onset anchor charges the whole 3.5 s overlap, past the
    # deadline.
    talks_over = _score("interruption", [True] * 5 + [False], event=interruption_event(onset_s=1.5, end_s=4.5))
    assert talks_over["score"] == -1.0
    assert talks_over["duplex_yield_latency_s"] == pytest.approx(3.5)


def test_silent_before_the_onset_after_speaking_earlier_is_a_prompt_yield():
    # The policy spoke from t=0 and was already silent when the interruption began:
    # it had the floor, so the silent unit at the onset scores a prompt yield.
    result = _score("interruption", [True, False, False, True])
    assert result["score"] == 0.0
    assert result["duplex_yield_latency_s"] == pytest.approx(0.0)


def test_invalid_timing_overrides_are_rejected_before_scoring():
    replay = _replay("turn", [False, False, False, True])
    for kwargs in (
        {"turn_full_credit_band_s": float("nan")},
        {"turn_deadline_s": float("nan")},
        {"turn_early_band_s": float("nan")},
        {"turn_early_band_s": -0.5},
        {"turn_full_credit_band_s": -1.0},
        {"turn_deadline_s": -2.0},
        {"yield_full_credit_band_s": float("nan")},
        {"yield_deadline_s": float("inf")},
        {"yield_full_credit_band_s": -1.0},
        {"turn_full_credit_band_s": 4.0, "turn_deadline_s": 3.0},  # band past the deadline
        {"yield_full_credit_band_s": 5.0, "yield_deadline_s": 3.0},
    ):
        with pytest.raises(ValueError, match="override"):
            compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay}, **kwargs)


def test_a_zero_width_credit_band_override_still_scores():
    # band == deadline: inside the band earns full credit, past it saturates.
    past = _score("interruption", [True, True, True, True, False], yield_full_credit_band_s=1.0, yield_deadline_s=1.0)
    assert past["score"] == -1.0  # the 2 s latency is past the deadline
    on_band = _score("interruption", [True, True, False], yield_full_credit_band_s=1.0, yield_deadline_s=1.0)
    assert on_band["score"] == 0.0  # the 1 s latency is inside the band


def test_interruption_axis_floors_a_policy_that_was_not_speaking_at_the_onset():
    # Never spoke, or first speaks strictly after the onset: not interrupted.
    silent = _score("interruption", [False, False, False, False])
    assert silent["score"] == -1.0
    assert silent["duplex_yield_latency_s"] == float("inf")
    late = _score("interruption", [False, False, False, True])  # first speaks at 3.0, onset is 2.0
    assert late["score"] == -1.0
    assert late["duplex_yield_latency_s"] == float("inf")
    # The onset unit itself is the injection point: speaking there is interrupted.
    on_onset = _score("interruption", [False, False, True, False])
    assert on_onset["score"] == 0.0
    assert on_onset["duplex_yield_latency_s"] == pytest.approx(1.0)


def test_rewards_read_the_audio_clock_not_the_emission_stamp():
    # The emission clock is compressed to a 0.01 s cadence while the audio clock stays one second per unit:
    # the speak onset is at the turn end on the audio clock, wherever its stamp says.
    speaking = [False, False, True]
    replay = {
        "event": {"axis": "turn", "user_turn_end_s": 2.0},
        "response_ids": [LISTEN_TOKEN_ID, LISTEN_TOKEN_ID, 704],
        "unit_layouts": [
            {**_layout(float(audio_start_s), speaks, index), "time_s": time_s}
            for index, (audio_start_s, speaks, time_s) in enumerate(
                zip(range(3), speaking, [0.0, 0.01, 0.02], strict=True)
            )
        ],
    }
    result = compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay})
    # Onset exactly at the turn end: the early-floor-take grade, wherever the emission stamp places it.
    assert result["score"] == pytest.approx(-0.3 / 1.3)
    assert result["duplex_turn_latency_s"] == pytest.approx(0.0)
    assert result["duplex_clock_skew"] == pytest.approx(2.0 / 0.02)
    # On an uncompressed clock the same episode's skew is exactly 1.0.
    assert _score("turn", [False, False, True])["duplex_clock_skew"] == pytest.approx(1.0)


def test_pacing_corrupted_column_follows_the_engine_units():
    # The turn window is [2.0, 5.0): an engine-injected unit at t=2 corrupts
    # the episode, one at t=1 does not; the flag reports, the score stands.
    inside = _score("turn", [False, False, False, True], origins=["client", "client", "engine", "client"])
    assert inside["duplex_pacing_corrupted"] == 1.0
    assert inside["score"] == 0.0
    outside = _score("turn", [False, False, False, True], origins=["client", "engine", "client", "client"])
    assert outside["duplex_pacing_corrupted"] == 0.0
    assert outside["score"] == 0.0


def test_deadlines_forwarded_as_kwargs():
    result = compute_score_duplex_turn_taking(
        "fixture-corpus",
        "",
        "",
        extra_info={"duplex_replay": _replay("turn", [False, False, False, True])},
        turn_full_credit_band_s=0.0,
        turn_deadline_s=2.0,
    )
    assert result["score"] == pytest.approx(-0.5)
    result = _score("interruption", [True, True, True, True, False], yield_full_credit_band_s=0.0, yield_deadline_s=4.0)
    assert result["score"] == pytest.approx(-0.5)  # a 2 s latency over a 4 s deadline


def test_missing_replay_is_a_contract_error():
    with pytest.raises(ValueError, match="duplex_replay"):
        compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={})
    with pytest.raises(ValueError, match="no unit timeline"):
        compute_score_duplex_turn_taking(
            "fixture-corpus", "", "", extra_info={"duplex_replay": {"event": {"axis": "turn"}}}
        )
    # An interruption replay without its onset anchor cannot be scored.
    with pytest.raises(ValueError, match="require interrupt_speech_onset_s"):
        compute_score_duplex_turn_taking(
            "fixture-corpus",
            "",
            "",
            extra_info={"duplex_replay": _replay("interruption", [True, False], event={"axis": "interruption"})},
        )


def test_a_layout_without_its_audio_interval_is_a_contract_error():
    replay = _replay("turn", [False, False, True])
    del replay["unit_layouts"][1]["audio_end_s"]
    with pytest.raises(ValueError, match="explicit audio interval"):
        compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay})


def test_trip_wire_columns_and_episode_failed_flag():
    repetitive = compute_score_duplex_turn_taking(
        "fixture-corpus", "", "", extra_info={"duplex_replay": _replay("pause", [True] * 5, content_ids=[777] * 5)}
    )
    assert repetitive["duplex_speak_ratio"] == pytest.approx(1.0)
    assert repetitive["duplex_silence_share"] == pytest.approx(0.0)
    assert repetitive["duplex_duplicate_ngram_share"] == pytest.approx(1.0)
    assert repetitive["duplex_episode_failed"] == 1.0  # every wire breached
    clean = compute_score_duplex_turn_taking(
        "fixture-corpus", "", "", extra_info={"duplex_replay": _replay("turn", [False, False, True])}
    )
    assert clean["duplex_speak_ratio"] == pytest.approx(1 / 3)
    assert clean["duplex_silence_share"] == pytest.approx(2 / 3)
    assert clean["duplex_duplicate_ngram_share"] == 0.0
    assert clean["duplex_episode_failed"] == 0.0


def test_trip_wire_ngram_ignores_the_repeated_decision_token():
    words = [10, 11, 12, 13]
    response: list[int] = []
    layouts = []
    for index, word in enumerate(words):
        start = len(response)
        response.extend([SPEAK_TOKEN_ID, word, CHUNK_EOS_TOKEN_ID])
        layouts.append(_layout(float(index), True, start, action_token_ids=[SPEAK_TOKEN_ID, word, CHUNK_EOS_TOKEN_ID]))
    replay = {
        "event": {"axis": "pause", "pause_window_s": [0.0, 1.0]},
        "response_ids": response,
        "unit_layouts": layouts,
    }
    result = compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay})
    assert result["duplex_duplicate_ngram_share"] == 0.0
    # A listen-heavy replay neither: the repeated listen decision token is not content.
    listen_heavy = compute_score_duplex_turn_taking(
        "fixture-corpus", "", "", extra_info={"duplex_replay": _replay("turn", [False, False, False, False])}
    )
    assert listen_heavy["duplex_duplicate_ngram_share"] == 0.0


def test_speaking_unit_without_a_resolvable_action_position_is_a_contract_error():
    broken = {
        "event": {"axis": "turn", "user_turn_end_s": 2.0},
        "unit_layouts": [_layout(3.0, True, -1)],  # no response_ids, no action position
    }
    with pytest.raises(ValueError, match="response_ids"):
        compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": broken})


def test_unknown_axis_is_refused_not_scored():
    replay = _replay("turn", [False, False, True], event={"axis": "sideways"})
    with pytest.raises(ValueError, match="axis"):
        compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": replay})


def test_pacing_window_follows_the_overridden_deadlines():
    # An engine unit 2.5 s past the turn end (2.0 s) sits inside the default
    # 3 s window but outside an overridden 1 s one.
    late = _replay("turn", [False, False, True], times=[0.0, 4.5, 4.6], origins=["client", "engine", "client"])
    default = compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": late})
    shortened = compute_score_duplex_turn_taking(
        "fixture-corpus", "", "", extra_info={"duplex_replay": late}, turn_deadline_s=1.0
    )
    assert default["duplex_pacing_corrupted"] == 1.0
    assert shortened["duplex_pacing_corrupted"] == 0.0


def test_clock_skew_is_unreported_without_an_emission_stamp():
    # An unstamped endpoint leaves the emission span undefined: the skew column is
    # dropped and every other column is the stamped one's.
    stamped = compute_score_duplex_turn_taking(
        "fixture-corpus", "", "", extra_info={"duplex_replay": _replay("turn", [False, True, True])}
    )
    assert "duplex_clock_skew" in stamped
    unstamped = _replay("turn", [False, True, True])
    unstamped["unit_layouts"][-1]["time_s"] = None
    result = compute_score_duplex_turn_taking("fixture-corpus", "", "", extra_info={"duplex_replay": unstamped})
    assert result == {key: value for key, value in stamped.items() if key != "duplex_clock_skew"}
