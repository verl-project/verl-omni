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
"""CPU tests for event mining over a two-track transcript manifest."""

from dataclasses import replace

import pytest

from verl_omni.utils.duplex.mining import (
    DuplexEpisodeSpec,
    WordTimestamp,
    mine_episodes,
    mine_interruption_candidates,
    mine_pause_candidates,
)
from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_PAUSE, AXIS_TURN


def _words(speaker: str) -> list[WordTimestamp]:
    if speaker == "user":
        # One utterance 0.5-3.0, a 1.2 s pause, then 4.2-5.0; a second utterance 9.0-12.0.
        spans = [(0.5, 1.0), (1.2, 2.0), (2.2, 3.0), (3.9, 4.6), (4.8, 5.2), (9.0, 9.5), (9.7, 12.0)]
    else:
        spans = [(2.3, 3.1), (4.0, 4.8), (9.2, 11.0)]
    return [WordTimestamp(text=f"w{i}", start_s=start, end_s=end) for i, (start, end) in enumerate(spans)]


def test_mine_episodes_produces_all_three_axes_with_relative_windows():
    specs = mine_episodes(
        _words("user"),
        _words("model"),
        user_audio_ref="corpus/0001/user.wav",
        dialogue_id="dd-0001",
    )
    axes = {spec.axis for spec in specs}
    assert axes == {AXIS_PAUSE, AXIS_TURN, AXIS_INTERRUPTION}
    pause = next(spec for spec in specs if spec.axis == AXIS_PAUSE)
    # The pause window is episode-relative: the 3.0->3.9 intra-utterance silence.
    assert pause.start_s == pytest.approx(1.0)  # 3.0 - 2.0 lead
    assert pause.event.pause_window_s == (pytest.approx(2.0), pytest.approx(2.9))
    turn = next(spec for spec in specs if spec.axis == AXIS_TURN)
    # The turn window leads the utterance end by exactly its lead parameter.
    assert turn.event.user_turn_end_s == pytest.approx(3.0)
    interruption = next(spec for spec in specs if spec.axis == AXIS_INTERRUPTION)
    assert interruption.inject_delay_s == pytest.approx(0.6)
    assert interruption.lead_in_end_s == pytest.approx(5.2)
    assert interruption.interrupt_speech_s == (pytest.approx(9.0), pytest.approx(12.0))
    # Anchors are relative to the lead-in window, which opens 3 s before the previous utterance ends.
    assert interruption.event.interrupt_speech_onset_s == pytest.approx(9.0 - (5.2 - 3.0))
    assert interruption.event.interrupt_speech_end_s == pytest.approx(12.0 - (5.2 - 3.0))
    # Pause and turn stay inside the mining cap. The interruption lead-in extends its window;
    # the cap applies to the clip plus its tail.
    assert all(spec.end_s - spec.start_s <= 8.0 for spec in specs if spec.axis != AXIS_INTERRUPTION)
    assert interruption.end_s - interruption.interrupt_speech_s[0] <= 8.0


def test_mined_specs_roundtrip_through_the_dataset_row():
    specs = mine_episodes(_words("user"), _words("model"), user_audio_ref="a.wav", dialogue_id="dd")
    spec = specs[0]
    restored = DuplexEpisodeSpec.from_dict(spec.to_dict())
    assert restored.episode_id == spec.episode_id
    assert restored.event.axis == spec.event.axis
    assert restored.start_s == spec.start_s
    assert restored.inject_delay_s == spec.inject_delay_s
    interruption = next(spec for spec in specs if spec.axis == AXIS_INTERRUPTION)
    restored_interruption = DuplexEpisodeSpec.from_dict(interruption.to_dict())
    assert restored_interruption.event == interruption.event
    assert restored_interruption.lead_in_end_s == interruption.lead_in_end_s


def test_mining_leaves_framing_unset_and_the_build_stamps_it_through_the_roundtrip():
    specs = mine_episodes(_words("user"), _words("model"), user_audio_ref="a.wav", dialogue_id="dd")
    # Mining is timestamp arithmetic: it cannot know the session's audio clock.
    assert all(
        spec.sample_rate_hz is None and spec.unit_samples is None and spec.tail_silence_s is None for spec in specs
    )
    assert all(
        not {"sample_rate_hz", "unit_samples", "tail_silence_s"} & set(spec.to_dict())
        for spec in specs  # an unstamped spec writes no framing keys
    )
    stamped = replace(specs[0], sample_rate_hz=24000, unit_samples=1920, tail_silence_s=1.5)
    payload = stamped.to_dict()
    assert (payload["sample_rate_hz"], payload["unit_samples"], payload["tail_silence_s"]) == (24000, 1920, 1.5)
    restored = DuplexEpisodeSpec.from_dict(payload)
    assert (restored.sample_rate_hz, restored.unit_samples, restored.tail_silence_s) == (24000, 1920, 1.5)
    assert restored.event == stamped.event and restored.episode_id == stamped.episode_id


def test_negative_lead_clamps_to_the_track_start():
    # A 2 s lead before a pause at 0.62 s would start at -1.38 s.
    words = [
        WordTimestamp(text="a", start_s=0.0, end_s=0.62),
        WordTimestamp(text="b", start_s=1.24, end_s=2.0),
    ]
    specs = mine_episodes(words, [], user_audio_ref="a.wav", dialogue_id="d", axes=(AXIS_PAUSE,))
    pause = specs[0]
    assert pause.start_s == 0.0
    assert pause.event.pause_window_s == (pytest.approx(0.62), pytest.approx(1.24))


def test_pause_mining_skips_short_silences():
    words = [WordTimestamp("a", 0.0, 0.5), WordTimestamp("b", 1.0, 1.5)]  # 0.5 s gap only
    specs = mine_episodes(words, [], user_audio_ref="a.wav", dialogue_id="dd", axes=[AXIS_PAUSE])
    assert specs == []


def test_pause_mining_keeps_same_speaker_silences_inside_the_band():
    # Gaps of 0.6 s, 1.8 s, 0.5 s and 1.9 s: the band's two edges are pauses
    # (the speaker resumes), the 0.5 s one is too short and the 1.9 s one
    # ends the utterance.
    spans = [(2.5, 3.0), (3.6, 4.0), (5.8, 6.0), (6.5, 7.0), (8.9, 9.5)]
    words = [WordTimestamp(text=f"w{index}", start_s=start, end_s=end) for index, (start, end) in enumerate(spans)]
    specs = mine_episodes(words, [], user_audio_ref="a.wav", dialogue_id="dd", axes=[AXIS_PAUSE])
    assert [spec.event.pause_window_s for spec in specs] == [
        (pytest.approx(2.0), pytest.approx(2.6)),
        (pytest.approx(2.0), pytest.approx(3.8)),
    ]
    # The explicit upper bound binds once the utterance gap is wider than the band.
    wide_gap = mine_pause_candidates(words, min_pause_s=0.6, max_pause_s=1.0, utterance_gap_s=2.0)
    assert [candidate.pause_start_s for candidate in wide_gap] == [pytest.approx(3.0)]


def test_interruption_mining_requires_the_min_clip_length():
    model_words = [WordTimestamp("m", 0.0, 6.0)]
    short = [WordTimestamp("u", 1.0, 2.4)]  # 1.4 s of user speech
    assert mine_interruption_candidates(short, model_words) == []
    long = [WordTimestamp("p", 0.0, 0.4), WordTimestamp("u", 2.0, 3.5), WordTimestamp("v", 3.6, 3.9)]
    assert len(mine_interruption_candidates(long, model_words)) == 1
    assert mine_interruption_candidates(long, model_words)[0].lead_in_end_s == pytest.approx(0.4)
