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
"""CPU tests for the duplex episode dataset."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from verl_omni.utils.duplex.episode_dataset import (
    DuplexEpisodeDataset,
    build_episode_chunks,
    interruption_feed_spans,
)
from verl_omni.utils.duplex.mining import DuplexEpisodeSpec
from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_PAUSE, AXIS_TURN, DuplexEpisodeEvent

_FRAMING = {"sample_rate_hz": 16000, "unit_samples": 16000, "tail_silence_s": 2.0}
_CORPUS = "fixture-corpus"


@pytest.fixture(scope="module")
def user_track(tmp_path_factory):
    """10 s of user-track audio with an amplitude bump over the speech span."""
    rate = 16000
    samples = np.zeros(rate * 10, dtype=np.float32)
    samples[rate * 1 : rate * 4] = 0.5  # speech 1-4 s
    path = tmp_path_factory.mktemp("duplex") / "user.wav"
    sf.write(path, samples, rate)
    return str(path), samples


def _chunks(samples, **window):
    return build_episode_chunks(samples, unit_samples=16000, sample_rate=16000, **window)


def test_build_episode_chunks_slices_windows_with_speech_hints(user_track):
    _, samples = user_track
    chunks = _chunks(samples, start_s=0.5, end_s=3.5, words=[{"start_s": 1.0, "end_s": 3.0}])
    assert len(chunks) == 3
    assert [chunk["is_speech"] for chunk in chunks] == [True, True, True]  # speech spans 1-3 s
    silent = _chunks(samples, start_s=4.0, end_s=6.0, words=[{"start_s": 1.0, "end_s": 3.0}])
    assert [chunk["is_speech"] for chunk in silent] == [False, False]
    # Partial overlap marks the chunk as speech.
    edge = _chunks(samples, start_s=0.0, end_s=2.0, words=[{"start_s": 1.5, "end_s": 2.5}])
    assert [chunk["is_speech"] for chunk in edge] == [False, True]


def test_padded_tail_does_not_count_a_word_past_the_real_audio(user_track):
    _, samples = user_track
    chunks = _chunks(samples, start_s=0.0, end_s=0.2, words=[{"start_s": 0.5, "end_s": 0.8}])
    assert len(chunks) == 1
    assert chunks[0]["is_speech"] is False
    assert chunks[0]["start_s"] == pytest.approx(0.0)


def test_build_episode_chunks_pads_the_final_chunk_and_rejects_bad_windows(user_track):
    _, samples = user_track
    chunks = _chunks(samples, start_s=0.0, end_s=2.5)
    assert len(chunks) == 3
    assert all(chunk["pcm"].size == 16000 for chunk in chunks)
    assert np.all(chunks[-1]["pcm"][8000:] == 0.0)
    with pytest.raises(ValueError, match="empty"):
        _chunks(samples, start_s=2.0, end_s=2.0)
    with pytest.raises(ValueError, match="before the track"):
        _chunks(samples, start_s=-0.1, end_s=1.0)
    with pytest.raises(ValueError, match="past the audio"):
        _chunks(samples, start_s=20.0, end_s=21.0)
    # A window whose tail outruns the track clips to the audio (the last
    # utterance of a corpus dialogue ends at the file end).
    clipped = _chunks(samples, start_s=0.0, end_s=20.0)
    assert len(clipped) == 10


def test_build_episode_chunks_cuts_by_the_unit_the_spec_declares(user_track):
    _, samples = user_track
    # A 500 ms unit over a 2.3 s window: four full chunks and a fifth of 4800 real samples, padded to 8000.
    chunks = build_episode_chunks(samples, start_s=0.0, end_s=2.3, unit_samples=8000, sample_rate=16000)
    assert [chunk["pcm"].size for chunk in chunks] == [8000] * 5
    assert np.all(chunks[-1]["pcm"][:4800] == 0.5)  # inside the fixture's 1-4 s speech span
    assert np.all(chunks[-1]["pcm"][4800:] == 0.0)
    assert [chunk["start_s"] for chunk in chunks] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])


def _spec(user_track, axis: str, **framing) -> DuplexEpisodeSpec:
    spec = DuplexEpisodeSpec(
        episode_id=f"dd-{axis}-0001",
        axis=axis,
        user_audio_ref=user_track[0],
        start_s=0.5,
        end_s=3.5,
        event=DuplexEpisodeEvent(
            axis=axis,
            pause_window_s=(1.5, 2.5) if axis == AXIS_PAUSE else None,
            user_turn_end_s=2.5 if axis == AXIS_TURN else None,
            interrupt_speech_onset_s=0.5 if axis == AXIS_INTERRUPTION else None,
            interrupt_speech_end_s=2.0 if axis == AXIS_INTERRUPTION else None,
        ),
    )
    return replace(spec, **{**_FRAMING, **framing})


def _row(
    spec: DuplexEpisodeSpec, words: list[dict], *, commit: bool = False, dialogue_id: str | None = "dd-0001"
) -> dict:
    row = {
        "episode": spec.to_dict(),
        "user_words": words,
        "duplex_seed": 5,
        "data_source": _CORPUS,
        "commit": commit,
    }
    if dialogue_id is not None:
        row["dialogue_id"] = dialogue_id
    return row


def _parquet(tmp_path, rows: list[dict], name: str = "episodes.parquet") -> str:
    path = tmp_path / name
    pd.DataFrame(rows).to_parquet(path)
    return str(path)


def test_dataset_emits_episode_columns_and_the_spec_framing(user_track, tmp_path):
    rows = [
        _row(_spec(user_track, AXIS_TURN), [{"start_s": 1.0, "end_s": 3.0}], commit=True),
        _row(_spec(user_track, AXIS_PAUSE), []),
        _row(_spec(user_track, AXIS_INTERRUPTION), [], dialogue_id=None),  # a row built before the column existed
    ]
    dataset = DuplexEpisodeDataset([_parquet(tmp_path, rows)])
    assert len(dataset) == 3
    sample = dataset[0]
    episode = sample["duplex_episode"]
    assert episode["axis"] == AXIS_TURN
    assert episode["event"]["user_turn_end_s"] == pytest.approx(2.5)  # episode-relative (3.0 s - 0.5 s window)
    assert len(episode["chunks"]) == 3
    assert sample["duplex_seed"] == 5
    assert sample["dialogue_id"] == "dd-0001"  # the build's source dialogue rides the sample
    # verl v1 mints uids off raw_prompt; it stays the stable episode id.
    assert sample["raw_prompt"] == "dd-turn-0001"
    # Rule-reward managers read ground_truth before the scorer runs.
    assert sample["reward_model"] == {"ground_truth": ""}
    # The corpus tag plus the axis: validation metrics split per axis.
    assert sample["data_source"] == f"{_CORPUS}-duplex-{AXIS_TURN}"
    # The commit flag survives the spec round-trip into the run spec.
    assert episode["commit"] is True
    assert dataset[1]["data_source"] == f"{_CORPUS}-duplex-{AXIS_PAUSE}"
    assert dataset[1]["duplex_episode"]["commit"] is False
    assert "dummy_tensor" in sample
    # The chunks carry real PCM from the track (speech span is non-zero).
    assert np.abs(episode["chunks"][1]["pcm"]).max() == pytest.approx(0.5)
    # Both interruption anchors survive the parquet round-trip; a missing
    # dialogue column reads as none instead of failing.
    interruption = dataset[2]
    assert interruption["duplex_episode"]["event"]["interrupt_speech_onset_s"] == pytest.approx(0.5)
    assert interruption["duplex_episode"]["event"]["interrupt_speech_end_s"] == pytest.approx(2.0)
    assert interruption["dialogue_id"] is None
    # The spec's framing is the episode's: what the agent loop validates against the adapter.
    assert (episode["sample_rate_hz"], episode["unit_samples"], episode["tail_silence_s"]) == (16000, 16000, 2.0)
    assert "tail_silence_chunks" not in episode
    assert all(chunk["pcm"].size == 16000 for chunk in episode["chunks"])


def test_dataset_loads_the_track_at_the_spec_rate_and_cuts_the_spec_unit(user_track, tmp_path):
    # A spec framed for a 24 kHz stream of 24000-sample units: the 16 kHz fixture track is resampled
    # on load, and the 3 s window cuts into three 24000-sample units.
    spec = _spec(user_track, AXIS_TURN, sample_rate_hz=24000, unit_samples=24000, tail_silence_s=0.5)
    episode = DuplexEpisodeDataset([_parquet(tmp_path, [_row(spec, [])])])[0]["duplex_episode"]
    assert [chunk["pcm"].size for chunk in episode["chunks"]] == [24000] * 3
    assert np.abs(episode["chunks"][1]["pcm"]).max() == pytest.approx(0.5, abs=1e-3)
    assert (episode["sample_rate_hz"], episode["unit_samples"], episode["tail_silence_s"]) == (24000, 24000, 0.5)


def test_optional_row_knobs_ride_only_when_present(user_track, tmp_path):
    spec = _spec(user_track, AXIS_TURN)
    bare = DuplexEpisodeDataset([_parquet(tmp_path, [_row(spec, [])], "bare.parquet")])[0]["duplex_episode"]
    assert "tail_horizon_s" not in bare and "speak_wait_horizon_s" not in bare
    assert bare["instructions"] is None
    knobbed = _row(spec, [])
    knobbed.update({"tail_horizon_s": 6.0, "speak_wait_horizon_s": 20.0, "instructions": "You are terse."})
    episode = DuplexEpisodeDataset([_parquet(tmp_path, [knobbed], "knobs.parquet")])[0]["duplex_episode"]
    assert (episode["tail_horizon_s"], episode["speak_wait_horizon_s"], episode["instructions"]) == (
        6.0,
        20.0,
        "You are terse.",
    )
    # A column present on the frame but null on the row (parquet NaN) reads as absent, never as NaN.
    half_null = _row(spec, [])
    half_null.update({"tail_horizon_s": None, "speak_wait_horizon_s": 20.0, "instructions": None})
    mixed = DuplexEpisodeDataset([_parquet(tmp_path, [knobbed, half_null], "mixed.parquet")])
    episode = mixed[1]["duplex_episode"]
    assert "tail_horizon_s" not in episode and episode["speak_wait_horizon_s"] == 20.0
    assert episode["instructions"] is None
    assert mixed[0]["duplex_episode"]["tail_horizon_s"] == 6.0


def test_interruption_lead_in_is_split_from_the_clip(user_track, tmp_path):
    spec = replace(
        DuplexEpisodeSpec(
            episode_id="dd-interruption-0001",
            axis=AXIS_INTERRUPTION,
            user_audio_ref=user_track[0],
            start_s=0.0,
            end_s=4.0,
            event=DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=2.0, interrupt_speech_end_s=3.0),
            interrupt_speech_s=(2.0, 3.0),
            lead_in_end_s=1.0,
        ),
        **_FRAMING,
    )
    assert interruption_feed_spans(spec) == ((0.0, 1.0), (2.0, 4.0))
    words = [{"start_s": 0.2, "end_s": 0.8}, {"start_s": 2.2, "end_s": 2.8}]
    episode = DuplexEpisodeDataset([_parquet(tmp_path, [_row(spec, words)])])[0]["duplex_episode"]
    assert len(episode["chunks"]) == 1
    assert len(episode["inject_clip_chunks"]) == 2
    assert episode["chunks"][0]["is_speech"] is True
    assert [chunk["is_speech"] for chunk in episode["inject_clip_chunks"]] == [True, False]


def test_tracks_are_cached_per_requested_sample_rate(user_track, tmp_path, monkeypatch):
    # One path at two rates is two waveforms: a 16 kHz row must not hand the
    # 24 kHz row its array, which the 24 kHz indices would slice into the
    # wrong audio.
    import verl_omni.utils.duplex.episode_dataset as episode_dataset_module

    calls: list[tuple[str, int]] = []

    def fake_load(reference: str, sample_rate: int) -> np.ndarray:
        calls.append((reference, sample_rate))
        return np.full(sample_rate * 10, float(sample_rate), dtype=np.float32)

    monkeypatch.setattr(episode_dataset_module, "_load_user_track", fake_load)
    rows = [
        _row(_spec(user_track, AXIS_TURN), []),
        _row(_spec(user_track, AXIS_PAUSE, sample_rate_hz=24000, unit_samples=24000), []),
    ]
    dataset = DuplexEpisodeDataset([_parquet(tmp_path, rows)])
    sixteen_k = dataset[0]["duplex_episode"]["chunks"][0]["pcm"]
    twenty_four_k = dataset[1]["duplex_episode"]["chunks"][0]["pcm"]
    assert calls == [(user_track[0], 16000), (user_track[0], 24000)]  # one load per rate
    assert sixteen_k[0] == pytest.approx(16000.0)
    assert twenty_four_k[0] == pytest.approx(24000.0)
    assert set(dataset._waveform_cache) == {(user_track[0], 16000), (user_track[0], 24000)}


def test_a_non_finite_tail_silence_is_refused(user_track, tmp_path):
    # A hand-edited parquet would otherwise reach the driver with a non-finite tail.
    # inf survives the parquet round-trip; nan degrades to a null field there and is
    # caught by the missing-framing check.
    spec = _spec(user_track, AXIS_TURN, tail_silence_s=float("inf"))
    with pytest.raises(ValueError, match="tail silence finite and non-negative"):
        DuplexEpisodeDataset([_parquet(tmp_path, [_row(spec, [])], "bad-inf.parquet")])
    spec = _spec(user_track, AXIS_TURN, tail_silence_s=float("nan"))
    with pytest.raises(ValueError, match="carries no tail_silence_s"):
        DuplexEpisodeDataset([_parquet(tmp_path, [_row(spec, [])], "bad-nan.parquet")])


def test_dataset_refuses_a_row_the_build_left_unstamped(user_track, tmp_path):
    unstamped = DuplexEpisodeSpec(
        episode_id="dd-turn-0001",
        axis=AXIS_TURN,
        user_audio_ref=user_track[0],
        start_s=0.5,
        end_s=3.5,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.5),
    )
    with pytest.raises(
        ValueError, match=r"row 0 \(dd-turn-0001\) carries no sample_rate_hz, unit_samples, tail_silence_s"
    ):
        DuplexEpisodeDataset([_parquet(tmp_path, [_row(unstamped, [])])])
    # One unstamped row among stamped ones is still refused, by its index.
    rows = [_row(_spec(user_track, AXIS_TURN), []), _row(unstamped, []), _row(_spec(user_track, AXIS_PAUSE), [])]
    with pytest.raises(ValueError, match="row 1"):
        DuplexEpisodeDataset([_parquet(tmp_path, rows)])


def test_dataset_refuses_nonsensical_framing_and_rows_without_a_corpus(user_track, tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        DuplexEpisodeDataset([_parquet(tmp_path, [{"foo": 1}])])
    with pytest.raises(ValueError, match="declares framing sample_rate_hz=16000, unit_samples=0"):
        DuplexEpisodeDataset([_parquet(tmp_path, [_row(_spec(user_track, AXIS_TURN, unit_samples=0), [])])])
    with pytest.raises(ValueError, match="declares framing sample_rate_hz=-1"):
        DuplexEpisodeDataset([_parquet(tmp_path, [_row(_spec(user_track, AXIS_TURN, sample_rate_hz=-1), [])])])
    row = _row(_spec(user_track, AXIS_TURN), [])
    row["data_source"] = None
    with pytest.raises(ValueError, match="without a corpus data_source"):
        DuplexEpisodeDataset([_parquet(tmp_path, [row])])
