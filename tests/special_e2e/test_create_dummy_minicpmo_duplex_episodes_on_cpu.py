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
"""CPU tests for the duplex smoke's synthetic episode helper: the parquet it writes is schema-true."""

import runpy
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verl_omni.utils.duplex.episode_dataset import DuplexEpisodeDataset
from verl_omni.utils.duplex.mining import DuplexEpisodeSpec
from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_PAUSE, AXIS_TURN, DuplexEpisodeEvent

_HELPER = runpy.run_path(str(Path(__file__).with_name("create_dummy_minicpmo_duplex_episodes.py")))


@pytest.fixture
def data_dir(tmp_path):
    _HELPER["build"](tmp_path)
    return tmp_path


def test_the_parquets_carry_four_train_rows_and_one_val_row_per_axis(data_dir):
    assert {path.name for path in data_dir.glob("*.parquet")} == {"train.parquet", "val.parquet"}
    # The raw parquet rows are specs the miner's classes read back.
    frame = pd.read_parquet(data_dir / "train.parquet")
    assert list(frame.columns) == ["episode", "user_words", "duplex_seed", "data_source", "dialogue_id", "commit"]
    for payload in frame["episode"]:
        spec = DuplexEpisodeSpec.from_dict(payload)
        assert spec.user_audio_ref.endswith(".wav") and Path(spec.user_audio_ref).is_file()
        assert (spec.sample_rate_hz, spec.unit_samples, spec.tail_silence_s) == (16000, 16000, 2.0)
    axes = {}
    for split, expected_rows in (("train", 12), ("val", 3)):
        dataset = DuplexEpisodeDataset([str(data_dir / f"{split}.parquet")])
        assert len(dataset) == expected_rows
        for index in range(len(dataset)):
            row = dataset[index]
            episode = row["duplex_episode"]
            assert episode["episode_id"] == row["raw_prompt"]
            assert DuplexEpisodeEvent.from_mapping(episode["event"]).axis == episode["axis"]
            axes.setdefault(split, []).append(episode["axis"])
            # Framing stamped with the MiniCPM-o declarations; the seed, the source and the commit ride the row.
            assert (episode["sample_rate_hz"], episode["unit_samples"], episode["tail_silence_s"]) == (
                16000,
                16000,
                2.0,
            )
            assert row["duplex_seed"] == 1000 + (0 if split == "train" else 12) + index
            assert row["data_source"].startswith("minicpmo-duplex-smoke-duplex-")
            assert episode["commit"] is True
            assert episode["instructions"] is None
    for split in ("train", "val"):
        assert axes[split].count(AXIS_TURN) == (4 if split == "train" else 1)
        assert axes[split].count(AXIS_PAUSE) == (4 if split == "train" else 1)
        assert axes[split].count(AXIS_INTERRUPTION) == (4 if split == "train" else 1)


def _speech_pattern(episode):
    return [int(chunk["is_speech"]) for chunk in episode["chunks"]]


def test_turn_rows_speech_stops_at_the_user_turn_end(data_dir):
    dataset = DuplexEpisodeDataset([str(data_dir / "train.parquet")])
    episode = dataset[0]["duplex_episode"]
    assert episode["axis"] == AXIS_TURN and episode["event"]["user_turn_end_s"] == 3.0
    # Three one-second units of the user's utterance, then silence the policy should take the floor in.
    assert _speech_pattern(episode) == [1, 1, 1, 0, 0, 0, 0]
    assert all(chunk["pcm"].shape == (16000,) for chunk in episode["chunks"])


def test_pause_rows_mark_the_intra_utterance_silence(data_dir):
    dataset = DuplexEpisodeDataset([str(data_dir / "train.parquet")])
    episode = dataset[1]["duplex_episode"]
    assert episode["axis"] == AXIS_PAUSE and list(episode["event"]["pause_window_s"]) == [1.5, 2.3]
    # The 0.8 s gap lies inside the second unit, which still carries the first burst's tail.
    assert _speech_pattern(episode) == [1, 1, 1, 1, 0, 0]


def test_interruption_rows_feed_a_lead_in_then_the_clip(data_dir):
    dataset = DuplexEpisodeDataset([str(data_dir / "train.parquet")])
    episode = dataset[2]["duplex_episode"]
    assert episode["axis"] == AXIS_INTERRUPTION
    assert episode["inject_delay_s"] == 0.6
    assert (episode["event"]["interrupt_speech_onset_s"], episode["event"]["interrupt_speech_end_s"]) == (6.0, 8.0)
    # The completed lead-in utterance, then — after the policy's speak onset — the clip and its tail.
    assert _speech_pattern(episode) == [1, 1, 1]
    assert _speech_pattern({"chunks": episode["inject_clip_chunks"]}) == [1, 1, 0, 0, 0]


def test_the_track_is_a_tone_burst_timeline_at_the_stream_rate(data_dir):
    with wave.open(str(data_dir / "train_0000.wav"), "rb") as handle:
        assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) == (1, 2, 16000)
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16).astype(np.float32) / 32767
    rms = [float(np.sqrt(np.mean(samples[second * 16000 : (second + 1) * 16000] ** 2))) for second in range(7)]
    # The turn row's burst is 0.5-3.0 s: a unit-amplitude sine over ``overlap`` of a second has RMS sqrt(overlap / 2).
    assert rms[0] == pytest.approx(np.sqrt(0.25), rel=0.05)
    assert rms[1] == pytest.approx(np.sqrt(0.5), rel=0.05) and rms[2] == pytest.approx(np.sqrt(0.5), rel=0.05)
    assert all(value == pytest.approx(0.0, abs=1e-3) for value in rms[3:])
