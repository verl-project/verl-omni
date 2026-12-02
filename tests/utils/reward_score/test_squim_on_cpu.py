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
"""CPU behavior tests for the SQUIM no-reference audio quality scorer."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

# A deterministic non-silent waveform: pure silence short-circuits to the
# floor score before the (stubbed) model runs.
_WAVE = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)

pytest.importorskip("torchaudio")

import verl_omni.utils.reward_score.scorers.squim as squim  # noqa: E402


class _StubModel:
    """Returns fixed (STOI, PESQ, SI-SDR) predictions for any input."""

    def __init__(self, stoi: float, pesq: float, sisdr: float):
        self.stoi = stoi
        self.pesq = pesq
        self.sisdr = sisdr
        self.calls: list[tuple[torch.Tensor, ...]] = []

    def __call__(self, waveform: torch.Tensor):
        self.calls.append(tuple(waveform.shape))
        return (
            torch.tensor([self.stoi]),
            torch.tensor([self.pesq]),
            torch.tensor([self.sisdr]),
        )


@pytest.fixture()
def stub_model(monkeypatch):
    """Patch the model cache so tests never touch the network or a GPU."""

    def install(stoi: float, pesq: float, sisdr: float) -> _StubModel:
        model = _StubModel(stoi, pesq, sisdr)
        scorer = squim.SQUIMScorer.__new__(squim.SQUIMScorer)
        scorer.weights = squim._validate_weights(None)
        scorer.model = model
        scorer.device = torch.device("cpu")
        monkeypatch.setattr(squim, "_single_shot_scorer", lambda device: scorer)
        return model

    return install


def test_prepares_a_mono_waveform():
    waveform = np.linspace(-0.5, 0.5, 64, dtype=np.float32)
    tensor = squim._prepare_waveform((waveform, 16_000))
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (64,)


def test_prepares_channel_singleton_dimensions_and_resamples():
    tensor = squim._prepare_waveform((np.zeros((1, 1, 96), dtype=np.float32), 24_000))
    assert tensor.shape == (64,)  # 96 samples at 24 kHz downsample to 64 at 16 kHz


def test_rejects_stereo_waveform():
    with pytest.raises(ValueError, match="mono waveform"):
        squim._prepare_waveform((np.zeros((2, 64), dtype=np.float32), 16_000))


def test_rejects_malformed_solution_audio():
    with pytest.raises(TypeError):
        squim._prepare_waveform("not-a-tuple")
    with pytest.raises(TypeError):
        squim._prepare_waveform((np.zeros(32, dtype=np.float32),))


def test_rejects_short_nonfinite_or_bad_rate():
    with pytest.raises(ValueError):
        squim._prepare_waveform((np.zeros(8, dtype=np.float32), 16_000))
    bad = np.zeros(64, dtype=np.float32)
    bad[7] = float("nan")
    with pytest.raises(ValueError):
        squim._prepare_waveform((bad, 16_000))
    with pytest.raises(TypeError):
        squim._prepare_waveform((np.zeros(64, dtype=np.float32), "16k"))
    with pytest.raises(TypeError):  # the sample rate must be a positive integer
        squim._prepare_waveform((np.zeros(64, dtype=np.float32), 0))


def test_accepts_numpy_scalar_sample_rate():
    tensor = squim._prepare_waveform((np.zeros(64, dtype=np.float32), np.int64(16_000)))
    assert tensor.shape == (64,)


def test_rejects_non_integer_numpy_sample_rate():
    with pytest.raises(TypeError):
        squim._prepare_waveform((np.zeros(64, dtype=np.float32), np.float64(16_000.5)))


def test_normalizes_each_metric_over_its_range(stub_model):
    pesq_low, pesq_high = squim._ranges()["pesq"]  # wideband P.862.2 bounds from the bundle
    assert pesq_high > pesq_low > 0.0
    assert pesq_low == pytest.approx(1.0)
    assert pesq_high > 4.5
    # The clamped linear map lives inside _score_prepared: predictions at the
    # range edges land on 0/1 and out-of-range values clamp into the interval.
    weights = squim._validate_weights(None)
    device = torch.device("cpu")
    top = stub_model(stoi=1.0, pesq=pesq_high, sisdr=30.0)
    assert squim._score_prepared(torch.from_numpy(_WAVE), weights, top, device)["score"] == pytest.approx(1.0)
    floor = stub_model(stoi=0.0, pesq=pesq_low, sisdr=-20.0)
    assert squim._score_prepared(torch.from_numpy(_WAVE), weights, floor, device)["score"] == pytest.approx(0.0)
    clamped = stub_model(stoi=2.0, pesq=-10.0, sisdr=99.0)
    assert squim._score_prepared(torch.from_numpy(_WAVE), weights, clamped, device)["score"] == pytest.approx(
        2.0 / 3.0
    )  # stoi/pesq/sisdr clamp to 1/0/1


def test_compute_score_uniform_weights(stub_model):
    pesq_top = squim._ranges()["pesq"][1]
    stub_model(stoi=1.0, pesq=pesq_top, sisdr=30.0)
    result = squim.compute_score((_WAVE, 16_000))
    assert result["score"] == pytest.approx(1.0)
    assert result["squim_stoi"] == pytest.approx(1.0)
    assert result["squim_pesq"] == pytest.approx(pesq_top)
    assert result["squim_sisdr"] == pytest.approx(30.0)


def test_compute_score_averages_normalized_metrics(stub_model):
    stub_model(stoi=0.5, pesq=2.0, sisdr=5.0)
    result = squim.compute_score((_WAVE, 16_000))
    pesq_part = (2.0 - squim._ranges()["pesq"][0]) / (squim._ranges()["pesq"][1] - squim._ranges()["pesq"][0])
    expected = (0.5 + pesq_part + (5.0 + 20.0) / 50) / 3
    assert result["score"] == pytest.approx(expected)


def test_compute_score_resamples_to_16k(stub_model):
    model = stub_model(stoi=1.0, pesq=4.5, sisdr=30.0)
    squim.compute_score((np.linspace(-0.5, 0.5, 2400, dtype=np.float32), 24_000))
    assert model.calls, "the scorer must run the model"
    batch_shape = model.calls[0]
    assert batch_shape[0] == 1  # one mono waveform
    assert batch_shape[1] == pytest.approx(1600, rel=0.05)  # 2400 @ 24 kHz -> ~1600


def test_compute_score_custom_weights(stub_model):
    stub_model(stoi=0.0, pesq=4.5, sisdr=30.0)
    result = squim.compute_score(
        (_WAVE, 16_000),
        weights={"stoi": 1.0, "pesq": 0.0, "sisdr": 0.0},
    )
    assert result["score"] == pytest.approx(0.0)


def test_compute_score_rejects_bad_weights(stub_model):
    stub_model(stoi=1.0, pesq=1.0, sisdr=1.0)
    for weights in (
        {"stoi": 1.0},
        {"stoi": 1.0, "pesq": 1.0, "sisdr": 1.0, "extra": 1.0},
        {"stoi": -1.0, "pesq": 1.0, "sisdr": 1.0},
        {"stoi": 0.0, "pesq": 0.0, "sisdr": 0.0},
    ):
        with pytest.raises(ValueError):
            squim.compute_score((_WAVE, 16_000), weights=weights)


def test_compute_score_absorbs_forwarded_kwargs(stub_model):
    stub_model(stoi=1.0, pesq=4.5, sisdr=30.0)
    result = squim.compute_score(
        (_WAVE, 16_000),
        data_source="tts",
        ground_truth="unused",
        extra_info={"num_turns": 2},
        device="cpu",
        some_unrelated_forwarded_key="ignored",
    )
    assert 0.0 <= result["score"] <= 1.0


def test_silent_audio_returns_floor_score_without_model(stub_model):
    model = stub_model(0.5, 3.0, 10.0)
    result = squim.compute_score((np.zeros(1600, dtype=np.float32), 16_000))
    assert model.calls == []
    assert result["score"] == 0.0
    assert result["squim_stoi"] == squim._ranges()["stoi"][0]
    assert result["squim_pesq"] == squim._ranges()["pesq"][0]
    assert result["squim_sisdr"] == squim._ranges()["sisdr"][0]


def test_too_short_after_resampling_rejected(stub_model):
    stub_model(stoi=1.0, pesq=1.0, sisdr=1.0)
    # 64 samples at 48 kHz pass the 16-sample pre-check but resample to ~21
    # samples, below the model's 64-sample window.
    with pytest.raises(ValueError, match="too short"):
        squim.compute_score((np.linspace(-1, 1, 64, dtype=np.float32), 48_000))


def test_weight_sum_overflow_rejected(stub_model):
    stub_model(stoi=1.0, pesq=1.0, sisdr=1.0)
    huge = 1e308
    with pytest.raises(ValueError, match="finite positive"):
        squim.compute_score(
            (_WAVE, 16_000),
            weights={"stoi": huge, "pesq": huge, "sisdr": huge},
        )


def test_importing_the_scorer_does_not_require_torchaudio():
    """The omni extra stays optional: importing the scorer must not load it.

    The subprocess poisons ``sys.modules["torchaudio"]`` and then imports the
    module — exercising the real deferral contract (an eager import anywhere
    in the chain fails the probe) without needing a torchaudio-less install.
    """
    import subprocess
    import sys

    probe_code = "import sys\nsys.modules['torchaudio'] = None\nimport verl_omni.utils.reward_score.scorers.squim\n"
    probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    assert probe.returncode == 0, probe.stderr
