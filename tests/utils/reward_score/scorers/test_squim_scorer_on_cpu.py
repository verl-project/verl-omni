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
"""CPU tests for the class-based SQUIM scorer."""

import numpy as np
import pytest
import torch

pytest.importorskip("torchaudio")

from verl_omni.utils.reward_score.scorers import squim as squim_module
from verl_omni.utils.reward_score.scorers.registry import get_scorer_cls, peek_registered_scorers
from verl_omni.utils.reward_score.scorers.squim import (
    SQUIMScorer,
    compute_score,
    compute_score_squim_batched,
)


def _direct(model):
    scorer = SQUIMScorer.__new__(SQUIMScorer)
    scorer.weights = squim_module._validate_weights(None)
    scorer.model = model
    scorer.device = torch.device("cpu")
    return scorer


class _StubModel(torch.nn.Module):
    """Deterministic stand-in for the torchaudio SQUIM objective bundle."""

    def __init__(self, stoi: float, pesq: float, sisdr: float):
        super().__init__()
        self.stoi = stoi
        self.pesq = pesq
        self.sisdr = sisdr
        self.calls: list[tuple[torch.Size, ...]] = []

    def forward(self, waveform: torch.Tensor):
        self.calls.append(tuple(waveform.shape))
        return (
            torch.tensor([self.stoi]),
            torch.tensor([self.pesq]),
            torch.tensor([self.sisdr]),
        )


def _tone(samples: int = 2048) -> np.ndarray:
    t = np.arange(samples, dtype=np.float32) / 16_000
    return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


@pytest.fixture()
def stub_load(monkeypatch):
    def install(stoi: float, pesq: float, sisdr: float) -> _StubModel:
        model = _StubModel(stoi, pesq, sisdr)
        monkeypatch.setattr(squim_module, "_load_model", lambda device: model)
        return model

    return install


def test_scorer_is_registered():
    assert get_scorer_cls("squim") is SQUIMScorer
    assert "squim" in peek_registered_scorers()


def test_score_batch_matches_the_free_function(stub_load, monkeypatch):
    model = stub_load(0.9, 3.0, 5.0)
    monkeypatch.setattr(squim_module, "_single_shot_scorer", lambda device: _direct(model))
    scorer = SQUIMScorer()
    scorer.load("cpu")
    request = {
        "data_source": "test",
        "solution_audio": (_tone(), 16_000),
        "ground_truth": None,
        "extra_info": {},
    }
    (result,) = scorer.score_batch([request])
    expected = compute_score((_tone(), 16_000), device="cpu")
    assert isinstance(result, dict)
    assert result["score"] == pytest.approx(expected["score"])
    assert result["squim_stoi"] == pytest.approx(expected["squim_stoi"])
    assert result["squim_pesq"] == pytest.approx(expected["squim_pesq"])
    assert result["squim_sisdr"] == pytest.approx(expected["squim_sisdr"])


def test_silence_returns_the_floors(stub_load):
    stub_load(0.9, 3.0, 5.0)
    scorer = SQUIMScorer()
    scorer.load("cpu")
    (result,) = scorer.score_batch([{"solution_audio": (np.zeros(2048, dtype=np.float32), 16_000)}])
    assert result["score"] == 0.0
    assert result["squim_stoi"] == pytest.approx(squim_module._ranges()["stoi"][0])
    assert result["squim_pesq"] == pytest.approx(squim_module._ranges()["pesq"][0])
    assert result["squim_sisdr"] == pytest.approx(squim_module._ranges()["sisdr"][0])


def test_per_request_weights_and_failure_isolation(stub_load):
    stub_load(0.9, 3.0, 5.0)
    scorer = SQUIMScorer(weights={"stoi": 1.0, "pesq": 1.0, "sisdr": 1.0})
    scorer.load("cpu")
    ok = {"solution_audio": (_tone(), 16_000), "weights": {"stoi": 2.0, "pesq": 0.0, "sisdr": 0.0}}
    bad = {"solution_audio": (_tone(), 16_000), "weights": {"stoi": 1.0}}
    plain = {"solution_audio": (_tone(), 16_000)}
    results = scorer.score_batch([ok, bad, plain])
    assert isinstance(results[0], dict)
    assert isinstance(results[1], ValueError)
    assert "SQUIM weights keys" in str(results[1])
    assert isinstance(results[2], dict)
    # The override changes the score; the constructor default applies otherwise.
    assert results[0]["score"] != pytest.approx(results[2]["score"])
    # Order is preserved: the failed request leaves its neighbors intact.
    assert scorer.score_batch([plain])[0]["score"] == pytest.approx(results[2]["score"])


def test_resamples_non_native_rates(stub_load):
    model = stub_load(0.8, 2.5, 0.0)
    scorer = SQUIMScorer()
    scorer.load("cpu")
    (result,) = scorer.score_batch([{"solution_audio": (_tone(4096), 8_000)}])
    assert isinstance(result, dict)
    assert 0.0 <= result["score"] <= 1.0
    # The stub records the resampled length the model actually scored.
    (shape,) = model.calls
    assert shape[-1] == 8192  # 4096 @ 8 kHz -> 16 kHz; leading dim is the batch


def test_lifecycle_hooks_keep_weights_managed(stub_load):
    stub_load(0.9, 3.0, 5.0)
    scorer = SQUIMScorer()
    scorer.load("cpu")
    assert scorer.model is not None and scorer.device == torch.device("cpu")
    scorer.sleep()
    assert scorer.model is not None
    scorer.wake_up()
    (result,) = scorer.score_batch([{"solution_audio": (_tone(), 16_000)}])
    assert isinstance(result, dict)
    scorer.close()
    assert scorer.model is None


@pytest.mark.asyncio
async def test_batched_entry_submits_to_the_executor():
    sentinel = {"score": 0.5}

    class _FakeExecutor:
        def __init__(self):
            self.requests = []

        async def score(self, request):
            self.requests.append(request)
            return sentinel

    executor = _FakeExecutor()
    result = await compute_score_squim_batched(
        "test-source",
        None,
        {"k": "v"},
        executor,
        solution_audio=(_tone(), 16_000),
        weights={"stoi": 1.0, "pesq": 1.0, "sisdr": 1.0},
    )
    assert result is sentinel
    (request,) = executor.requests
    assert request["data_source"] == "test-source"
    assert request["solution_audio"][1] == 16_000
    assert request["extra_info"] == {"k": "v"}
    assert set(request["weights"]) == {"stoi", "pesq", "sisdr"}
