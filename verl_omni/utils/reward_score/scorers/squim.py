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
"""Class-based SQUIM scorer backed by the frozen legacy adapter."""

from __future__ import annotations

from typing import Any

import torch

from verl_omni.utils.reward_score import squim as _frozen
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

__all__ = ["SQUIMScorer", "compute_score_squim_batched"]


@register_scorer("squim")
class SQUIMScorer(RewardScorer):
    """SQUIM no-reference audio quality as an executor-managed scorer.

    Wraps the frozen :mod:`~verl_omni.utils.reward_score.squim` math; the
    executor owns batching, device placement, and lifecycle. Requests carry
    the free-function contract (``solution_audio=(waveform, sample_rate)``)
    plus a per-request ``weights`` override of the constructor default.

    Args:
        weights: Default per-metric weights over ``{"stoi", "pesq",
            "sisdr"}`` (uniform when unset); per-request ``weights`` override
            it. ``max_batch_size`` stays ``None`` — the model takes one
            waveform per forward here, since zero-padding clips to a common
            length would change the predictions.
    """

    supports_cpu_offload = True

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        # Configuration only — validated per use so a bad default fails at
        # the first request with the frozen module's precise message.
        self.weights = weights

    def load(self, device: Any) -> None:
        target = torch.device(device)
        model, _ = _frozen._load_model(target)
        self.model = model
        self.device = target

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        results: list[dict[str, Any] | Exception] = [None] * len(batch)
        for index, request in enumerate(batch):
            try:
                weights = _frozen._validate_weights(request.get("weights", self.weights))
                waveform, sample_rate = _frozen._extract_waveform(request.get("solution_audio"))
                if sample_rate != _frozen._TARGET_SAMPLE_RATE:
                    import torchaudio.functional  # the omni extra; deferred so plain imports stay lean

                    waveform = torchaudio.functional.resample(
                        waveform, sample_rate, _frozen._TARGET_SAMPLE_RATE
                    )
                if waveform.numel() < _frozen._MODEL_MIN_SAMPLES:
                    raise ValueError(
                        f"SQUIM scorer received too short a waveform "
                        f"({waveform.numel()} samples at 16 kHz)."
                    )
                results[index] = _frozen._score_prepared(waveform, weights, self.model, self.device)
            except Exception as error:  # noqa: BLE001 — per-request isolation is the contract
                results[index] = error
        return results


async def compute_score_squim_batched(
    data_source: str,
    ground_truth: str,
    extra_info: dict,
    reward_model,
    *,
    solution_audio=None,
    batch=None,
    **kwargs,
) -> dict:
    """Submit one sample to the batched SQUIM scorer hosted by ``reward_model``.

    ``reward_model`` is the native executor of the named model whose
    ``executor.model`` resolves to :class:`SQUIMScorer`. Configured via
    ``reward_functions.<key>.path`` and ``.name`` plus ``model=squim``; the
    constructor takes ``weights`` through ``executor.kwargs``.
    """
    request = {
        "data_source": data_source,
        "solution_audio": solution_audio,
        "ground_truth": ground_truth,
        "extra_info": extra_info,
        "batch": batch,
    }
    request.update(kwargs)
    return await reward_model.score(request)
