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
"""SQUIM no-reference audio quality scorer.

Predicts STOI, PESQ (wideband P.862.2 bounds from the bundle) and SI-SDR
with torchaudio's ``SQUIM_OBJECTIVE`` (Kumar et al. 2023, *Torchaudio-Squim:
Reference-Less Speech Quality and Intelligibility Measures in Torchaudio*,
ICASSP 2023) and maps each into [0, 1]; the score is their weighted mean.
Silent audio returns the floors without loading weights.

Entry points: `compute_score` scores one waveform; the registered
``SQUIMScorer``/`compute_score_squim_batched` pair is the executor-managed
batching form. ``torchaudio`` (the `omni` extra) and the 28 MB bundle load
on first use — set ``TORCH_HOME`` to pin the cache.
"""

from __future__ import annotations

import functools
import math
import numbers
from typing import Any

import torch

from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

__all__ = ["SQUIMScorer", "compute_score", "compute_score_squim_batched"]


def compute_score(
    solution_audio: tuple | list,
    ground_truth: str | None = None,
    extra_info: dict | None = None,
    data_source: str | None = None,
    *,
    device: str = "cpu",
    weights: dict[str, float] | None = None,
    **kwargs,
) -> dict[str, float]:
    """Score one generated waveform with the SQUIM objective predictor.

    Args:
        solution_audio: ``(waveform, sample_rate)`` from the audio reward
            manager — a mono float waveform and its integer sample rate.
        ground_truth: Unused, part of the scorer contract.
        extra_info: Manager-injected metadata (unused here).
        data_source: The dataset source (unused, part of the contract).
        device: Inference device for the SQUIM model ("cpu", "cuda:0", ...).
        weights: Per-metric weights over {"stoi", "pesq", "sisdr"}; the
            normalized metrics are averaged with these weights (uniform when
            unset). Unknown keys are rejected.
        **kwargs: Absorbs forwarded config keys the scorer does not use.

    Returns:
        ``{"score": float}`` in [0, 1] plus the raw predictions as
        ``squim_stoi`` / ``squim_pesq`` / ``squim_sisdr``.

    Raises:
        TypeError / ValueError: Malformed waveform, sample rate or weights —
            this single-request entry point raises instead of isolating the
            failure into a results list like the batched executor does.
    """
    waveform = _prepare_waveform(solution_audio)
    if not waveform.any():
        return _silence_floor()
    scorer = _single_shot_scorer(device)
    result = scorer.score_batch([{"solution_audio": solution_audio, "weights": weights}])[0]
    # The executor-managed contract isolates per-request failures into the results
    # list; this direct entry point has one caller, so its failure must raise.
    if isinstance(result, Exception):
        raise result
    return result


@register_scorer("squim")
class SQUIMScorer(RewardScorer):
    """Executor-managed SQUIM scorer over the shared per-sample path.

    Args:
        weights: Default per-metric weights over ``{"stoi", "pesq",
            "sisdr"}`` (uniform when unset); per-request ``weights`` override
            it. ``max_batch_size`` stays ``None`` — the model takes one
            waveform per forward here, since padding clips to a common
            length would change the predictions.
    """

    supports_cpu_offload = True

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        # Validated here (not per use) so a bad default fails at construction,
        # before the executor loads weights or starts the microbatcher.
        self.weights = _validate_weights(weights)

    def load(self, device: Any) -> None:
        target = torch.device(device)
        self.model = _load_model(target)
        self.device = target

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        results: list[dict[str, Any] | Exception] = [None] * len(batch)
        for index, request in enumerate(batch):
            try:
                waveform = _prepare_waveform(request.get("solution_audio"))
                weights = _validate_weights(request.get("weights", self.weights))
                if not waveform.any():
                    results[index] = _silence_floor()
                    continue
                results[index] = _score_prepared(waveform, weights, self.model, self.device)
            except Exception as error:  # noqa: BLE001 — per-request isolation is the contract
                results[index] = error
        return results


async def compute_score_squim_batched(
    data_source: str,
    ground_truth: str | None,
    extra_info: dict,
    reward_model,
    *,
    solution_audio: tuple | list | None = None,
    **kwargs: Any,
) -> dict:
    """Submit one sample to the batched SQUIM scorer hosted by ``reward_model``.

    ``reward_model`` is the native executor of the named model whose
    ``executor.model`` resolves to :class:`SQUIMScorer`; concurrent
    submissions are packed into batches. Configured via
    ``reward_functions.<key>.path`` and ``.name`` plus ``model=squim``; the
    constructor takes ``weights`` through ``executor.kwargs``.
    """
    request = {
        "data_source": data_source,
        "solution_audio": solution_audio,
        "ground_truth": ground_truth,
        "extra_info": extra_info,
    }
    request.update(kwargs)
    return await reward_model.score(request)


# ---- shared per-sample path -------------------------------------------------

_TARGET_SAMPLE_RATE = 16_000
_MIN_WAVEFORM_SAMPLES = 16  # rejects garbage before resampling
_MODEL_MIN_SAMPLES = 64  # the bundle's convolution window


@functools.cache
def _ranges() -> dict[str, tuple[float, float]]:
    """Per-metric (low, high) bounds; the PESQ bounds come from the bundle.

    Resolved lazily — ``torchaudio`` is an optional extra, so importing this
    module must not require it.
    """
    from torchaudio.models.squim.objective import PESQRange

    return {
        "stoi": (0.0, 1.0),
        "pesq": (float(PESQRange[0]), float(PESQRange[1])),
        "sisdr": (-20.0, 30.0),
    }


def _silence_floor() -> dict[str, float]:
    """The floor scores pure silence returns — the model's RMS normalization
    divides by the waveform energy, so silence never reaches it."""
    return {
        "score": 0.0,
        "squim_stoi": _ranges()["stoi"][0],
        "squim_pesq": _ranges()["pesq"][0],
        "squim_sisdr": _ranges()["sisdr"][0],
    }


def _validate_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Validate the per-metric weights; ``None`` means uniform."""
    if weights is None:
        weights = {name: 1.0 for name in _ranges()}
    if set(weights) != set(_ranges()):
        raise ValueError(f"SQUIM weights keys must be exactly {sorted(_ranges())}, got {sorted(weights)}.")
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, int | float) or not math.isfinite(float(weight)):
            raise ValueError(f"SQUIM weight for {name!r} must be a finite number, got {weight!r}.")
        if float(weight) < 0.0:
            raise ValueError(f"SQUIM weight for {name!r} must be non-negative, got {weight!r}.")
    total = sum(float(weight) for weight in weights.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"SQUIM weights must sum to a finite positive value, got {total}.")
    return weights


def _prepare_waveform(solution_audio) -> torch.Tensor:
    """Validate, resample to 16 kHz, and length-check one waveform.

    The model's convolutions use a 64-sample window, so shorter inputs
    (which resampling can also produce) fail deep inside the bundle.
    """
    if not isinstance(solution_audio, tuple | list) or len(solution_audio) != 2:
        raise TypeError("SQUIM scorer expects solution_audio=(waveform, sample_rate).")
    waveform, sample_rate = solution_audio
    tensor = torch.as_tensor(waveform).detach().float().cpu()
    while tensor.ndim > 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 1:
        raise ValueError(
            f"SQUIM scorer expects a mono waveform with shape (T,) or leading singleton dimensions, "
            f"got {tuple(tensor.shape)}."
        )
    if tensor.numel() < _MIN_WAVEFORM_SAMPLES:
        raise ValueError(f"SQUIM scorer received too short a waveform ({tensor.numel()} samples).")
    if not torch.isfinite(tensor).all():
        raise ValueError("SQUIM scorer received a waveform containing NaN or infinity.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, numbers.Real):
        raise TypeError(f"SQUIM scorer sample rate must be an integer, got {sample_rate!r}.")
    if int(sample_rate) != sample_rate or int(sample_rate) <= 0:
        raise TypeError(f"SQUIM scorer sample rate must be a positive integer, got {sample_rate!r}.")
    if int(sample_rate) != _TARGET_SAMPLE_RATE:
        import torchaudio.functional  # the omni extra; deferred so plain imports stay lean

        tensor = torchaudio.functional.resample(tensor, int(sample_rate), _TARGET_SAMPLE_RATE)
    if tensor.numel() < _MODEL_MIN_SAMPLES:
        raise ValueError(f"SQUIM scorer received too short a waveform ({tensor.numel()} samples at 16 kHz).")
    return tensor


def _load_model(device):
    """Load the SQUIM objective bundle onto ``device`` (downloads on first use)."""
    from torchaudio.pipelines import SQUIM_OBJECTIVE

    return SQUIM_OBJECTIVE.get_model().to(device=device).eval()


def _score_prepared(waveform: torch.Tensor, weights: dict[str, float], model, device) -> dict[str, float]:
    """Score one prepared 16 kHz mono waveform under a loaded model."""
    with torch.inference_mode():
        stoi, pesq, sisdr = model(waveform.unsqueeze(0).to(device))
    values = {
        "stoi": float(stoi.reshape(-1)[0]),
        "pesq": float(pesq.reshape(-1)[0]),
        "sisdr": float(sisdr.reshape(-1)[0]),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"SQUIM produced non-finite predictions: {values}.")
    score = 0.0
    for name, value in values.items():
        low, high = _ranges()[name]
        normalized = min(max((value - low) / (high - low), 0.0), 1.0)
        score += normalized * float(weights[name])
    return {
        "score": score / sum(float(weight) for weight in weights.values()),
        "squim_stoi": values["stoi"],
        "squim_pesq": values["pesq"],
        "squim_sisdr": values["sisdr"],
    }


@functools.cache
def _single_shot_scorer(device: str) -> SQUIMScorer:
    """One cached model per device for the single-shot path (the class path
    owns its own lifecycle through the executor)."""
    scorer = SQUIMScorer()
    scorer.load(device)
    return scorer
