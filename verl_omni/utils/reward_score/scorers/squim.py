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

Scores a generated waveform with torchaudio's SQUIM objective predictor
("Rethinking Audio Quality Assessment for Text-to-Speech", Dey et al.,
IEEE Signal Processing Letters 2024): a wav2vec2-based model that predicts
three no-reference quality impairments — STOI, PESQ and SI-SDR — from the
audio alone. Each metric is mapped into [0, 1] over its standard range
(the PESQ range follows the bundle's wideband P.862.2 bounds) and the
score is the weighted mean (uniform by default). Silent audio returns the
floors (score 0.0) without loading any weights.

One file, two entry points: the class-based scorer registered as
``squim`` (executor-managed batching, device placement, lifecycle —
configure through the named-reward contract) and the single-shot
``compute_score`` convenience for direct ``AudioRewardManager`` wiring.
The model is a torchaudio bundle (28 MB) downloaded on first use into
the torch cache; set ``TORCH_HOME`` on air-gapped clusters to pin the
cache directory. ``torchaudio`` is an optional extra, so every import
stays deferred to first use.
"""

from __future__ import annotations

import math
import numbers
import threading
from typing import Any

import torch

from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer

__all__ = ["SQUIMScorer", "compute_score", "compute_score_squim_batched"]


_TARGET_SAMPLE_RATE = 16_000
_MIN_WAVEFORM_SAMPLES = 16  # rejects garbage before resampling
_MODEL_MIN_SAMPLES = 64  # the bundle's convolution window

_STOI_RANGE = (0.0, 1.0)
_SISDR_RANGE_DB = (-20.0, 30.0)
_PESQ_RANGE: tuple[float, float] | None = None


def _pesq_range() -> tuple[float, float]:
    """SQUIM predicts wideband PESQ (ITU-T P.862.2), whose range differs from
    the narrowband [-0.5, 4.5]; read it from the bundle instead of hardcoding
    it. Resolved lazily — ``torchaudio`` is an optional extra, so importing
    this module must not require it."""
    global _PESQ_RANGE
    if _PESQ_RANGE is None:
        from torchaudio.models.squim.objective import PESQRange

        _PESQ_RANGE = (float(PESQRange[0]), float(PESQRange[1]))
    return _PESQ_RANGE


def _metric_ranges() -> dict[str, tuple[float, float]]:
    return {
        "stoi": _STOI_RANGE,
        "pesq": _pesq_range(),
        "sisdr": _SISDR_RANGE_DB,
    }


def _silence_floor() -> dict[str, float]:
    """The floor scores pure silence returns — the model's RMS normalization
    divides by the waveform energy, so silence never reaches it."""
    return {
        "score": 0.0,
        "squim_stoi": _STOI_RANGE[0],
        "squim_pesq": _pesq_range()[0],
        "squim_sisdr": _SISDR_RANGE_DB[0],
    }


_MODEL_CACHE: dict[str, tuple] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _load_model(device: str):
    from torchaudio.pipelines import SQUIM_OBJECTIVE

    model = SQUIM_OBJECTIVE.get_model()
    model = model.to(device=device).eval()
    return model, SQUIM_OBJECTIVE


def _cached_model(device: str):
    key = str(device)
    with _MODEL_CACHE_LOCK:
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = _load_model(device)
        return _MODEL_CACHE[key]


def _normalize_metric(name: str, value: float) -> float:
    low, high = _metric_ranges()[name]
    return min(max((value - low) / (high - low), 0.0), 1.0)


def _extract_waveform(solution_audio) -> tuple[torch.Tensor, int]:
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
    if int(sample_rate) != sample_rate:
        raise TypeError(f"SQUIM scorer sample rate must be an integer, got {sample_rate!r}.")
    if int(sample_rate) <= 0:
        raise ValueError(f"SQUIM scorer sample rate must be positive, got {sample_rate!r}.")
    return tensor, int(sample_rate)


def _validate_weights(weights: dict[str, float] | None) -> dict[str, float]:
    """Validate the per-metric weights; ``None`` means uniform."""
    if weights is None:
        weights = {name: 1.0 for name in _metric_ranges()}
    if set(weights) != set(_metric_ranges()):
        raise ValueError(f"SQUIM weights keys must be exactly {sorted(_metric_ranges())}, got {sorted(weights)}.")
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, int | float) or not math.isfinite(float(weight)):
            raise ValueError(f"SQUIM weight for {name!r} must be a finite number, got {weight!r}.")
        if float(weight) < 0.0:
            raise ValueError(f"SQUIM weight for {name!r} must be non-negative, got {weight!r}.")
    total = sum(float(weight) for weight in weights.values())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"SQUIM weights must sum to a finite positive value, got {total}.")
    return weights


def _score_prepared(waveform: torch.Tensor, weights: dict[str, float], model, device) -> dict[str, float]:
    """Score one prepared 16 kHz mono waveform under a loaded SQUIM model.

    Shared by the free :func:`compute_score` and the stateful
    ``SQUIMScorer``: the silence floor, the forward, and the
    normalization/weighting live here so both callers score identically.
    The caller owns model access serialization.
    """
    if not waveform.any():
        return _silence_floor()

    with torch.inference_mode():
        stoi, pesq, sisdr = model(waveform.unsqueeze(0).to(device))
    values = {
        "stoi": float(stoi.reshape(-1)[0]),
        "pesq": float(pesq.reshape(-1)[0]),
        "sisdr": float(sisdr.reshape(-1)[0]),
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError(f"SQUIM produced non-finite predictions: {values}.")
    total = sum(float(weight) for weight in weights.values())
    score = sum(_normalize_metric(name, value) * float(weights[name]) for name, value in values.items()) / total
    return {
        "score": score,
        "squim_stoi": values["stoi"],
        "squim_pesq": values["pesq"],
        "squim_sisdr": values["sisdr"],
    }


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
    """
    del ground_truth, extra_info, data_source, kwargs
    weights = _validate_weights(weights)

    waveform, sample_rate = _extract_waveform(solution_audio)
    if sample_rate != _TARGET_SAMPLE_RATE:
        import torchaudio.functional  # the omni extra; deferred so plain imports stay lean

        waveform = torchaudio.functional.resample(waveform, sample_rate, _TARGET_SAMPLE_RATE)
    # The model's convolutions use a 64-sample window; shorter inputs (which
    # resampling can also produce) fail deep inside the bundle.
    if waveform.numel() < _MODEL_MIN_SAMPLES:
        raise ValueError(f"SQUIM scorer received too short a waveform ({waveform.numel()} samples at 16 kHz).")
    # Silence scores the floors without loading any weights.
    if not waveform.any():
        return _silence_floor()

    model, _ = _cached_model(device)
    with _MODEL_CACHE_LOCK:
        return _score_prepared(waveform, weights, model, device)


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
        model, _ = _load_model(target)
        self.model = model
        self.device = target

    def score_batch(self, batch: list[dict[str, Any]]) -> list[dict[str, Any] | Exception]:
        results: list[dict[str, Any] | Exception] = [None] * len(batch)
        for index, request in enumerate(batch):
            try:
                weights = _validate_weights(request.get("weights", self.weights))
                waveform, sample_rate = _extract_waveform(request.get("solution_audio"))
                if sample_rate != _TARGET_SAMPLE_RATE:
                    import torchaudio.functional  # the omni extra; deferred so plain imports stay lean

                    waveform = torchaudio.functional.resample(waveform, sample_rate, _TARGET_SAMPLE_RATE)
                if waveform.numel() < _MODEL_MIN_SAMPLES:
                    raise ValueError(
                        f"SQUIM scorer received too short a waveform ({waveform.numel()} samples at 16 kHz)."
                    )
                results[index] = _score_prepared(waveform, weights, self.model, self.device)
            except Exception as error:  # noqa: BLE001 — per-request isolation is the contract
                results[index] = error
        return results


async def compute_score_squim_batched(
    data_source: str,
    ground_truth: str | None,
    extra_info: dict,
    reward_model: Any,
    *,
    solution_audio: tuple | list | None = None,
    batch: Any | None = None,
    **kwargs: Any,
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
