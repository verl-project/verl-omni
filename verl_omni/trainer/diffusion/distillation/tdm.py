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
"""Pure tensor math for Trajectory Distribution Matching (TDM).

These functions own no model or runtime. They implement the paper-faithful
flow-matching conversion and the student/fake-score objectives used by the
TDM loss.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from .utils import expand_loss_mask, velocity_to_x0

__all__ = [
    "build_flow_timestep_grid",
    "sample_interval",
    "tdm_microbatch_seed",
    "flow_score",
    "flow_renoise",
    "flow_next_boundary",
    "flow_bridge_state",
    "fake_score_weight",
    "flow_score_difference",
    "flow_revised_x0",
    "tdm_surrogate_loss",
    "tdm_fake_score_loss",
    "effective_huber_c",
]


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _per_sample_like(value: Tensor, reference: Tensor) -> Tensor:
    if value.ndim > 1 and value.shape[1:] == (1,) * (value.ndim - 1):
        value = value.reshape(value.shape[0])
    if value.ndim == 1:
        if value.shape[0] != reference.shape[0]:
            raise ValueError(f"per-sample batch size {value.shape[0]} does not match {reference.shape[0]}.")
        return value.reshape(value.shape[0], *([1] * (reference.ndim - 1)))
    if value.shape != reference.shape[: value.ndim]:
        try:
            return torch.broadcast_to(value, reference.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"per-sample shape {tuple(value.shape)} is not broadcastable to {tuple(reference.shape)}."
            ) from exc
    return value


def _per_sample_weight(weight: Tensor, batch_size: int) -> Tensor:
    """Normalize a scalar or per-sample weight to one value per sample."""
    weight = weight.float().reshape(-1)
    if weight.numel() == 1:
        weight = weight.expand(batch_size)
    if weight.shape[0] != batch_size:
        raise ValueError("weight must have one value per sample.")
    return weight


def build_flow_timestep_grid(num_train_timesteps: int, sampling_steps: int) -> Tensor:
    """Return the descending ``K + 1`` flow timestep grid."""
    _check_positive_int("num_train_timesteps", num_train_timesteps)
    _check_positive_int("sampling_steps", sampling_steps)
    if num_train_timesteps <= 1:
        raise ValueError("num_train_timesteps must be greater than 1.")
    grid = torch.linspace(num_train_timesteps - 1, 0, sampling_steps + 1)
    grid = grid.floor().long()
    if torch.any(grid[1:] >= grid[:-1]):
        raise ValueError("sampling_steps is too large for the timestep grid.")
    return grid


def sample_interval(
    grid: Tensor,
    batch_size: int,
    generator: Optional[torch.Generator] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample one non-overlapping interval and timestep per batch item.

    The returned timestep satisfies ``low <= tau < high``. Intervals are
    ``[grid[i + 1], grid[i])`` and therefore never overlap.
    """
    if grid.ndim != 1 or grid.numel() < 2:
        raise ValueError("grid must be a one-dimensional tensor with at least two points.")
    if torch.any(grid[1:] >= grid[:-1]):
        raise ValueError("grid must be strictly descending.")
    _check_positive_int("batch_size", batch_size)
    steps = grid.numel() - 1
    index = torch.randint(steps, (batch_size,), generator=generator, device=grid.device)
    low = grid[index + 1]
    high = grid[index]
    span = high - low
    fraction = torch.rand(batch_size, generator=generator, device=grid.device)
    tau = low + torch.floor(fraction * span).long()
    return index, tau, low, high


def tdm_microbatch_seed(base_seed: int, rank: int, update_index: int, micro_index: int) -> int:
    """Return a distinct 63-bit generator seed for one (update, rank, microbatch)."""
    value = (
        (int(base_seed) + 1) * 0x9E3779B1
        + (int(rank) + 1) * 0x85EBCA77
        + (int(update_index) + 1) * 0xC2B2AE3D
        + int(micro_index)
    )
    return value & ((1 << 63) - 1)


def flow_score(
    x_tau: Tensor,
    velocity: Tensor,
    sigma: Tensor,
    normalization_epsilon: float = 1e-6,
) -> Tensor:
    """Convert flow velocity ``epsilon - x0`` to the score at ``x_tau``."""
    if x_tau.shape != velocity.shape:
        raise ValueError("x_tau and velocity must have identical shapes.")
    if normalization_epsilon <= 0 or not math.isfinite(normalization_epsilon):
        raise ValueError("normalization_epsilon must be finite and positive.")
    sigma = _per_sample_like(sigma, x_tau).float().clamp_min(normalization_epsilon)
    x_tau = x_tau.float()
    velocity = velocity.float()
    x0 = velocity_to_x0(x_tau, velocity, sigma)
    return ((1 - sigma) * x0 - x_tau) / sigma.square()


def flow_score_difference(
    fake_x0: Tensor,
    teacher_x0: Tensor,
    sigma: Tensor,
    normalization_epsilon: float = 1e-6,
) -> Tensor:
    """Return ``s_fake - s_teacher`` from two clean predictions."""
    if fake_x0.shape != teacher_x0.shape:
        raise ValueError("fake_x0 and teacher_x0 must have identical shapes.")
    if normalization_epsilon <= 0 or not math.isfinite(normalization_epsilon):
        raise ValueError("normalization_epsilon must be finite and positive.")
    sigma = _per_sample_like(sigma, fake_x0).float().clamp_min(normalization_epsilon)
    return (1 - sigma) * (fake_x0.float() - teacher_x0.float()) / sigma.square()


def flow_renoise(anchor_x0: Tensor, sigma_tau: Tensor, noise: Tensor) -> Tensor:
    """Return ``(1 - sigma) * x0 + sigma * noise`` with per-sample ``sigma``."""
    if anchor_x0.shape != noise.shape:
        raise ValueError("anchor_x0 and noise must have identical shapes.")
    if isinstance(sigma_tau, bool) or not isinstance(sigma_tau, int | float | Tensor):
        raise ValueError(f"sigma_tau must be a float or tensor, got {type(sigma_tau).__name__}.")
    if isinstance(sigma_tau, int | float):
        if not math.isfinite(sigma_tau) or not 0 <= sigma_tau <= 1:
            raise ValueError(f"sigma_tau must be in [0, 1], got {sigma_tau!r}.")
        return (1 - sigma_tau) * anchor_x0.float() + sigma_tau * noise.float()
    sigma = _per_sample_like(sigma_tau, anchor_x0).float()
    return (1 - sigma) * anchor_x0.float() + sigma * noise.float()


def flow_next_boundary(
    x_boundary: Tensor,
    velocity: Tensor,
    sigma_boundary: Tensor,
    sigma_next: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(x0_hat, eps_hat, x_next)`` for the reference next ODE boundary.

    ``x_next`` re-noises the clean prediction with the *predicted* noise at the
    interval's lower boundary, before the forward bridge to ``sigma_tau``.
    """
    if x_boundary.shape != velocity.shape:
        raise ValueError("x_boundary and velocity must have identical shapes.")
    sigma_boundary = _per_sample_like(sigma_boundary, x_boundary).float()
    sigma_next = _per_sample_like(sigma_next, x_boundary).float()
    x0_hat = velocity_to_x0(x_boundary, velocity, sigma_boundary)
    eps_hat = velocity.float() + x0_hat
    x_next = (1 - sigma_next) * x0_hat + sigma_next * eps_hat
    return x0_hat, eps_hat, x_next


def flow_bridge_state(
    x_next: Tensor,
    eps_hat: Tensor,
    sigma_next: Tensor,
    sigma_tau: Tensor,
    noise: Tensor,
    sigma_floor: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Advance ``x_next`` to ``sigma_tau`` with the reference forward transition.

    Returns ``(x_tau, mixed_noise)``. ``mixed_noise`` is the effective noise of
    the bridge, used by the demo's importance weight.
    """
    if x_next.shape != eps_hat.shape or x_next.shape != noise.shape:
        raise ValueError("x_next, eps_hat and noise must have identical shapes.")
    sigma_next = _per_sample_like(sigma_next, x_next).float()
    sigma_tau = _per_sample_like(sigma_tau, x_next).float().clamp_min(sigma_floor)
    alpha_next = (1 - sigma_next).clamp_min(sigma_floor)
    coef = (1 - sigma_tau) / alpha_next
    beta = (sigma_tau.square() - (coef * sigma_next).square()).clamp_min(0).sqrt()
    x_tau = coef * x_next.float() + beta * noise.float()
    mixed_noise = (coef * sigma_next * eps_hat.float() + beta * noise.float()) / sigma_tau
    return x_tau, mixed_noise


def fake_score_weight(
    mixed_noise: Tensor,
    noise: Tensor,
    sigma_tau: Tensor,
    snr_cap: float = 5.0,
    sigma_floor: float = 1e-3,
) -> Tensor:
    """Return the demo's per-sample ``min(SNR, cap) * importance`` fake-score weight."""
    if mixed_noise.shape != noise.shape:
        raise ValueError("mixed_noise and noise must have identical shapes.")
    if snr_cap <= 0 or not math.isfinite(snr_cap):
        raise ValueError("snr_cap must be finite and positive.")
    sigma = _per_sample_like(sigma_tau, mixed_noise).float().clamp_min(sigma_floor)
    snr = ((1 - sigma) / sigma).square().clamp_max(snr_cap).reshape(-1)
    scaled_mixed = -0.5 * mixed_noise.float().flatten(1).square().mean(dim=1)
    scaled_noise = -0.5 * noise.float().flatten(1).square().mean(dim=1)
    return snr * (scaled_mixed - scaled_noise).exp()


def flow_revised_x0(
    student_x0: Tensor,
    teacher_x0: Tensor,
    fake_x0: Tensor,
    sigma: Tensor,
    score_weight: float | Tensor,
    normalization_epsilon: float = 1e-6,
) -> Tensor:
    """Build the detached Pseudo-Huber target ``x_ti + lambda * (s_teacher - s_fake)``."""
    if student_x0.shape != teacher_x0.shape or student_x0.shape != fake_x0.shape:
        raise ValueError("student_x0, teacher_x0 and fake_x0 must have identical shapes.")
    if isinstance(score_weight, Tensor):
        weight = _per_sample_like(score_weight, student_x0).float()
        if not torch.isfinite(weight).all() or torch.any(weight < 0):
            raise ValueError("score_weight must be finite and non-negative.")
    else:
        if isinstance(score_weight, bool) or not isinstance(score_weight, int | float):
            raise ValueError(f"score_weight must be a float or tensor, got {type(score_weight).__name__}.")
        if not math.isfinite(score_weight) or score_weight < 0:
            raise ValueError("score_weight must be finite and non-negative.")
        weight = score_weight
    delta = weight * flow_score_difference(
        fake_x0,
        teacher_x0,
        sigma,
        normalization_epsilon=normalization_epsilon,
    )
    return (student_x0.detach() - delta).detach()


def tdm_surrogate_loss(
    student_x0: Tensor,
    revised_x0: Tensor,
    huber_c: float,
    mask: Optional[Tensor] = None,
) -> tuple[Tensor, int]:
    """Norm-form Pseudo-Huber loss against a stopped revised target."""
    if student_x0.shape != revised_x0.shape:
        raise ValueError("student_x0 and revised_x0 must have identical shapes.")
    if not math.isfinite(huber_c) or huber_c <= 0:
        raise ValueError("huber_c must be finite and greater than zero.")
    delta = student_x0.float() - revised_x0.detach().float()
    if mask is None:
        squared_norm = delta.square().flatten(1).sum(dim=1)
        per_sample = torch.sqrt(squared_norm + huber_c**2) - huber_c
        if per_sample.numel() == 0:
            raise ValueError("TDM loss requires a nonempty tensor.")
        return per_sample.mean(), delta.numel()
    flat_mask = expand_loss_mask(mask, delta).flatten(1)
    active = int(flat_mask.sum().item())
    if active == 0:
        raise ValueError("all-masked TDM loss is an error, not zero.")
    squared_norm = (delta.flatten(1) * flat_mask).square().sum(dim=1)
    per_sample = torch.sqrt(squared_norm + huber_c**2) - huber_c
    valid = flat_mask.any(dim=1)
    return per_sample[valid].mean(), active


def tdm_fake_score_loss(
    prediction: Tensor,
    target: Tensor,
    weight: Optional[Tensor] = None,
    mask: Optional[Tensor] = None,
    normalize_weight: bool = True,
) -> tuple[Tensor, int]:
    """Weighted clean-prediction MSE for the TDM fake score.

    ``normalize_weight=True`` returns the weight-normalized mean; the demo
    variant uses ``False`` to match its ``mean(mse * snr * importance)``.
    """
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes.")
    residual = prediction.float() - target.detach().float()
    if mask is not None:
        flat_mask = expand_loss_mask(mask, residual).flatten(1)
        active = int(flat_mask.sum().item())
        if active == 0:
            raise ValueError("all-masked TDM fake-score loss is an error, not zero.")
        active_per_sample = flat_mask.sum(dim=1)
        valid = active_per_sample > 0
        per_sample = (residual.flatten(1) * flat_mask).square().sum(dim=1) / active_per_sample.clamp_min(1)
        per_sample = per_sample[valid]
        if weight is None:
            return per_sample.mean(), active
        weight = _per_sample_weight(weight, prediction.shape[0])[valid]
        if weight.numel() == 0 or not torch.isfinite(weight).all() or torch.any(weight < 0) or weight.sum() <= 0:
            raise ValueError("weight must be finite, non-negative, and have a positive sum.")
        weighted = per_sample * weight
        return (weighted.sum() / weight.sum() if normalize_weight else weighted.mean()), active
    per_sample = residual.flatten(1).square().mean(dim=1)
    if weight is None:
        return per_sample.mean(), prediction.numel()
    weight = _per_sample_weight(weight, prediction.shape[0])
    if not torch.isfinite(weight).all() or torch.any(weight < 0) or weight.sum() <= 0:
        raise ValueError("weight must be finite, non-negative, and have a positive sum.")
    weighted = per_sample * weight
    return (weighted.sum() / weight.sum() if normalize_weight else weighted.mean()), prediction.numel()


def effective_huber_c(latent_dim: int) -> Tensor:
    """Return the paper's dimension-scaled Pseudo-Huber constant."""
    _check_positive_int("latent_dim", latent_dim)
    return torch.tensor(0.00054 * math.sqrt(latent_dim), dtype=torch.float32)
