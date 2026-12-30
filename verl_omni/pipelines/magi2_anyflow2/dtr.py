# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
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
"""Single-interval DTR adapted from NVlabs/AnyFlow (AnyFlow2.0, 4574824f) to v = noise - clean."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from verl_omni.trainer.diffusion.distillation.utils import (
    dmd_surrogate_loss,
    fake_score_loss,
    ode_euler_step,
    timestep_shift,
    velocity_to_x0,
)

from .readout import RAW_GRID, SHIFTS

Pair = tuple[Tensor, Tensor]
Predict = Callable[[Pair, Pair, Tensor | None], Pair]


def _finite(*values: Tensor) -> None:
    if not torch.stack([torch.isfinite(value).all() for value in values]).all():
        raise FloatingPointError("Nonfinite MAGI-2 trajectory, score or loss.")


def velocity_to_score(noisy: Tensor, sigma: Tensor, velocity: Tensor) -> Tensor:
    """Convert native velocity to the FP32 marginal score at a scalar noise level."""
    return -(noisy.float() + (1 - sigma.float()) * velocity.float()) / sigma.float().clamp_min(1e-6)


@dataclass(frozen=True)
class DTRInterval:
    """One trajectory's video/audio [N, 48/64] rows, Boolean [N] masks and raw query.

    Predictors take (rows, shifted scalar times, raw [Q, 2] queries) and return
    [Q, N, C] velocities per modality, or [N, C] for the teacher (queries=None).
    Conditions and model selection belong to the caller.
    """

    rows: Pair
    valid: Pair
    step: int
    q: float

    def __post_init__(self) -> None:
        if not 0 <= self.step < len(RAW_GRID) - 1:
            raise ValueError("Expected a four-step interval index in [0, 3].")
        if not RAW_GRID[self.step + 1] < self.q < RAW_GRID[self.step]:
            raise ValueError("q must be strictly inside the raw interval.")
        for rows, valid, channels in zip(self.rows, self.valid, (48, 64), strict=True):
            if rows.ndim != 2 or rows.shape[1] != channels:
                raise ValueError(f"Expected [N, {channels}] latent rows without channel padding.")
            if valid.dtype != torch.bool or valid.shape != rows.shape[:1] or not valid.any():
                raise ValueError("Each modality needs a nonempty Boolean row mask.")

    def _times(self, raw: float) -> Pair:
        start, end = RAW_GRID[self.step : self.step + 2]
        times = []
        for rows, shift in zip(self.rows, SHIFTS, strict=True):
            grid = rows.new_tensor([start, raw, end], dtype=torch.float32)
            t, sigma, r = timestep_shift(grid, 1, shift).unbind()
            if end < raw < start:
                sigma = sigma.clamp(torch.nextafter(r, t), torch.nextafter(t, r))
            times.append(sigma)
        return times[0], times[1]

    def _masked(self, values: Pair, queries: int | None = None) -> Pair:
        output = []
        for value, rows, mask in zip(values, self.rows, self.valid, strict=True):
            expected = rows.shape if queries is None else (queries, *rows.shape)
            if value.shape != expected:
                raise ValueError(f"Expected velocity or latent shape {expected}, got {value.shape}.")
            output.append(value.float().masked_fill(~mask[:, None], 0))
        _finite(*output)
        return output[0], output[1]

    def _curve(self, student: Predict, teacher: Predict | None) -> tuple[Tensor, Pair, Pair]:
        start, end = RAW_GRID[self.step : self.step + 2]
        mirror = min(max(start + end - self.q, math.nextafter(end, start)), math.nextafter(start, end))
        queries = [(start, end), (start, self.q)]
        if teacher is not None:
            queries.extend([(self.q, self.q), (start, mirror), (mirror, mirror)])
        rows = self._masked(tuple(x.detach() for x in self.rows))
        times = self._times(start)
        velocities = self._masked(student(rows, times, torch.tensor(queries, dtype=torch.float64)), len(queries))

        def advance(index: int, target: Pair) -> Pair:
            return tuple(
                ode_euler_step(x, v[index], t, s) for x, v, t, s in zip(rows, velocities, times, target, strict=True)
            )

        with torch.no_grad():
            carry = advance(0, self._times(end))
        sigma_q = self._times(self.q)
        primary = advance(1, sigma_q)
        # Extrapolate with the interval mean, not the instantaneous regression prediction.
        clean = tuple(velocity_to_x0(x, v[1], s) for x, v, s in zip(primary, velocities, sigma_q, strict=True))
        _finite(*carry, *clean)
        regression = rows[0].new_zeros(())
        if teacher is not None:
            with torch.no_grad():
                sigma_mirror = self._times(mirror)
                targets = (
                    self._masked(teacher(tuple(x.detach() for x in primary), sigma_q, None)),
                    self._masked(teacher(advance(3, sigma_mirror), sigma_mirror, None)),
                )
            for index, target in zip((2, 4), targets, strict=True):
                for v, ref, mask in zip(velocities, target, self.valid, strict=True):
                    regression = regression + 0.5 * (v[index] - ref.detach())[mask].square().mean()
        return regression, clean, carry

    @torch.no_grad()
    def _renoise(self, clean: Pair, tau: float, noise: Pair) -> tuple[Pair, Pair, Pair, Tensor]:
        start, end = RAW_GRID[self.step : self.step + 2]
        if not end < tau < start:
            raise ValueError("tau must be strictly inside the raw interval.")
        times = self._times(tau)
        noise = self._masked(noise)
        noisy = tuple(
            (1 - s) * x + s.square().clamp_min(1e-8).sqrt() * eps for x, s, eps in zip(clean, times, noise, strict=True)
        )
        _finite(*noisy)
        return noisy, times, noise, torch.tensor([[start, self.q]], dtype=torch.float64)

    def student_loss(
        self,
        student: Predict,
        teacher: Predict,
        fake: Predict,
        *,
        iteration: int,
        tau: float | None = None,
        noise: Pair | None = None,
    ) -> tuple[Tensor, Pair]:
        """Return the student objective and detached carry. Supply independent tau and noise after warm-up."""
        if iteration < 0:
            raise ValueError("Expected a zero-based iteration.")
        loss, clean, carry = self._curve(student, teacher)
        if iteration >= 200:
            if tau is None or noise is None:
                raise ValueError("Distribution matching requires tau and noise.")
            noisy, times, eps, query = self._renoise(clean, tau, noise)
            with torch.no_grad():
                real = self._masked(teacher(noisy, times, None))
                estimated = self._masked(fake(noisy, times, query), 1)
            for x, y, s, e, ref, pred, mask in zip(clean, noisy, times, eps, real, estimated, self.valid, strict=True):
                with torch.no_grad():
                    teacher_score = velocity_to_score(y, s, ref)
                    fake_score = velocity_to_score(y, s, pred[0])
                    conditional = -e / s.square().clamp_min(1e-8).sqrt()
                    normalizer = (conditional - teacher_score)[mask].abs().mean().clamp_min(1e-6)
                    gradient = (fake_score - teacher_score) / normalizer
                    _finite(gradient, normalizer)
                surrogate, _ = dmd_surrogate_loss(x, gradient, mask)
                loss = loss + 2 * surrogate
        _finite(loss)
        return loss, carry

    def fake_loss(self, student: Predict, fake: Predict, *, tau: float, noise: Pair) -> tuple[Tensor, Pair]:
        """Train only the fake predictor on a fresh interval from the updated student. Return loss and carry."""
        with torch.no_grad():
            _, clean, carry = self._curve(student, None)
            noisy, times, eps, query = self._renoise(clean, tau, noise)
        predicted = self._masked(fake(noisy, times, query), 1)
        loss = sum(
            fake_score_loss(v[0], e, x, mask)[0]
            for v, e, x, mask in zip(predicted, eps, clean, self.valid, strict=True)
        )
        _finite(loss)
        return loss, carry
