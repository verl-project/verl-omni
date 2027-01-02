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
"""Continuous output projections adapted from NVlabs/AnyFlow (AnyFlow2.0, 4574824f).

MAGI-2 integrates in descending noise time and shares the base weight across all hats.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["RAW_GRID", "SHIFTS", "ReadoutSpec", "Magi2Readout", "basis_coefficients"]

RAW_GRID = (1.0, 0.75, 0.5, 0.25, 0.0)
SHIFTS = (7.0, 3.0)


def basis_coefficients(queries: Tensor, shift: float, num_basis: int) -> Tensor:
    """Average triangular hats in shifted time for raw (start, end) pairs. Returns FP64 [Q, K]."""
    if not math.isfinite(shift) or shift < 1 or num_basis < 1:
        raise ValueError("Expected a finite shift >= 1 and at least one basis.")
    if queries.ndim != 2 or queries.size(1) != 2 or not queries.size(0):
        raise ValueError("Expected nonempty raw queries with shape [Q, 2].")
    start, end = queries.double().split(1, dim=1)
    if not ((0 <= end) & (end <= start) & (start <= 1)).all():
        raise ValueError("Raw time must descend within [0, 1].")
    if num_basis == 1:
        return torch.ones_like(start)

    # On each raw-time cell both active hats are linear, so only mass and centroid are needed.
    knots = torch.arange(num_basis, device=queries.device, dtype=torch.float64) / (num_basis - 1)
    left = torch.maximum(end, knots[:-1])
    width = (torch.minimum(start, knots[1:]) - left).clamp_min(0)
    z = 1 + (shift - 1) * left
    p = (shift - 1) * width / z
    mass = shift * width / (z * (z + (shift - 1) * width))

    # Mean fractional position under (1 + p*x)^-2; the series includes the unshifted limit.
    small = p < 1e-3
    fraction = torch.where(
        small,
        0.5 - p / 6 + p.square() / 12 - p.pow(3) / 20,
        ((1 + p) * p.log1p() - p) / p.square().masked_fill(small, 1),
    )
    right = (((left - knots[:-1]) + width * fraction) * (num_basis - 1)).clamp(0, 1)
    weights = F.pad(mass * (1 - right), (0, 1)) + F.pad(mass * right, (1, 0))
    point = (1 - (start - knots).abs() * (num_basis - 1)).clamp_min(0)
    weights = torch.where(start == end, point, weights)
    # Basis zero is at noise (u=1), not at the left edge of the raw-time grid.
    return (weights / weights.sum(dim=1, keepdim=True)).flip(1)


@dataclass(frozen=True)
class ReadoutSpec:
    """Shared dimensions and scaling for the video and audio curvature factors."""

    width: int
    rank: int = 32
    alpha: float = 64.0
    num_basis: int = 128

    def __post_init__(self) -> None:
        if min(self.width, self.rank, self.num_basis) < 1 or not math.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Readout dimensions and alpha must be positive and finite.")


class Magi2Readout(nn.Module):
    """One modality's FP32 factors. The caller owns the frozen, bias-free native projection."""

    def __init__(self, spec: ReadoutSpec, channels: int) -> None:
        super().__init__()
        if channels not in (48, 64):
            raise ValueError("Expected 48 video or 64 audio channels.")
        self.spec = spec
        self.shift = SHIFTS[0] if channels == 48 else SHIFTS[1]
        self.a = nn.Parameter(torch.empty(spec.rank, spec.width, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(spec.num_basis, channels, spec.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def mixed_b(self, queries: Tensor) -> Tensor:
        """Contract the K basis rows before projecting tokens; returns scaled FP32 [Q, C, rank]."""
        coeff = basis_coefficients(queries, self.shift, self.spec.num_basis).to(self.b)
        return torch.einsum("qk,kcr->qcr", coeff, self.b) * (self.spec.alpha / self.spec.rank)

    def forward(self, hidden: Tensor, weight: Tensor, queries: Tensor | None = None, *, enabled: bool = True) -> Tensor:
        """Project normalized [N, H] rows to FP32 [N, C], or [Q, N, C] for explicit queries."""
        if weight.shape != (self.b.size(1), self.spec.width) or weight.dtype != torch.float32:
            raise ValueError("Expected the unfused FP32 [channels, width] base projection.")
        with torch.autocast(hidden.device.type, enabled=False):
            hidden = hidden.float()
            base = F.linear(hidden, weight.detach())
            if queries is None:
                return base
            if not enabled:
                return base.expand(len(queries), -1, -1)
            return base + F.linear(hidden, self.a) @ self.mixed_b(queries).transpose(1, 2)
