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
"""Projected distribution matching in endpoint space (Wang et al., arXiv:2609.35768, Eq. 4)."""

import torch
from torch import Tensor


@torch.no_grad()
def projected_update(
    student: Tensor, teacher: Tensor, critic: Tensor, *, eps: float, normalizer_floor: float
) -> Tensor:
    """Project out the student-critic residual independently for each sample of one modality."""
    if student.shape != teacher.shape or student.shape != critic.shape or student.ndim < 2 or not student.numel():
        raise ValueError("PDMD expects three identical nonempty (batch, ...) endpoint shapes.")
    real = student.float() - teacher.float()
    residual = student.float() - critic.float()
    direction = real - residual
    dims = tuple(range(1, student.ndim))
    dot = (direction * residual).sum(dims, keepdim=True)
    norm_sq = residual.square().sum(dims, keepdim=True)
    projected = direction - residual * (dot / (norm_sq + eps))
    return projected / real.abs().mean(dims, keepdim=True).clamp_min(normalizer_floor)


def pdmd_loss(
    prediction: Tensor, target: Tensor, *, critic: Tensor | None, eps: float, normalizer_floor: float, loss_clamp: float
) -> tuple[Tensor, Tensor]:
    """Return the fake velocity or projected student loss and the fraction of samples capped."""
    if prediction.shape != target.shape:
        raise ValueError("PDMD prediction and target shapes differ.")
    prediction = prediction.float()
    if critic is not None:
        update = projected_update(prediction, target, critic, eps=eps, normalizer_floor=normalizer_floor)
        target = prediction.detach() - update
    mse = (prediction - target.detach().float()).square().flatten(1).mean(1)
    finite = torch.isfinite(mse)
    clipped = (finite & (mse > loss_clamp)).float().mean()
    return torch.where(finite, mse.clamp_max(loss_clamp), mse).mean(), clipped
