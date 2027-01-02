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

"""Apply modality-specific rows of a physical checkpoint matrix."""

from typing import Any

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.nn import functional as F


class _MergedLoRA(torch.autograd.Function):
    """Round the merged weight once, as in rollout, without materializing its dense gradient."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float
    ) -> torch.Tensor:
        delta = b @ a
        merged = torch.add(weight, delta, alpha=scale, out=delta).to(weight.dtype)
        del delta
        need_x, _, need_a, need_b, _ = ctx.needs_input_grad
        factor_inputs = (x, a, b) if need_a or need_b else ()
        ctx.save_for_backward(merged if need_x else None, *factor_inputs)
        ctx.scale = scale
        return F.linear(x, merged)

    @staticmethod
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, torch.Tensor | None, torch.Tensor | None, None]:
        if ctx.needs_input_grad[1]:
            raise NotImplementedError("MAGI-2 merged LoRA requires a frozen base weight")
        merged, *factor_inputs = ctx.saved_tensors
        dx = grad @ merged if merged is not None else None
        if not factor_inputs:
            return dx, None, None, None, None

        x, a, b = factor_inputs
        # Associate the products through the rank dimension. A full gate
        # projection would otherwise require a 32768 x 6144 gradient per modality.
        da = torch.zeros_like(a) if ctx.needs_input_grad[2] else None
        db = torch.zeros_like(b) if ctx.needs_input_grad[3] else None
        for rows, dy in zip(x.split(4096), grad.split(4096), strict=True):
            rows, dy = rows.float(), dy.float()
            if da is not None:
                da.addmm_((dy @ b).T, rows, alpha=ctx.scale)
            if db is not None:
                db.addmm_(dy.T, F.linear(rows, a), alpha=ctx.scale)
        return dx, None, da, db, None


def project_by_modality(
    projection: nn.Module, rows: torch.Tensor, row_counts: tuple[int, int, int], groups: int
) -> torch.Tensor:
    """Apply the shared LoRA A and the matching base and LoRA B rows to each modality."""
    if isinstance(projection, LoraLinear):
        if projection.merged or projection.fan_in_fan_out:
            raise ValueError("MAGI-2 projections require unmerged LoRA on nn.Linear")
        weight = projection.get_base_layer().weight
        names = () if projection.disable_adapters else tuple(projection.active_adapters)
        names = tuple(name for name in names if name in projection.lora_A)
        if len(names) > 1 or any(
            name in projection.lora_variant or not isinstance(projection.lora_dropout[name], nn.Identity)
            for name in names
        ):
            raise ValueError("MAGI-2 projections support one standard active LoRA adapter without dropout")
    else:
        weight = projection.weight
        names = ()
    weight_slices = weight.chunk(groups, dim=0)
    parts = rows.split(row_counts) if groups > 1 else (rows,)
    if names:
        name = names[0]
        a = projection.lora_A[name].weight.float()
        b_slices = projection.lora_B[name].weight.float().chunk(groups, dim=0)
        outputs = [
            _MergedLoRA.apply(x, w, a, b, projection.scaling[name]) if x.size(0) else F.linear(x, w)
            for x, w, b in zip(parts, weight_slices, b_slices, strict=True)
        ]
    else:
        outputs = [F.linear(x, w) for x, w in zip(parts, weight_slices, strict=True)]
    return torch.cat(outputs, dim=0) if groups > 1 else outputs[0]
