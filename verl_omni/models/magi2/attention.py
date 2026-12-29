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

"""Differentiable MAGI-2 grouped-query attention with one sink per query head."""

from typing import Any

import torch
from torch.nn import functional as F


class _FlashWithSinks(torch.autograd.Function):
    """Use the native rollout's BF16 rounding and differentiate its sink softmax."""

    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        from vllm_omni.diffusion.attention.backends.utils.fa import (
            resolve_vllm_flash_attn_version,
            vllm_flash_attn_varlen_with_lse,
        )

        # Match MAGI-2's deterministic rollout, including the fallback on devices without FA2.
        try:
            version = resolve_vllm_flash_attn_version(2)
        except RuntimeError:
            version = resolve_vllm_flash_attn_version()
        length = q.size(0)
        bounds = torch.arange(0, 2 * length, length, dtype=torch.int32, device=q.device)
        out, lse = vllm_flash_attn_varlen_with_lse(
            q,
            k,
            v,
            cu_seqlens_q=bounds,
            cu_seqlens_k=bounds,
            max_seqlen_q=length,
            max_seqlen_k=length,
            softmax_scale=q.size(-1) ** -0.5,
            deterministic=True,
            fa_version=version,
            num_splits=1 if version == 3 else 0,
        )
        result = (out.float() * (lse.T - sinks).sigmoid().unsqueeze(-1)).to(q.dtype)
        # The zero-valued sink contributes to the softmax denominator and the
        # saved output. Scaling the incoming gradient alone would miss dLSE/dQ,K.
        ctx.save_for_backward(q, k, v, result, torch.logaddexp(lse, sinks[:, None]), bounds)
        return result

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        q, k, v, result, lse, bounds = ctx.saved_tensors
        length = q.size(0)
        unused = q.new_empty(0)  # No dropout state.
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad, q, k, v, result, lse, bounds, bounds, length, length, 0.0, False, unused, unused
        )
        return dq, dk, dv, None


def attention_with_sinks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Attend over token-major Q/K/V with one frozen, zero-value sink per query head."""
    if query.device.type != "cpu":
        return _FlashWithSinks.apply(query, key, value, sinks)
    q, k, v = (t.transpose(0, 1).unsqueeze(0).contiguous() for t in (query, key, value))
    sink_index = k.size(-2)
    k, v = F.pad(k, (0, 0, 0, 1)), F.pad(v, (0, 0, 0, 1))
    if q.size(1) * q.size(-2) * k.size(-2) > 16 * 1024**2:
        raise ValueError("MAGI-2 CPU attention is for small inputs. Use an accelerator for longer sequences.")
    bias = F.pad(sinks.float().reshape(1, -1, 1, 1), (sink_index, 0))
    result = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), attn_mask=bias, enable_gqa=q.size(1) != k.size(1)
    )
    return result.squeeze(0).transpose(0, 1).to(query.dtype)
