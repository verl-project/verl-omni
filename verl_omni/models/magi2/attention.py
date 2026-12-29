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
        if ctx.needs_input_grad[3]:
            raise NotImplementedError("MAGI-2 FlashAttention requires frozen attention sinks")
        q, k, v, result, lse, bounds = ctx.saved_tensors
        length = q.size(0)
        unused = q.new_empty(0)  # No dropout state.
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(), q, k, v, result, lse, bounds, bounds, length, length, 0.0, False, unused, unused
        )
        return dq, dk, dv, None


def attention_with_sinks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """Attend over token-major Q/K/V with one frozen, zero-value sink per query head."""
    if not query.size(0) == key.size(0) == value.size(0):
        raise ValueError("MAGI-2 self-attention requires the same token count for query, key and value")
    if query.device.type != "cpu":
        return _FlashWithSinks.apply(query, key, value, sinks)
    rows, heads, dim = query.shape
    if rows * heads * key.size(0) > 16 * 1024**2:
        raise ValueError("MAGI-2 CPU attention is for small inputs. Use an accelerator for longer sequences.")
    repeat = heads // key.size(1)
    k, v = (t.float().repeat_interleave(repeat, dim=1) for t in (key, value))
    scores = torch.einsum("qhd,khd->hqk", query.float(), k) * dim**-0.5
    # Native MAGI-2 rounds the attention output before applying the sink correction.
    out = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v).to(query.dtype)
    scale = (scores.logsumexp(dim=-1).T - sinks).sigmoid()
    return (out.float() * scale.unsqueeze(-1)).to(query.dtype)
