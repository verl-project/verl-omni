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
"""Bitwise-exact forward fusions for Qwen3 LLM backbones.

Replaces ``Qwen3MLP`` with ``LigerSwiGLUMLP`` (bitwise identical forward) and
pairs eager Hugging Face ``Qwen3RMSNorm`` forward with Liger's fused Triton
``rms_norm_backward`` so forward log-probabilities remain unchanged while
eliminating unfused backward elementwise kernels.
"""

from __future__ import annotations

import logging
import types
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from verl.utils.device import get_device_name, is_cuda_available

logger = logging.getLogger(__name__)

__all__ = [
    "apply_exact_forward_qwen3_fusions",
    "patch_qwen3_rmsnorm_fused_backward",
]


class _ExactFwdFusedBwdRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_module: torch.nn.Module,
    ) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_fp32 = hidden_states.to(torch.float32)
        variance = hidden_fp32.pow(2).mean(-1, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        output = weight * (hidden_fp32 * rstd).to(input_dtype)
        ctx.save_for_backward(hidden_states, rstd.reshape(-1).contiguous())
        ctx.norm_module = norm_module
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None, None]:
        from liger_kernel.ops.rms_norm import _CASTING_MODE_LLAMA, rms_norm_backward
        from liger_kernel.ops.utils import calculate_settings

        hidden_states, rstd = ctx.saved_tensors
        orig_shape = grad_output.shape
        hidden_dim = orig_shape[-1]
        hidden_2d = hidden_states.contiguous().view(-1, hidden_dim)
        grad_output_2d = grad_output.contiguous().view(-1, hidden_dim)
        weight = ctx.norm_module.weight
        if isinstance(weight, DTensor):
            weight = weight.full_tensor()
        weight_cast = weight.to(hidden_2d.dtype).contiguous()
        block_size, num_warps = calculate_settings(hidden_dim)
        grad_input_2d, grad_weight_fp32 = rms_norm_backward(
            grad_output_2d,
            hidden_2d,
            weight_cast,
            rstd,
            0.0,
            _CASTING_MODE_LLAMA.value,
            block_size,
            num_warps,
            False,
            None,
        )
        grad_input = grad_input_2d.view(*orig_shape)
        grad_weight = grad_weight_fp32.to(weight.dtype) if ctx.needs_input_grad[1] else None
        return grad_input, grad_weight, None, None


def _eager_qwen3_rmsnorm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_fp32 = hidden_states.to(torch.float32)
    variance = hidden_fp32.pow(2).mean(-1, keepdim=True)
    normalized = hidden_fp32 * torch.rsqrt(variance + eps)
    return weight * normalized.to(input_dtype)


def patch_qwen3_rmsnorm_fused_backward(llm: torch.nn.Module) -> int:
    """Keep eager ``Qwen3RMSNorm`` forward and dispatch training backward to Liger's Triton kernel.

    Args:
        llm: A ``Qwen3ForCausalLM`` (or parent module containing ``Qwen3RMSNorm``).

    Returns:
        Number of ``Qwen3RMSNorm`` submodules patched during this call.
    """
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    marker = "_verl_omni_exact_fwd_rmsnorm_patched"
    device_name = get_device_name()

    def _forward(self: Qwen3RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
        can_fuse_backward = (
            torch.is_grad_enabled()
            and hidden_states.requires_grad
            and is_cuda_available
            and hidden_states.device.type == device_name
            and not (isinstance(self.weight, DTensor) and self.weight.requires_grad)
        )
        if can_fuse_backward:
            return _ExactFwdFusedBwdRMSNormFn.apply(hidden_states, self.weight, float(self.variance_epsilon), self)
        return _eager_qwen3_rmsnorm(hidden_states, self.weight, float(self.variance_epsilon))

    patched = 0
    for submodule in llm.modules():
        if isinstance(submodule, Qwen3RMSNorm) and not getattr(submodule, marker, False):
            submodule.forward = types.MethodType(_forward, submodule)
            setattr(submodule, marker, True)
            patched += 1
    return patched


def apply_exact_forward_qwen3_fusions(llm: torch.nn.Module) -> bool:
    """Apply bitwise-exact Liger SwiGLU and fused-backward RMSNorm to a Qwen3 LLM.

    Leaves eager RoPE and eager RMSNorm forward untouched so forward logits
    match the stock Hugging Face implementation. Returns ``False`` without
    error when CUDA or ``liger_kernel`` is unavailable or ``llm`` is not a
    ``Qwen3ForCausalLM``.

    Args:
        llm: Candidate inner language model.

    Returns:
        ``True`` if the fusions were applied (or already active), ``False`` otherwise.
    """
    marker = "_verl_omni_qwen3_exact_fusions_applied"
    if getattr(llm, marker, False):
        return True
    if not is_cuda_available or llm.__class__.__name__ != "Qwen3ForCausalLM":
        return False
    try:
        from liger_kernel.ops.rms_norm import rms_norm_backward
        from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen3
    except ImportError:
        logger.debug("liger_kernel is unavailable; keeping eager Qwen3 MLP and RMSNorm.")
        return False

    if not callable(rms_norm_backward):
        return False

    apply_liger_kernel_to_qwen3(
        rope=False,
        cross_entropy=False,
        fused_linear_cross_entropy=False,
        rms_norm=False,
        swiglu=True,
        model=llm,
    )
    patch_qwen3_rmsnorm_fused_backward(llm)
    setattr(llm, marker, True)
    return True
