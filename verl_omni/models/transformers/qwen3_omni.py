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
"""Training kernels for the Qwen3-Omni Thinker: Ascend fusions, grouped_mm MoE, and true on-policy actor kernels."""

import functools
import logging
from copy import copy

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers import AttentionInterface
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, ExpertsInterface, grouped_mm_experts_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as modeling
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextExperts,
    Qwen3OmniMoeThinkerTextModel,
)
from transformers.utils import is_torch_npu_available
from verl.utils.device import get_device_name, is_cuda_available

logger = logging.getLogger(__name__)

__all__ = [
    "ExactMRotaryEmbedding",
    "FROZEN_GROUPED_MM_EXPERTS",
    "GROUPED_MM_EXPERTS",
    "enable_ascend_grouped_mm",
    "enable_ascend_rmsnorm_rope",
    "enable_frozen_grouped_mm",
    "enable_grouped_mm",
    "frozen_grouped_mm_experts_forward",
    "fused_experts",
    "hub_fa3_attention",
    "packed_cu_seqlens",
    "register_frozen_grouped_mm_experts",
    "register_hub_fa3_attention",
    "register_vllm_fused_moe_experts",
    "vllm_fused_moe_experts_forward",
]

HUB_FA3_ATTENTION = "hub_fa3"
VLLM_FUSED_MOE_EXPERTS = "vllm_fused_moe"
GROUPED_MM_EXPERTS = "grouped_mm"
FROZEN_GROUPED_MM_EXPERTS = "frozen_grouped_mm"


def _ascend_grouped_mm(
    experts: Qwen3OmniMoeThinkerTextExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    if hidden_states.device.type != "npu" or hidden_states.dtype != torch.bfloat16:
        raise ValueError("ascend_grouped_mm requires BF16 Thinker activations on an Ascend NPU.")

    import torch_npu
    from verl.models.transformers.npu_patch import NPUGmmFunction

    gate_up_weight = experts.gate_up_proj.transpose(1, 2)
    down_weight = experts.down_proj.transpose(1, 2)
    permuted, row_ids = torch_npu.npu_moe_token_permute(hidden_states, top_k_index.to(torch.int32))
    counts = torch.histc(top_k_index, bins=experts.num_experts, min=0, max=experts.num_experts)
    gate_up = NPUGmmFunction.apply(permuted, gate_up_weight, counts)
    activated = torch_npu.npu_swiglu(gate_up, dim=-1)
    output = NPUGmmFunction.apply(activated, down_weight, counts)
    unpermuted = torch_npu.npu_moe_token_unpermute(output.to(top_k_weights.dtype), row_ids, probs=top_k_weights)
    return unpermuted.to(hidden_states.dtype)


def enable_ascend_grouped_mm(text_model: Qwen3OmniMoeThinkerTextModel) -> None:
    if not is_torch_npu_available():
        raise ValueError("ascend_grouped_mm requires an available Ascend NPU.")
    if text_model.config.hidden_act != "silu":
        raise ValueError("ascend_grouped_mm requires SiLU Thinker experts.")

    ALL_EXPERTS_FUNCTIONS.register("ascend_grouped_mm", _ascend_grouped_mm)
    text_model.config = copy(text_model.config)
    text_model.set_experts_implementation("ascend_grouped_mm")
    for experts in text_model.modules():
        if isinstance(experts, Qwen3OmniMoeThinkerTextExperts):
            experts.config = text_model.config


def enable_ascend_rmsnorm_rope() -> None:
    from verl.models.transformers.npu_patch import apply_rotary_pos_emb_npu, rms_norm_forward_npu

    if modeling.Qwen3OmniMoeThinkerTextRMSNorm.forward is rms_norm_forward_npu:
        return

    eager_rope = modeling.apply_rotary_pos_emb

    def apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.device.type == "npu" and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16:
            return apply_rotary_pos_emb_npu(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        return eager_rope(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    modeling.Qwen3OmniMoeThinkerTextRMSNorm.forward = rms_norm_forward_npu
    modeling.Qwen3OmniMoeTextRMSNorm.forward = rms_norm_forward_npu
    modeling.apply_rotary_pos_emb = apply_rotary_pos_emb
    logger.info("Enabled Ascend RMSNorm and RoPE fusions for Qwen3-Omni Thinker.")


class ExactMRotaryEmbedding(nn.Module):
    """Drop-in for ``Qwen3OmniMoeThinkerTextRotaryEmbedding`` with elementwise fp32 frequencies.

    Transformers computes the frequencies as a matmul of positions and inverse frequencies or elementwise,
    depending on the release. Under vLLM's batch-invariant mode that matmul runs on a Triton kernel that
    rounds fp32 operands to TF32, so the two no longer agree. The vLLM-Omni rollout computes them
    elementwise, and so does this module.
    """

    def __init__(self, inv_freq: torch.Tensor, mrope_section: list[int], attention_scaling: float) -> None:
        super().__init__()
        # Stored as int32 bits so casting the model to bf16 (fsdp_config.model_dtype) keeps fp32 frequencies.
        self.register_buffer("inv_freq_bits", inv_freq.float().view(torch.int32), persistent=False)
        self.mrope_section = list(mrope_section)
        self.attention_scaling = attention_scaling

    @property
    def inv_freq(self) -> torch.Tensor:
        return self.inv_freq_bits.view(torch.float32)

    @classmethod
    def from_hf(cls, rotary: nn.Module) -> "ExactMRotaryEmbedding":
        return cls(rotary.inv_freq, rotary.mrope_section, rotary.attention_scaling)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            position_ids = position_ids[None].expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            idx = slice(offset, self.mrope_section[dim] * 3, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(x.dtype), sin.to(x.dtype)


@functools.cache
def _flash_attn_varlen_func():
    from kernels import get_kernel

    return get_kernel("kernels-community/vllm-flash-attn3", version=1).flash_attn_varlen_func


def packed_cu_seqlens(position_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Derive varlen boundaries from packed position ids.

    Args:
        position_ids: ``(N,)`` positions of sequences packed along one row, restarting at 0 per sequence.

    Returns:
        ``cu_seqlens`` ``(num_seqs + 1,)`` int32 and the longest sequence length.
    """
    starts = torch.nonzero(position_ids == 0).flatten()
    cu_seqlens = torch.cat([starts, starts.new_tensor([position_ids.numel()])]).to(torch.int32)
    return cu_seqlens, int((cu_seqlens[1:] - cu_seqlens[:-1]).max())


def hub_fa3_attention(module, query, key, value, attention_mask, scaling=None, position_ids=None, **kwargs):
    """Causal varlen attention over a packed batch, on the hub FlashAttention-3 kernel vLLM runs on Hopper.

    The kernel is fetched from the ``kernels`` hub on first call, so processes without a GPU can register
    the name.

    Args:
        query, key, value: ``(1, H, N, D)`` packed along ``N``.
        position_ids: ``(1, N)``, or ``(C, 1, N)`` M-RoPE positions whose first row is used.

    Returns:
        ``(attn_output, None)`` with ``attn_output`` of shape ``(1, N, H, D)``.
    """
    text_positions = position_ids[0] if position_ids.dim() == 2 else position_ids[0, 0]
    cu_seqlens, max_seqlen = packed_cu_seqlens(text_positions)
    out = _flash_attn_varlen_func()(
        query[0].transpose(0, 1).contiguous(),
        key[0].transpose(0, 1).contiguous(),
        value[0].transpose(0, 1).contiguous(),
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        softmax_scale=scaling,
        causal=True,
    )
    out = out[0] if isinstance(out, tuple) else out  # some kernel builds also return the softmax lse
    return out[None], None


def register_hub_fa3_attention() -> str:
    """Register :func:`hub_fa3_attention` and the FlashAttention-2 mask under ``hub_fa3``."""
    AttentionInterface.register(HUB_FA3_ATTENTION, hub_fa3_attention)
    AttentionMaskInterface.register(HUB_FA3_ATTENTION, ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"])
    return HUB_FA3_ATTENTION


def fused_experts(hidden_states, gate_up_proj, down_proj, top_k_index, top_k_weights):
    """Run vLLM's fused experts on HF-layout weights.

    Args:
        hidden_states: ``(N, H)`` routed tokens.
        gate_up_proj: ``(E, 2I, H)`` gate and up projections, gate first.
        down_proj: ``(E, H, I)`` down projections.
        top_k_index: ``(N, K)`` selected experts.
        top_k_weights: ``(N, K)`` routing weights in the activation dtype.

    Returns:
        ``(N, H)`` combined expert output in the activation dtype.
    """
    from vllm.model_executor.layers.fused_moe import fused_experts as vllm_fused_experts

    return vllm_fused_experts(
        hidden_states, gate_up_proj, down_proj, top_k_weights.float(), top_k_index.to(torch.int32)
    )


class _ValueWithGradientOf(torch.autograd.Function):
    """Returns ``value`` and sends its gradient to ``reference``."""

    @staticmethod
    def forward(ctx, reference, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def vllm_fused_moe_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Experts forward for ``ExpertsInterface``: vLLM ``fused_experts`` output with the ``grouped_mm`` gradient.

    ``fused_experts`` is the kernel the vLLM-Omni rollout runs and has no backward, so the gradient is taken
    from Transformers' ``grouped_mm`` experts evaluated on the same inputs.
    """
    with torch.no_grad():
        output = fused_experts(hidden_states, self.gate_up_proj, self.down_proj, top_k_index, top_k_weights)
    if not torch.is_grad_enabled():
        return output
    reference = grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
    return _ValueWithGradientOf.apply(reference, output)


def register_vllm_fused_moe_experts() -> str:
    """Register :func:`vllm_fused_moe_experts_forward` under ``vllm_fused_moe``."""
    ExpertsInterface.register(VLLM_FUSED_MOE_EXPERTS, vllm_fused_moe_experts_forward)
    return VLLM_FUSED_MOE_EXPERTS


def _has_grouped_mm_op() -> bool:
    return hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")


def _grouped_mm(lhs: torch.Tensor, rhs: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    if lhs.device.type != "cpu":
        if hasattr(torch.nn.functional, "grouped_mm"):
            return torch.nn.functional.grouped_mm(lhs, rhs, offs=offs)
        return torch._grouped_mm(lhs, rhs, offs=offs)
    out = lhs.new_empty((lhs.shape[0], rhs.shape[2]))
    start = 0
    for expert_idx, end in enumerate(offs.tolist()):
        if end > start:
            out[start:end] = lhs[start:end] @ rhs[expert_idx]
        start = end
    return out


def _swiglu_fwd_impl(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def _unpermute_weighted_sum_impl(
    down_out: torch.Tensor,
    inv_order_2d: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    gathered = down_out[inv_order_2d]
    return (gathered.float() * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(down_out.dtype)


def _unpermute_sum_impl(grad_permuted: torch.Tensor, inv_order_2d: torch.Tensor) -> torch.Tensor:
    return grad_permuted[inv_order_2d].float().sum(dim=1).to(grad_permuted.dtype)


def _swiglu_router_bwd_impl(
    gate_up: torch.Tensor,
    g_act_unweighted: torch.Tensor,
    weights_sorted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate, up = gate_up.chunk(2, dim=-1)
    g_f = gate.float()
    u_f = up.float()
    ga_f = g_act_unweighted.float()
    w_f = weights_sorted.float().unsqueeze(-1)
    sig = torch.sigmoid(g_f)
    silu_g = g_f * sig
    grad_w_sorted = (ga_f * (silu_g * u_f)).sum(dim=-1)
    dy_f = ga_f * w_f
    d_u = dy_f * silu_g
    d_g = dy_f * u_f * sig * (1.0 + g_f * (1.0 - sig))
    return torch.cat((d_g.to(gate_up.dtype), d_u.to(gate_up.dtype)), dim=-1), grad_w_sorted


def _swiglu_only_bwd_impl(
    gate_up: torch.Tensor,
    g_act_unweighted: torch.Tensor,
    weights_sorted: torch.Tensor,
) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    g_f = gate.float()
    u_f = up.float()
    dy_f = g_act_unweighted.float() * weights_sorted.float().unsqueeze(-1)
    sig = torch.sigmoid(g_f)
    silu_g = g_f * sig
    d_u = dy_f * silu_g
    d_g = dy_f * u_f * sig * (1.0 + g_f * (1.0 - sig))
    return torch.cat((d_g.to(gate_up.dtype), d_u.to(gate_up.dtype)), dim=-1)


@functools.cache
def _compiled(fn):
    return torch.compile(fn, dynamic=True)


def _op(fn, device: torch.device):
    return _compiled(fn) if device.type != "cpu" else fn


@functools.cache
def _has_vllm_fused_experts() -> bool:
    try:
        from vllm.model_executor.layers import fused_moe
    except ImportError:
        return False
    return callable(getattr(fused_moe, "fused_experts", None))


def _can_use_vllm_fused_experts(hidden_states: torch.Tensor) -> bool:
    return (
        is_cuda_available
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.device.type == get_device_name()
        and _has_vllm_fused_experts()
    )


class _FrozenGroupedMMMoE(torch.autograd.Function):
    """2-GEMM backward and non-atomic unpermute for frozen MoE expert weights.

    Backward uses ``<grad_out, act @ W_down^T> = <grad_out @ W_down, act>`` so
    router-weight gradients reuse ``grad_out @ W_down`` without recomputing
    ``down_out`` or saving ``permuted_x``, ``activated``, or ``down_out``.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> torch.Tensor:
        if not hidden_states.is_contiguous():
            hidden_states = hidden_states.contiguous()
        device = hidden_states.device
        top_k = top_k_index.shape[1]
        num_experts = gate_up_proj.shape[0]
        flat_idx = top_k_index.reshape(-1)
        order = torch.argsort(flat_idx)
        token_idx = torch.div(order, top_k, rounding_mode="floor")
        inv_order = torch.empty_like(order)
        inv_order.scatter_(0, order, torch.arange(order.numel(), device=device, dtype=order.dtype))
        inv_order_2d = inv_order.view(top_k_index.shape)
        histc_input = flat_idx.float() if device.type in ("cpu", "mps") else flat_idx.int()
        offs = torch.histc(histc_input, bins=num_experts, min=0, max=num_experts - 1).cumsum(dim=0, dtype=torch.int32)

        permuted_x = hidden_states.index_select(0, token_idx)
        weights_sorted = top_k_weights.reshape(-1).index_select(0, order)
        gate_up = _grouped_mm(permuted_x, gate_up_proj.transpose(1, 2), offs)
        del permuted_x
        activated = _op(_swiglu_fwd_impl, device)(gate_up)
        down_out = _grouped_mm(activated, down_proj.transpose(1, 2), offs)
        del activated
        out = _op(_unpermute_weighted_sum_impl, device)(down_out, inv_order_2d, top_k_weights)
        del down_out

        ctx.save_for_backward(gate_up, token_idx, inv_order_2d, offs, weights_sorted, gate_up_proj, down_proj)
        ctx.top_k_dtype = top_k_weights.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0] and not ctx.needs_input_grad[2]:
            return None, None, None, None, None

        gate_up, token_idx, inv_order_2d, offs, weights_sorted, gate_up_proj, down_proj = ctx.saved_tensors
        device = grad_out.device
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        grad_weighted = grad_out.index_select(0, token_idx)
        if grad_weighted.dtype != down_proj.dtype:
            grad_weighted = grad_weighted.to(down_proj.dtype)
        g_act_unweighted = _grouped_mm(grad_weighted, down_proj, offs)
        del grad_weighted

        grad_top_k_weights = None
        if ctx.needs_input_grad[2]:
            grad_gate_up, grad_w_sorted = _op(_swiglu_router_bwd_impl, device)(
                gate_up, g_act_unweighted, weights_sorted
            )
            del g_act_unweighted
            grad_top_k_weights = grad_w_sorted[inv_order_2d].to(ctx.top_k_dtype)
            del grad_w_sorted
        else:
            grad_gate_up = _op(_swiglu_only_bwd_impl, device)(gate_up, g_act_unweighted, weights_sorted)
            del g_act_unweighted

        grad_hidden = None
        if ctx.needs_input_grad[0]:
            if grad_gate_up.dtype != gate_up_proj.dtype:
                grad_gate_up = grad_gate_up.to(gate_up_proj.dtype)
            grad_permuted_x = _grouped_mm(grad_gate_up, gate_up_proj, offs)
            del grad_gate_up
            grad_hidden = _op(_unpermute_sum_impl, device)(grad_permuted_x, inv_order_2d)
            if grad_hidden.dtype != grad_out.dtype:
                grad_hidden = grad_hidden.to(grad_out.dtype)
            del grad_permuted_x
        else:
            del grad_gate_up

        return grad_hidden, None, grad_top_k_weights, None, None


def frozen_grouped_mm_experts_forward(
    self: Qwen3OmniMoeThinkerTextExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Experts forward for ``ExpertsInterface``: fast 2-GEMM frozen-expert MoE with no-grad vLLM kernel.

    Uses vLLM ``fused_experts`` for no-grad BF16 CUDA passes when available,
    a 2-GEMM algebraic backward saving only ``gate_up`` when expert weights are
    frozen, and Transformers' ``grouped_mm_experts_forward`` otherwise.

    Args:
        hidden_states: ``(N, H)`` routed token representations.
        top_k_index: ``(N, K)`` selected expert indices.
        top_k_weights: ``(N, K)`` routing weights.

    Returns:
        ``(N, H)`` combined expert output in ``hidden_states.dtype``.
    """
    gate_up_proj = self.gate_up_proj
    down_proj = self.down_proj
    supported_dtype = (
        hidden_states.dtype in (torch.bfloat16, torch.float32)
        if hidden_states.device.type == "cpu"
        else hidden_states.dtype == torch.bfloat16
    )
    can_use_fast_path = (
        hidden_states.ndim == 2
        and hidden_states.shape[0] > 0
        and top_k_index.ndim == 2
        and top_k_weights.shape == top_k_index.shape
        and not getattr(self, "has_bias", False)
        and not getattr(self, "is_transposed", False)
        and not isinstance(hidden_states, DTensor)
        and not isinstance(gate_up_proj, DTensor)
        and not isinstance(down_proj, DTensor)
        and supported_dtype
        and gate_up_proj.dtype == hidden_states.dtype
        and down_proj.dtype == hidden_states.dtype
    )
    if can_use_fast_path:
        if not torch.is_grad_enabled():
            if _can_use_vllm_fused_experts(hidden_states):
                return fused_experts(
                    hidden_states.contiguous(),
                    gate_up_proj,
                    down_proj,
                    top_k_index.contiguous(),
                    top_k_weights.contiguous(),
                )
            return _FrozenGroupedMMMoE.apply(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj)
        if not gate_up_proj.requires_grad and not down_proj.requires_grad:
            return _FrozenGroupedMMMoE.apply(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj)
    return grouped_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)


def register_frozen_grouped_mm_experts() -> str:
    """Register :func:`frozen_grouped_mm_experts_forward` under ``frozen_grouped_mm``."""
    ExpertsInterface.register(FROZEN_GROUPED_MM_EXPERTS, frozen_grouped_mm_experts_forward)
    return FROZEN_GROUPED_MM_EXPERTS


def enable_grouped_mm(text_model: Qwen3OmniMoeThinkerTextModel) -> None:
    """Switch Qwen3-Omni Thinker MoE experts to Transformers' ``grouped_mm`` implementation."""
    if not _has_grouped_mm_op():
        raise ValueError("grouped_mm requires torch.nn.functional.grouped_mm or torch._grouped_mm.")
    text_model.config = copy(text_model.config)
    text_model.set_experts_implementation(GROUPED_MM_EXPERTS)
    for experts in text_model.modules():
        if isinstance(experts, Qwen3OmniMoeThinkerTextExperts):
            experts.config = text_model.config
    logger.info("Enabled grouped_mm experts implementation for Qwen3-Omni Thinker.")


def enable_frozen_grouped_mm(text_model: Qwen3OmniMoeThinkerTextModel) -> None:
    """Enable ``frozen_grouped_mm`` MoE experts on a Qwen3-Omni Thinker text model."""
    if not _has_grouped_mm_op():
        raise ValueError("frozen_grouped_mm requires torch.nn.functional.grouped_mm or torch._grouped_mm.")
    if text_model.config.hidden_act != "silu":
        raise ValueError("frozen_grouped_mm requires SiLU Thinker experts.")

    register_frozen_grouped_mm_experts()
    text_model.config = copy(text_model.config)
    text_model.set_experts_implementation(FROZEN_GROUPED_MM_EXPERTS)
    for experts in text_model.modules():
        if isinstance(experts, Qwen3OmniMoeThinkerTextExperts):
            experts.config = text_model.config
    logger.info("Enabled frozen_grouped_mm experts implementation for Qwen3-Omni Thinker.")
