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
"""vLLM-Omni Qwen3-Omni thinker for the rollout under true on-policy.

It is vLLM-Omni's HF-numerics thinker with two kernel choices of vLLM's batch-invariant mode replaced. The dense
projections run on ``F.linear``, the call the actor's ``nn.Linear`` makes, instead of vLLM's Triton matmul, and
decode batches run the experts on small tiles instead of the 64-row tiles of the mode. Both sit in custom ops,
opaque to torch.compile like the HF-numerics ops.
"""

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe import override_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm_omni.model_executor.models.qwen3_omni.hf_numerics import HFNumericsSparseMoeBlock, hf_moe
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)


@torch.library.custom_op("verl_omni::hf_linear", mutates_args=())
def hf_linear(hidden_states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """``F.linear``, kept out of torch.compile."""
    return F.linear(hidden_states, weight, bias)


@hf_linear.register_fake
def _(hidden_states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return hidden_states.new_empty((*hidden_states.shape[:-1], weight.shape[0]))


@torch.library.custom_op("verl_omni::hf_moe_decode_tiles", mutates_args=())
def hf_moe_decode_tiles(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    """vLLM-Omni's ``hf_moe`` with the experts of a decode batch on small tiles.

    The batch-invariant tiles pad the rows of every expert to 64, far more than a decode batch routes to one
    expert; from a few hundred tokens up they are the faster ones. The branch sits in the op because vLLM
    compiles the model forward once, which would freeze a branch taken there.

    Args:
        hidden_states: ``(tokens, hidden)``.
    """
    if hidden_states.shape[0] > 256:
        return hf_moe(hidden_states, gate_weight, w13, w2, top_k, norm_topk_prob)
    decode_tiles = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "SPLIT_K": 1}
    # vLLM's override_config puts the previous tiles back only when its body returns.
    tiles = override_config(decode_tiles)
    tiles.__enter__()
    try:
        return hf_moe(hidden_states, gate_weight, w13, w2, top_k, norm_topk_prob)
    finally:
        tiles.__exit__(None, None, None)


@hf_moe_decode_tiles.register_fake
def _(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


class HFLinearMethod(UnquantizedLinearMethod):
    """Unquantized linear method that runs the GEMM on ``hf_linear``."""

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return torch.ops.verl_omni.hf_linear(x, layer.weight, bias)


class HFEmbeddingMethod(UnquantizedEmbeddingMethod):
    """Unquantized embedding method whose LM-head projection runs on ``hf_linear``."""

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return torch.ops.verl_omni.hf_linear(x, layer.weight, bias)


def use_hf_linear(layer: nn.Module) -> None:
    """Run the GEMM of a vLLM linear or LM-head layer on ``hf_linear`` instead of vLLM's choice.

    Raises:
        ValueError: If the layer is quantized.
    """
    method = layer.quant_method
    if isinstance(method, UnquantizedLinearMethod):
        method.__class__ = HFLinearMethod
    elif isinstance(method, UnquantizedEmbeddingMethod):
        method.__class__ = HFEmbeddingMethod
    else:
        raise ValueError(f"true on-policy needs unquantized linear weights, got {type(method).__name__}")


class DecodeTileSparseMoeBlock(HFNumericsSparseMoeBlock):
    """vLLM-Omni's HF-numerics MoE block on ``hf_moe_decode_tiles``; the forward is otherwise the parent's."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        experts = self.experts.routed_experts
        out = torch.ops.verl_omni.hf_moe_decode_tiles(
            hidden_states.view(-1, hidden_states.shape[-1]),
            self.gate.weight,
            experts.w13_weight,
            experts.w2_weight,
            self.top_k,
            self.norm_topk_prob,
        )
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out.view(hidden_states.shape)


class TrueOnPolicyQwen3OmniMoeThinker(Qwen3OmniMoeThinkerForConditionalGeneration):
    """vLLM-Omni's HF-numerics thinker with ``F.linear`` projections and decode tiles for the experts."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The parent builds and loads its layers; swapping the classes replaces only their forward.
        for layer in self.language_model.model.layers:
            use_hf_linear(layer.self_attn.qkv_proj)
            use_hf_linear(layer.self_attn.o_proj)
            if not isinstance(layer.mlp, HFNumericsSparseMoeBlock):
                raise ValueError(f"true on-policy needs the hf_numerics MoE block, got {type(layer.mlp).__name__}")
            layer.mlp.__class__ = DecodeTileSparseMoeBlock
        use_hf_linear(self.language_model.lm_head)
