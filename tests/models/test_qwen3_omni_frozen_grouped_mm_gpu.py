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
"""GPU parity and activation-memory tests for Qwen3-Omni frozen_grouped_mm MoE experts."""

import pytest
import torch
from transformers import Qwen3OmniMoeTextConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextExperts
from verl.utils.device import get_device_name, get_torch_device

from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.models.transformers import qwen3_omni

pytestmark = pytest.mark.skipif(not enabled_gpu_count(), reason="requires a GPU")

HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K = 2048, 768, 128, 8
DEVICE = get_device_name()


def _experts(experts_implementation: str, dtype: torch.dtype, *, freeze: bool = True) -> Qwen3OmniMoeThinkerTextExperts:
    config = Qwen3OmniMoeTextConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        hidden_act="silu",
    )
    config._experts_implementation = experts_implementation
    experts = Qwen3OmniMoeThinkerTextExperts(config).to(device=DEVICE, dtype=dtype)
    torch.manual_seed(0)
    with torch.no_grad():
        for param in experts.parameters():
            param.normal_(0, 0.02)
    if freeze:
        for param in experts.parameters():
            param.requires_grad_(False)
    return experts


def _routing(tokens: int, dtype: torch.dtype):
    torch.manual_seed(1)
    hidden_states = torch.randn(tokens, HIDDEN, device=DEVICE, dtype=dtype, requires_grad=True)
    logits = torch.randn(tokens, NUM_EXPERTS, device=DEVICE)
    top_k_weights, top_k_index = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
    top_k_weights = (top_k_weights / top_k_weights.sum(-1, keepdim=True)).to(dtype).requires_grad_()
    return hidden_states, top_k_index, top_k_weights


def test_frozen_grouped_mm_matches_fp32_reference_at_thinker_shapes():
    tokens = 512
    qwen3_omni.register_frozen_grouped_mm_experts()
    experts = _experts("frozen_grouped_mm", torch.bfloat16, freeze=True)
    reference = _experts("eager", torch.float32, freeze=True)
    with torch.no_grad():
        reference.load_state_dict({k: v.float() for k, v in experts.state_dict().items()})

    hidden_states, top_k_index, top_k_weights = _routing(tokens, torch.bfloat16)
    ref_hidden = hidden_states.detach().float().requires_grad_()
    ref_weights = top_k_weights.detach().float().requires_grad_()
    torch.manual_seed(2)
    grad_out = torch.randn(tokens, HIDDEN, device=DEVICE, dtype=torch.bfloat16)

    out = experts(hidden_states, top_k_index, top_k_weights)
    out.backward(grad_out)
    ref_out = reference(ref_hidden, top_k_index, ref_weights)
    ref_out.backward(grad_out.float())

    assert experts.gate_up_proj.grad is None
    assert experts.down_proj.grad is None
    for actual, expected in (
        (out, ref_out),
        (hidden_states.grad, ref_hidden.grad),
        (top_k_weights.grad, ref_weights.grad),
    ):
        assert torch.isfinite(actual).all()
        cosine = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.flatten(), dim=0)
        rel_l2 = (actual.float() - expected).norm() / expected.norm()
        assert cosine > 0.9999, cosine
        assert rel_l2 < 0.01, rel_l2


def test_frozen_grouped_mm_no_grad_uses_vllm_fused_experts_on_gpu():
    tokens = 256
    qwen3_omni.register_frozen_grouped_mm_experts()
    experts = _experts("frozen_grouped_mm", torch.bfloat16, freeze=True)
    hidden_states, top_k_index, top_k_weights = _routing(tokens, torch.bfloat16)
    if not qwen3_omni._can_use_vllm_fused_experts(hidden_states):
        pytest.skip("requires vLLM fused_experts fast path")

    non_contiguous_hidden = hidden_states.detach().t().contiguous().t()
    non_contiguous_index = top_k_index.t().contiguous().t()
    non_contiguous_weights = top_k_weights.detach().t().contiguous().t()
    assert not non_contiguous_hidden.is_contiguous()
    assert not non_contiguous_index.is_contiguous()
    assert not non_contiguous_weights.is_contiguous()

    with torch.no_grad():
        out = experts(hidden_states, top_k_index, top_k_weights)
        non_contiguous_out = experts(non_contiguous_hidden, non_contiguous_index, non_contiguous_weights)
        kernel = qwen3_omni.fused_experts(
            hidden_states, experts.gate_up_proj, experts.down_proj, top_k_index, top_k_weights
        )

    assert not out.requires_grad
    assert not non_contiguous_out.requires_grad
    assert torch.equal(out, kernel)
    assert torch.equal(non_contiguous_out, kernel)


def test_frozen_grouped_mm_reduces_saved_activation_memory_vs_grouped_mm():
    tokens = 2048
    qwen3_omni.register_frozen_grouped_mm_experts()
    torch_dev = get_torch_device()
    hidden_states, top_k_index, top_k_weights = _routing(tokens, torch.bfloat16)

    def _measure_saved_bytes(impl: str) -> int:
        experts = _experts(impl, torch.bfloat16, freeze=True)
        h = hidden_states.detach().clone().requires_grad_(True)
        w = top_k_weights.detach().clone().requires_grad_(True)
        torch_dev.synchronize()
        torch_dev.empty_cache()
        before = torch_dev.memory_allocated()
        out = experts(h, top_k_index, w)
        torch_dev.synchronize()
        saved = torch_dev.memory_allocated() - before
        del out, h, w, experts
        torch_dev.empty_cache()
        return saved

    grouped_mm_bytes = _measure_saved_bytes("grouped_mm")
    frozen_bytes = _measure_saved_bytes("frozen_grouped_mm")
    assert frozen_bytes < 0.5 * grouped_mm_bytes, (frozen_bytes, grouped_mm_bytes)
