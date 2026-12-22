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
"""CPU unit tests for Qwen3-Omni Thinker grouped_mm and frozen_grouped_mm MoE experts."""

import pytest
import torch
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, ExpertsInterface
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTextConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerTextExperts,
    Qwen3OmniMoeThinkerTextModel,
)

from verl_omni.models.transformers import qwen3_omni

HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOKENS = 24, 16, 6, 10


def _build_experts(
    experts_implementation: str,
    *,
    dtype: torch.dtype = torch.float32,
    top_k: int = 2,
    freeze_experts: bool = True,
) -> Qwen3OmniMoeThinkerTextExperts:
    config = Qwen3OmniMoeTextConfig(
        hidden_size=HIDDEN,
        moe_intermediate_size=INTERMEDIATE,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=top_k,
        hidden_act="silu",
    )
    config._experts_implementation = experts_implementation
    experts = Qwen3OmniMoeThinkerTextExperts(config).to(dtype=dtype)
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for param in experts.parameters():
            param.copy_(torch.randn(param.shape, generator=generator).to(dtype) * 0.2)
    if freeze_experts:
        for param in experts.parameters():
            param.requires_grad_(False)
    return experts


def _routing(
    *,
    dtype: torch.dtype = torch.float32,
    weight_dtype: torch.dtype | None = None,
    top_k: int = 2,
    requires_grad_hidden: bool = True,
    requires_grad_weights: bool = True,
):
    generator = torch.Generator().manual_seed(7)
    hidden_states = torch.randn(TOKENS, HIDDEN, generator=generator).to(dtype)
    hidden_states.requires_grad_(requires_grad_hidden)
    # Deliberately omit experts 2 and 4 so empty-expert offsets are exercised.
    active_experts = [0, 1, 3, 5]
    rows = []
    for row_idx in range(TOKENS):
        picked = [active_experts[(row_idx + offset) % len(active_experts)] for offset in range(top_k)]
        rows.append(picked)
    top_k_index = torch.tensor(rows, dtype=torch.long)
    w_dtype = weight_dtype or dtype
    raw_weights = torch.randn(TOKENS, top_k, generator=generator).softmax(dim=-1).to(w_dtype)
    raw_weights.requires_grad_(requires_grad_weights)
    return hidden_states, top_k_index, raw_weights


def test_register_adds_frozen_grouped_mm_implementation():
    name = qwen3_omni.register_frozen_grouped_mm_experts()

    assert name == "frozen_grouped_mm"
    assert ExpertsInterface()["frozen_grouped_mm"] is qwen3_omni.frozen_grouped_mm_experts_forward


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("top_k", [1, 2])
def test_frozen_grouped_mm_matches_eager_forward_and_gradients(dtype, top_k):
    qwen3_omni.register_frozen_grouped_mm_experts()
    candidate = _build_experts("frozen_grouped_mm", dtype=dtype, top_k=top_k, freeze_experts=True)
    reference = _build_experts("eager", dtype=torch.float32, top_k=top_k, freeze_experts=True)
    with torch.no_grad():
        reference.load_state_dict({k: v.float() for k, v in candidate.state_dict().items()})

    hidden, top_k_index, top_k_weights = _routing(dtype=dtype, top_k=top_k)
    ref_hidden = hidden.detach().float().requires_grad_()
    ref_weights = top_k_weights.detach().float().requires_grad_()
    grad_out = torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(99)).to(dtype)

    out = candidate(hidden, top_k_index, top_k_weights)
    out.backward(grad_out)
    ref_out = reference(ref_hidden, top_k_index, ref_weights)
    ref_out.backward(grad_out.float())

    assert candidate.gate_up_proj.grad is None
    assert candidate.down_proj.grad is None
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(top_k_weights.grad, ref_weights.grad, rtol=1e-5, atol=1e-5)
    else:
        for actual, expected in (
            (out, ref_out),
            (hidden.grad, ref_hidden.grad),
            (top_k_weights.grad, ref_weights.grad),
        ):
            err = (actual.float() - expected).norm() / expected.norm()
            assert err < 0.015, err


@pytest.mark.parametrize("req_hidden,req_weights", [(True, False), (False, True)])
def test_frozen_grouped_mm_partial_input_grad_masks(req_hidden, req_weights):
    qwen3_omni.register_frozen_grouped_mm_experts()
    candidate = _build_experts("frozen_grouped_mm", dtype=torch.float32, freeze_experts=True)
    reference = _build_experts("eager", dtype=torch.float32, freeze_experts=True)

    hidden, top_k_index, top_k_weights = _routing(
        dtype=torch.float32,
        requires_grad_hidden=req_hidden,
        requires_grad_weights=req_weights,
    )
    ref_hidden = hidden.detach().clone().requires_grad_(req_hidden)
    ref_weights = top_k_weights.detach().clone().requires_grad_(req_weights)
    grad_out = torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(11))

    candidate(hidden, top_k_index, top_k_weights).backward(grad_out)
    reference(ref_hidden, top_k_index, ref_weights).backward(grad_out)

    if req_hidden:
        torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=1e-5, atol=1e-5)
    else:
        assert hidden.grad is None
    if req_weights:
        torch.testing.assert_close(top_k_weights.grad, ref_weights.grad, rtol=1e-5, atol=1e-5)
    else:
        assert top_k_weights.grad is None


def test_frozen_grouped_mm_handles_non_contiguous_inputs_and_fp32_router_weights():
    qwen3_omni.register_frozen_grouped_mm_experts()
    candidate = _build_experts("frozen_grouped_mm", dtype=torch.bfloat16, freeze_experts=True)
    reference = _build_experts("eager", dtype=torch.float32, freeze_experts=True)
    with torch.no_grad():
        reference.load_state_dict({k: v.float() for k, v in candidate.state_dict().items()})

    hidden_base = torch.randn(HIDDEN, TOKENS, generator=torch.Generator().manual_seed(3), dtype=torch.bfloat16)
    hidden = hidden_base.t().requires_grad_()
    assert not hidden.is_contiguous()
    _, top_k_index, top_k_weights = _routing(dtype=torch.bfloat16, weight_dtype=torch.float32)
    grad_out = torch.randn(HIDDEN, TOKENS, generator=torch.Generator().manual_seed(5), dtype=torch.bfloat16).t()
    assert not grad_out.is_contiguous()

    ref_hidden = hidden.detach().float().requires_grad_()
    ref_weights = top_k_weights.detach().clone().requires_grad_()

    out = candidate(hidden, top_k_index, top_k_weights)
    out.backward(grad_out)
    ref_out = reference(ref_hidden, top_k_index, ref_weights)
    ref_out.backward(grad_out.float())

    assert out.dtype == torch.bfloat16
    assert top_k_weights.grad.dtype == torch.float32
    assert (out.float() - ref_out).norm() / ref_out.norm() < 0.015
    assert (hidden.grad.float() - ref_hidden.grad).norm() / ref_hidden.grad.norm() < 0.015
    assert (top_k_weights.grad - ref_weights.grad).norm() / ref_weights.grad.norm() < 0.015


def test_frozen_grouped_mm_falls_back_to_grouped_mm_for_trainable_experts():
    qwen3_omni.register_frozen_grouped_mm_experts()
    candidate = _build_experts("frozen_grouped_mm", dtype=torch.float32, freeze_experts=False)
    reference = _build_experts("grouped_mm", dtype=torch.float32, freeze_experts=False)

    hidden, top_k_index, top_k_weights = _routing(dtype=torch.float32)
    ref_hidden = hidden.detach().clone().requires_grad_()
    ref_weights = top_k_weights.detach().clone().requires_grad_()
    grad_out = torch.randn(TOKENS, HIDDEN, generator=torch.Generator().manual_seed(17))

    out = candidate(hidden, top_k_index, top_k_weights)
    out.backward(grad_out)
    ref_out = reference(ref_hidden, top_k_index, ref_weights)
    ref_out.backward(grad_out)

    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad)
    torch.testing.assert_close(top_k_weights.grad, ref_weights.grad)
    torch.testing.assert_close(candidate.gate_up_proj.grad, reference.gate_up_proj.grad)
    torch.testing.assert_close(candidate.down_proj.grad, reference.down_proj.grad)


def test_frozen_grouped_mm_no_grad_dispatches_to_vllm_fused_experts_when_available(monkeypatch):
    qwen3_omni.register_frozen_grouped_mm_experts()
    experts = _build_experts("frozen_grouped_mm", dtype=torch.bfloat16, freeze_experts=True)
    hidden, top_k_index, top_k_weights = _routing(
        dtype=torch.bfloat16, requires_grad_hidden=False, requires_grad_weights=False
    )

    calls = []

    def fake_fused_experts(h, gate_up, down, idx, weights):
        calls.append((h, gate_up, down, idx, weights))
        return h + 3.0

    monkeypatch.setattr(qwen3_omni, "fused_experts", fake_fused_experts)
    monkeypatch.setattr(qwen3_omni, "_can_use_vllm_fused_experts", lambda _h: True)
    with torch.no_grad():
        out_vllm = experts(hidden, top_k_index, top_k_weights)

    assert len(calls) == 1
    assert not out_vllm.requires_grad
    assert torch.equal(out_vllm, hidden + 3.0)

    monkeypatch.setattr(qwen3_omni, "_can_use_vllm_fused_experts", lambda _h: False)
    with torch.no_grad():
        out_fallback = experts(hidden, top_k_index, top_k_weights)

    assert len(calls) == 1
    assert not out_fallback.requires_grad
    assert out_fallback.shape == hidden.shape


def test_frozen_grouped_mm_no_grad_makes_non_contiguous_inputs_contiguous_for_vllm(monkeypatch):
    qwen3_omni.register_frozen_grouped_mm_experts()
    experts = _build_experts("frozen_grouped_mm", dtype=torch.bfloat16, freeze_experts=True)
    hidden, top_k_index, top_k_weights = _routing(
        dtype=torch.bfloat16, requires_grad_hidden=False, requires_grad_weights=False
    )
    non_contiguous_hidden = hidden.t().contiguous().t()
    non_contiguous_index = top_k_index.t().contiguous().t()
    non_contiguous_weights = top_k_weights.t().contiguous().t()
    assert not non_contiguous_hidden.is_contiguous()
    assert not non_contiguous_index.is_contiguous()
    assert not non_contiguous_weights.is_contiguous()

    calls = []

    def fake_fused_experts(h, gate_up, down, idx, weights):
        calls.append((h, gate_up, down, idx, weights))
        return h + 3.0

    monkeypatch.setattr(qwen3_omni, "fused_experts", fake_fused_experts)
    monkeypatch.setattr(qwen3_omni, "_can_use_vllm_fused_experts", lambda _h: True)
    with torch.no_grad():
        out = experts(non_contiguous_hidden, non_contiguous_index, non_contiguous_weights)

    assert len(calls) == 1
    assert calls[0][0].is_contiguous()
    assert calls[0][3].is_contiguous()
    assert calls[0][4].is_contiguous()
    assert torch.equal(calls[0][0], hidden)
    assert torch.equal(calls[0][3], top_k_index)
    assert torch.equal(calls[0][4], top_k_weights)
    assert torch.equal(out, hidden + 3.0)


@pytest.mark.parametrize(
    "enabler,expected_impl",
    [
        (qwen3_omni.enable_grouped_mm, "grouped_mm"),
        (qwen3_omni.enable_frozen_grouped_mm, "frozen_grouped_mm"),
    ],
)
def test_enable_experts_is_local_to_selected_thinker(monkeypatch, enabler, expected_impl):
    config = Qwen3OmniMoeTextConfig(
        vocab_size=16,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_act="silu",
        experts_implementation="eager",
    )
    selected_model = Qwen3OmniMoeThinkerTextModel(config)
    untouched = Qwen3OmniMoeThinkerTextExperts(config)
    experts = Qwen3OmniMoeThinkerTextExperts(config)
    selected_model.experts = experts
    original_params = dict(experts.named_parameters())

    monkeypatch.setattr(type(ALL_EXPERTS_FUNCTIONS), "_global_mapping", ALL_EXPERTS_FUNCTIONS._global_mapping.copy())
    enabler(selected_model)

    assert selected_model.config._experts_implementation == expected_impl
    assert experts.config is selected_model.config
    assert untouched.config is config
    assert config._experts_implementation == "eager"
    assert all(param is original_params[name] for name, param in experts.named_parameters())


def test_enable_frozen_grouped_mm_rejects_non_silu_activation():
    config = Qwen3OmniMoeTextConfig(
        vocab_size=16,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_act="gelu",
    )
    text_model = Qwen3OmniMoeThinkerTextModel(config)

    with pytest.raises(ValueError, match="SiLU"):
        qwen3_omni.enable_frozen_grouped_mm(text_model)


@pytest.mark.parametrize("enabler", [qwen3_omni.enable_grouped_mm, qwen3_omni.enable_frozen_grouped_mm])
def test_enablers_reject_missing_grouped_mm_op(monkeypatch, enabler):
    config = Qwen3OmniMoeTextConfig(
        vocab_size=16,
        hidden_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        hidden_act="silu",
    )
    text_model = Qwen3OmniMoeThinkerTextModel(config)
    monkeypatch.setattr(qwen3_omni, "_has_grouped_mm_op", lambda: False)

    with pytest.raises(ValueError, match="grouped_mm"):
        enabler(text_model)
