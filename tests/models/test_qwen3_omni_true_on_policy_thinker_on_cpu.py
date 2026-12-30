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
"""CPU tests for the vLLM-Omni thinker the rollout runs under true on-policy.

Kernel-level equality is covered by tests/models/test_qwen3_omni_true_on_policy_thinker_gpu.py and
tests/special_e2e/run_qwen3_omni_true_on_policy_gate.sh.
"""

from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.layers import linear as vllm_linear
from vllm.model_executor.layers import vocab_parallel_embedding as vllm_embedding
from vllm.model_executor.layers.fused_moe import get_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
from vllm.model_executor.models import ModelRegistry
from vllm.platforms import current_platform
from vllm_omni.model_executor.models.qwen3_omni import hf_numerics
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)
from vllm_omni.model_executor.models.registry import OmniModelRegistry

from verl_omni.models.vllm_omni import qwen3_omni, register_models
from verl_omni.pipelines.qwen3_omni.omni_rollout_adapter import Qwen3OmniRolloutAdapter

HIDDEN, NUM_EXPERTS, TOP_K = 32, 4, 2


class _Projection(nn.Module):
    def __init__(self, quant_method) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 8))
        self.quant_method = quant_method


def _moe_block() -> hf_numerics.HFNumericsSparseMoeBlock:
    block = hf_numerics.HFNumericsSparseMoeBlock.__new__(hf_numerics.HFNumericsSparseMoeBlock)
    nn.Module.__init__(block)
    block.gate = nn.Linear(HIDDEN, NUM_EXPERTS, bias=False)
    block.experts = SimpleNamespace(
        routed_experts=SimpleNamespace(
            w13_weight=torch.randn(NUM_EXPERTS, 16, HIDDEN), w2_weight=torch.randn(NUM_EXPERTS, HIDDEN, 8)
        )
    )
    block.top_k, block.norm_topk_prob, block.tp_size = TOP_K, True, 1
    return block


@pytest.mark.parametrize("method_type", [UnquantizedLinearMethod, UnquantizedEmbeddingMethod])
def test_use_hf_linear_replaces_the_batch_invariant_matmul_with_f_linear(monkeypatch, method_type):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    matmul_calls = []
    for module in (vllm_linear, vllm_embedding):
        monkeypatch.setattr(
            module, "linear_batch_invariant", lambda *args: matmul_calls.append(args) or F.linear(*args)
        )
    layer = _Projection(method_type())
    hidden_states, bias = torch.randn(3, 8), torch.randn(4)

    layer.quant_method.apply(layer, hidden_states, bias)
    qwen3_omni.use_hf_linear(layer)
    out = layer.quant_method.apply(layer, hidden_states, bias)

    assert len(matmul_calls) == 1
    assert isinstance(layer.quant_method, method_type)
    assert torch.equal(out, F.linear(hidden_states, layer.weight, bias))


def test_use_hf_linear_rejects_quantized_layers():
    with pytest.raises(ValueError, match="unquantized"):
        qwen3_omni.use_hf_linear(_Projection(object()))


def test_only_decode_batches_run_the_experts_on_the_decode_tiles(monkeypatch):
    tiles = []
    monkeypatch.setattr(
        hf_numerics, "fused_experts", lambda hidden_states, *args: tiles.append(get_config()) or hidden_states.clone()
    )
    block = _moe_block()
    experts = block.experts.routed_experts

    for tokens in (256, 257):
        qwen3_omni.hf_moe_decode_tiles(
            torch.randn(tokens, HIDDEN), block.gate.weight, experts.w13_weight, experts.w2_weight, TOP_K, True
        )

    assert tiles == [
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "SPLIT_K": 1},
        None,
    ]
    assert get_config() is None


def test_the_tiles_are_restored_when_the_experts_raise(monkeypatch):
    def failing_fused_experts(*args):
        raise RuntimeError("experts failed")

    monkeypatch.setattr(hf_numerics, "fused_experts", failing_fused_experts)
    block = _moe_block()
    experts = block.experts.routed_experts

    with pytest.raises(RuntimeError, match="experts failed"):
        qwen3_omni.hf_moe_decode_tiles(
            torch.randn(4, HIDDEN), block.gate.weight, experts.w13_weight, experts.w2_weight, TOP_K, True
        )

    assert get_config() is None


def test_decode_tile_block_computes_what_the_vllm_omni_block_computes(monkeypatch):
    calls = []

    def fake_fused_experts(hidden_states, w13, w2, topk_weights, topk_ids):
        calls.append((hidden_states, w13, w2, topk_weights, topk_ids))
        return hidden_states * 2

    monkeypatch.setattr(hf_numerics, "fused_experts", fake_fused_experts)
    block = _moe_block()
    hidden_states = torch.randn(5, HIDDEN)

    reference = block(hidden_states)
    block.__class__ = qwen3_omni.DecodeTileSparseMoeBlock
    out = block(hidden_states)

    assert torch.equal(out, reference)
    for argument, reference_argument in zip(calls[1], calls[0], strict=True):
        assert torch.equal(argument, reference_argument)


def test_decode_tile_block_adds_the_tensor_parallel_partials(monkeypatch):
    monkeypatch.setattr(hf_numerics, "fused_experts", lambda hidden_states, *args: hidden_states * 2)
    reduced = []
    monkeypatch.setattr(
        qwen3_omni, "tensor_model_parallel_all_reduce", lambda partial: reduced.append(partial) or partial + 1
    )
    block = _moe_block()
    block.__class__ = qwen3_omni.DecodeTileSparseMoeBlock
    block.tp_size = 2
    hidden_states = torch.randn(2, 5, HIDDEN)

    out = block(hidden_states)

    (partial,) = reduced
    assert torch.equal(partial, hidden_states.view(-1, HIDDEN) * 2)
    assert torch.equal(out, hidden_states * 2 + 1)


def _stub_stock_thinker(monkeypatch, moe_block) -> None:
    def layer() -> SimpleNamespace:
        return SimpleNamespace(
            self_attn=SimpleNamespace(
                qkv_proj=_Projection(UnquantizedLinearMethod()), o_proj=_Projection(UnquantizedLinearMethod())
            ),
            mlp=moe_block(),
        )

    def stock_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.language_model = SimpleNamespace(
            model=SimpleNamespace(layers=[layer(), layer()]), lm_head=_Projection(UnquantizedEmbeddingMethod())
        )

    monkeypatch.setattr(Qwen3OmniMoeThinkerForConditionalGeneration, "__init__", stock_init)


def test_thinker_swaps_the_projections_and_the_moe_block_of_every_layer(monkeypatch):
    _stub_stock_thinker(monkeypatch, _moe_block)

    thinker = qwen3_omni.TrueOnPolicyQwen3OmniMoeThinker(vllm_config=None)

    language_model = thinker.language_model
    for decoder_layer in language_model.model.layers:
        assert isinstance(decoder_layer.self_attn.qkv_proj.quant_method, qwen3_omni.HFLinearMethod)
        assert isinstance(decoder_layer.self_attn.o_proj.quant_method, qwen3_omni.HFLinearMethod)
        assert type(decoder_layer.mlp) is qwen3_omni.DecodeTileSparseMoeBlock
    assert isinstance(language_model.lm_head.quant_method, qwen3_omni.HFEmbeddingMethod)


def test_thinker_rejects_a_moe_block_without_hf_numerics(monkeypatch):
    _stub_stock_thinker(monkeypatch, nn.Identity)

    with pytest.raises(ValueError, match="hf_numerics"):
        qwen3_omni.TrueOnPolicyQwen3OmniMoeThinker(vllm_config=None)


def test_the_arch_the_rollout_adapter_selects_resolves_to_the_thinker():
    register_models()
    model_config = SimpleNamespace(true_on_policy=True)
    arch = Qwen3OmniRolloutAdapter.get_stage_engine_extras(0, model_config=model_config)["model_arch"]

    for registry in (ModelRegistry, OmniModelRegistry):
        assert registry.models[arch].load_model_cls() is qwen3_omni.TrueOnPolicyQwen3OmniMoeThinker


def test_vllm_loads_the_registration_as_a_general_plugin():
    (plugin,) = [
        entry_point
        for entry_point in entry_points(group="vllm.general_plugins")
        if entry_point.value.startswith("verl_omni.")
    ]

    assert plugin.load() is register_models
