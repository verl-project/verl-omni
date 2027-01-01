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
"""CPU tests for diffusers model dtype finalization."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from verl_omni.pipelines.wan22_dance_grpo.diffusers_training_adapter import Wan22DanceGRPO
from verl_omni.workers.engine.fsdp.diffusers_impl import (
    PPODiffusersFSDPEngine,
    _cast_loaded_diffusers_module,
    _fsdp_param_dtype,
)
from verl_omni.workers.engine.lora_adapter_mixin import apply_lora_dtype


class _MixedPrecisionModel(torch.nn.Module):
    _keep_in_fp32_modules = ["sensitive"]

    def __init__(self) -> None:
        super().__init__()
        self.regular = torch.nn.Linear(4, 4).to(torch.bfloat16)
        self.sensitive = torch.nn.Linear(4, 4).to(torch.float32)


class _MixedDtypeModelWithoutDeclaredFp32Islands(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Linear(4, 4).to(torch.bfloat16)
        self.trainable = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))


def test_diffusers_declared_fp32_islands_are_not_truncated():
    model = _MixedPrecisionModel()
    sensitive_before = model.sensitive.weight.detach().clone()

    _cast_loaded_diffusers_module(model, torch.bfloat16)

    assert model.regular.weight.dtype == torch.bfloat16
    assert model.sensitive.weight.dtype == torch.float32
    torch.testing.assert_close(model.sensitive.weight, sensitive_before, rtol=0, atol=0)
    assert _fsdp_param_dtype(model, torch.bfloat16) is None


def test_adapter_can_request_uniform_dtype_for_fsdp_flattening():
    model = _MixedPrecisionModel()

    assert Wan22DanceGRPO.preserve_fp32_modules() is False
    _cast_loaded_diffusers_module(model, torch.bfloat16, preserve_fp32_modules=False)

    assert {parameter.dtype for parameter in model.parameters()} == {torch.bfloat16}
    assert _fsdp_param_dtype(model, torch.bfloat16, preserve_fp32_modules=False) == torch.bfloat16


def test_mixed_dtype_model_without_declared_fp32_islands_uses_engine_dtype():
    model = _MixedDtypeModelWithoutDeclaredFp32Islands()

    assert {parameter.dtype for parameter in model.parameters()} == {torch.bfloat16, torch.float32}
    assert _fsdp_param_dtype(model, torch.bfloat16) == torch.bfloat16


def test_ordinary_diffusers_model_is_cast_to_engine_dtype():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4))

    _cast_loaded_diffusers_module(model, torch.bfloat16)

    assert model[0].weight.dtype == torch.bfloat16
    assert _fsdp_param_dtype(model, torch.bfloat16) == torch.bfloat16


def test_from_config_layout_matches_from_pretrained_mixed_dtypes(tmp_path):
    """A from_config-built module must land on from_pretrained's dtype layout.

    from_pretrained keeps ``_keep_in_fp32_modules`` entries in fp32 and casts the
    rest to torch_dtype. Meta ranks build via from_config (all fp32); if the cast
    skipped islands wholesale their layout stays uniform fp32 while rank 0 is
    mixed, FSDP2 shard sizes diverge across ranks, and weight-sync collectives
    deadlock (MiniMax-H3 T2VA gpu-smoke).
    """
    from diffusers import MiniMaxH3Transformer3DModel

    from verl_omni.workers.engine.fsdp.diffusers_impl import _cast_loaded_diffusers_module

    config = {
        "attention_head_dim": 32,
        "audio_in_channels": 32,
        "ffn_dim": 128,
        "freq_dim": 64,
        "hidden_size": 64,
        "in_channels": 24,
        "num_attention_heads": 2,
        "num_layers": 2,
        "num_refiner_layers": 1,
        "patch_size": [1, 2, 2],
        "rope_freq_dim": 4,
        "rope_theta": 10000.0,
        "text_dim": 32,
        "time_embed_dim": 32,
        "time_embed_hidden_dim": 64,
    }
    MiniMaxH3Transformer3DModel.from_config(config).save_pretrained(tmp_path)

    rank0 = MiniMaxH3Transformer3DModel.from_pretrained(tmp_path, torch_dtype=torch.bfloat16)
    _cast_loaded_diffusers_module(rank0, torch.bfloat16)

    from accelerate import init_empty_weights as _init_empty

    with _init_empty():
        meta = MiniMaxH3Transformer3DModel.from_config(config)
    _cast_loaded_diffusers_module(meta, torch.bfloat16)

    def layout(module):
        return {name: tensor.dtype for name, tensor in [*module.named_parameters(), *module.named_buffers()]}

    assert layout(meta) == layout(rank0)
    assert layout(rank0)["proj_in.weight"] == torch.float32
    assert layout(rank0)["transformer_blocks.0.attn.to_q.weight"] == torch.bfloat16


def test_island_matching_uses_whole_name_segments_like_from_pretrained():
    """diffusers matches _keep_in_fp32_modules on dot segments, not substrings."""

    class _IslandModel(torch.nn.Module):
        _keep_in_fp32_modules = ["modulation"]

        def __init__(self) -> None:
            super().__init__()
            self.modulation = torch.nn.Linear(4, 4)
            self.va_modulation = torch.nn.Linear(4, 4)

    model = _IslandModel()
    _cast_loaded_diffusers_module(model, torch.bfloat16)

    assert model.modulation.weight.dtype == torch.float32
    assert model.va_modulation.weight.dtype == torch.bfloat16


def test_bare_string_island_declaration_is_normalized():
    class _BareStringIslandModel(torch.nn.Module):
        _keep_in_fp32_modules = "sensitive"

        def __init__(self) -> None:
            super().__init__()
            self.sensitive = torch.nn.Linear(4, 4)
            self.regular = torch.nn.Linear(4, 4)

    model = _BareStringIslandModel()
    _cast_loaded_diffusers_module(model, torch.bfloat16)

    assert model.sensitive.weight.dtype == torch.float32
    assert model.regular.weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("lora_rank", "model_dtype", "param_dtype"),
    [(64, torch.bfloat16, None), (0, torch.float32, torch.bfloat16)],
)
def test_qwen21_timestep_frequencies_survive_uniform_cast_on_loaded_and_meta_ranks(
    tmp_path, lora_rank, model_dtype, param_dtype
):
    from accelerate import init_empty_weights

    from tests.model_merger.model_fixtures import tiny_transformer
    from verl_omni.pipelines.qwen_image_21_diffusion_nft.diffusers_training_adapter import QwenImage21DiffusionNFT

    tiny = tiny_transformer("QwenImage21Pipeline")
    expected = tiny.time_text_embed.time_proj.freqs.detach().clone()
    assert expected.dtype == torch.float32
    assert not torch.equal(expected, expected.bfloat16().float())
    tiny.save_pretrained(tmp_path)
    model_class = QwenImage21DiffusionNFT.diffusers_model_class(SimpleNamespace(lora_rank=lora_rank))
    loaded = model_class.from_pretrained(tmp_path, torch_dtype=model_dtype)
    with init_empty_weights(include_buffers=False):
        meta = model_class.from_config(tiny.config)
    assert next(meta.parameters()).is_meta

    for model in (loaded, meta):
        _cast_loaded_diffusers_module(
            model,
            model_dtype,
            preserve_fp32_modules=QwenImage21DiffusionNFT.preserve_fp32_modules(),
        )
        assert {parameter.dtype for parameter in model.parameters()} == {model_dtype}
        assert _fsdp_param_dtype(model, torch.bfloat16) == param_dtype
        torch.testing.assert_close(model.time_text_embed.time_proj.freqs, expected, atol=0, rtol=0)
        assert "time_text_embed.time_proj.freqs" not in model.state_dict()


@pytest.mark.parametrize(
    ("keep_in_fp32", "preserve_fp32_modules", "expected_time_embedder_dtype"),
    [
        (["time_embedder"], True, torch.float32),
        (None, True, torch.bfloat16),
        (["time_embedder"], False, torch.bfloat16),
    ],
)
def test_non_persistent_fp32_buffers_survive_cast(
    keep_in_fp32,
    preserve_fp32_modules,
    expected_time_embedder_dtype,
):
    from accelerate import init_empty_weights

    class _RotaryEmb(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8.0))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.register_buffer("persistent_scale", torch.ones(4, dtype=torch.float32), persistent=True)

    class _RotaryModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.time_embedder = torch.nn.Linear(4, 4)
            self.proj = torch.nn.Linear(4, 4)
            self.rotary_emb = _RotaryEmb()
            self.register_buffer("top_level_non_persistent", torch.linspace(0.1, 0.9, 5), persistent=False)

    if keep_in_fp32 is not None:
        _RotaryModel._keep_in_fp32_modules = keep_in_fp32

    loaded = _RotaryModel()
    with init_empty_weights(include_buffers=False):
        meta = _RotaryModel()
    assert next(meta.parameters()).is_meta

    expected_inv_freq = loaded.rotary_emb.inv_freq.detach().clone()
    expected_top = loaded.top_level_non_persistent.detach().clone()
    assert not torch.equal(expected_inv_freq, expected_inv_freq.bfloat16().float())

    for model in (loaded, meta):
        _cast_loaded_diffusers_module(
            model,
            torch.bfloat16,
            preserve_fp32_modules=preserve_fp32_modules,
        )

        assert model.proj.weight.dtype == torch.bfloat16
        assert model.time_embedder.weight.dtype == expected_time_embedder_dtype
        assert model.rotary_emb.persistent_scale.dtype == torch.bfloat16
        assert model.rotary_emb.inv_freq.dtype == torch.float32
        assert model.top_level_non_persistent.dtype == torch.float32
        torch.testing.assert_close(model.rotary_emb.inv_freq, expected_inv_freq, atol=0, rtol=0)
        torch.testing.assert_close(model.top_level_non_persistent, expected_top, atol=0, rtol=0)


def test_fp32_lora_restores_input_casting_when_fsdp_param_dtype_is_none(monkeypatch):
    from peft import LoraConfig, inject_adapter_in_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    class _IslandLinearModel(torch.nn.Module):
        _keep_in_fp32_modules = ["time_embedder"]

        def __init__(self) -> None:
            super().__init__()
            self.time_embedder = torch.nn.Linear(4, 4)
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    captured: dict[str, object] = {}

    def fake_apply_fsdp2(module, fsdp_kwargs, config, ignored_names=()):
        captured["param_dtype"] = fsdp_kwargs["mp_policy"].param_dtype

    def make_engine(*, preserve_fp32_modules: bool, lora_dtype: str | None) -> PPODiffusersFSDPEngine:
        adapter_cls = MagicMock()
        adapter_cls.preserve_fp32_modules.return_value = preserve_fp32_modules
        adapter_cls.get_fsdp_ignored_module_names.return_value = []
        monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", staticmethod(lambda cfg: adapter_cls))

        engine = object.__new__(PPODiffusersFSDPEngine)
        engine.device_mesh = None
        engine.model_config = SimpleNamespace(lora_rank=4, lora_dtype=lora_dtype)
        engine.engine_config = SimpleNamespace(
            strategy="fsdp2",
            mixed_precision=None,
            offload_policy=False,
            forward_only=False,
            reshard_after_forward=True,
            forward_prefetch=False,
            use_orig_params=True,
            wrap_policy={},
            get=lambda key, default=None: {},
        )
        return engine

    monkeypatch.setattr(diffusers_impl, "apply_fsdp2", fake_apply_fsdp2)
    monkeypatch.setattr(diffusers_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_sharding_strategy", lambda mesh: None)
    monkeypatch.setattr(diffusers_impl, "fsdp2_load_full_state_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    model = _IslandLinearModel()
    _cast_loaded_diffusers_module(model, torch.bfloat16)
    inject_adapter_in_model(
        LoraConfig(r=4, lora_alpha=4, init_lora_weights=False, target_modules=["proj"], bias="none"),
        model,
        adapter_name="default",
    )
    apply_lora_dtype(model, torch.float32)

    tuner_layers = [m for m in model.modules() if isinstance(m, BaseTunerLayer)]
    assert tuner_layers
    assert all(layer.cast_input_dtype_enabled is False for layer in tuner_layers)

    x = torch.randn(2, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        model(x)

    # Non-None param_dtype lets FSDP cast LoRA weights; PEFT casting stays disabled.
    make_engine(preserve_fp32_modules=False, lora_dtype="float32")._build_fsdp_module(model)
    assert captured["param_dtype"] == torch.bfloat16
    assert all(layer.cast_input_dtype_enabled is False for layer in tuner_layers)

    # Without lora_dtype, param_dtype=None leaves PEFT casting untouched.
    make_engine(preserve_fp32_modules=True, lora_dtype=None)._build_fsdp_module(model)
    assert captured["param_dtype"] is None
    assert all(layer.cast_input_dtype_enabled is False for layer in tuner_layers)

    # With param_dtype=None and lora_dtype set, _build_fsdp_module re-enables PEFT casting.
    make_engine(preserve_fp32_modules=True, lora_dtype="float32")._build_fsdp_module(model)
    assert captured["param_dtype"] is None
    assert all(layer.cast_input_dtype_enabled is True for layer in tuner_layers)

    out = model(x)
    assert out.dtype == torch.bfloat16
    out.float().pow(2).mean().backward()
    lora_params = [p for name, p in model.named_parameters() if ".lora_" in name and p.requires_grad]
    assert lora_params
    assert {p.dtype for p in lora_params} == {torch.float32}
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in lora_params)
