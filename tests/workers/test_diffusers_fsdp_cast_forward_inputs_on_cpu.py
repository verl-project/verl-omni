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
"""CPU tests for the opt-in ``fsdp_cast_forward_inputs`` hook in DiffusersFSDPEngine."""

from types import SimpleNamespace

import pytest
import torch

import verl_omni.workers.engine.fsdp.diffusers_impl as diffusers_impl
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine


class _NoCastForwardInputsAdapter(DiffusionModelBase):
    @classmethod
    def fsdp_cast_forward_inputs(cls) -> bool:
        return False


class _KeepFP32Adapter(DiffusionModelBase):
    @classmethod
    def preserve_fp32_modules(cls) -> bool:
        return True


def _make_engine(strategy: str) -> PPODiffusersFSDPEngine:
    engine = object.__new__(PPODiffusersFSDPEngine)
    engine.device_mesh = None
    engine.model_config = SimpleNamespace(lora_rank=0, lora_dtype=None)
    engine.engine_config = SimpleNamespace(
        strategy=strategy,
        mixed_precision={"param_dtype": "bf16", "reduce_dtype": "fp32", "buffer_dtype": "fp32"},
        offload_policy=False,
        forward_only=False,
        reshard_after_forward=True,
        forward_prefetch=False,
        use_orig_params=True,
        wrap_policy={},
        get=lambda key, default=None: {},
    )
    return engine


def test_diffusion_model_base_fsdp_cast_forward_inputs_default() -> None:
    assert DiffusionModelBase.fsdp_cast_forward_inputs() is True
    assert _NoCastForwardInputsAdapter.fsdp_cast_forward_inputs() is False


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
@pytest.mark.parametrize(
    "adapter_cls, expected_cast_inputs",
    [(_NoCastForwardInputsAdapter, False), (DiffusionModelBase, True)],
)
def test_diffusers_fsdp_engine_wires_cast_forward_inputs_hook(
    monkeypatch, strategy, adapter_cls, expected_cast_inputs
) -> None:
    captured: dict[str, object] = {}

    class _FakeFSDP(torch.nn.Module):
        def __init__(self, inner, **kwargs):
            super().__init__()
            self.inner = inner
            captured["fsdp1_mp"] = kwargs["mixed_precision"]

        @staticmethod
        def set_state_dict_type(*args, **kwargs):
            return None

    def fake_apply_fsdp2(mod, fsdp_kwargs, config, ignored_names=()):
        captured["fsdp2_mp"] = fsdp_kwargs["mp_policy"]

    monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", staticmethod(lambda cfg: adapter_cls))
    monkeypatch.setattr(diffusers_impl, "FSDP", _FakeFSDP)
    monkeypatch.setattr(diffusers_impl, "apply_fsdp2", fake_apply_fsdp2)
    monkeypatch.setattr(diffusers_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_sharding_strategy", lambda mesh: None)
    monkeypatch.setattr(diffusers_impl, "fsdp2_load_full_state_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: 0)
    monkeypatch.setattr(diffusers_impl, "fsdp_version", lambda m: 1 if strategy == "fsdp" else 2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    wrapped = _make_engine(strategy)._build_fsdp_module(torch.nn.Linear(4, 4, dtype=torch.float32))
    assert wrapped._verl_fsdp_param_dtype == torch.bfloat16
    if strategy == "fsdp":
        assert captured["fsdp1_mp"].param_dtype == torch.bfloat16
        assert captured["fsdp1_mp"].cast_root_forward_inputs is expected_cast_inputs
        assert captured["fsdp1_mp"].cast_forward_inputs is False
    else:
        assert captured["fsdp2_mp"].param_dtype == torch.bfloat16
        assert captured["fsdp2_mp"].cast_forward_inputs is expected_cast_inputs


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_diffusers_fsdp_engine_skips_param_dtype_stamp_when_none(monkeypatch, strategy) -> None:
    class _FakeFSDP(torch.nn.Module):
        def __init__(self, inner, **kwargs):
            super().__init__()
            self.inner = inner

        @staticmethod
        def set_state_dict_type(*args, **kwargs):
            return None

    monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", staticmethod(lambda cfg: _KeepFP32Adapter))
    monkeypatch.setattr(diffusers_impl, "FSDP", _FakeFSDP)
    monkeypatch.setattr(diffusers_impl, "apply_fsdp2", lambda *args, **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_fsdp_wrap_policy", lambda **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_sharding_strategy", lambda mesh: None)
    monkeypatch.setattr(diffusers_impl, "fsdp2_load_full_state_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: 0)
    monkeypatch.setattr(diffusers_impl, "fsdp_version", lambda m: 1 if strategy == "fsdp" else 2)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)

    module = torch.nn.Linear(4, 4, dtype=torch.float32)
    module._keep_in_fp32_modules = ["weight"]
    wrapped = _make_engine(strategy)._build_fsdp_module(module)
    assert not hasattr(wrapped, "_verl_fsdp_param_dtype")
