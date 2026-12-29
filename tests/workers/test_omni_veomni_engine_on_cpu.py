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

"""Shared VeOmni dispatch, with CPU tensors and a stub distributed base."""

import importlib.util
import os
import sys
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from tensordict import TensorDict

_ROOT = Path(__file__).resolve().parents[2]
_QWEN_BACKEND = "verl_omni.pipelines.qwen3_omni.veomni"


def _check_smoke_expert_group(rank, rendezvous):
    from check_qwen3_omni_veomni_backend import _init_parallel_state
    from veomni.distributed import parallel_state

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2")
    dist = torch.distributed
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        init_from_config = parallel_state.init_parallel_state_from_config
        with (
            patch.object(parallel_state, "get_device_type", return_value="cpu"),
            patch.object(parallel_state, "init_parallel_state_from_config", wraps=init_from_config) as init,
        ):
            _init_parallel_state()
        assert init.call_args.kwargs["name"] is None
        state = parallel_state.get_parallel_state()
        assert (state.dp_replicate_size, state.dp_shard_size, state.ulysses_size, state.dp_mode) == (1, 2, 1, "fsdp2")
        group = state.ep_group
        assert group is not None
        assert state.ep_size == dist.get_world_size(group) == 2
        total = torch.tensor(rank + 1)
        dist.all_reduce(total, group=group)
        assert total.item() == 3
    finally:
        parallel_state.clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_backend_smoke_builds_a_shared_expert_group(tmp_path, monkeypatch):
    pytest.importorskip("veomni")
    monkeypatch.syspath_prepend(str(_ROOT / "tests/special_e2e"))
    torch.multiprocessing.spawn(_check_smoke_expert_group, args=((tmp_path / "gloo").as_uri(),), nprocs=2)


def _load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, _ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def _patch_modules(modules):
    # Restore only our stubs. Restoring all of sys.modules also unloads native
    # extensions imported inside the context, which may not support reloading.
    with pytest.MonkeyPatch.context() as monkeypatch:
        for name, module in modules.items():
            monkeypatch.setitem(sys.modules, name, module)
        yield


# Keep the real registry and model hooks, isolating package __init__ imports
# that would otherwise load all rollout engines during CPU test collection.
with _patch_modules({"verl_omni.workers.config": SimpleNamespace(DiffusionModelConfig=object)}):
    _model_base = _load_source("omni_model_base_test", "verl_omni/pipelines/model_base.py")
OmniModelBase = _model_base.OmniModelBase
qwen_backend = _load_source(_QWEN_BACKEND, "verl_omni/pipelines/qwen3_omni/veomni.py")
with _patch_modules({"verl_omni.pipelines.model_base": _model_base}):
    _qwen_adapter = _load_source(
        "verl_omni.pipelines.qwen3_omni.thinker_training_adapter",
        "verl_omni/pipelines/qwen3_omni/thinker_training_adapter.py",
    )
Qwen3OmniThinkerAdapter = _qwen_adapter.Qwen3OmniThinkerAdapter


class _BaseEngine:
    def _apply_veomni_input_transforms(self, model_inputs, micro_batch):
        model_inputs["base_transform_called"] = True

    def prepare_model_inputs(self, micro_batch):
        inputs = {"input_ids": micro_batch["input_ids"].values().unsqueeze(0)}
        self._apply_veomni_input_transforms(inputs, micro_batch)
        return inputs, {"output_metadata": True}

    def _get_model_config_path(self):
        return self.model_config.local_hf_config_path

    def _build_optimizer(self, module):
        return [p for p in module.parameters() if p.requires_grad]


_registry = MagicMock()
_registry.register.return_value = lambda cls: cls
_path = Path(__file__).resolve().parents[2] / "verl_omni/workers/engine/veomni/omni_impl.py"
_spec = importlib.util.spec_from_file_location("omni_veomni_test_engine", _path)
_engine_module = importlib.util.module_from_spec(_spec)
with _patch_modules(
    {
        "verl_omni.pipelines.model_base": _model_base,
        "verl.workers.engine.base": SimpleNamespace(EngineRegistry=_registry),
        "verl.workers.engine.veomni.transformer_impl": SimpleNamespace(VeOmniEngineWithLMHead=_BaseEngine),
    },
):
    _spec.loader.exec_module(_engine_module)
OmniVeOmniEngine = _engine_module.OmniVeOmniEngine


@pytest.fixture
def backend_setup():
    class QwenRoot(torch.nn.Module):
        pass

    handlers = {}
    with _patch_modules(
        {
            "veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe": SimpleNamespace(
                Qwen3OmniMoeForConditionalGeneration=QwenRoot
            ),
            "verl.workers.engine.veomni.utils.veomni_utils": SimpleNamespace(MOE_PARAM_HANDERS=handlers),
            _QWEN_BACKEND: qwen_backend,
        }
    ):
        yield handlers


def _engine(architecture="Qwen3OmniMoeForConditionalGeneration"):
    engine = OmniVeOmniEngine()
    engine.model_config = SimpleNamespace(
        architecture=architecture,
        hf_config=SimpleNamespace(
            model_type="qwen3_omni_moe",
            thinker_config=SimpleNamespace(image_token_id=151655, video_token_id=151656, audio_token_id=151675),
        ),
        model_stage="thinker",
        trainer_type="policy_gradient",
        use_remove_padding=True,
        true_on_policy=False,
        lora_rank=0,
        lora={},
        lora_adapter_path=None,
        local_hf_config_path="checkpoint",
    )
    engine.engine_config = SimpleNamespace(ulysses_parallel_size=1)
    return engine


def _batch():
    return TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor([torch.tensor([1, 151655, 2, 151655])], layout=torch.jagged),
            "response_mask": torch.nested.as_nested_tensor([torch.ones(2, dtype=torch.bool)], layout=torch.jagged),
        },
        batch_size=1,
    )


def test_registers_one_shared_omni_engine():
    _registry.register.assert_called_once_with(model_type="omni_model", backend="veomni", device=["cuda", "npu"])


def test_resolves_existing_adapter_and_sets_up_before_loading(backend_setup):
    engine = _engine()
    assert engine._get_model_config_path() == "checkpoint"
    assert engine.model_adapter_cls is Qwen3OmniThinkerAdapter
    assert backend_setup["qwen3_omni_moe"] is qwen_backend.map_qwen3_omni_moe_param


def test_veomni_root_exposes_thinker_embeddings(backend_setup):
    from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeForConditionalGeneration,
    )

    _engine()._get_model_config_path()
    module = Qwen3OmniMoeForConditionalGeneration()
    module.thinker = MagicMock()
    assert module.get_input_embeddings() is module.thinker.get_input_embeddings()
    assert module.get_output_embeddings() is module.thinker.get_output_embeddings()


def test_engine_masks_the_prompt_image_and_preserves_response_ids(backend_setup):
    engine = _engine()
    engine._get_model_config_path()
    batch = _batch()
    inputs = {"input_ids": batch["input_ids"].values().unsqueeze(0), "pixel_values": torch.ones(2, 3)}
    expected = inputs["input_ids"].clone()
    engine._apply_veomni_input_transforms(inputs, batch)
    torch.testing.assert_close(inputs["input_ids"], expected)
    torch.testing.assert_close(inputs["image_mask"], torch.tensor([[False, True, False, False]]))
    assert inputs["base_transform_called"]


def test_engine_rejects_malformed_audio_features(backend_setup):
    engine = _engine()
    engine._get_model_config_path()
    with pytest.raises(ValueError, match="input_features"):
        engine._apply_veomni_input_transforms(
            {"input_ids": torch.tensor([[1]]), "input_features": torch.ones(1)}, _batch()
        )


def test_engine_requires_prompt_boundaries(backend_setup):
    engine = _engine()
    engine._get_model_config_path()
    with pytest.raises(ValueError, match="response_mask"):
        engine._apply_veomni_input_transforms({"input_ids": torch.tensor([[1]])}, {})


@pytest.mark.parametrize(
    ("owner", "key", "value"),
    [
        ("model_config", "model_stage", "talker"),
        ("model_config", "lora_rank", 8),
        # setup_backend re-raises resolver errors as the engine's NotImplementedError.
        ("model_config", "lora", {"rank": 8}),
        ("model_config", "lora_adapter_path", "existing-adapter"),
        ("model_config", "trainer_type", "direct_preference"),
        ("model_config", "use_remove_padding", False),
        ("engine_config", "ulysses_parallel_size", 2),
    ],
)
def test_engine_rejects_unsupported_config_before_model_loading(owner, key, value, backend_setup):
    engine = _engine()
    setattr(getattr(engine, owner), key, value)
    with pytest.raises(NotImplementedError):
        engine._get_model_config_path()
    assert not backend_setup


def test_optimizer_excludes_modality_towers(backend_setup):
    model = torch.nn.Module()
    model.thinker = torch.nn.Module()
    model.thinker.visual = torch.nn.Linear(2, 2)
    model.thinker.audio_tower = torch.nn.Linear(2, 2)
    model.thinker.model = torch.nn.Linear(2, 2)
    engine = _engine()
    engine._get_model_config_path()
    params = engine._build_optimizer(model)
    assert {id(p) for p in params} == {id(p) for p in model.thinker.model.parameters()}


def test_optimizer_can_train_all_thinker_parameters(backend_setup):
    model = torch.nn.Module()
    model.thinker = torch.nn.Module()
    model.thinker.visual = torch.nn.Linear(2, 2)
    model.thinker.audio_tower = torch.nn.Linear(2, 2)
    model.thinker.model = torch.nn.Linear(2, 2)
    engine = _engine()
    engine.model_config.override_config = {"freeze_vision_tower": False, "freeze_audio_tower": False}
    engine._get_model_config_path()
    params = engine._build_optimizer(model)
    assert {id(p) for p in params} == {id(p) for p in model.parameters()}


@pytest.mark.parametrize("freeze", [False, True])
def test_native_and_veomni_apply_same_explicit_tower_policy(freeze):
    def model():
        module = torch.nn.Module()
        module.thinker = torch.nn.Module()
        module.thinker.visual = torch.nn.Linear(2, 2)
        module.thinker.audio_tower = torch.nn.Linear(2, 2)
        module.thinker.model = torch.nn.Linear(2, 2)
        module.thinker.get_input_embeddings = MagicMock()
        module.thinker.set_input_embeddings = MagicMock()
        return module

    config = _engine().model_config
    config.override_config = {"freeze_vision_tower": freeze, "freeze_audio_tower": freeze}
    native, veomni = model(), model()
    with _patch_modules({_QWEN_BACKEND: qwen_backend}):
        Qwen3OmniThinkerAdapter.configure_model(native, config)
        Qwen3OmniThinkerAdapter.configure_veomni_trainable_params(veomni, config)
    assert {name for name, p in native.named_parameters() if p.requires_grad} == {
        name for name, p in veomni.named_parameters() if p.requires_grad
    }


def test_none_override_config_uses_backend_defaults():
    def model():
        module = torch.nn.Module()
        module.thinker = torch.nn.Module()
        module.thinker.visual = torch.nn.Linear(2, 2)
        module.thinker.audio_tower = torch.nn.Linear(2, 2)
        module.thinker.model = torch.nn.Linear(2, 2)
        module.thinker.get_input_embeddings = MagicMock()
        module.thinker.set_input_embeddings = MagicMock()
        return module

    config = _engine().model_config
    config.override_config = None
    native, veomni = model(), model()
    with _patch_modules({_QWEN_BACKEND: qwen_backend}):
        Qwen3OmniThinkerAdapter.configure_model(native, config)
        Qwen3OmniThinkerAdapter.configure_veomni_trainable_params(veomni, config)
    assert all(p.requires_grad for p in native.parameters())
    assert {name for name, p in veomni.named_parameters() if p.requires_grad} == {
        f"thinker.model.{name}" for name, _ in veomni.thinker.model.named_parameters()
    }


@pytest.mark.parametrize("speech_module", ["talker", "code2wav", "code_predictor", "thinker.code_predictor"])
def test_optimizer_rejects_speech_modules_even_with_has_talker_false(speech_module, backend_setup):
    model = torch.nn.Module()
    model.has_talker = False
    model.thinker = torch.nn.Module()
    owner = model.thinker if speech_module.startswith("thinker.") else model
    setattr(owner, speech_module.rsplit(".", 1)[-1], torch.nn.Linear(2, 2))
    engine = _engine()
    engine._get_model_config_path()
    with patch.object(_BaseEngine, "_build_optimizer") as build_optimizer:
        with pytest.raises(ValueError, match="Thinker-only.*" + speech_module):
            engine._build_optimizer(model)
        build_optimizer.assert_not_called()


def test_optimizer_rejects_has_talker_without_visible_speech_module(backend_setup):
    model = torch.nn.Module()
    model.has_talker = True
    engine = _engine()
    engine._get_model_config_path()
    with patch.object(_BaseEngine, "_build_optimizer") as build_optimizer:
        with pytest.raises(ValueError, match="has_talker=True"):
            engine._build_optimizer(model)
        build_optimizer.assert_not_called()


def test_another_architecture_uses_same_engine_and_replay_hooks(monkeypatch):
    calls = []

    class AnotherAdapter(OmniModelBase):
        @classmethod
        def setup_veomni(cls, model_config, engine_config):
            calls.append("setup")

        @classmethod
        def prepare_veomni_inputs(cls, model_inputs, micro_batch, model_config):
            assert model_inputs["base_transform_called"]
            calls.append("backend_inputs")
            return {"input_ids": model_inputs["input_ids"], "conditioning": 42}

        @classmethod
        def prepare_model_inputs(cls, model_inputs, micro_batch, model_config):
            calls.append("replay_inputs")
            return {**model_inputs, "trajectory": micro_batch["response_mask"]}

        @classmethod
        def configure_veomni_trainable_params(cls, module, model_config):
            calls.append("trainability")
            module.bias.requires_grad_(False)

    monkeypatch.setitem(OmniModelBase._registry, ("AnotherArchitecture", "thinker"), AnotherAdapter)
    engine = _engine("AnotherArchitecture")
    engine.model_config.hf_config.model_type = "another_model"
    assert engine._get_model_config_path() == "checkpoint"
    assert engine.model_adapter_cls is AnotherAdapter
    inputs, output_args = engine.prepare_model_inputs(_batch())
    assert set(inputs) == {"input_ids", "conditioning", "trajectory"}
    assert inputs["conditioning"] == 42
    assert output_args == {"output_metadata": True}
    model = torch.nn.Linear(2, 2)
    assert [id(p) for p in engine._build_optimizer(model)] == [id(model.weight)]
    assert calls == ["setup", "backend_inputs", "replay_inputs", "trainability"]


def test_unported_adapter_fails_before_model_loading(monkeypatch):
    class NativeOnlyAdapter(OmniModelBase):
        pass

    monkeypatch.setitem(OmniModelBase._registry, ("NativeOnly", "thinker"), NativeOnlyAdapter)
    with pytest.raises(NotImplementedError, match="NativeOnlyAdapter does not support the VeOmni backend"):
        _engine("NativeOnly")._get_model_config_path()


def test_external_adapter_uses_existing_registry_loader(monkeypatch):
    engine = _engine("ExternalArchitecture")
    engine.model_config.external_lib = "test_external_adapter"
    external_adapter = MagicMock()

    def register_external(name):
        assert name == "test_external_adapter"
        monkeypatch.setitem(OmniModelBase._registry, ("ExternalArchitecture", "thinker"), external_adapter)

    with patch("verl.utils.misc.import_utils.import_external_libs", side_effect=register_external):
        assert engine._get_model_config_path() == "checkpoint"
    external_adapter.setup_veomni.assert_called_once_with(engine.model_config, engine.engine_config)


@pytest.mark.parametrize("hook", ["prepare_veomni_inputs", "prepare_model_inputs"])
def test_rejects_invalid_adapter_input_return(hook, monkeypatch):
    class InvalidAdapter(OmniModelBase):
        @classmethod
        def setup_veomni(cls, model_config, engine_config):
            pass

    monkeypatch.setitem(OmniModelBase._registry, ("Invalid", "thinker"), InvalidAdapter)
    monkeypatch.setattr(InvalidAdapter, hook, MagicMock(return_value=None))
    engine = _engine("Invalid")
    engine._get_model_config_path()
    with pytest.raises(TypeError, match=f"{hook} must return a dict"):
        engine.prepare_model_inputs(_batch())


def test_native_qwen_adapter_does_not_require_veomni():
    model = torch.nn.Module()
    model.thinker = SimpleNamespace(
        forward=MagicMock(return_value="thinker output"),
        get_input_embeddings=MagicMock(),
        set_input_embeddings=MagicMock(),
    )
    model.talker = torch.nn.Linear(2, 2)
    model.code2wav = torch.nn.Linear(2, 2)
    model.code_predictor = torch.nn.Linear(2, 2)
    with _patch_modules({_QWEN_BACKEND: None, "veomni": None}):
        configured = Qwen3OmniThinkerAdapter.configure_model(model, _engine().model_config)
    assert configured is model
    assert configured.forward() == "thinker output"
    assert not any(hasattr(configured, name) for name in ("talker", "code2wav", "code_predictor"))


def test_opted_in_adapter_can_keep_default_inputs_and_trainability(monkeypatch):
    class PlainAdapter(OmniModelBase):
        @classmethod
        def setup_veomni(cls, model_config, engine_config):
            pass

    monkeypatch.setitem(OmniModelBase._registry, ("Plain", "thinker"), PlainAdapter)
    engine = _engine("Plain")
    engine._get_model_config_path()
    inputs, output_args = engine.prepare_model_inputs(_batch())
    assert inputs["base_transform_called"]
    torch.testing.assert_close(inputs["input_ids"], _batch()["input_ids"].values().unsqueeze(0))
    assert output_args == {"output_metadata": True}
    model = torch.nn.Linear(2, 2)
    assert {id(p) for p in engine._build_optimizer(model)} == {id(p) for p in model.parameters()}
