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
"""CPU tests for VeOmni diffusion configuration, adapter hooks and backend smoke helpers."""

import importlib.util
import sys
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import NonTensorStack, TensorDict, get_defaults_to_none, set_get_defaults_to_none
from verl.utils.misc.config import omega_conf_to_dataclass

_ROOT = Path(__file__).resolve().parents[2]


def _load_source(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_package_stubs(monkeypatch, names: tuple[str, ...]) -> dict[str, ModuleType]:
    modules: dict[str, ModuleType] = {}
    for name in names:
        pkg = ModuleType(name)
        pkg.__path__ = [str(_ROOT / name.replace(".", "/"))]
        monkeypatch.setitem(sys.modules, name, pkg)
        modules[name] = pkg
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = sys.modules.get(parent_name)
            if parent is not None:
                monkeypatch.setattr(parent, attr_name, pkg, raising=False)
    return modules


@pytest.fixture
def diffusion_actor_module(monkeypatch):
    packages = _install_package_stubs(
        monkeypatch,
        (
            "verl_omni",
            "verl_omni.workers",
            "verl_omni.workers.config",
            "verl_omni.workers.config.diffusion",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.workers.config.diffusion.model",
        SimpleNamespace(DiffusionModelConfig=object),
    )
    module = _load_source(
        "verl_omni.workers.config.diffusion.actor",
        "verl_omni/workers/config/diffusion/actor.py",
    )
    monkeypatch.setitem(sys.modules, "verl_omni.workers.config.diffusion.actor", module)
    for name in module.__all__:
        setattr(packages["verl_omni.workers.config.diffusion"], name, getattr(module, name))
        setattr(packages["verl_omni.workers.config"], name, getattr(module, name))
    return module


class _FSDPCheckpointManager:
    def __init__(self, model, **kwargs):
        self.model = model


@pytest.fixture
def diffusion_engine_module(monkeypatch, diffusion_actor_module):
    _install_package_stubs(
        monkeypatch,
        (
            "verl_omni.pipelines",
            "verl_omni.workers.engine",
            "verl_omni.workers.engine.veomni",
            "verl.workers.engine.fsdp.utils",
            "verl.workers.engine",
            "veomni",
            "veomni.distributed",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.engine.fsdp.utils.checkpoint_manager",
        SimpleNamespace(FSDPCheckpointManager=_FSDPCheckpointManager),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.workers.engine.veomni.lora_utils",
        SimpleNamespace(_reject_veomni_moe_expert_lora=MagicMock(), _validate_veomni_lora_support=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.workers.utils.diffusion",
        SimpleNamespace(
            build_scheduler=MagicMock(),
            forward_and_sample_previous_step=MagicMock(),
            prepare_model_inputs=MagicMock(),
        ),
    )
    monkeypatch.setattr(sys.modules["verl_omni.workers.config"], "DiffusionModelConfig", object, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "veomni.distributed.offloading",
        SimpleNamespace(
            build_activation_offloading_context=MagicMock(),
            load_model_to_gpu=MagicMock(),
            load_optimizer=MagicMock(),
            offload_model_to_cpu=MagicMock(),
            offload_optimizer=MagicMock(),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "veomni.distributed.parallel_state",
        SimpleNamespace(get_parallel_state=MagicMock(), use_parallel_state=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "veomni.distributed.torch_parallelize",
        SimpleNamespace(build_parallelize_model=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "veomni.models",
        SimpleNamespace(build_foundation_model=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "veomni.optim",
        SimpleNamespace(build_lr_scheduler=MagicMock(), build_optimizer=MagicMock()),
    )
    registry = MagicMock()
    registry.register.return_value = lambda cls: cls
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.engine.base",
        SimpleNamespace(BaseEngine=object, BaseEngineCtx=object, EngineRegistry=registry),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.engine.utils",
        SimpleNamespace(
            enable_full_determinism=MagicMock(),
            prepare_micro_batches=MagicMock(),
        ),
    )
    return _load_source(
        "veomni_diffusion_impl_ops_test",
        "verl_omni/workers/engine/veomni/diffusion_impl.py",
    )


@pytest.fixture
def diffusion_engine_cls(diffusion_engine_module, monkeypatch):
    engine_cls = diffusion_engine_module.VeOmniDiffusionEngine
    # Tests constructing engines without __init__ use the default adapter.
    monkeypatch.setattr(engine_cls, "_adapter", diffusion_engine_module.DiffusionModelBase, raising=False)
    return engine_cls


def test_diffusion_rejects_ulysses_before_mesh_setup(diffusion_actor_module, diffusion_engine_cls, monkeypatch):
    message = "VeOmni diffusion backend does not support Ulysses SP"
    with pytest.raises(NotImplementedError, match=message):
        diffusion_actor_module.VeOmniDiffusionEngineConfig(ulysses_parallel_size=2)

    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(AcceleratorConfig=object, FSDPConfig=object))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = SimpleNamespace(ulysses_parallel_size=2)
    with pytest.raises(NotImplementedError, match=message):
        engine._init_device_mesh()


def test_engine_validates_adapter_before_device_setup(monkeypatch, diffusion_engine_module):
    impl = diffusion_engine_module
    adapter = MagicMock()
    adapter.validate_engine_config.side_effect = ValueError("incompatible precision")
    monkeypatch.setattr(impl.DiffusionModelBase, "get_class", lambda _: adapter)
    config = SimpleNamespace(lora_rank=0, lora_adapter_path=None)
    engine_config = object()
    with pytest.raises(ValueError, match="incompatible precision"):
        impl.VeOmniDiffusionEngine(config, engine_config, None, None)
    adapter.validate_engine_config.assert_called_once_with(engine_config)


def test_engine_checkpoint_manager_reads_veomni_lora_settings(diffusion_engine_module):
    lora_config = SimpleNamespace(r=4, lora_alpha=16.0, task_type=None)
    module = SimpleNamespace(veomni_lora_config={"default": lora_config}, get_lora_config=lambda: lora_config)
    engine = MagicMock(module=module)
    diffusion_engine_module.VeOmniDiffusionEngine.initialize(engine)
    meta = engine.checkpoint_manager._get_lora_train_meta(module)
    assert meta == {"r": 4, "lora_alpha": 16, "task_type": None}
    assert isinstance(meta["lora_alpha"], int)
    assert engine.checkpoint_manager._has_lora()


def test_engine_checkpoint_manager_without_lora(diffusion_engine_module):
    engine = MagicMock(module=SimpleNamespace())
    diffusion_engine_module.VeOmniDiffusionEngine.initialize(engine)
    assert not engine.checkpoint_manager._has_lora()
    assert engine.checkpoint_manager._get_lora_train_meta(engine.module) is None


@pytest.mark.parametrize(
    "operation,has_optimizer,optimizer_offload",
    [
        ("save_checkpoint", True, True),
        ("load_checkpoint", True, True),
        ("load_checkpoint", False, True),
        ("load_checkpoint", True, False),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("param_offload", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_checkpoint_restores_offload_state(
    monkeypatch, diffusion_engine_module, operation, has_optimizer, optimizer_offload, device, param_offload, failed
):
    impl = diffusion_engine_module
    events = MagicMock()
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(impl, "load_model_to_gpu", events.load_model)
    monkeypatch.setattr(impl, "offload_model_to_cpu", events.offload_model)
    monkeypatch.setattr(impl, "offload_optimizer", events.offload_optimizer)
    monkeypatch.setattr(impl, "aggressive_empty_cache", MagicMock())
    monkeypatch.setattr(torch.distributed, "barrier", events.barrier)
    engine = object.__new__(impl.VeOmniDiffusionEngine)
    engine.module = torch.nn.Linear(2, 2, device=device)
    engine.optimizer = object() if has_optimizer else None
    engine._is_offload_param = param_offload
    engine._is_offload_optimizer = optimizer_offload
    engine.checkpoint_manager = events.manager

    if failed:
        error = RuntimeError("checkpoint failed")
        getattr(events.manager, operation).side_effect = error
        with pytest.raises(RuntimeError) as raised:
            getattr(engine, operation)("checkpoint")
        assert raised.value is error
    else:
        getattr(engine, operation)("checkpoint")

    expected = [call.load_model(engine.module, "cpu")] if device == "cpu" else []
    if operation == "save_checkpoint":
        expected.append(
            call.manager.save_checkpoint(local_path="checkpoint", hdfs_path=None, global_step=0, max_ckpt_to_keep=None)
        )
    else:
        expected.append(
            call.manager.load_checkpoint(local_path="checkpoint", hdfs_path=None, del_local_after_load=True)
        )
    if not failed:
        expected.append(call.barrier())
    if device == "cpu" or param_offload:
        expected.append(call.offload_model(engine.module))
    if operation == "load_checkpoint" and has_optimizer and optimizer_offload:
        expected.append(call.offload_optimizer(engine.optimizer))
    assert events.mock_calls == expected


@pytest.mark.parametrize("ignored_types", [None, ()])
def test_empty_mixed_precision_exclusions_use_default_dtype(diffusion_engine_module, ignored_types):
    module = torch.nn.Linear(2, 2)
    module.get_ignore_modules_in_mixed_precision = lambda: ignored_types
    assert diffusion_engine_module.DiffusionModelBase.veomni_export_fp32_module_names(module) == set()


@pytest.mark.parametrize("override", [False, True])
def test_engine_discovers_fp32_modules_before_sharding(
    monkeypatch, tmp_path, diffusion_engine_module, diffusion_actor_module, override
):
    impl = diffusion_engine_module
    monkeypatch.setitem(
        sys.modules, "veomni.arguments", SimpleNamespace(MixedPrecisionConfig=SimpleNamespace, OptimizerConfig=object)
    )
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    impl.build_activation_offloading_context.return_value = (None, None)

    class Transformer(torch.nn.Module):
        def get_ignore_modules_in_mixed_precision(self):
            impl.build_parallelize_model.assert_not_called()
            return (torch.nn.Linear,)

    class Adapter(impl.DiffusionModelBase):
        @classmethod
        def veomni_export_fp32_module_names(cls, transformer):
            impl.build_parallelize_model.assert_not_called()
            assert transformer is module
            return {"norm"}

    module = Transformer()
    module.heads = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
    module.norm = torch.nn.LayerNorm(2)
    impl.build_foundation_model.return_value = module
    impl.build_parallelize_model.return_value = module

    adapter = Adapter if override else impl.DiffusionModelBase
    monkeypatch.setattr(impl.DiffusionModelBase, "get_class", lambda _: adapter)
    monkeypatch.setattr(impl.VeOmniDiffusionEngine, "_init_device_mesh", lambda self: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    model_config = SimpleNamespace(lora_rank=0, lora_adapter_path=None, enable_gradient_checkpointing=False)
    engine_config = diffusion_actor_module.VeOmniDiffusionEngineConfig(forward_only=True)
    engine = impl.VeOmniDiffusionEngine(model_config, engine_config, None, None)
    assert engine._fp32_modules == set()
    engine._parallel_state = None
    engine._get_veomni_model_paths = lambda: ("other-config", str(tmp_path))
    engine._build_ops_config = lambda: None
    engine._build_model_optimizer()
    params, _ = engine.get_per_tensor_param()
    weights = dict(params)
    head_dtype = torch.bfloat16 if override else torch.float32
    assert weights["transformer.heads.0.weight"].dtype == head_dtype
    assert weights["transformer.heads.1.bias"].dtype == head_dtype
    assert weights["transformer.norm.weight"].dtype == (torch.float32 if override else torch.bfloat16)


@pytest.mark.parametrize("param_offload", [False, True])
def test_export_base_then_adapter_with_renamed_keys(monkeypatch, diffusion_engine_module, param_offload):
    impl = diffusion_engine_module
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    model = torch.nn.Module()
    model.dit = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2) for name in ("proj", "other")})
    model.dit.proj.child = torch.nn.Linear(2, 2, bias=False)
    model.dit.wrapped = torch.nn.ModuleDict({"base_layer": torch.nn.Linear(2, 2)})
    model.dit.register_buffer("ids", torch.arange(2))
    model.dit.other.register_buffer("scale", torch.tensor([1.0001]))
    model.dit.alias = torch.nn.ModuleDict({"base_layer": torch.nn.Module()})
    model.dit.alias.base_layer.register_buffer("shared_scale", model.dit.other.scale)
    model.dit.other.register_buffer("cache", torch.ones(2), persistent=False)
    model.dit.other.register_buffer("offset", torch.ones(2, dtype=torch.float16))
    peft = MagicMock()
    peft.get_base_model.return_value = model
    config = MagicMock()
    config.to_peft_dict.return_value = {"r": 2}
    state = {"base_model.model.dit.wrapped.lora_A.weight": torch.ones(2, 2)}
    monkeypatch.setitem(
        sys.modules, "veomni.lora.state_dict", SimpleNamespace(get_lora_state_dict=lambda *a, **kw: state)
    )

    class Adapter(impl.DiffusionModelBase):
        @classmethod
        def veomni_export_weight_keys(cls, params, module):
            assert params, "Unexpected empty weight mapping"
            assert not any(".base_layer." in key for key in params)
            return {k.removeprefix("dit."): v for k, v in params.items()}

    engine = object.__new__(impl.VeOmniDiffusionEngine)
    engine.module = peft
    engine.engine_config = SimpleNamespace(model_dtype="bfloat16")
    engine._adapter = Adapter
    engine._is_lora = True
    engine._is_offload_param = param_offload
    engine._fp32_modules = {"dit.proj", "dit.wrapped.base_layer"}
    engine._get_lora_model_and_config = lambda _: (peft, config)
    base, metadata = engine.get_per_tensor_param()
    assert metadata == {"r": 2}
    assert {k: v.dtype for k, v in base} == {
        "transformer.proj.weight": torch.float32,
        "transformer.proj.bias": torch.float32,
        "transformer.proj.child.weight": torch.bfloat16,
        "transformer.other.weight": torch.bfloat16,
        "transformer.other.bias": torch.bfloat16,
        "transformer.wrapped.weight": torch.float32,
        "transformer.wrapped.bias": torch.float32,
        "transformer.alias.shared_scale": torch.float32,
        "transformer.ids": torch.int64,
        "transformer.other.scale": torch.float32,
        "transformer.other.offset": torch.bfloat16,
    }
    impl.load_model_to_gpu.assert_called_once_with(peft, "cpu")
    if param_offload:
        impl.offload_model_to_cpu.assert_called_once_with(peft)
    else:
        impl.offload_model_to_cpu.assert_not_called()
    impl.load_model_to_gpu.reset_mock()
    impl.offload_model_to_cpu.reset_mock()

    peft.get_base_model.reset_mock()
    update, _ = engine.get_per_tensor_param(base_sync_done=True)
    peft.get_base_model.assert_not_called()
    assert {k: v.dtype for k, v in update} == {"transformer.wrapped.lora_A.weight": torch.bfloat16}
    if param_offload:
        impl.load_model_to_gpu.assert_not_called()
        impl.offload_model_to_cpu.assert_called_once_with(peft)
    else:
        impl.load_model_to_gpu.assert_called_once_with(peft, "cpu")
        impl.offload_model_to_cpu.assert_not_called()


def test_offloaded_shard_moves_before_gather_and_uses_default_mapping(monkeypatch, diffusion_engine_module):
    impl = diffusion_engine_module
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    events = []

    class Shard:
        def to(self, device, non_blocking):
            events.append(("to", device))
            return self

        def full_tensor(self):
            events.append("gather")
            return torch.ones(1)

    monkeypatch.setattr(impl, "DTensor", Shard)
    impl.offload_model_to_cpu.side_effect = lambda module: events.append("offload")
    engine = object.__new__(impl.VeOmniDiffusionEngine)
    engine.engine_config = SimpleNamespace(model_dtype="bfloat16")
    engine._adapter = impl.DiffusionModelBase
    engine._is_lora = False
    engine._is_offload_param = True
    engine.module = torch.nn.Module()
    engine.module._checkpoint_conversion_mapping = {"^": "wrapped_"}
    scale = torch.tensor([1.0001])
    engine.module.register_buffer("wrapped_cache", scale, persistent=False)
    engine.module.register_buffer("wrapped_scale", scale)
    state = engine.module.state_dict()
    engine.module.state_dict = lambda: {**state, "wrapped_proj.weight": Shard()}
    engine._fp32_modules = engine._adapter.veomni_export_fp32_module_names(engine.module)
    params, _ = engine.get_per_tensor_param()
    weights = dict(params)
    assert set(weights) == {"transformer.scale", "transformer.proj.weight"}
    torch.testing.assert_close(weights["transformer.scale"], engine.module.wrapped_scale, rtol=0, atol=0)
    assert weights["transformer.proj.weight"].dtype == torch.bfloat16
    assert events == ["offload", ("to", "cpu"), "gather"]


@dataclass
class _OpsConfig:
    attn_implementation: str | None = "flash_attention_2"
    moe_implementation: str | None = None
    cross_entropy_loss_implementation: str | None = None
    rms_norm_implementation: str | None = None
    gated_mlp_implementation: str | None = None
    rotary_pos_emb_implementation: str | None = None
    load_balancing_loss_implementation: str | None = None


@pytest.mark.parametrize(
    ("engine_overrides", "expected_mlp"),
    [
        ({}, "eager"),
        ({"swiglu_mlp_implementation": "liger_kernel"}, "liger_kernel"),
        ({"gated_mlp_implementation": "liger_kernel"}, "liger_kernel"),
        ({"gated_mlp_implementation": "eager", "swiglu_mlp_implementation": "liger_kernel"}, "eager"),
        ({"gated_mlp_implementation": "liger_kernel", "swiglu_mlp_implementation": "eager"}, "liger_kernel"),
    ],
    ids=["default", "legacy-only", "canonical-only", "explicit-eager-wins", "explicit-liger-wins"],
)
def test_build_ops_config_resolves_gated_and_swiglu_fields(
    monkeypatch, diffusion_actor_module, diffusion_engine_cls, engine_overrides, expected_mlp
):
    config = diffusion_actor_module.VeOmniDiffusionEngineConfig(**engine_overrides)
    assert config.gated_mlp_implementation == engine_overrides.get("gated_mlp_implementation")
    assert config.swiglu_mlp_implementation == engine_overrides.get("swiglu_mlp_implementation")

    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsConfig))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = config
    assert engine._build_ops_config().gated_mlp_implementation == expected_mlp


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ([], ((0.9, 0.95), 1e-8, True)),
        (["betas=[0.9,0.999]", "eps=1e-6", "fused=False"], ((0.9, 0.999), 1e-6, False)),
    ],
)
def test_veomni_adamw_options_reach_optimizer(
    monkeypatch, tmp_path, diffusion_actor_module, diffusion_engine_cls, overrides, expected
):
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "diffusion/model_engine=veomni_diffusion",
                "actor_rollout_ref.actor.optim.total_training_steps=2",
                *[f"actor_rollout_ref.actor.optim.{item}" for item in overrides],
            ],
        )
    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.optim)
    ref = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref.optim)
    assert isinstance(actor, diffusion_actor_module.VeOmniDiffusionOptimizerConfig)
    assert (tuple(ref.betas), ref.eps, ref.fused) == ((0.9, 0.95), 1e-8, True)

    def optim_config(**kwargs):
        return SimpleNamespace(no_decay_modules=[], no_decay_params=[], **kwargs)

    monkeypatch.setitem(
        sys.modules,
        "veomni.arguments",
        SimpleNamespace(MixedPrecisionConfig=SimpleNamespace, OptimizerConfig=optim_config),
    )
    sys.modules["veomni.distributed.offloading"].build_activation_offloading_context.return_value = (None, None)
    engine = object.__new__(diffusion_engine_cls)
    engine.optimizer_config = actor
    engine.engine_config = diffusion_actor_module.VeOmniDiffusionEngineConfig(forward_only=False)
    engine.model_config = SimpleNamespace(enable_gradient_checkpointing=False)
    engine._parallel_state = None
    engine._build_veomni_lora_config = lambda: None
    engine._build_ops_config = lambda: None
    engine._get_veomni_model_paths = lambda: (str(tmp_path), str(tmp_path))
    engine._build_scheduler = lambda: None
    engine._build_model_optimizer()
    options = sys.modules["veomni.optim"].build_optimizer.call_args.kwargs
    assert (options["betas"], options["eps"], options["fused"]) == expected


def test_default_veomni_config_attention_matches_rollout_default(diffusion_actor_module):
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=["diffusion/model_engine=veomni_diffusion"],
        )
    assert cfg.actor_rollout_ref.actor.veomni_config.attn_implementation == "flash_attention_3_hub"
    assert cfg.actor_rollout_ref.ref.veomni_config.attn_implementation == "flash_attention_3_hub"
    assert cfg.actor_rollout_ref.rollout.rollout_attn_backend == "FLASH_ATTN_3_HUB"
    assert diffusion_actor_module.VeOmniDiffusionEngineConfig().attn_implementation == "eager"


@pytest.mark.parametrize(("role", "other_role"), [("actor", "ref"), ("ref", "actor")])
def test_diffusion_veomni_yaml_keeps_mlp_overrides_local_to_role(monkeypatch, diffusion_actor_module, role, other_role):
    kernels_stub = ModuleType("kernels")
    kernels_stub.__spec__ = ModuleSpec("kernels", loader=None)
    monkeypatch.setitem(sys.modules, "kernels", kernels_stub)
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "diffusion/model_engine=veomni_diffusion",
                f"actor_rollout_ref.{role}.veomni_config.gated_mlp_implementation=eager",
                f"actor_rollout_ref.{role}.veomni_config.swiglu_mlp_implementation=liger_kernel",
            ],
        )

    parsed = omega_conf_to_dataclass(cfg.actor_rollout_ref[role].veomni_config)
    assert isinstance(parsed, diffusion_actor_module.VeOmniDiffusionEngineConfig)
    assert parsed.gated_mlp_implementation == "eager"
    assert parsed.swiglu_mlp_implementation == "liger_kernel"
    other = cfg.actor_rollout_ref[other_role].veomni_config
    assert other.gated_mlp_implementation is None
    assert other.swiglu_mlp_implementation is None


@pytest.mark.parametrize(
    ("legacy_fields", "expected_mlp"),
    [({}, "eager"), ({"swiglu_mlp_implementation": "liger_kernel"}, "liger_kernel")],
    ids=["missing-both", "legacy-only"],
)
def test_build_ops_config_accepts_missing_mlp_fields(monkeypatch, diffusion_engine_cls, legacy_fields, expected_mlp):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsConfig))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = SimpleNamespace(attn_implementation="eager", **legacy_fields)
    assert engine._build_ops_config().gated_mlp_implementation == expected_mlp


@pytest.mark.parametrize("requested", ["flash_attention_2", "flash_attention_3"])
def test_build_ops_config_accepts_local_flash_attention_backends(monkeypatch, diffusion_engine_cls, requested):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsConfig))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = SimpleNamespace(attn_implementation=requested)
    assert engine._build_ops_config().attn_implementation == requested


def test_build_ops_config_gates_veomni_eager_on_veomni_version(
    monkeypatch, diffusion_engine_module, diffusion_engine_cls
):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsConfig))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = SimpleNamespace(attn_implementation="veomni_eager")

    monkeypatch.setattr(diffusion_engine_module, "_veomni_supports_veomni_eager", lambda: False)
    with pytest.raises(ValueError, match="not supported by the VeOmni diffusion engine"):
        engine._build_ops_config()

    monkeypatch.setattr(diffusion_engine_module, "_veomni_supports_veomni_eager", lambda: True)
    assert engine._build_ops_config().attn_implementation == "veomni_eager"


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.1.14", False),
        ("0.1.15rc1", False),
        ("0.1.15.dev0", False),
        ("0.1.15", True),
        ("0.1.15.post1", True),
        ("0.1.16.dev0", True),
        ("not-a-version", False),
        (None, False),
        ("", False),
    ],
)
def test_veomni_eager_requires_veomni_015(monkeypatch, diffusion_engine_module, version, expected):
    monkeypatch.setattr(diffusion_engine_module.importlib.metadata, "version", lambda _: version)
    assert diffusion_engine_module._veomni_supports_veomni_eager() is expected


def test_veomni_eager_rejects_version_parse_value_error(monkeypatch, diffusion_engine_module):
    monkeypatch.setattr(diffusion_engine_module.importlib.metadata, "version", lambda _: "0.1.15")

    def reject_version(_):
        raise ValueError("cannot parse version")

    monkeypatch.setattr(diffusion_engine_module, "Version", reject_version)
    assert diffusion_engine_module._veomni_supports_veomni_eager() is False


def test_backend_check_requests_unnamed_ep_mesh(monkeypatch):
    """Check the smoke script's configuration even in CPU jobs without VeOmni."""
    init = MagicMock()
    arguments = SimpleNamespace(
        AcceleratorConfig=SimpleNamespace, FSDPConfig=SimpleNamespace, OpsImplementationConfig=_OpsConfig
    )
    monkeypatch.setitem(sys.modules, "veomni.arguments", arguments)
    monkeypatch.setitem(
        sys.modules,
        "veomni.distributed",
        SimpleNamespace(parallel_state=SimpleNamespace(init_parallel_state_from_config=init)),
    )
    for module in ("build_qwen3_omni_tiny_random", "veomni.models.auto", "verl_omni.workers.engine.veomni.omni_impl"):
        monkeypatch.setitem(sys.modules, module, MagicMock())

    smoke = _load_source("qwen3_omni_backend_check", "tests/special_e2e/check_qwen3_omni_veomni_backend.py")
    smoke._init_parallel_state()

    init.assert_called_once_with(
        SimpleNamespace(
            dp_replicate_size=1,
            dp_shard_size=2,
            ep_size=2,
            ulysses_size=1,
            fsdp_config=SimpleNamespace(fsdp_mode="fsdp2"),
        ),
        name=None,
    )


def test_veomni_diffusion_registers_both_devices(diffusion_engine_cls):
    registry = sys.modules["verl.workers.engine.base"].EngineRegistry
    registry.register.assert_called_once_with(model_type="diffusion_model", backend=["veomni"], device=["cuda", "npu"])


@pytest.fixture
def input_engine(diffusion_engine_cls):
    engine = object.__new__(diffusion_engine_cls)
    engine.module = object()
    engine.model_config = object()
    engine.use_ulysses_sp = False
    return engine


@pytest.mark.parametrize("negative", ["absent", "both", "embeds", "mask"])
def test_optional_negative_embeddings_reach_adapter(input_engine, negative):
    batch = TensorDict(
        {
            "all_latents": torch.zeros(1, 2, 4),
            "all_timesteps": torch.ones(1, 1),
            "prompt_embeds": torch.zeros(1, 2, 4),
            "prompt_embeds_mask": torch.ones(1, 2, dtype=torch.bool),
        },
        batch_size=[1],
    )
    if negative in ("both", "embeds"):
        batch["negative_prompt_embeds"] = torch.ones_like(batch["prompt_embeds"])
    if negative in ("both", "mask"):
        batch["negative_prompt_embeds_mask"] = torch.zeros_like(batch["prompt_embeds_mask"])
    previous = get_defaults_to_none()
    try:
        set_get_defaults_to_none(False)
        input_engine.prepare_model_inputs(batch, step=0)
    finally:
        set_get_defaults_to_none(previous)
    args = sys.modules["verl_omni.workers.utils.diffusion"].prepare_model_inputs.call_args.kwargs
    assert args["negative_prompt_embeds"] is batch.get("negative_prompt_embeds", None)
    assert args["negative_prompt_embeds_mask"] is batch.get("negative_prompt_embeds_mask", None)


def test_prompt_lookup_preserves_non_tensor_values_after_slicing(input_engine):
    batch = TensorDict({"all_latents": torch.zeros(2, 2, 4), "all_timesteps": torch.ones(2, 1)}, batch_size=[2])
    prompts = [torch.ones(2, 3), torch.zeros(1, 3)]
    videos = [torch.ones(1, 3, 4), torch.zeros(1, 2, 4)]
    batch["prompt_embeds"] = NonTensorStack(*prompts)
    batch["condition_video_rows"] = NonTensorStack(*videos)
    micro_batch = batch[1:]
    micro_batch.set_non_tensor("negative_prompt_embeds", prompts[:1])

    input_engine.prepare_model_inputs(micro_batch, step=0)

    args = sys.modules["verl_omni.workers.utils.diffusion"].prepare_model_inputs.call_args.kwargs
    assert len(args["prompt_embeds"]) == 1
    assert args["prompt_embeds"][0] is prompts[1]
    assert args["negative_prompt_embeds"][0] is prompts[0]
    assert args["prompt_embeds_mask"] is None
    assert args["micro_batch"]["condition_video_rows"][0] is videos[1]


@pytest.mark.parametrize("modality", ["video", "audio", "image"])
def test_condition_rows_reach_adapter_without_prompts(input_engine, modality):
    key = f"condition_{modality}_rows"
    rows = [torch.ones(2, 3), torch.full((1, 3), 2.0)]
    masks = [torch.ones(len(row), dtype=torch.bool) for row in rows]
    batch = TensorDict(
        {
            "all_latents": torch.zeros(2, 2, 4),
            "all_timesteps": torch.ones(2, 1),
            key: torch.nested.nested_tensor(rows, layout=torch.jagged),
            f"{key}_mask": torch.nested.nested_tensor(masks, layout=torch.jagged),
            f"condition_{modality}_row_count": torch.tensor([[2], [1]]),
        },
        batch_size=[2],
    )

    input_engine.prepare_model_inputs(batch, step=0)

    args = sys.modules["verl_omni.workers.utils.diffusion"].prepare_model_inputs.call_args.kwargs
    assert args["prompt_embeds"] is args["prompt_embeds_mask"] is None
    restored = args["micro_batch"]
    torch.testing.assert_close(restored[key], torch.nn.utils.rnn.pad_sequence(rows, batch_first=True))
    torch.testing.assert_close(restored[f"{key}_mask"], torch.tensor([[True, True], [True, False]]))


def test_invalid_condition_rows_fail_before_adapter_dispatch(input_engine):
    batch = TensorDict(
        {
            "all_latents": torch.zeros(1, 2, 4),
            "all_timesteps": torch.ones(1, 1),
            "condition_audio_rows": torch.nested.nested_tensor([torch.ones(2, 3)], layout=torch.jagged),
        },
        batch_size=[1],
    )
    with pytest.raises(ValueError, match="requires a nested condition_audio_rows_mask"):
        input_engine.prepare_model_inputs(batch, step=0)

    batch["condition_audio_rows"] = torch.ones(1, 2, 3)
    batch["condition_audio_rows_mask"] = torch.nested.nested_tensor([torch.ones(2)], layout=torch.jagged)
    with pytest.raises(ValueError, match="requires a dense condition_audio_rows_mask"):
        input_engine.prepare_model_inputs(batch, step=0)

    batch["condition_audio_rows_mask"] = torch.tensor([[True, False]])
    batch["condition_audio_row_count"] = torch.tensor([2])
    with pytest.raises(ValueError, match="do not match condition_audio_row_count"):
        input_engine.prepare_model_inputs(batch, step=0)
    sys.modules["verl_omni.workers.utils.diffusion"].prepare_model_inputs.assert_not_called()
