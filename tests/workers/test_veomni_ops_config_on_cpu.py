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
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch.distributed import fsdp
from verl.utils.config import omega_conf_to_dataclass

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


@pytest.fixture
def diffusion_engine_module(monkeypatch, diffusion_actor_module):
    _install_package_stubs(
        monkeypatch,
        (
            "verl_omni.pipelines",
            "verl_omni.workers.engine",
            "verl_omni.workers.engine.veomni",
            "verl.utils.checkpoint",
            "verl.workers.engine",
            "veomni",
            "veomni.distributed",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl.utils.checkpoint.fsdp_checkpoint_manager",
        SimpleNamespace(FSDPCheckpointManager=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.workers.engine.veomni.lora_utils",
        SimpleNamespace(_reject_veomni_moe_expert_lora=MagicMock(), _validate_veomni_lora_support=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.pipelines.utils",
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
def diffusion_engine_cls(diffusion_engine_module):
    return diffusion_engine_module.VeOmniDiffusionEngine


def test_cross_backend_lora_validates_the_engine_copy(monkeypatch, diffusion_engine_module):
    impl = diffusion_engine_module
    config = SimpleNamespace(training_backend="fsdp2", lora_rank=4)
    adapter = MagicMock()
    adapter.validate_lora_config.side_effect = ValueError("incompatible targets")
    monkeypatch.setattr(impl.DiffusionModelBase, "get_class", lambda _: adapter)

    with pytest.raises(ValueError, match="incompatible targets"):
        impl.VeOmniDiffusionEngine(config, SimpleNamespace(strategy="veomni"), None, None)

    validated = adapter.validate_lora_config.call_args.args[0]
    assert validated.training_backend == "veomni"
    assert config.training_backend == "fsdp2"


def test_fp32_sharding_and_export_with_renamed_keys(
    monkeypatch, tmp_path, diffusion_actor_module, diffusion_engine_module
):
    impl = diffusion_engine_module
    model = torch.nn.Module()
    model.dit = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2) for name in ("proj", "other")})
    adapter = SimpleNamespace(
        veomni_fp32_modules=("dit.proj",),
        veomni_export_weight_keys=lambda params, module: {k.removeprefix("dit."): v for k, v in params.items()},
    )
    monkeypatch.setattr(impl.DiffusionModelBase, "get_class", lambda _: adapter)
    monkeypatch.setitem(
        sys.modules, "veomni.arguments", SimpleNamespace(MixedPrecisionConfig=SimpleNamespace, OptimizerConfig=object)
    )
    monkeypatch.setattr(impl, "get_device_id", lambda: "cpu")
    impl.build_foundation_model.return_value = model
    impl.build_activation_offloading_context.return_value = (None, None)
    shard = MagicMock()
    monkeypatch.setattr(fsdp, "fully_shard", shard)

    def parallelize(module, **kwargs):
        shard.assert_called_once()
        assert shard.call_args.args[0] is module.dit.proj
        assert shard.call_args.kwargs["mp_policy"].param_dtype == torch.float32
        return module

    impl.build_parallelize_model.side_effect = parallelize
    engine = object.__new__(impl.VeOmniDiffusionEngine)
    engine.engine_config = diffusion_actor_module.VeOmniDiffusionEngineConfig(forward_only=True, model_dtype="bfloat16")
    engine.model_config = SimpleNamespace(enable_gradient_checkpointing=False)
    engine._parallel_state = SimpleNamespace(fsdp_mesh=object())
    engine._is_lora = engine._is_offload_param = False
    engine._build_ops_config = lambda: None
    engine._get_veomni_model_paths = lambda: (str(tmp_path), str(tmp_path))
    engine._build_model_optimizer()

    params, _ = engine.get_per_tensor_param()
    assert {name: tensor.dtype for name, tensor in params} == {
        "transformer.proj.weight": torch.float32,
        "transformer.proj.bias": torch.float32,
        "transformer.other.weight": torch.bfloat16,
        "transformer.other.bias": torch.bfloat16,
    }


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
    ("overrides", "expected_fused"),
    [([], True), (["actor_rollout_ref.actor.optim.fused=False"], False)],
    ids=["default", "actor-override"],
)
def test_veomni_fused_adamw_default_and_actor_override(diffusion_actor_module, overrides, expected_fused):
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=["diffusion/model_engine=veomni_diffusion", *overrides],
        )

    actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor.optim)
    ref = omega_conf_to_dataclass(cfg.actor_rollout_ref.ref.optim)
    assert isinstance(actor, diffusion_actor_module.VeOmniDiffusionOptimizerConfig)
    assert actor.fused is expected_fused
    assert ref.fused is True


@pytest.mark.parametrize(("role", "other_role"), [("actor", "ref"), ("ref", "actor")])
def test_diffusion_veomni_yaml_keeps_mlp_overrides_local_to_role(diffusion_actor_module, role, other_role):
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
