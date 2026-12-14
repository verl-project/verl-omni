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
"""CPU tests for VeOmni gated_mlp_implementation dual-compat and backend smoke helpers."""

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hydra import compose, initialize_config_dir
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
def diffusion_engine_cls(monkeypatch, diffusion_actor_module):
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
    patch_mod = _load_source(
        "verl_omni.workers.engine.veomni.patch",
        "verl_omni/workers/engine/veomni/patch.py",
    )
    monkeypatch.setitem(sys.modules, "verl_omni.workers.engine.veomni.patch", patch_mod)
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
    impl_mod = _load_source(
        "veomni_diffusion_impl_ops_test",
        "verl_omni/workers/engine/veomni/diffusion_impl.py",
    )
    return impl_mod.VeOmniDiffusionEngine


@dataclass
class _OpsV0112:
    attn_implementation: str = "flash_attention_2"
    moe_implementation: str = "fused_triton"
    cross_entropy_loss_implementation: str = "liger_kernel"
    rms_norm_implementation: str = "liger_kernel"
    swiglu_mlp_implementation: str = "liger_kernel"
    rotary_pos_emb_implementation: str = "liger_kernel"
    load_balancing_loss_implementation: str = "triton"


@dataclass
class _OpsV0114:
    attn_implementation: str | None = "flash_attention_2"
    moe_implementation: str | None = None
    cross_entropy_loss_implementation: str | None = None
    rms_norm_implementation: str | None = None
    gated_mlp_implementation: str | None = None
    rotary_pos_emb_implementation: str | None = None
    load_balancing_loss_implementation: str | None = None

    @staticmethod
    def normalize_hub_attention_backend(name: str) -> str:
        return name


@dataclass
class _LegacyVerlEngineConfig:
    attn_implementation: str = "flash_attention_2"
    moe_implementation: str = "fused"
    cross_entropy_loss_implementation: str = "eager"
    rms_norm_implementation: str = "eager"
    swiglu_mlp_implementation: str = "eager"
    rotary_pos_emb_implementation: str = "eager"
    load_balancing_loss_implementation: str = "eager"


@dataclass
class _DualVerlEngineConfig(_LegacyVerlEngineConfig):
    gated_mlp_implementation: str = "eager"


def test_diffusion_engine_config_accepts_gated_and_legacy_mlp_aliases(diffusion_actor_module):
    cfg_cls = diffusion_actor_module.VeOmniDiffusionEngineConfig

    default_cfg = cfg_cls()
    assert default_cfg.gated_mlp_implementation is None
    assert default_cfg.swiglu_mlp_implementation is None

    canonical = cfg_cls(gated_mlp_implementation="liger_kernel")
    assert canonical.gated_mlp_implementation == "liger_kernel"
    assert canonical.swiglu_mlp_implementation is None

    legacy = cfg_cls(swiglu_mlp_implementation="liger_kernel")
    assert legacy.gated_mlp_implementation is None
    assert legacy.swiglu_mlp_implementation == "liger_kernel"

    overridden = cfg_cls(gated_mlp_implementation="eager", swiglu_mlp_implementation="liger_kernel")
    assert overridden.gated_mlp_implementation == "eager"
    assert overridden.swiglu_mlp_implementation == "liger_kernel"


@pytest.mark.parametrize(
    ("ops_cls", "target_field"),
    [
        (_OpsV0112, "swiglu_mlp_implementation"),
        (_OpsV0114, "gated_mlp_implementation"),
    ],
    ids=["veomni-0.1.12", "veomni-0.1.14"],
)
@pytest.mark.parametrize(
    ("extra_overrides", "expected_gated", "expected_swiglu", "expected_mlp"),
    [
        ([], None, None, "eager"),
        (
            ["actor_rollout_ref.actor.veomni_config.swiglu_mlp_implementation=liger_kernel"],
            None,
            "liger_kernel",
            "liger_kernel",
        ),
        (
            [
                "actor_rollout_ref.actor.veomni_config.swiglu_mlp_implementation=liger_kernel",
                "actor_rollout_ref.actor.veomni_config.gated_mlp_implementation=eager",
            ],
            "eager",
            "liger_kernel",
            "eager",
        ),
        (
            [
                "actor_rollout_ref.actor.veomni_config.swiglu_mlp_implementation=liger_kernel",
                "actor_rollout_ref.actor.veomni_config.gated_mlp_implementation=triton",
            ],
            "triton",
            "liger_kernel",
            "triton",
        ),
    ],
    ids=["default", "legacy-only", "inherited-legacy-overridden-to-eager", "inherited-legacy-overridden-to-triton"],
)
def test_diffusion_veomni_yaml_composes_and_resolves_mlp_overrides(
    monkeypatch,
    diffusion_actor_module,
    diffusion_engine_cls,
    ops_cls,
    target_field,
    extra_overrides,
    expected_gated,
    expected_swiglu,
    expected_mlp,
):
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=["diffusion/model_engine=veomni_diffusion", *extra_overrides],
        )

    actor_engine_cfg = cfg.actor_rollout_ref.actor.veomni_config
    ref_engine_cfg = cfg.actor_rollout_ref.ref.veomni_config
    assert actor_engine_cfg.gated_mlp_implementation == expected_gated
    assert actor_engine_cfg.swiglu_mlp_implementation == expected_swiglu
    assert ref_engine_cfg.gated_mlp_implementation is None
    assert ref_engine_cfg.swiglu_mlp_implementation is None

    parsed = omega_conf_to_dataclass(actor_engine_cfg)
    assert isinstance(parsed, diffusion_actor_module.VeOmniDiffusionEngineConfig)
    assert parsed.gated_mlp_implementation == expected_gated
    assert parsed.swiglu_mlp_implementation == expected_swiglu

    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=ops_cls))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = parsed
    ops = engine._build_ops_config()
    assert isinstance(ops, ops_cls)
    assert getattr(ops, target_field) == expected_mlp


@pytest.mark.parametrize(
    ("ops_cls", "target_field"),
    [
        (_OpsV0112, "swiglu_mlp_implementation"),
        (_OpsV0114, "gated_mlp_implementation"),
    ],
    ids=["veomni-0.1.12", "veomni-0.1.14"],
)
@pytest.mark.parametrize(
    ("engine_overrides", "expected_mlp"),
    [
        ({}, "eager"),
        ({"gated_mlp_implementation": "eager"}, "eager"),
        ({"gated_mlp_implementation": "liger_kernel"}, "liger_kernel"),
        ({"swiglu_mlp_implementation": "liger_kernel"}, "liger_kernel"),
        ({"gated_mlp_implementation": "eager", "swiglu_mlp_implementation": "liger_kernel"}, "eager"),
        ({"gated_mlp_implementation": "triton", "swiglu_mlp_implementation": "liger_kernel"}, "triton"),
    ],
)
def test_build_ops_config_bridges_gated_and_swiglu_fields(
    monkeypatch,
    diffusion_actor_module,
    diffusion_engine_cls,
    ops_cls,
    target_field,
    engine_overrides,
    expected_mlp,
):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=ops_cls))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = diffusion_actor_module.VeOmniDiffusionEngineConfig(**engine_overrides)

    ops = engine._build_ops_config()
    assert isinstance(ops, ops_cls)
    assert getattr(ops, target_field) == expected_mlp
    assert ops.attn_implementation == "eager"


def test_build_ops_config_canonical_overrides_legacy_on_plain_config_stub(monkeypatch, diffusion_engine_cls):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsV0114))
    engine = object.__new__(diffusion_engine_cls)

    engine.engine_config = SimpleNamespace(
        attn_implementation="eager",
        swiglu_mlp_implementation="liger_kernel",
    )
    assert engine._build_ops_config().gated_mlp_implementation == "liger_kernel"

    engine.engine_config = SimpleNamespace(
        attn_implementation="eager",
        gated_mlp_implementation="eager",
        swiglu_mlp_implementation="liger_kernel",
    )
    assert engine._build_ops_config().gated_mlp_implementation == "eager"


def test_build_ops_config_allows_minimal_stub_without_mlp_fields(monkeypatch, diffusion_engine_cls):
    monkeypatch.setitem(sys.modules, "veomni.arguments", SimpleNamespace(OpsImplementationConfig=_OpsV0112))
    engine = object.__new__(diffusion_engine_cls)
    engine.engine_config = SimpleNamespace(attn_implementation="flash_attention_3_hub")

    ops = engine._build_ops_config()
    assert ops.attn_implementation == "eager"


def _load_backend_check_module(monkeypatch, parallel_state_stub, ops_cls=_OpsV0114):
    @dataclass
    class _FSDPConfig:
        fsdp_mode: str = "fsdp2"

    @dataclass
    class _AcceleratorConfig:
        dp_replicate_size: int = -1
        dp_shard_size: int = -1
        ep_size: int = 1
        ulysses_size: int = 1
        fsdp_config: _FSDPConfig | None = None

    _install_package_stubs(
        monkeypatch,
        (
            "veomni",
            "veomni.distributed",
            "veomni.models",
            "verl_omni",
            "verl_omni.workers",
            "verl_omni.workers.engine",
            "verl_omni.workers.engine.veomni",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "build_qwen3_omni_tiny_random",
        SimpleNamespace(_build_tiny_config=MagicMock()),
    )
    monkeypatch.setitem(
        sys.modules,
        "veomni.arguments",
        SimpleNamespace(
            OpsImplementationConfig=ops_cls,
            AcceleratorConfig=_AcceleratorConfig,
            FSDPConfig=_FSDPConfig,
        ),
    )
    monkeypatch.setitem(sys.modules, "veomni.distributed.parallel_state", parallel_state_stub)
    monkeypatch.setitem(sys.modules, "veomni.models.auto", SimpleNamespace(build_foundation_model=MagicMock()))
    monkeypatch.setitem(
        sys.modules,
        "verl_omni.workers.engine.veomni.omni_impl",
        SimpleNamespace(OmniVeOmniEngine=MagicMock()),
    )
    return _load_source(
        "check_qwen3_omni_veomni_backend_cpu_test",
        "tests/special_e2e/check_qwen3_omni_veomni_backend.py",
    )


def test_backend_check_init_parallel_state_prefers_config_api(monkeypatch):
    calls = []

    def init_from_config(accelerator, name):
        calls.append((accelerator, name))

    parallel_state_stub = SimpleNamespace(init_parallel_state_from_config=init_from_config)
    mod = _load_backend_check_module(monkeypatch, parallel_state_stub)
    mod._init_parallel_state()

    assert len(calls) == 1
    accelerator, name = calls[0]
    assert name is None
    actual_topology = (
        accelerator.dp_replicate_size,
        accelerator.dp_shard_size,
        accelerator.ep_size,
        accelerator.ulysses_size,
    )
    assert actual_topology == (1, 2, 2, 1)
    assert accelerator.fsdp_config.fsdp_mode == "fsdp2"


def test_backend_check_init_parallel_state_falls_back_for_v0112(monkeypatch):
    legacy_init = MagicMock()
    parallel_state_stub = SimpleNamespace(init_parallel_state=legacy_init)
    mod = _load_backend_check_module(monkeypatch, parallel_state_stub, ops_cls=_OpsV0112)
    mod._init_parallel_state()

    legacy_init.assert_called_once_with(dp_size=2, dp_replicate_size=1, dp_shard_size=2, extra_parallel_sizes=(2,))


def test_backend_check_ops_kwargs_handles_v0112_and_v0114_none_defaults(monkeypatch):
    mod = _load_backend_check_module(monkeypatch, SimpleNamespace(init_parallel_state=MagicMock()))

    v0112_kwargs = mod._build_engine_ops_kwargs(
        _OpsV0112(attn_implementation="flash_attention_2", moe_implementation="fused_triton"),
        attn_implementation="flash_attention_2",
        engine_config_cls=_LegacyVerlEngineConfig,
    )
    assert v0112_kwargs == {
        "attn_implementation": "flash_attention_2",
        "moe_implementation": "fused_triton",
        "cross_entropy_loss_implementation": "liger_kernel",
        "rms_norm_implementation": "liger_kernel",
        "swiglu_mlp_implementation": "liger_kernel",
        "rotary_pos_emb_implementation": "liger_kernel",
        "load_balancing_loss_implementation": "triton",
    }

    v0114_none_kwargs = mod._build_engine_ops_kwargs(
        _OpsV0114(attn_implementation="flash_attention_2", moe_implementation="fused_triton"),
        attn_implementation="flash_attention_2",
        engine_config_cls=_DualVerlEngineConfig,
    )
    assert v0114_none_kwargs == {
        "attn_implementation": "flash_attention_2",
        "moe_implementation": "fused_triton",
    }
    assert all(value is not None for value in v0114_none_kwargs.values())

    v0114_explicit_dual = mod._build_engine_ops_kwargs(
        _OpsV0114(
            attn_implementation="flash_attention_2",
            moe_implementation="fused_triton",
            gated_mlp_implementation="liger_kernel",
        ),
        attn_implementation="flash_attention_2",
        engine_config_cls=_DualVerlEngineConfig,
    )
    assert v0114_explicit_dual["gated_mlp_implementation"] == "liger_kernel"
    assert "swiglu_mlp_implementation" not in v0114_explicit_dual

    v0114_explicit_legacy = mod._build_engine_ops_kwargs(
        _OpsV0114(
            attn_implementation="flash_attention_2",
            moe_implementation="fused_triton",
            gated_mlp_implementation="liger_kernel",
        ),
        attn_implementation="flash_attention_2",
        engine_config_cls=_LegacyVerlEngineConfig,
    )
    assert v0114_explicit_legacy["swiglu_mlp_implementation"] == "liger_kernel"
