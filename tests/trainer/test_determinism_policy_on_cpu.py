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

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize(
    "config_path",
    [
        "verl_omni/trainer/config/diffusion_trainer.yaml",
        "verl_omni/trainer/config/omni_trainer.yaml",
        "verl_omni/trainer/config/omni_megatron_trainer.yaml",
    ],
)
def test_unified_determinism_defaults_are_opt_in(config_path):
    root = Path(__file__).resolve().parents[2]
    config = OmegaConf.load(root / config_path)

    assert config.trainer.determinism.enable is False
    assert config.trainer.determinism.seed is None


def _module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _load_v1_entrypoint(monkeypatch):
    def hydra_main(**kwargs):
        return lambda function: function

    stubs = {
        "hydra": _module("hydra", main=hydra_main),
        "verl.trainer.constants_ppo": _module(
            "verl.trainer.constants_ppo",
            available_physical_cores=lambda: 1,
            get_ppo_ray_runtime_env=lambda: {},
        ),
        "verl.utils.device": _module("verl.utils.device", auto_set_device=lambda config: None, is_cuda_available=False),
        "verl.utils.import_utils": _module("verl.utils.import_utils", load_class_from_fqn=lambda value: value),
        "verl_omni.utils.config": _module("verl_omni.utils.config", validate_config=lambda config: None),
        "verl_omni.utils.diffusion_attention": _module(
            "verl_omni.utils.diffusion_attention", validate_attention_consistency=lambda config: None
        ),
        "verl_omni.utils.rl_insight": _module("verl_omni.utils.rl_insight", enable_rl_insight=lambda config: None),
        "verl_omni.workers.config.reward": _module(
            "verl_omni.workers.config.reward",
            get_reward_model_entries=lambda config: {},
            has_fsdp_reward_models=lambda config: False,
            normalize_reward_config=lambda config: config,
            parse_reward_model_config=lambda name, entry: entry,
            validate_reward_model_terms=lambda config: None,
            warn_deprecated_reward_config=lambda config: None,
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parents[2] / "verl_omni/trainer/main_diffusion_v1.py"
    spec = importlib.util.spec_from_file_location("_determinism_v1_entrypoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v1_entrypoint_prepares_determinism_before_ray_init(monkeypatch):
    module = _load_v1_entrypoint(monkeypatch)
    events = []
    config = OmegaConf.create(
        {
            "global_profiler": {"tool": "console", "steps": None},
            "transfer_queue": {"enable": False},
            "ray_kwargs": {"ray_init": {}},
        }
    )

    def prepare(config):
        events.append("determinism")
        return False

    class Runner:
        @classmethod
        def remote(cls):
            events.append("runner")
            return cls()

        run = SimpleNamespace(remote=lambda config: None)

    monkeypatch.setattr(module, "prepare_determinism", prepare)
    monkeypatch.setattr(module.ray, "is_initialized", lambda: events.append("ray_init") or True)
    monkeypatch.setattr(module.ray, "get", lambda value: events.append("ray_get"))

    module.run_diffusion_v1(config, task_runner_class=Runner)

    assert events[:3] == ["determinism", "ray_init", "runner"]


def _load_entrypoint(monkeypatch, filename, stubs):
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[2] / "verl_omni/trainer" / filename
    spec = importlib.util.spec_from_file_location(f"_determinism_{filename.removesuffix('.py')}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _v0_stubs():
    return {
        "hydra": _module("hydra", main=lambda **kwargs: lambda function: function),
        "verl.trainer.constants_ppo": _module("verl.trainer.constants_ppo", get_ppo_ray_runtime_env=lambda: {}),
        "verl.trainer.distillation": _module("verl.trainer.distillation", is_distillation_enabled=lambda config: False),
        "verl.trainer.ppo.utils": _module("verl.trainer.ppo.utils", need_reference_policy=lambda config: False),
        "verl.utils.device": _module("verl.utils.device", auto_set_device=lambda config: None, is_cuda_available=False),
        "verl_omni.trainer.diffusion.ray_diffusion_trainer": _module(
            "verl_omni.trainer.diffusion.ray_diffusion_trainer",
            CompositePolicyGradientRayTrainer=object,
            DirectPreferenceRayTrainer=object,
            PolicyGradientRayTrainer=object,
            use_composite_policy_gradient=lambda config: False,
            validate_separate_config=lambda config: None,
        ),
        "verl_omni.utils.config": _module(
            "verl_omni.utils.config", resolve_lora_config=lambda config: None, validate_config=lambda config: None
        ),
        "verl_omni.utils.diffusion_attention": _module(
            "verl_omni.utils.diffusion_attention", validate_attention_consistency=lambda config: None
        ),
        "verl_omni.utils.rl_insight": _module("verl_omni.utils.rl_insight", enable_rl_insight=lambda config: None),
        "verl_omni.workers.config.reward": _module(
            "verl_omni.workers.config.reward",
            normalize_reward_config=lambda config: config,
            reward_pool_is_separate=lambda config: False,
            reward_role_required=lambda config: False,
            warn_deprecated_reward_config=lambda config: None,
        ),
    }


def test_v0_entrypoint_prepares_determinism_before_ray_init(monkeypatch):
    module = _load_entrypoint(monkeypatch, "main_diffusion.py", _v0_stubs())
    events = []
    config = OmegaConf.create(
        {
            "algorithm": {"sample_source": "online", "trainer_type": "policy_gradient"},
            "reward": {"reward_model": {"enable": False, "rollout": {"full_determinism": False, "seed": 42}}},
            "trainer": {},
            "ray_kwargs": {"ray_init": {}},
        }
    )

    class Runner:
        @classmethod
        def remote(cls):
            events.append("runner")
            return cls()

        run = SimpleNamespace(remote=lambda config: None)

    monkeypatch.setattr(module, "prepare_determinism", lambda config: events.append("determinism"))
    monkeypatch.setattr(module.ray, "is_initialized", lambda: events.append("ray_init") or True)
    monkeypatch.setattr(module.ray, "get", lambda value: events.append("ray_get"))

    with pytest.warns(DeprecationWarning):
        module.run_diffusion(config, task_runner_class=Runner)

    assert events[:3] == ["determinism", "ray_init", "runner"]


def _omni_stubs():
    return {
        "hydra": _module("hydra", main=lambda **kwargs: lambda function: function),
        "verl.trainer.constants_ppo": _module(
            "verl.trainer.constants_ppo",
            batch_invariant_requested=lambda config: False,
            export_batch_invariant_env=lambda: None,
            get_ppo_ray_runtime_env=lambda: {},
        ),
        "verl.trainer.ppo.utils": _module("verl.trainer.ppo.utils", need_reference_policy=lambda config: False),
        "verl.utils.device": _module("verl.utils.device", auto_set_device=lambda config: None, is_cuda_available=False),
        "verl_omni.trainer.omni": _module("verl_omni.trainer.omni"),
        "verl_omni.trainer.diffusion.ray_diffusion_trainer": _module(
            "verl_omni.trainer.diffusion.ray_diffusion_trainer",
            CompositePolicyGradientRayTrainer=object,
            DirectPreferenceRayTrainer=object,
            PolicyGradientRayTrainer=object,
            use_composite_policy_gradient=lambda config: False,
        ),
        "verl_omni.utils.config": _module(
            "verl_omni.utils.config",
            resolve_lora_config=lambda config: None,
            validate_config=lambda config: None,
        ),
        "verl_omni.utils.fs": _module("verl_omni.utils.fs", resolve_model_local_dir=lambda *args, **kwargs: ""),
        "verl_omni.utils.rl_insight": _module("verl_omni.utils.rl_insight", enable_rl_insight=lambda config: None),
        "verl_omni.workers.config.reward": _module(
            "verl_omni.workers.config.reward",
            normalize_reward_config=lambda config: config,
            reward_pool_is_separate=lambda config: False,
            reward_role_required=lambda config: False,
            warn_deprecated_reward_config=lambda config: None,
        ),
    }


def test_omni_entrypoint_prepares_determinism_before_launch(monkeypatch):
    module = _load_entrypoint(monkeypatch, "main_omni.py", _omni_stubs())
    events = []
    config = OmegaConf.create({"algorithm": {"sample_source": "offline", "trainer_type": "direct_preference"}})
    monkeypatch.setattr(module, "prepare_determinism", lambda config: events.append("determinism"))
    monkeypatch.setattr(module, "launch_ray_task_runner", lambda config, runner: events.append("launch"))

    module.run_omni(config, task_runner_class=object)

    assert events == ["determinism", "launch"]
