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
from verl.trainer.constants_ppo import BATCH_INVARIANT_ENV

from verl_omni.utils.determinism import prepare_determinism

_ROOT = Path(__file__).resolve().parents[2]
_DETERMINISM_ENV = (
    *BATCH_INVARIANT_ENV,
    "VERL_FULL_DETERMINISM",
    "PYTHONHASHSEED",
    "VERL_SEED",
    "FLASH_ATTENTION_DETERMINISTIC",
    "VEOMNI_DETERMINISM_STRICT",
)


@pytest.fixture(autouse=True)
def _clear_determinism_env(monkeypatch):
    for name in _DETERMINISM_ENV:
        monkeypatch.setenv(name, "original")
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize(
    "config_path",
    [
        "verl_omni/trainer/config/diffusion_trainer.yaml",
        "verl_omni/trainer/config/omni_trainer.yaml",
        "verl_omni/trainer/config/omni_megatron_trainer.yaml",
    ],
)
def test_unified_determinism_defaults_are_opt_in(config_path):
    config = OmegaConf.load(_ROOT / config_path)

    assert config.trainer.determinism.enable is False
    assert config.trainer.determinism.seed is None


def _module(name, **attributes):
    module = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _entrypoint_stubs():
    return {
        "hydra": _module("hydra", main=lambda **kwargs: lambda function: function),
        "verl.trainer.distillation": _module("verl.trainer.distillation", is_distillation_enabled=lambda config: False),
        "verl.trainer.ppo.utils": _module(
            "verl.trainer.ppo.utils", need_critic=lambda config: False, need_reference_policy=lambda config: False
        ),
        "verl.utils.misc.import_utils": _module(
            "verl.utils.misc.import_utils", load_class_from_fqn=lambda value: value
        ),
        "verl_omni.trainer.omni": _module("verl_omni.trainer.omni"),
        "verl_omni.trainer.diffusion.ray_diffusion_trainer": _module(
            "verl_omni.trainer.diffusion.ray_diffusion_trainer",
            CompositePolicyGradientRayTrainer=object,
            DirectPreferenceRayTrainer=object,
            PolicyGradientRayTrainer=object,
            use_composite_policy_gradient=lambda config: False,
            validate_separate_config=lambda config: None,
        ),
        "verl_omni.utils.diffusion_attention": _module(
            "verl_omni.utils.diffusion_attention", validate_attention_consistency=lambda config: None
        ),
        "verl_omni.utils.fs": _module("verl_omni.utils.fs", resolve_model_local_dir=lambda *args, **kwargs: ""),
        "verl_omni.utils.rl_insight": _module("verl_omni.utils.rl_insight", enable_rl_insight=lambda config: None),
        "verl_omni.workers.config.reward": _module(
            "verl_omni.workers.config.reward",
            get_reward_model_entries=lambda config: {},
            has_fsdp_reward_models=lambda config: False,
            named_streaming_enabled=lambda config: False,
            normalize_reward_config=lambda config: config,
            parse_reward_model_config=lambda name, entry: entry,
            reward_pool_is_separate=lambda config: False,
            reward_role_required=lambda config: False,
            streaming_reward_enabled=lambda config: False,
            validate_reward_model_terms=lambda config: None,
            warn_deprecated_reward_config=lambda config: None,
        ),
    }


def _load_entrypoint(monkeypatch, filename):
    for name, module in _entrypoint_stubs().items():
        monkeypatch.setitem(sys.modules, name, module)
    path = _ROOT / "verl_omni/trainer" / filename
    spec = importlib.util.spec_from_file_location(f"_determinism_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("entrypoint", ["v1", "v0", "omni"])
def test_entrypoint_prepares_determinism_before_launch(monkeypatch, entrypoint):
    filenames = {"v1": "main_diffusion_v1.py", "v0": "main_diffusion.py", "omni": "main_omni.py"}
    module = _load_entrypoint(monkeypatch, filenames[entrypoint])
    events = []

    class Runner:
        @classmethod
        def options(cls, **kwargs):
            return cls

        @classmethod
        def remote(cls):
            events.append("runner")
            return cls()

        run = SimpleNamespace(remote=lambda config: None)

    monkeypatch.setattr(module, "prepare_determinism", lambda config: events.append("determinism"))
    if entrypoint == "omni":
        config = OmegaConf.create(
            {
                "actor_rollout_ref": {"actor": {}, "ref": {}},
                "critic": {},
                "global_profiler": {"tool": "console", "steps": None},
                "ray_kwargs": {"ray_init": {}},
            }
        )
        monkeypatch.setattr(module, "maybe_set_determinism_env", lambda config: None)
        monkeypatch.setattr(module, "batch_invariant_requested", lambda config: False)
        monkeypatch.setattr(
            module, "get_platform", lambda: SimpleNamespace(get_ray_init_kwargs=lambda: {"runtime_env": {}})
        )
        monkeypatch.setattr(module.ray, "is_initialized", lambda: False)
        monkeypatch.setattr(module.ray, "init", lambda **kwargs: events.append("ray_init"))
        monkeypatch.setattr(module.ray, "get", lambda value: events.append("ray_get"))
        module.launch_ray_task_runner(config, Runner)
        assert events[:3] == ["determinism", "ray_init", "runner"]
        return

    monkeypatch.setattr(module.ray, "is_initialized", lambda: events.append("ray_init") or True)
    monkeypatch.setattr(module.ray, "get", lambda value: events.append("ray_get"))
    if entrypoint == "v1":
        config = OmegaConf.create(
            {
                "actor_rollout_ref": {"actor": {}, "ref": {}},
                "critic": {},
                "global_profiler": {"tool": "console", "steps": None},
                "transfer_queue": {"enable": False},
                "ray_kwargs": {"ray_init": {}},
            }
        )
        module.run_diffusion_v1(config, task_runner_class=Runner)
    else:
        config = OmegaConf.create(
            {
                "actor_rollout_ref": {"actor": {}, "ref": {}},
                "critic": {},
                "algorithm": {"sample_source": "online", "trainer_type": "policy_gradient"},
                "reward": {"reward_model": {"enable": False, "rollout": {"full_determinism": False, "seed": 42}}},
                "trainer": {"resume_mode": "disable"},
                "ray_kwargs": {"ray_init": {}},
            }
        )
        with pytest.warns(DeprecationWarning):
            module.run_diffusion(config, task_runner_class=Runner)

    assert events[:3] == ["determinism", "ray_init", "runner"]


def _v1_runtime_env_config(user_env):
    return OmegaConf.create(
        {
            "trainer": {
                "determinism": {
                    "_target_": "verl_omni.trainer.config.DeterminismConfig",
                    "enable": True,
                    "seed": 314,
                }
            },
            "actor_rollout_ref": {
                "actor": {
                    "_target_": "verl_omni.workers.config.diffusion.FSDPDiffusionActorConfig",
                    "fsdp_config": {"full_determinism": False, "seed": 42},
                    "data_loader_seed": 42,
                },
                "ref": {"fsdp_config": {"full_determinism": False, "seed": 42}},
                "rollout": {
                    "full_determinism": False,
                    "seed": 42,
                    "algo": {"sde_window_seed": None},
                    "val_kwargs": {
                        "_target_": "verl_omni.workers.config.diffusion.DiffusionSamplingConfig",
                        "seed": 42,
                    },
                },
            },
            "critic": {},
            "reward": {"reward_model": {"enable": False, "rollout": {"full_determinism": False, "seed": 42}}},
            "data": {"seed": None},
            "global_profiler": {"tool": "console", "steps": None},
            "transfer_queue": {"enable": False},
            "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": user_env}}},
        }
    )


def _run_v1_for_ray_init(monkeypatch, config):
    module = _load_entrypoint(monkeypatch, "main_diffusion_v1.py")
    events = []

    class Runner:
        @classmethod
        def options(cls, **kwargs):
            return cls

        @classmethod
        def remote(cls):
            events.append("runner")
            return cls()

        run = SimpleNamespace(remote=lambda config: None)

    monkeypatch.setattr(module.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(module.ray, "init", lambda **kwargs: events.append(kwargs["runtime_env"]))
    monkeypatch.setattr(module.ray, "get", lambda value: None)
    module.run_diffusion_v1(config, task_runner_class=Runner)
    return events


def test_v1_entrypoint_enforces_policy_runtime_env_and_preserves_user_keys(monkeypatch):
    events = _run_v1_for_ray_init(monkeypatch, _v1_runtime_env_config({"OMP_NUM_THREADS": "2"}))

    env_vars = events[0]["env_vars"]
    assert env_vars["OMP_NUM_THREADS"] == "2"
    assert env_vars["VERL_FULL_DETERMINISM"] == "1"
    assert env_vars["PYTHONHASHSEED"] == "314"
    assert env_vars["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    assert env_vars["VEOMNI_DETERMINISM_STRICT"] == "1"
    assert "VERL_SEED" not in env_vars


def test_v1_entrypoint_rejects_policy_runtime_env_override(monkeypatch):
    config = _v1_runtime_env_config({"VERL_FULL_DETERMINISM": "0", "OMP_NUM_THREADS": "2"})

    with pytest.raises(ValueError, match="VERL_FULL_DETERMINISM"):
        _run_v1_for_ray_init(monkeypatch, config)


def test_v1_entrypoint_rejects_veomni_strict_override(monkeypatch):
    config = _v1_runtime_env_config({"VEOMNI_DETERMINISM_STRICT": "0", "OMP_NUM_THREADS": "2"})

    with pytest.raises(ValueError, match="VEOMNI_DETERMINISM_STRICT"):
        _run_v1_for_ray_init(monkeypatch, config)


def test_v1_entrypoint_rejects_null_runtime_env(monkeypatch):
    config = _v1_runtime_env_config(None)

    with pytest.raises(ValueError, match="VERL_FULL_DETERMINISM is missing"):
        _run_v1_for_ray_init(monkeypatch, config)


@pytest.mark.parametrize("entrypoint", ["v1", "v0"])
def test_diffusion_entrypoints_reject_initialized_ray_when_policy_is_enabled(monkeypatch, entrypoint):
    filenames = {"v1": "main_diffusion_v1.py", "v0": "main_diffusion.py"}
    module = _load_entrypoint(monkeypatch, filenames[entrypoint])
    config = _v1_runtime_env_config({"OMP_NUM_THREADS": "2"})
    monkeypatch.setattr(module.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(module.ray, "init", lambda **kwargs: pytest.fail("ray.init must not run"))

    with pytest.raises(ValueError, match="already initialized"):
        if entrypoint == "v1":
            module.run_diffusion_v1(config, task_runner_class=object)
        else:
            module.run_diffusion(config, task_runner_class=object)


def test_omni_launch_rejects_initialized_ray_when_policy_is_enabled(monkeypatch):
    module = _load_entrypoint(monkeypatch, "main_omni.py")
    config = _v1_runtime_env_config({"OMP_NUM_THREADS": "2"})
    monkeypatch.setattr(module.ray, "is_initialized", lambda: True)

    with pytest.raises(ValueError, match="already initialized"):
        module.launch_ray_task_runner(config, object)


@pytest.mark.parametrize(
    "config_path, expects_validation_seed, expects_batch_invariant",
    [
        ("verl_omni/trainer/config/_generated_diffusion_trainer.yaml", True, False),
        ("verl_omni/trainer/config/_generated_omni_trainer.yaml", False, True),
    ],
)
def test_real_config_exports_determinism_env_to_ray_runtime(
    config_path, expects_validation_seed, expects_batch_invariant
):
    from verl.trainer.constants_ppo import (
        batch_invariant_requested,
        export_batch_invariant_env,
        get_ppo_ray_runtime_env,
    )

    from verl_omni.utils.config import export_full_determinism_env
    from verl_omni.utils.determinism import merge_determinism_runtime_env

    config = OmegaConf.load(_ROOT / config_path)
    config.trainer.determinism.enable = True
    config.trainer.determinism.seed = 314

    assert prepare_determinism(config) is True
    if expects_validation_seed:
        assert config.actor_rollout_ref.rollout.val_kwargs.seed == 314
    else:
        assert "seed" not in config.actor_rollout_ref.rollout.val_kwargs
    export_full_determinism_env(config)
    if expects_batch_invariant:
        assert batch_invariant_requested(config) is True
        export_batch_invariant_env()
    else:
        assert "critic" not in config
    runtime_env = merge_determinism_runtime_env(config, get_ppo_ray_runtime_env())
    env_vars = runtime_env["env_vars"]

    assert env_vars["VERL_FULL_DETERMINISM"] == "1"
    assert env_vars["PYTHONHASHSEED"] == "314"
    assert env_vars["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    assert env_vars["VEOMNI_DETERMINISM_STRICT"] == "1"
    assert "VERL_SEED" not in env_vars
    if expects_batch_invariant:
        assert env_vars["VLLM_BATCH_INVARIANT"] == "1"
        assert env_vars["VLLM_ALLREDUCE_USE_SYMM_MEM"] == "0"
        assert env_vars["VLLM_USE_AOT_COMPILE"] == "0"
        assert env_vars["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
    else:
        assert env_vars["VLLM_BATCH_INVARIANT"] == "0"
        assert "CUBLAS_WORKSPACE_CONFIG" not in env_vars
