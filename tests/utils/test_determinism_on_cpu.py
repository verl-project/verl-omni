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

import os
import random

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.trainer.constants_ppo import BATCH_INVARIANT_ENV

from verl_omni.utils.determinism import (
    determinism_generator,
    merge_determinism_runtime_env,
    prepare_determinism,
    validate_determinism_runtime_env,
)


def _config(*, enable=True, seed=42, rollout_seed=42, data_seed=None):
    return OmegaConf.create(
        {
            "trainer": {
                "determinism": {
                    "_target_": "verl_omni.trainer.config.DeterminismConfig",
                    "enable": enable,
                    "seed": seed,
                }
            },
            "actor_rollout_ref": {
                "rollout": {
                    "full_determinism": False,
                    "seed": rollout_seed,
                    "algo": {"sde_window_seed": None},
                    "val_kwargs": {"seed": None},
                },
                "actor": {
                    "fsdp_config": {"full_determinism": False, "seed": 42},
                    "data_loader_seed": 42,
                },
                "ref": {"fsdp_config": {"full_determinism": False, "seed": 42}},
            },
            "reward": {
                "reward_model": {
                    "enable": True,
                    "rollout": {"full_determinism": False, "seed": 42},
                },
                "models": {
                    "ocr": {
                        "backend": "engine",
                        "rollout": {"full_determinism": False, "seed": 42},
                    },
                    "native": {"backend": "native"},
                },
            },
            "data": {"seed": data_seed, "validation_shuffle": True},
        }
    )


@pytest.fixture(autouse=True)
def _clear_determinism_env(monkeypatch):
    for name in (
        *BATCH_INVARIANT_ENV,
        "VERL_FULL_DETERMINISM",
        "PYTHONHASHSEED",
        "VERL_SEED",
        "FLASH_ATTENTION_DETERMINISTIC",
        "VEOMNI_DETERMINISM_STRICT",
    ):
        monkeypatch.setenv(name, "original")
        monkeypatch.delenv(name, raising=False)


def test_disabled_switch_preserves_component_config_and_env():
    config = _config(enable=False, seed=7, rollout_seed=11, data_seed=13)

    assert prepare_determinism(config) is False
    assert config.actor_rollout_ref.rollout.seed == 11
    assert config.actor_rollout_ref.rollout.full_determinism is False
    assert config.data.seed == 13
    assert "VERL_FULL_DETERMINISM" not in os.environ
    assert determinism_generator(config) is None


def test_enabled_switch_derives_flags_and_seeds():
    config = _config(seed=7)

    assert prepare_determinism(config) is True
    assert config.actor_rollout_ref.rollout.full_determinism is True
    assert config.actor_rollout_ref.rollout.seed == 7
    assert config.actor_rollout_ref.rollout.algo.sde_window_seed == 7
    assert config.actor_rollout_ref.rollout.val_kwargs.seed == 7
    assert config.actor_rollout_ref.actor.fsdp_config.full_determinism is True
    assert config.actor_rollout_ref.actor.fsdp_config.batch_invariant is True
    assert config.actor_rollout_ref.actor.fsdp_config.seed == 7
    assert config.actor_rollout_ref.actor.data_loader_seed == 7
    assert config.actor_rollout_ref.ref.fsdp_config.full_determinism is True
    assert config.actor_rollout_ref.ref.fsdp_config.batch_invariant is True
    assert config.actor_rollout_ref.ref.fsdp_config.seed == 7
    assert config.reward.reward_model.rollout.full_determinism is True
    assert config.reward.reward_model.rollout.seed == 7
    assert config.reward.models.ocr.rollout.full_determinism is True
    assert config.reward.models.ocr.rollout.seed == 7
    assert "rollout" not in config.reward.models.native
    assert config.data.seed == 7


def test_enabled_switch_leaves_env_export_to_component_flags():
    config = _config(seed=314)

    prepare_determinism(config)

    assert "VERL_FULL_DETERMINISM" not in os.environ
    assert "VLLM_BATCH_INVARIANT" not in os.environ
    assert "PYTHONHASHSEED" not in os.environ
    assert "VERL_SEED" not in os.environ
    assert "FLASH_ATTENTION_DETERMINISTIC" not in os.environ
    assert "VEOMNI_DETERMINISM_STRICT" not in os.environ


def test_enabled_switch_exports_veomni_determinism_env():
    from verl_omni.utils.config import export_full_determinism_env

    config = _config(seed=314)
    prepare_determinism(config)

    assert export_full_determinism_env(config) is True
    assert os.environ["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    assert os.environ["VEOMNI_DETERMINISM_STRICT"] == "1"

    runtime_env = OmegaConf.create(
        {
            "env_vars": {
                "OMP_NUM_THREADS": "2",
                "VERL_FULL_DETERMINISM": "1",
                "PYTHONHASHSEED": "314",
                "FLASH_ATTENTION_DETERMINISTIC": "1",
            }
        }
    )
    runtime_env = merge_determinism_runtime_env(config, runtime_env)
    validate_determinism_runtime_env(config, runtime_env)

    assert runtime_env.env_vars["OMP_NUM_THREADS"] == "2"
    assert runtime_env.env_vars["VEOMNI_DETERMINISM_STRICT"] == "1"


def test_runtime_env_merge_ignores_batch_invariant_env(monkeypatch):
    from verl_omni.utils.config import export_full_determinism_env

    config = _config(seed=314)
    prepare_determinism(config)
    export_full_determinism_env(config)
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")

    runtime_env = OmegaConf.create({"env_vars": {"OMP_NUM_THREADS": "2"}})
    runtime_env = merge_determinism_runtime_env(config, runtime_env)

    assert runtime_env.env_vars["OMP_NUM_THREADS"] == "2"
    assert runtime_env.env_vars["FLASH_ATTENTION_DETERMINISTIC"] == "1"
    assert runtime_env.env_vars["VEOMNI_DETERMINISM_STRICT"] == "1"
    assert "VLLM_BATCH_INVARIANT" not in runtime_env.env_vars


def test_runtime_env_merge_is_noop_when_policy_disabled():
    config = _config(enable=False)
    runtime_env = OmegaConf.create({"env_vars": {"OMP_NUM_THREADS": "2"}})

    assert merge_determinism_runtime_env(config, runtime_env) is runtime_env


def test_component_determinism_export_keeps_veomni_env_local():
    from verl_omni.utils.config import export_full_determinism_env

    config = _config(enable=False, rollout_seed=7)
    config.actor_rollout_ref.rollout.full_determinism = True

    assert export_full_determinism_env(config) is True
    assert os.environ["VERL_FULL_DETERMINISM"] == "1"
    assert os.environ["PYTHONHASHSEED"] == "7"
    assert "FLASH_ATTENTION_DETERMINISTIC" not in os.environ
    assert "VEOMNI_DETERMINISM_STRICT" not in os.environ


@pytest.mark.parametrize("seed", [None, True, 1.5, -1, 2**32, 2**63 - 1])
def test_enabled_switch_rejects_invalid_or_missing_seed(seed):
    config = _config(seed=seed)

    with pytest.raises(ValueError, match="trainer.determinism.seed"):
        prepare_determinism(config)


def test_enabled_switch_accepts_max_numpy_seed():
    config = _config(seed=2**32 - 1)

    assert prepare_determinism(config) is True
    assert config.actor_rollout_ref.rollout.seed == 2**32 - 1


def test_enabled_switch_rejects_conflicting_non_default_component_seed():
    config = _config(seed=7, rollout_seed=11)

    with pytest.raises(ValueError, match="actor_rollout_ref.rollout.seed"):
        prepare_determinism(config)


def test_enabled_switch_rejects_conflicting_data_seed():
    config = _config(seed=7, data_seed=13)

    with pytest.raises(ValueError, match="data.seed"):
        prepare_determinism(config)


def test_enabled_switch_rejects_conflicting_named_reward_seed():
    config = _config(seed=7)
    config.reward.models.ocr.rollout.seed = 13

    with pytest.raises(ValueError, match=r"reward\.models\.ocr\.rollout\.seed"):
        prepare_determinism(config)


def test_enabled_switch_requires_a_supported_engine_config():
    config = _config(seed=7)
    config.actor_rollout_ref.actor.pop("fsdp_config")
    config.actor_rollout_ref.ref.pop("fsdp_config")

    with pytest.raises(ValueError, match="engine config"):
        prepare_determinism(config)


def test_enabled_switch_handles_dotted_reward_model_names():
    config = _config(seed=7)
    model = config.reward.models.pop("ocr")
    config.reward.models["ocr.v1"] = model

    prepare_determinism(config)

    assert "ocr" not in config.reward.models
    assert config.reward.models["ocr.v1"].rollout.seed == 7
    assert config.reward.models["ocr.v1"].rollout.full_determinism is True


def test_enabled_switch_normalizes_null_named_reward_rollout():
    config = _config(seed=7)
    config.reward.models.ocr.rollout = None

    prepare_determinism(config)

    assert config.reward.models.ocr.rollout.seed == 7
    assert config.reward.models.ocr.rollout.full_determinism is True


def test_enabled_switch_rejects_megatron_engine_config():
    config = _config(seed=7)
    config.actor_rollout_ref.actor.pop("fsdp_config")
    config.actor_rollout_ref.actor["megatron"] = {"seed": 42}
    config.actor_rollout_ref.ref.pop("fsdp_config")

    with pytest.raises(ValueError, match="Megatron"):
        prepare_determinism(config)


@pytest.mark.parametrize("engine", ["veomni_config", "veomni"])
def test_enabled_switch_supports_veomni_engine_config(engine):
    config = _config(seed=7)
    for role in ("actor", "ref"):
        node = config.actor_rollout_ref[role]
        node[engine] = node.pop("fsdp_config")

    prepare_determinism(config)

    for role in ("actor", "ref"):
        node = config.actor_rollout_ref[role][engine]
        assert node.full_determinism is True
        assert node.seed == 7
        assert "batch_invariant" not in node


def test_omni_veomni_ref_seed_conflict_precedes_policy_changes():
    config = _config(seed=7)
    config.actor_rollout_ref.ref = {"veomni": {"seed": 11}}

    with pytest.raises(ValueError, match=r"actor_rollout_ref\.ref\.veomni\.seed"):
        prepare_determinism(config)
    assert config.actor_rollout_ref.actor.fsdp_config.seed == 42


def test_prepare_is_idempotent():
    config = _config(seed=7)

    prepare_determinism(config)
    prepare_determinism(config)

    assert config.actor_rollout_ref.rollout.seed == 7
    assert config.data.seed == 7


def test_determinism_generator_replays_the_same_random_stream():
    config = _config(seed=7)
    prepare_determinism(config)

    first = determinism_generator(config)
    second = determinism_generator(config)

    assert first is not None and second is not None
    assert torch.equal(torch.rand(8, generator=first), torch.rand(8, generator=second))


class _RNGDataset(Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, index):
        return [index, random.random(), float(np.random.rand()), float(torch.rand(1))]


@pytest.mark.filterwarnings("ignore:'set_vital' is deprecated:UserWarning")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded.*:DeprecationWarning")
def test_determinism_generator_replays_stateful_dataloader_save_restore():
    config = _config(seed=7)
    prepare_determinism(config)

    def make_loader():
        return StatefulDataLoader(
            dataset=_RNGDataset(),
            batch_size=4,
            shuffle=True,
            num_workers=2,
            generator=determinism_generator(config),
        )

    loader = make_loader()
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()
    expected = next(iterator)

    restored = make_loader()
    restored.load_state_dict(state)
    actual = next(iter(restored))

    assert all(
        torch.equal(actual_item, expected_item) for actual_item, expected_item in zip(actual, expected, strict=True)
    )


def test_enabled_switch_skips_batch_invariant_for_diffusion_engine():
    config = _config(seed=7)
    config.actor_rollout_ref.actor["_target_"] = "verl_omni.workers.config.diffusion.FSDPDiffusionActorConfig"

    prepare_determinism(config)

    assert "batch_invariant" not in config.actor_rollout_ref.actor.fsdp_config
    assert "batch_invariant" not in config.actor_rollout_ref.ref.fsdp_config


def test_enabled_switch_accepts_validation_seed_default_42():
    config = _config(seed=7)
    config.actor_rollout_ref.rollout.val_kwargs.seed = 42

    prepare_determinism(config)

    assert config.actor_rollout_ref.rollout.val_kwargs.seed == 7


def test_fresh_ray_is_required_when_policy_is_enabled(monkeypatch):
    import ray

    config = _config(seed=314)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)

    with pytest.raises(ValueError, match="already initialized"):
        prepare_determinism(config)


def test_fresh_ray_check_is_noop_when_policy_is_disabled(monkeypatch):
    import ray

    config = _config(enable=False)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)

    assert prepare_determinism(config) is False


def test_runtime_env_rejects_policy_key_override(monkeypatch):
    config = _config(seed=314)
    monkeypatch.setenv("VERL_FULL_DETERMINISM", "1")
    monkeypatch.setenv("PYTHONHASHSEED", "314")
    runtime_env = OmegaConf.create(
        {"env_vars": {"VERL_FULL_DETERMINISM": "0", "PYTHONHASHSEED": "42", "OMP_NUM_THREADS": "2"}}
    )

    with pytest.raises(ValueError, match="VERL_FULL_DETERMINISM"):
        validate_determinism_runtime_env(config, runtime_env)


def test_runtime_env_rejects_missing_policy_key(monkeypatch):
    config = _config(seed=314)
    monkeypatch.setenv("VERL_FULL_DETERMINISM", "1")
    monkeypatch.setenv("PYTHONHASHSEED", "314")
    runtime_env = OmegaConf.create({"env_vars": {"OMP_NUM_THREADS": "2"}})

    with pytest.raises(ValueError, match="VERL_FULL_DETERMINISM is missing"):
        validate_determinism_runtime_env(config, runtime_env)


def test_runtime_env_check_preserves_user_keys_without_writing(monkeypatch):
    config = _config(seed=314)
    monkeypatch.setenv("VERL_FULL_DETERMINISM", "1")
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    runtime_env = OmegaConf.create(
        {
            "env_vars": {
                "OMP_NUM_THREADS": "2",
                "VERL_FULL_DETERMINISM": "1",
                "VLLM_BATCH_INVARIANT": "1",
            }
        }
    )
    before = OmegaConf.to_container(runtime_env)

    validate_determinism_runtime_env(config, runtime_env)

    assert OmegaConf.to_container(runtime_env) == before
