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

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from verl.trainer.constants_ppo import BATCH_INVARIANT_ENV

from verl_omni.utils.determinism import determinism_generator, prepare_determinism


def _config(*, enable=True, seed=42, rollout_seed=42, data_seed=None):
    return OmegaConf.create(
        {
            "trainer": {"determinism": {"enable": enable, "seed": seed}},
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
    for name in (*BATCH_INVARIANT_ENV, "VERL_FULL_DETERMINISM", "PYTHONHASHSEED", "VERL_SEED"):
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


def test_enabled_switch_exports_env_before_workers_start():
    config = _config(seed=314)

    prepare_determinism(config)

    assert os.environ["VERL_FULL_DETERMINISM"] == "1"
    assert os.environ["VLLM_BATCH_INVARIANT"] == "1"
    assert os.environ["PYTHONHASHSEED"] == "314"
    assert os.environ["VERL_SEED"] == "314"
    assert os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] == "0"
    assert os.environ["VLLM_USE_AOT_COMPILE"] == "0"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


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


def test_enabled_switch_supports_veomni_engine_config():
    config = _config(seed=7)
    actor = config.actor_rollout_ref.actor
    actor.pop("fsdp_config")
    actor["veomni_config"] = {"full_determinism": False, "seed": 42}
    ref = config.actor_rollout_ref.ref
    ref.pop("fsdp_config")
    ref["veomni_config"] = {"full_determinism": False, "seed": 42}

    prepare_determinism(config)

    assert actor.veomni_config.full_determinism is True
    assert actor.veomni_config.seed == 7
    assert "batch_invariant" not in actor.veomni_config
    assert ref.veomni_config.full_determinism is True
    assert ref.veomni_config.seed == 7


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


def test_determinism_generator_replays_dataloader_order():
    config = _config(seed=7)
    prepare_determinism(config)

    def make_loader():
        return DataLoader(
            dataset=list(range(16)),
            batch_size=4,
            shuffle=True,
            generator=determinism_generator(config),
        )

    assert [batch.tolist() for batch in make_loader()] == [batch.tolist() for batch in make_loader()]
