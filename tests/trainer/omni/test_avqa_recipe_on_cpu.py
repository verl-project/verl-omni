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
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("backend", ["megatron", "fsdp2"])
def test_avqa_launcher_resolves_paths_from_caller(tmp_path, backend):
    launcher = REPO_ROOT / "examples/gspo_trainer/qwen3_omni/run_qwen3_omni_avqa.sh"
    tmp_path = tmp_path / r"split=clean, part 1\"audio"
    checkpoint = tmp_path / "checkpoint\\"
    checkpoint.mkdir(parents=True)
    model = "Qwen/Qwen3-Omni" if backend == "megatron" else checkpoint.name
    (tmp_path / "train.parquet").touch()
    (tmp_path / "val.parquet").touch()
    subprocess.run(
        ["bash", str(launcher), backend],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHON": sys.executable,
            "AVQA_CONFIG_ONLY": "1",
            "MODEL_PATH": model,
            "TRAIN_FILE": "train.parquet",
            "VAL_FILE": "val.parquet",
            "OUTPUT_DIR": "results",
        },
        check=True,
    )

    (run_dir,) = (tmp_path / "results").glob("run.*")
    assert (run_dir / "config-compose.log").stat().st_size > 0
    config = OmegaConf.load(run_dir / "config.yaml")
    assert config.data.train_files == str(tmp_path / "train.parquet")
    assert config.data.val_files == str(tmp_path / "val.parquet")
    assert config.actor_rollout_ref.model.path == (str(checkpoint) if backend == "fsdp2" else model)
    assert config.trainer.default_local_dir == str(run_dir / "checkpoints")
    assert config.trainer.rollout_data_dir == str(run_dir / "samples/rollouts")
    assert config.trainer.validation_data_dir == str(run_dir / "samples/validation")
    assert config.ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR == str(run_dir / "tensorboard")


def test_avqa_recipe_uses_common_settings_with_native_backend_presets():
    path = REPO_ROOT / "verl_omni" / "trainer" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(path)):
        megatron = compose(config_name="omni_megatron_trainer", overrides=["+recipe=qwen3_omni_avqa_megatron"])
        fsdp2 = compose(config_name="omni_trainer", overrides=["+recipe=qwen3_omni_avqa_fsdp2"])

    for field in (
        "data.seed",
        "data.train_batch_size",
        "data.max_prompt_length",
        "data.max_response_length",
        "data.custom_cls",
        "algorithm.adv_estimator",
        "algorithm.rollout_correction.bypass_mode",
        "actor_rollout_ref.actor.clip_ratio_low",
        "actor_rollout_ref.actor.clip_ratio_high",
        "actor_rollout_ref.actor.policy_loss.loss_mode",
        "actor_rollout_ref.rollout.n",
        "actor_rollout_ref.rollout.engine_kwargs.vllm_omni.limit_mm_per_prompt",
        "reward.reward_manager",
        "reward.custom_reward_function",
        "trainer.v1",
    ):
        assert OmegaConf.select(megatron, field) == OmegaConf.select(fsdp2, field), field

    assert fsdp2.reward.reward_manager.name == "naive"
    assert megatron.actor_rollout_ref.actor.strategy == "megatron"
    assert megatron.actor_rollout_ref.actor.megatron.override_transformer_config.freeze_audio_model
    assert megatron.actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_model
    assert fsdp2.actor_rollout_ref.actor.strategy == "fsdp2"
    assert fsdp2.actor_rollout_ref.model.override_config.freeze_vision_tower
    assert fsdp2.actor_rollout_ref.model.override_config.freeze_audio_tower
    assert fsdp2.actor_rollout_ref.actor.fsdp_config.fsdp_size == 4
