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
"""GSPO disaggregation and DAPO validation as seen by the omni trainer."""

import re
from pathlib import Path

import pytest

from tests.trainer.launcher_utils import (
    assert_minicpm_gspo_config,
    capture_launcher,
    compose_launcher,
    prepare_launchers,
)

launcher_root = pytest.fixture(scope="module")(prepare_launchers)

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_GSPO = _EXAMPLES / "gspo_trainer"
_MINICPM_ASYNC = _GSPO / "minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_separate_async_v1.sh"


def test_minicpm_gspo_uses_packed_avqa(launcher_root):
    script = _GSPO / "minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_v1.sh"
    (invocation,) = capture_launcher(script, launcher_root)
    # Resolving pkg://verl.trainer.config can take over 3 s on the first import of verl in a worker.
    # Use the installed package so this recipe exercises the pinned upstream PPO defaults.
    config = compose_launcher(invocation)
    assert_minicpm_gspo_config(invocation, config)
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    assert config.trainer.v1.trainer_mode == "omni_sync"
    assert config.data.max_response_length == 12288


@pytest.mark.parametrize(
    ("script", "tp", "memory", "offload", "merge"),
    [
        pytest.param(_MINICPM_ASYNC, 1, 0.7, False, True, id="minicpm"),
        pytest.param(
            _GSPO / "qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_separate_async_v1.sh",
            2,
            0.8,
            True,
            False,
            id="qwen3-omni",
        ),
    ],
)
def test_separate_async_gspo_pool_and_weight_sync(launcher_root, script, tp, memory, offload, merge):
    """Strict Hydra composition rejected both async recipes when they passed the removed num_warmup_batches key."""
    (clean,) = capture_launcher(script, launcher_root, VERL_USE_EXTERNAL_MODULES="")
    assert clean.modules == "verl_omni"
    (invocation,) = capture_launcher(script, launcher_root, VERL_USE_EXTERNAL_MODULES="existing")
    assert invocation.modules == "existing,verl_omni"
    config = compose_launcher(invocation)
    trainer = config.trainer
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    assert actor.policy_loss.loss_mode == "gspo"
    assert trainer.v1.trainer_mode == "omni_separate_async"
    assert trainer.v1.separate_async.watermark_batches == 1
    assert "num_warmup_batches" not in trainer.v1.separate_async
    assert trainer.v1.separate_async.parameter_sync_step == 8
    assert config.data.train_batch_size == trainer.v1.separate_async.parameter_sync_step * actor.ppo_mini_batch_size
    assert trainer.nnodes == rollout.nnodes == 1
    assert trainer.n_gpus_per_node == rollout.n_gpus_per_node == 2
    assert rollout.tensor_model_parallel_size == tp
    assert rollout.gpu_memory_utilization == memory
    assert rollout.checkpoint_engine.backend == "nccl"
    assert config.actor_rollout_ref.model.lora.merge is merge
    assert actor.fsdp_config.param_offload is offload
    assert actor.fsdp_config.optimizer_offload is offload
    if script == _MINICPM_ASYNC:
        assert_minicpm_gspo_config(invocation, config)
        assert config.data.max_response_length == 12288
        assert trainer.v1.sampler.max_off_policy_threshold == 8


@pytest.mark.parametrize("custom_files", [False, True], ids=["defaults", "custom-files"])
def test_dapo_without_dynamic_sampling_validates_all_avqa_examples(launcher_root, custom_files):
    script = _EXAMPLES / "dapo_trainer/qwen3_omni/run_qwen3_omni_thinker_dapo_lora_v1.sh"
    data_dir = launcher_root / ("custom data" if custom_files else "data/avqa_r1_6k")
    train, val = str(data_dir / "train.parquet"), str(data_dir / "validation.parquet")
    env = {"TRAIN_FILE": train, "VAL_FILE": val} if custom_files else {"HOME": str(launcher_root)}
    (invocation,) = capture_launcher(script, launcher_root, **env)
    config = compose_launcher(invocation)
    assert invocation.argv[:2] == ["-m", "verl_omni.trainer.main_omni"]
    actor = config.actor_rollout_ref.actor
    assert actor.policy_loss.loss_mode == "vanilla"
    assert (actor.clip_ratio_low, actor.clip_ratio_high, actor.clip_ratio_c) == (0.2, 0.28, 10.0)
    assert actor.loss_agg_mode == "token-mean"
    assert actor.use_kl_loss is False
    assert actor.entropy_coeff == 0
    assert actor.freeze_vision_tower is True
    exclusions = config.actor_rollout_ref.model.exclude_modules
    for tower in ("talker", "code2wav", "code_predictor", "visual", "audio_tower"):
        assert re.fullmatch(exclusions, f"model.{tower}.proj")
    algorithm = config.algorithm
    assert algorithm.trainer_type == "policy_gradient"
    assert algorithm.sample_source == "online"
    assert algorithm.adv_estimator == "grpo"
    assert algorithm.use_kl_in_reward is False
    assert algorithm.filter_groups.enable is False
    assert not any("overlong_buffer_cfg" in arg.partition("=")[0] for arg in invocation.argv)
    assert config.reward.reward_manager.source == "register"
    assert config.reward.reward_manager.name == "naive"
    assert config.reward.custom_reward_function.path == "verl_omni/utils/reward_score/choice_reward.py"
    assert config.reward.custom_reward_function.name == "compute_score"
    assert config.data.train_files == train
    assert config.data.val_files == val
    assert config.data.custom_cls.name == "QwenOmniRLHFDataset"
    assert config.data.seed == 42
    assert config.data.validation_shuffle is False
    assert config.data.val_max_samples == -1
    assert config.trainer.val_before_train is True
    assert config.trainer.test_freq == 10
    rollout = config.actor_rollout_ref.rollout
    assert rollout.engine_kwargs.vllm_omni.pipeline_name == "qwen3_omni_moe"
    val = rollout.val_kwargs
    assert val.n == 1 and val.do_sample is False
    assert (val.temperature, val.top_p, val.top_k) == (0, 1.0, -1)
