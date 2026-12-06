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
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def test_avqa_recipe_uses_common_settings_with_native_backend_presets():
    path = Path(__file__).resolve().parents[3] / "verl_omni" / "trainer" / "config"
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
    assert fsdp2.actor_rollout_ref.model.freeze_encoder_towers
    assert fsdp2.actor_rollout_ref.actor.fsdp_config.fsdp_size == 4
