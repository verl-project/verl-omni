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
"""Synchronous v1 TDM (Trajectory Distribution Matching) diffusion trainer.

TDM reuses the sync v1 loop (colocated actor/rollout, sleep replicas after
sampling, weight sync at step end) because its student/fake-score/teacher
update is owned by the model engine registered for ``model_type=tdm_model``.
"""

import torch
from omegaconf import open_dict
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics

from verl_omni.trainer.diffusion.v1.trainer_base import register_diffusion_trainer
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.workers.config import DiffusionTDMConfig
from verl_omni.workers.config.reward import reward_scoring_configured


@register_diffusion_trainer("tdm")
class TDMDiffusionTrainerV1Sync(PolicyGradientDiffusionTrainerV1Sync):
    """TDM v1 trainer; the three-role update is delegated to the TDM engine."""

    # Keeps consecutive training steps from reusing each other's microbatch seeds.
    STEP_SEED_STRIDE = 10_000_019

    def __init__(self, config):
        # Instantiate the dataclass so __post_init__ validates the composed config.
        self.tdm_config = omega_conf_to_dataclass(config.tdm, DiffusionTDMConfig)
        # The student optimizer and its scheduler are built from actor.optim, so
        # seed the configured TDM student LR there before worker initialization.
        with open_dict(config):
            config.actor_rollout_ref.actor.optim.lr = float(self.tdm_config.student_lr)
        self._validate_batch_geometry(config)
        super().__init__(config)

    @staticmethod
    def _validate_batch_geometry(config) -> None:
        """Reject a GPU count or SP degree that cannot split the TDM mini-batch."""
        mini_batch = int(config.actor_rollout_ref.actor.ppo_mini_batch_size)
        mini_batch *= max(int(config.actor_rollout_ref.rollout.n), 1)
        world_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes)
        ulysses = int(config.actor_rollout_ref.actor.fsdp_config.get("ulysses_sequence_parallel_size", 1) or 1)
        if ulysses <= 0 or world_size % ulysses != 0:
            raise ValueError(f"Cannot derive the data-parallel size from {world_size} GPUs and ulysses={ulysses}.")
        dp_size = world_size // ulysses
        if mini_batch % dp_size != 0:
            raise ValueError(
                f"ppo_mini_batch_size * rollout.n ({mini_batch}) must divide the data-parallel size "
                f"({dp_size}); adjust NUM_GPUS or the batch size."
            )

    def _compute_metrics(self, batch_meta, metrics, timing_raw, global_steps, epoch):
        """TDM is reward-free; skip the PG reward/advantage metric fields."""
        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        for key, value in timing_raw.items():
            metrics.setdefault(f"timing/{key}", value)
        return metrics

    def get_reward_handles(self):
        """Keep configured reward workers for validation; reward-free runs get none."""
        if not reward_scoring_configured(self.config):
            return None
        return super().get_reward_handles()

    @classmethod
    def _tdm_step_seed(cls, base_seed: int, global_steps: int) -> int:
        return int(base_seed) + int(global_steps) * cls.STEP_SEED_STRIDE

    def _assign_actor_update_metadata(self, batch_td) -> None:
        """Forward the TDM knobs that the engine reads from the training batch."""
        tdm = self.tdm_config
        seed = self._tdm_step_seed(self.config.actor_rollout_ref.actor.data_loader_seed, self.global_steps)
        for key, value in (
            ("tdm_fake_score_lr", float(tdm.fake_score_lr)),
            ("tdm_fake_score_betas", tuple(tdm.fake_score_betas)),
            ("tdm_max_grad_norm", float(tdm.max_grad_norm)),
            ("tdm_teacher_guidance_scale", float(tdm.teacher_guidance_scale)),
            ("tdm_score_weight", float(tdm.score_weight)),
            ("tdm_normalization_epsilon", float(tdm.normalization_epsilon)),
            ("tdm_objective_variant", tdm.objective_variant),
            ("tdm_seed", seed),
        ):
            tu.assign_non_tensor_data(batch_td, key, value)
        if tdm.huber_c is not None:
            tu.assign_non_tensor_data(batch_td, "tdm_huber_c", float(tdm.huber_c))
        if tdm.ema_decay is not None:
            tu.assign_non_tensor_data(batch_td, "tdm_ema_decay", float(tdm.ema_decay))

    def _train_sampled_batch(self, metrics, timing_raw, batch_meta, data=None, teacher_handle=None):
        """Run one reward-free TDM update on an already sampled batch."""
        if data is None:
            data = self._read_training_batch(batch_meta)
        if "sample_level_rewards" not in data.batch:
            data.batch["sample_level_rewards"] = torch.zeros(len(data), dtype=torch.float32)
        if "sample_level_scores" not in data.batch:
            data.batch["sample_level_scores"] = data.batch["sample_level_rewards"]
        with marked_timer("update_actor", timing_raw, color="red"):
            actor_output = self._update_actor(data)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
        return batch_meta
