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
from verl import DataProto
from verl.utils import tensordict_utils as tu
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict

from verl_omni.trainer.diffusion.diffusion_trainer_utils import _to_diffusion_worker_tensordict
from verl_omni.trainer.diffusion.v1.trainer_base import register_diffusion_trainer
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding


@register_diffusion_trainer("tdm")
class TDMDiffusionTrainerV1Sync(PolicyGradientDiffusionTrainerV1Sync):
    """TDM v1 trainer; the three-role update is delegated to the TDM engine."""

    def _compute_metrics(self, batch_meta, metrics, timing_raw, global_steps, epoch):
        """TDM is reward-free; skip the PG reward/advantage metric fields."""
        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        for key, value in timing_raw.items():
            metrics.setdefault(f"timing/{key}", value)
        return metrics

    def get_reward_handles(self):
        """TDM is reward-free; never build or call reward workers."""
        return None

    def _tdm_update_actor(self, data: DataProto) -> DataProto:
        """Send the sampled TDM batch and its update knobs to the actor workers."""
        rollout_config = self.config.actor_rollout_ref.rollout
        data.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch_td = _to_diffusion_worker_tensordict(data)
        batch_td = embeds_padding_2_no_padding(batch_td)
        actor_cfg = self.config.actor_rollout_ref.actor
        mini_batch_size = actor_cfg.ppo_mini_batch_size * rollout_config.n
        tu.assign_non_tensor(
            batch_td,
            global_batch_size=mini_batch_size,
            mini_batch_size=mini_batch_size,
            epochs=actor_cfg.ppo_epochs,
            seed=actor_cfg.data_loader_seed,
            dataloader_kwargs={"shuffle": False},
            height=self.config.actor_rollout_ref.model.pipeline.height,
            width=self.config.actor_rollout_ref.model.pipeline.width,
            vae_scale_factor=self.config.actor_rollout_ref.model.get("vae_scale_factor", 8),
        )
        tdm = self.config.tdm
        seed = int(actor_cfg.data_loader_seed) + int(getattr(self, "global_steps", 0))
        for key, value in (
            ("tdm_fake_score_lr", float(tdm.fake_score_lr)),
            ("tdm_student_lr", float(tdm.student_lr)),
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
        actor_output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/")
        if (actor_mfu := actor_output.pop("actor/mfu", None)) is not None:
            actor_output["perf/mfu/actor"] = actor_mfu
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

    def _train_sampled_batch(self, metrics, timing_raw, batch_meta, data=None, teacher_handle=None):
        """Run one reward-free TDM update on an already sampled batch."""
        if data is None:
            data = self._read_training_batch(batch_meta)
        if "sample_level_rewards" not in data.batch:
            data.batch["sample_level_rewards"] = torch.zeros(len(data), dtype=torch.float32)
        if "sample_level_scores" not in data.batch:
            data.batch["sample_level_scores"] = data.batch["sample_level_rewards"]
        with marked_timer("update_actor", timing_raw, color="red"):
            actor_output = self._tdm_update_actor(data)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
        return batch_meta
