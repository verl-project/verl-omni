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
Only the algorithm-specific update (``_train_sampled_batch``) differs, and
Phase B implements it.
"""

from verl_omni.trainer.diffusion.v1.trainer_base import register_diffusion_trainer
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync


@register_diffusion_trainer("tdm")
class TDMDiffusionTrainerV1Sync(PolicyGradientDiffusionTrainerV1Sync):
    """TDM v1 trainer; the three-role update is delegated to the TDM engine."""

    def _train_sampled_batch(self, metrics, timing_raw, batch_meta, data=None, teacher_handle=None):
        raise NotImplementedError(
            "TDM student/fake-score/teacher updates are not implemented yet (Phase B). "
            "The TDM engine (model_type=tdm_model) will own the three-role update instead of PPO."
        )
