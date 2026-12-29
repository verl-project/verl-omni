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
"""Omni colocate-async trainer: a thin ``PPOTrainerColocateAsync`` subclass."""

import ray
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.utils.misc.config import omega_conf_to_dataclass

from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.workers.config import OmniModelConfig


@register_trainer("omni_colocate_async")
class OmniPPOTrainerColocateAsync(OmniPPOTrainer, PPOTrainerColocateAsync):
    """``PPOTrainerColocateAsync`` subclass that wires tokenizer/processor
    from ``OmniModelConfig`` and the omni actor worker. Warmup and the
    async lifecycle hooks are inherited and read ``trainer.v1.colocate_async``.
    """

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        # Upstream's actor worker has no omni model path.
        from verl_omni.workers.engine_workers import ActorRolloutRefWorker

        for role in (Role.ActorRolloutRef, Role.ActorRollout):
            if role in self.role_worker_mapping:
                self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)

    def _init_tokenizer(self):
        # Skip super(): OmniModelConfig loads tokenizer/processor via the registered adapter.
        model_config: OmniModelConfig = omega_conf_to_dataclass(self.config.actor_rollout_ref.model, OmniModelConfig)
        self.tokenizer = model_config.tokenizer
        self.processor = model_config.processor
