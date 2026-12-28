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
"""Colocated asynchronous FlowGRPO with whole-sample diffusion retries."""

import ray
from verl.utils.profiler import marked_timer
from verl.workers.rollout.llm_server import LLMServerManager

from verl_omni.trainer.diffusion.v1.trainer_base import register_diffusion_trainer
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.workers.config.reward import reward_pool_is_separate
from verl_omni.workers.rollout.diffusion_llm_server import (
    DEFAULT_REQUEST_TIMEOUT_S,
    DiffusionWholeSampleRetryLLMServerClient,
)


@register_diffusion_trainer("colocate_async")
class PolicyGradientDiffusionTrainerV1ColocateAsync(PolicyGradientDiffusionTrainerV1Sync):
    """Collect complete groups, reclaim rollout GPUs, train, then commit weights.

    Pending requests wait outside the rollout servers while the actor owns the
    GPUs. Aborted requests restart from the original prompt and noise seed.
    Actor PPO mini-batches run within one trainer step and one weight sync.
    """

    supports_seed_groups = False

    def get_llm_client(self):
        """Retry whole samples while the hybrid pool is temporarily unavailable."""
        return LLMServerManager.build_client(
            self.llm_server_manager,
            self.config,
            client_cls=DiffusionWholeSampleRetryLLMServerClient,
            only_hybrid=True,
            request_timeout_s=self.config.trainer.v1.colocate_async.get("request_timeout_s", DEFAULT_REQUEST_TIMEOUT_S),
        )

    def on_sample_end(self):
        """Close routing and reclaim rollout resources before actor computation."""
        manager = self.llm_server_manager
        with marked_timer("colocate_handoff_to_actor", self.timing_raw):
            # disable_pool removes the servers, aborts their requests and sleeps their engines in one
            # RPC; retries wait outside the servers until on_step_end routes to them again.
            ray.get(manager.disable_pool.remote(LLMServerManager.HYBRID_POOL))
        if self.curr_step_profile:
            self._stop_rollout_profiling()

    def on_step_end(self):
        """Reopen routing only after committing weights and resuming generation."""
        with marked_timer("update_weights", self.timing_raw, color="red"):
            with marked_timer("colocate_weight_sync", self.timing_raw):
                self.checkpoint_manager.update_weights(self.global_steps)
            with marked_timer("colocate_resume", self.timing_raw):
                self.checkpoint_manager.resume_generation_replicas()
            manager = self.llm_server_manager
            with marked_timer("colocate_route_open", self.timing_raw):
                ray.get(manager.enable_pool.remote(LLMServerManager.HYBRID_POOL))

    def _compute_validation_reward(self, data):
        if reward_pool_is_separate(self.config):
            return super()._compute_validation_reward(data)

        manager = self.llm_server_manager
        # In-flight hybrid requests are aborted rather than drained (the manager has no quiesce RPC).
        ray.get(manager.disable_pool.remote(LLMServerManager.HYBRID_POOL))

        reward = self._compute_reward_colocate(data)
        if self.config.actor_rollout_ref.rollout.free_cache_engine:
            self.checkpoint_manager.wake_up_replicas()
        self.checkpoint_manager.resume_generation_replicas()
        ray.get(manager.enable_pool.remote(LLMServerManager.HYBRID_POOL))
        return reward

    def prepare_step(self) -> dict:
        """Observe the sampleable depth from the data actor without consuming."""
        metrics = super().prepare_step()
        count = ray.get(self.streaming_dataloader.count_sampleable.remote(self.global_steps))
        metrics["rollout/queue/sampleable_groups"] = count
        return metrics

    def _sample_training_batch(self, batch_size):
        # The data actor enforces the colocate refill deadline (request_timeout_s) while serving this sample.
        batch, metrics = super()._sample_training_batch(batch_size)
        tags = [tag for tag in batch.tags if not tag.get("is_padding", False)]
        metrics["rollout/trained_trajectories/retries"] = sum(tag.get("rollout_retries", 0) for tag in tags)
        metrics["rollout/trained_trajectories/retry_wait_s"] = sum(tag.get("rollout_retry_wait_s", 0) for tag in tags)
        return batch, metrics

    def _compute_metrics(self, batch_meta, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch_meta, metrics, timing_raw, global_steps, epoch)
        metrics["perf/colocate_gpu_handoff_s"] = timing_raw["colocate_handoff_to_actor"] + timing_raw["update_weights"]
        metrics["perf/trained_trajectories_per_s"] = (
            sum(not tag.get("is_padding", False) for tag in batch_meta.tags) / timing_raw["step"]
        )
