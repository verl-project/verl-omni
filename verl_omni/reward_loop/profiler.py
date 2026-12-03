# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Reward-loop profiling shared by Omni reward configurations."""

import copy

import ray
from verl.experimental.reward_loop.reward_loop import RewardLoopManager, RewardLoopWorker
from verl.plugin.platform import get_platform

from verl_omni.utils.profiling.llm_server import ProfiledRewardModelManager as RewardModelManager
from verl_omni.utils.profiling.nsight import (
    _build_ray_actor_nsight_launch_options,
    _ray_actor_profile_enabled,
    _resolve_ray_actor_profiler_config,
)
from verl_omni.utils.profiling.ray_profile import _RayActorProfilerMixin


class ProfiledRewardLoopWorker(_RayActorProfilerMixin, RewardLoopWorker):
    """Reward worker with independently controlled profiling."""


class ProfiledRewardLoopManager(RewardLoopManager):
    """Initialize and control profiling after reward workers are created."""

    # Subclasses may override to select the worker implementation.
    _reward_loop_worker_class = ProfiledRewardLoopWorker

    def __init__(self, config, rm_resource_pool=None):
        super().__init__(config=config, rm_resource_pool=rm_resource_pool)
        self._init_reward_loop_profilers()

    def _create_reward_model_manager(self, config, resource_pool):
        """Resolve a private config before creating the profiled reward model manager."""
        reward_model_config = copy.deepcopy(config)
        profiler_config = reward_model_config.rollout.get("profiler")
        if profiler_config is not None:
            reward_model_config.rollout.profiler = _resolve_ray_actor_profiler_config(profiler_config, self.config)
        return RewardModelManager(reward_model_config, resource_pool)

    def _init_reward_loop_workers(self):
        """Create workers using _reward_loop_worker_class; subclasses may override."""
        self.reward_loop_workers_class = ray.remote(self._reward_loop_worker_class)
        self.reward_loop_workers = []
        num_workers = self.config.reward.num_workers
        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        profiler_config = _resolve_ray_actor_profiler_config(getattr(self.config.reward, "profiler", None), self.config)

        for i in range(num_workers):
            # Round-robin scheduling over the all nodes
            node_id = node_ids[i % len(node_ids)]

            actor_options = {
                "name": f"reward_loop_worker_{i}",
                "scheduling_strategy": ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_id,
                    soft=True,
                ),
            }
            nsight_options = _build_ray_actor_nsight_launch_options(
                profiler_config,
                rank=i,
                role="reward_loop",
            )
            if nsight_options is not None:
                # The CUDA profiler API needs device visibility even without a GPU allocation.
                actor_options["runtime_env"] = {
                    "nsight": nsight_options,
                    "env_vars": {name: "1" for name in get_platform().ray_noset_envvars()},
                }
            self.reward_loop_workers.append(
                self.reward_loop_workers_class.options(
                    **actor_options,
                ).remote(self.config, self.reward_router_address)
            )

    def _init_reward_loop_profilers(self) -> None:
        """Initialize profilers after worker creation; subclasses may override."""
        profiler_config = _resolve_ray_actor_profiler_config(getattr(self.config.reward, "profiler", None), self.config)
        self._profile_reward_loop_workers = _ray_actor_profile_enabled(profiler_config)
        if self._profile_reward_loop_workers:
            ray.get(
                [
                    worker.init_profiler.remote(i, profiler_config, "reward_loop")
                    for i, worker in enumerate(self.reward_loop_workers)
                ]
            )

    def start_profile(self, **kwargs) -> None:
        """Start profiling on every selected reward-loop worker."""
        if not self._profile_reward_loop_workers:
            return
        ray.get([worker.start_profile.remote(**kwargs) for worker in self.reward_loop_workers])

    def stop_profile(self, run_command: bool = True) -> None:
        """Stop profiling on every selected reward-loop worker."""
        if not self._profile_reward_loop_workers:
            return
        ray.get([worker.stop_profile.remote(run_command=run_command) for worker in self.reward_loop_workers])
