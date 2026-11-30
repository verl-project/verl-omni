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

"""Rollout manager configuration for independently profiled servers."""

import copy

from verl.experimental.reward_loop.reward_model import RewardModelManager
from verl.workers.rollout.llm_server import LLMServerManager

from .nsight import _resolve_ray_actor_profiler_config


class ProfiledLLMServerManager(LLMServerManager):
    """Resolve private rollout launch options before creating replicas."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.rollout_config = copy.deepcopy(config.actor_rollout_ref.rollout)
        self.rollout_replica_class = _profiled_replica_class(self.rollout_replica_class, self.rollout_config)
        if self.rollout_config.get("profiler") is not None:
            self.rollout_config.profiler = _resolve_ray_actor_profiler_config(self.rollout_config.profiler, config)


def _profiled_replica_class(replica_class, rollout_config):
    """Keep custom replicas while extending the standard vLLM implementation."""
    if rollout_config.get("name") == "vllm":
        from .vllm import ProfiledVLLMReplica, vLLMReplica

        if replica_class is vLLMReplica:
            return ProfiledVLLMReplica
    return replica_class


class ProfiledRewardModelManager(RewardModelManager):
    """Use the local server integration for standard vLLM reward models."""

    def _get_rollout_replica_class(self, rollout_config):
        """Select a profiled replica while preserving custom implementations."""
        return _profiled_replica_class(super()._get_rollout_replica_class(rollout_config), rollout_config)
