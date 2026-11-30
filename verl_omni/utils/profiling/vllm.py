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

"""Nsight integration for vLLM-based rollout servers."""

import logging

import ray
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_visible_devices_keyword
from verl.utils.profiler import build_rollout_dist_profiler, rollout_profiler_global_ranks
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

from .nsight import _build_rollout_ray_actor_nsight_launch_options

logger = logging.getLogger(__name__)


class ProfiledVLLMHttpServer(vLLMHttpServer):
    """Control one Nsight session per server process tree."""

    def _init_profiler(self) -> None:
        # used for controlling vllm server profiler
        profiler_config = self.config.profiler
        tool_config = None
        if profiler_config is not None:
            if profiler_config.tool in ["torch", "npu", "nsys"]:
                tool_config = omega_conf_to_dataclass((profiler_config.tool_config or {}).get(profiler_config.tool))
            else:
                logger.warning(f"agent loop only support torch and npu profiler, got {profiler_config.tool}")
                profiler_config = None
        # `ranks` in the rollout profiler config are global GPU ranks (as in the training roles);
        # map them to the replica that owns them so e.g. ranks=[0, 8] with tp=8 profiles the replicas
        # holding global ranks 0 and 8 (replicas 0 and 1), not replica indices 0 and 8.
        self.replica_world_size = (
            self.config.tensor_model_parallel_size
            * self.config.data_parallel_size
            * self.config.pipeline_model_parallel_size
        )
        self.profiler_controller = build_rollout_dist_profiler(
            self.replica_rank, self.replica_world_size, config=profiler_config, tool_config=tool_config
        )
        self.profiler_controller.save_file_prefix = f"rollout_server_node_{self.node_rank}"
        # A tp>1 engine profiles its whole replica, but the user asked for specific global GPU ranks;
        # keep only those when relocating so ranks=[0, 8] yields exactly GPU 0 and 8, not their tp-mates.
        self.profiler_keep_global_ranks = rollout_profiler_global_ranks(profiler_config)

    def _should_profile(self):
        return self.profiler_controller._tool != "nsys" and super()._should_profile()

    async def start_profile(self, **kwargs):
        """Start server capture or delegate to the engine profiler."""
        if self.profiler_controller._tool == "nsys":
            # One controller per Nsight session; its capture includes engine subprocesses.
            # Forwarding the same CUDA-profiler calls can discard repeated capture ranges.
            self.profiler_controller.start(**kwargs)
        else:
            await super().start_profile(**kwargs)

    async def stop_profile(self):
        """Stop server capture without running a duplicate finish command."""
        if self.profiler_controller._tool == "nsys":
            self.profiler_controller.stop(run_command=False)
        else:
            await super().stop_profile()


class ProfiledVLLMReplica(vLLMReplica):
    """Attach Nsight and assigned devices before creating server processes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(ProfiledVLLMHttpServer)

    def _build_server_runtime_env(self, node_rank: int, cuda_visible_devices: str, node_ids: list[str]) -> dict:
        """Bind assigned devices and Nsight options before the server starts."""
        runtime_env = {
            "env_vars": {
                **self._get_server_env_vars(node_ids),
                # Nsight can initialize CUDA before the server constructor runs.
                get_visible_devices_keyword(): cuda_visible_devices,
            }
        }
        nsight_options = _build_rollout_ray_actor_nsight_launch_options(
            self.config.profiler,
            replica_rank=self.replica_rank,
            replica_world_size=self.world_size,
            role=f"rollout_server_node_{node_rank}",
        )
        if nsight_options is not None:
            runtime_env["nsight"] = nsight_options
        return runtime_env
