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

import ray
from verl.utils.device import get_visible_devices_keyword
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

from .nsight import _build_rollout_ray_actor_nsight_launch_options


class ProfiledVLLMHttpServer(vLLMHttpServer):
    """Control one Nsight session per server process tree."""

    _supported_profiler_tools = ("torch", "npu", "nsys")

    def _init_profiler(self) -> None:
        """Initialize the profiler and set the server report role."""
        super()._init_profiler()
        self.profiler_controller.save_file_prefix = f"rollout_server_node_{self.node_rank}"

    def _should_profile(self):
        """Exclude server-controlled Nsight capture from engine profiling."""
        return self.profiler_controller.config.tool != "nsys" and super()._should_profile()

    async def start_profile(self, **kwargs):
        """Start server capture or delegate to the engine profiler."""
        if self.profiler_controller.config.tool == "nsys":
            # One controller per Nsight session; its capture includes engine subprocesses.
            # Forwarding the same CUDA-profiler calls can discard repeated capture ranges.
            self.profiler_controller.start(**kwargs)
        else:
            await super().start_profile(**kwargs)

    async def stop_profile(self):
        """Stop server capture without running a duplicate finish command."""
        if self.profiler_controller.config.tool == "nsys":
            self.profiler_controller.stop(run_command=False)
        else:
            await super().stop_profile()


class ProfiledVLLMReplica(vLLMReplica):
    """Attach Nsight and assigned devices before creating server processes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(ProfiledVLLMHttpServer)

    def _get_server_env_vars(self, node_ids: list[str], node_rank: int, cuda_visible_devices: str) -> dict[str, str]:
        """Expose assigned devices before Nsight initializes CUDA."""
        env_vars = super()._get_server_env_vars(node_ids, node_rank, cuda_visible_devices)
        env_vars[get_visible_devices_keyword()] = cuda_visible_devices
        return env_vars

    def _get_server_extra_runtime_env(self, node_ids: list[str], node_rank: int, cuda_visible_devices: str) -> dict:
        """Add rank-selected Nsight launch options for this server."""
        nsight_options = _build_rollout_ray_actor_nsight_launch_options(
            self.config.profiler,
            replica_rank=self.replica_rank,
            replica_world_size=self.world_size,
            role=f"rollout_server_node_{node_rank}",
        )
        return {"nsight": nsight_options} if nsight_options is not None else {}
