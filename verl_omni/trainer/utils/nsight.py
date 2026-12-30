# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Nsight launch options and capture state for trainer-controlled sessions."""

import ray
from omegaconf import DictConfig, OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from verl.plugin.platform import get_platform
from verl.utils.profiler import DistProfiler, ProfilerConfig
from verl.utils.profiler.config import NsightToolConfig


def _count_capture_ranges(profile_steps: list[int], profile_continuous_steps: bool) -> int:
    """Return the number of CUDA profiler capture ranges in the configured training steps."""
    steps = sorted(set(profile_steps))
    if not profile_continuous_steps:
        return len(steps)
    return sum(index == 0 or step != steps[index - 1] + 1 for index, step in enumerate(steps))


def resolve_controller_nsight_options(config: DictConfig) -> dict:
    """Resolve controller Nsight options for the configured profiling steps."""
    profiler = config.global_profiler
    return _resolve_capture_options(profiler, profiler.global_tool_config.nsys.controller_nsight_options)


def _resolve_capture_options(profiler: DictConfig, options: DictConfig) -> dict:
    nsight_options = OmegaConf.to_container(options)
    if nsight_options.get("capture-range") == "cudaProfilerApi" and nsight_options.get("capture-range-end") is None:
        capture_count = _count_capture_ranges(
            profiler.steps,
            profiler.get("profile_continuous_steps", False),
        )
        nsight_options["capture-range-end"] = f"repeat-shutdown:{capture_count}"
    return nsight_options


def is_controller_capture_enabled(config: DictConfig) -> bool:
    return (
        OmegaConf.select(config, "global_profiler.tool") == "nsys"
        and OmegaConf.select(config, "global_profiler.global_tool_config.nsys.controller_nsight_options.capture-range")
        == "cudaProfilerApi"
    )


class ControllerNsightProfiler:
    """Track controller CUDA-profiler API capture independently of worker lifecycles."""

    def __init__(self, config: DictConfig):
        self.enabled = is_controller_capture_enabled(config)
        self.active = False

    def start(self) -> bool:
        """Start enabled capture, returning whether this call started it."""
        if self.enabled:
            if self.active:
                raise RuntimeError("Controller Nsight profiling is already active")
            get_platform().profiler_start()
            self.active = True
            return True
        return False

    def stop(self) -> None:
        """Stop active capture and clear its state even if stopping fails."""
        if self.active:
            try:
                get_platform().profiler_stop()
            finally:
                self.active = False


def get_gpu_metrics_options(profiler: DictConfig) -> DictConfig | None:
    """Return the configured launch options when GPU metrics collection is enabled."""
    if profiler.get("tool") != "nsys" or not profiler.get("steps"):
        return None
    options = OmegaConf.select(profiler, "global_tool_config.nsys.gpu_metrics_nsight_options")
    if not options:
        return None
    if options.get("capture-range") != "cudaProfilerApi":
        raise ValueError("GPU metrics profiling requires capture-range=cudaProfilerApi")
    return options


class GpuMetricsProfiler:
    """Synchronize the dedicated node-local metrics actor with the trainer's window."""

    @classmethod
    def from_config(cls, profiler: DictConfig) -> "GpuMetricsProfiler | None":
        options = get_gpu_metrics_options(profiler)
        if options is not None:
            return cls(profiler, options)
        return None

    def __init__(self, profiler: DictConfig, options: DictConfig):
        launch_options = _resolve_capture_options(profiler, options)
        launch_options.setdefault("kill", "none")
        profiler_config = ProfilerConfig(
            tool="nsys",
            enable=True,
            ranks=[0],
            save_path=profiler.save_path,
            relocate_results=profiler.get("relocate_results", False),
            finish_hook_cmd=profiler.get("finish_hook_cmd"),
            finish_hook_all_ranks=profiler.get("finish_hook_all_ranks", False),
            finish_hook_ranks=profiler.get("finish_hook_ranks") or [],
        )
        self.actor = (
            ray.remote(DistProfiler)
            .options(
                num_cpus=0,
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=ray.get_runtime_context().get_node_id(), soft=False
                ),
                runtime_env={
                    "nsight": launch_options,
                    "env_vars": {name: "1" for name in get_platform().ray_noset_envvars()},
                },
            )
            .remote(
                rank=0,
                config=profiler_config,
                tool_config=NsightToolConfig(discrete=False),
                save_file_prefix="gpu_metrics",
            )
        )

    def start_profile(self) -> None:
        ray.get(self.actor.start.remote())

    def stop_profile(self, run_command: bool) -> None:
        ray.get(self.actor.stop.remote(run_command=run_command))
