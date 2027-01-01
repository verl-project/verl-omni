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
"""Controller Nsight launch options and capture state."""

from omegaconf import DictConfig, OmegaConf
from verl.plugin.platform import get_platform


def _count_controller_capture_ranges(profile_steps: list[int], profile_continuous_steps: bool) -> int:
    """Return the number of CUDA profiler capture ranges emitted by the controller."""
    steps = sorted(set(profile_steps))
    if not profile_continuous_steps:
        return len(steps)
    return sum(index == 0 or step != steps[index - 1] + 1 for index, step in enumerate(steps))


def resolve_controller_nsight_options(config: DictConfig) -> dict:
    """Resolve controller Nsight options for the configured profiling steps."""
    nsight_options = OmegaConf.to_container(config.global_profiler.global_tool_config.nsys.controller_nsight_options)
    if nsight_options.get("capture-range") == "cudaProfilerApi" and nsight_options.get("capture-range-end") is None:
        capture_count = _count_controller_capture_ranges(
            OmegaConf.select(config, "global_profiler.steps"),
            OmegaConf.select(config, "global_profiler.profile_continuous_steps", default=False),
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
