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
"""Shared Ray launch options and controller capture state for Omni profiling."""

from verl.plugin.platform import get_platform
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import is_cuda_available
from verl.utils.profiler import build_controller_nsight_launch_options
from verl.utils.profiler.config import GlobalProfilerConfig


def _build_controller_runner_options(config) -> dict:
    """Build the TaskRunner actor options for controller Nsight capture."""
    profiler = omega_conf_to_dataclass(config.get("global_profiler")) or GlobalProfilerConfig()
    if is_cuda_available and profiler.tool == "nsys" and profiler.steps:
        from verl.utils.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        nsight_options = build_controller_nsight_launch_options(profiler)
        return {"runtime_env": {"nsight": nsight_options}}
    return {}


class ControllerNsightProfiler:
    """Track controller CUDA-profiler API capture independently of worker lifecycles."""

    def __init__(self, *, enabled: bool):
        self.enabled = enabled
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
