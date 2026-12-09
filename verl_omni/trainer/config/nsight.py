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

"""Global Nsight configuration for Omni trainers."""

from dataclasses import dataclass, field
from typing import Any

from verl.utils.profiler.config import GlobalNsightToolConfig as VerlGlobalNsightToolConfig

__all__ = ["GlobalNsightToolConfig"]


@dataclass
class GlobalNsightToolConfig(VerlGlobalNsightToolConfig):
    """Nsight launch options for the controller, workers, and GPU metrics session."""

    # An empty mapping disables the dedicated GPU metrics session.
    gpu_metrics_nsight_options: dict[str, Any] | None = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        options = self.gpu_metrics_nsight_options
        if options and options.get("capture-range") != "cudaProfilerApi":
            raise ValueError("GPU metrics profiling requires capture-range=cudaProfilerApi")
