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

from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from verl.utils.profiler.config import NsightToolConfig, ProfilerConfig

from verl_omni.utils.profiling.ray_profile import _RayActorProfilerMixin


def test_init_profiler_resolves_nsight_config():
    config = OmegaConf.create(
        {
            "tool": "nsys",
            "enable": True,
            "ranks": [2],
            "save_path": "traces",
            "tool_config": {"nsys": {"_target_": "verl.utils.profiler.config.NsightToolConfig", "discrete": True}},
        }
    )
    worker = _RayActorProfilerMixin()
    worker.init_profiler(2, config, role="reward_loop")

    assert worker.profiler.tool_config == NsightToolConfig(discrete=True)
    assert worker.profiler.check_enable()
    assert worker.profiler.check_this_rank()
    assert worker.profiler.save_file_prefix == "reward_loop"


def test_init_profiler_rejects_other_tools():
    worker = _RayActorProfilerMixin()
    worker.init_profiler(0, ProfilerConfig(tool="torch", enable=True), role="reward_loop")
    assert not worker.profiler.check_enable()


def test_start_profile_forwards_arguments():
    worker = _RayActorProfilerMixin()
    worker.profiler = Mock()

    worker.start_profile(role="reward_loop", profile_step="3")

    worker.profiler.start.assert_called_once_with(role="reward_loop", profile_step="3")


@pytest.mark.parametrize("kwargs, run_command", [({}, True), ({"run_command": False}, False)])
def test_stop_profile_forwards_finish_hook_control(kwargs, run_command):
    worker = _RayActorProfilerMixin()
    worker.profiler = Mock()

    worker.stop_profile(**kwargs)

    worker.profiler.stop.assert_called_once_with(run_command=run_command)
