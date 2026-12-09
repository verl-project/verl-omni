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

import copy
from unittest.mock import Mock, patch

from omegaconf import OmegaConf

from verl_omni.utils.profiling.llm_server import ProfiledLLMServerManager as LLMServerManager


def test_manager_resolves_profiler_in_a_private_rollout_config():
    config = OmegaConf.create(
        {
            "global_profiler": {"_target_": "verl.utils.profiler.config.GlobalProfilerConfig", "steps": [2]},
            "actor_rollout_ref": {
                "rollout": {
                    "_target_": "verl.workers.config.RolloutConfig",
                    "name": "vllm",
                    "nnodes": 1,
                    "profiler": {
                        "_target_": "verl.utils.profiler.ProfilerConfig",
                        "tool": "nsys",
                        "ray_actor_nsight_options": {"capture-range": "cudaProfilerApi"},
                    },
                },
                "model": {},
            },
        }
    )
    original = copy.deepcopy(config)
    with patch.object(LLMServerManager, "rollout_replica_class", Mock(), create=True):
        manager = LLMServerManager(config)

    assert manager.rollout_config.profiler.ray_actor_nsight_options["capture-range-end"] == "repeat-shutdown:1"
    assert config == original
