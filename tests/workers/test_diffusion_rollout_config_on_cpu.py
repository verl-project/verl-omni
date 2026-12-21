# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""L1 CPU contracts for the optional SDE window seed in rollout config conversion."""

from verl.utils.misc.config import omega_conf_to_dataclass

from verl_omni.workers.config.diffusion.rollout import DiffusionRolloutConfig


def test_null_sde_window_seed_survives_rollout_config_conversion():
    config = omega_conf_to_dataclass(
        {"name": "vllm_omni", "algo": {"sde_window_seed": None}}, dataclass_type=DiffusionRolloutConfig
    )

    assert config.algo.sde_window_seed is None


def test_sde_window_seed_defaults_to_unset():
    config = omega_conf_to_dataclass({"name": "vllm_omni"}, dataclass_type=DiffusionRolloutConfig)

    assert config.algo.sde_window_seed is None
