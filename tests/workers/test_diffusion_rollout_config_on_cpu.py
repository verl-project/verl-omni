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

"""L1 CPU contracts for the SDE window fields in rollout config conversion."""

import pytest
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


def _windowed_rollout_config(sde_type: str, sde_window_range: list[int] | None) -> DiffusionRolloutConfig:
    return omega_conf_to_dataclass(
        {
            "name": "vllm_omni",
            "pipeline": {"num_inference_steps": 4},
            "algo": {"sde_type": sde_type, "sde_window_size": 2, "sde_window_range": sde_window_range},
        },
        dataclass_type=DiffusionRolloutConfig,
    )


@pytest.mark.parametrize("sde_window_range", [[0, 4], None])
def test_cps_window_that_can_reach_final_step_is_rejected(sde_window_range):
    with pytest.raises(ValueError, match="final CPS denoising step"):
        _windowed_rollout_config("cps", sde_window_range)


@pytest.mark.parametrize(("sde_type", "sde_window_range"), [("cps", [0, 3]), ("sde", [0, 4])])
def test_window_with_noise_on_every_step_is_accepted(sde_type, sde_window_range):
    config = _windowed_rollout_config(sde_type, sde_window_range)

    assert list(config.algo.sde_window_range) == sde_window_range


@pytest.mark.parametrize(
    "noise,log_probs,size,window",
    [(0.1, False, 4, [0, 4]), (0, True, 4, [0, 4]), (0, False, 3, [1, 4]), (0, False, 4, [0, 5])],
)
def test_cps_endpoint_requires_full_deterministic_replay(noise, log_probs, size, window):
    with pytest.raises(ValueError, match="final CPS denoising step"):
        omega_conf_to_dataclass(
            {
                "name": "vllm_omni",
                "calculate_log_probs": log_probs,
                "pipeline": {"num_inference_steps": 4},
                "algo": {
                    "sde_type": "cps",
                    "noise_level": noise,
                    "sde_window_size": size,
                    "sde_window_range": window,
                },
            },
            dataclass_type=DiffusionRolloutConfig,
        )


def test_cps_accepts_full_deterministic_replay():
    config = omega_conf_to_dataclass(
        {
            "name": "vllm_omni",
            "calculate_log_probs": False,
            "pipeline": {"num_inference_steps": 4},
            "algo": {"sde_type": "cps", "noise_level": 0.0, "sde_window_size": 4, "sde_window_range": [0, 4]},
        },
        dataclass_type=DiffusionRolloutConfig,
    )
    assert config.algo.sde_window_size == 4
    assert list(config.algo.sde_window_range) == [0, 4]
    assert config.algo.noise_level == 0 and not config.calculate_log_probs
