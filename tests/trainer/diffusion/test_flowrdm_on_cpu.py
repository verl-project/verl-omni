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
"""CPU tests for FlowRDM configuration validation."""

import pytest

from verl_omni.workers.config import DiffusionLossConfig


def test_flowrdm_loss_config_defaults():
    cfg = DiffusionLossConfig()
    assert cfg.flowrdm_kernel == "gaussian"
    assert cfg.flowrdm_bandwidth_multiplier == 0.5
    assert cfg.flowrdm_step_size == 1.0
    assert cfg.flowrdm_representation_mode == "dit_text_latent"
    assert cfg.flowrdm_feature_chunk == 8
    assert cfg.flowrdm_pull_back_chunk == 4
    assert cfg.flowrdm_fixed_bandwidths is None


def test_flowrdm_loss_config_accepts_valid_overrides():
    cfg = DiffusionLossConfig(
        flowrdm_kernel="linear",
        flowrdm_bandwidth_multiplier=1.25,
        flowrdm_step_size=0.5,
        flowrdm_representation_mode="latent",
        flowrdm_feature_chunk=16,
        flowrdm_pull_back_chunk=2,
        flowrdm_fixed_bandwidths={"latent": 1.5, "dit_text": 2.0},
    )
    assert cfg.flowrdm_kernel == "linear"
    assert cfg.flowrdm_bandwidth_multiplier == pytest.approx(1.25)
    assert cfg.flowrdm_step_size == pytest.approx(0.5)
    assert cfg.flowrdm_representation_mode == "latent"
    assert cfg.flowrdm_feature_chunk == 16
    assert cfg.flowrdm_pull_back_chunk == 2
    assert cfg.flowrdm_fixed_bandwidths == {"latent": 1.5, "dit_text": 2.0}


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"flowrdm_kernel": "laplacian"}, "flowrdm_kernel"),
        ({"flowrdm_bandwidth_multiplier": 0.0}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_bandwidth_multiplier": float("nan")}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_bandwidth_multiplier": True}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_step_size": -1.0}, "flowrdm_step_size"),
        ({"flowrdm_step_size": float("inf")}, "flowrdm_step_size"),
        ({"flowrdm_step_size": True}, "flowrdm_step_size"),
        ({"flowrdm_representation_mode": "unknown"}, "flowrdm_representation_mode"),
        ({"flowrdm_feature_chunk": 0}, "flowrdm_feature_chunk"),
        ({"flowrdm_feature_chunk": True}, "flowrdm_feature_chunk"),
        ({"flowrdm_pull_back_chunk": 0}, "flowrdm_pull_back_chunk"),
        ({"flowrdm_pull_back_chunk": False}, "flowrdm_pull_back_chunk"),
        ({"flowrdm_fixed_bandwidths": {}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": 0.0}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": float("nan")}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": True}}, "flowrdm_fixed_bandwidths"),
    ],
)
def test_flowrdm_loss_config_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiffusionLossConfig(**kwargs)
