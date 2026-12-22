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
"""Serving metadata validation needs no episode collector or trajectory state."""

import sys

import pytest

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import serving_rollout_provenance


def test_observed_serving_identity_is_preserved_without_loading_the_collector():
    loaded = set(sys.modules)
    result = serving_rollout_provenance(
        {"rollout_policy_version": 7, "rollout_replica_id": "replica-1", "serving_provenance_verified": True},
        required=True,
    )
    assert result == {
        "rollout_policy_version": 7,
        "rollout_replica_id": "replica-1",
        "serving_provenance_verified": True,
    }
    assert "verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.episode" not in set(sys.modules) - loaded
    assert serving_rollout_provenance.__module__ == "verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving"


@pytest.mark.parametrize(
    "field,value", [("rollout_policy_version", True), ("rollout_policy_version", -1), ("rollout_replica_id", "")]
)
def test_malformed_observed_identity_is_rejected(field, value):
    with pytest.raises(ValueError, match="Invalid observed serving"):
        serving_rollout_provenance({field: value})


def test_a_request_step_cannot_stand_in_for_observed_serving_identity():
    assert not serving_rollout_provenance({"global_steps": 7})["serving_provenance_verified"]
    with pytest.raises(ValueError, match="observed serving version"):
        serving_rollout_provenance({"global_steps": 7}, required=True)


@pytest.mark.parametrize("layout,shape", [("CHW", (1, 2, 2)), ("HWC", (2, 2, 1))])
def test_single_channel_preview(tmp_path, layout, shape):
    import torch
    from PIL import Image

    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import save_diffusion_image
    from verl_omni.pipelines.rollout_media import MediaArtifact, MediaSpec

    artifact = MediaArtifact(MediaSpec("image", "decoded", layout), torch.full(shape, 37, dtype=torch.uint8))
    path = save_diffusion_image(artifact, seed=0, root=str(tmp_path))
    assert (tmp_path / path).stat().st_mode & 0o077 == 0
    with Image.open(path) as image:
        assert image.getpixel((0, 0)) == (37, 37, 37)


@pytest.mark.parametrize("size", [-1, 0])
def test_reject_invalid_gen_window(size, monkeypatch):
    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import build_gen_sampling_params

    monkeypatch.setenv("BAGEL_CORL_GEN_DECODE", "sde")
    config = {
        "calculate_log_probs": True,
        "pipeline": {"num_inference_steps": 4},
        "algo": {"noise_level": 0.5, "sde_window_size": size},
    }
    with pytest.raises(ValueError, match="sde_window_size"):
        build_gen_sampling_params(config)


def test_single_step_denoising_requires_disabled_noise():
    from verl_omni.pipelines.bagel_flow_grpo.vllm_omni_rollout_adapter import _pick_sde_window

    with pytest.raises(ValueError, match="at least two"):
        _pick_sde_window(1, (2, 7), 0, num_denoise_steps=1)
    assert _pick_sde_window(0, None, 0, num_denoise_steps=1) is None
