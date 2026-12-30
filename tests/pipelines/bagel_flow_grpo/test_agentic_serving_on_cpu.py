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


@pytest.mark.parametrize("fold", [False, True])
def test_gen_replay_rows_survive_sharding(fold):
    import torch
    from verl.utils.tensor import tensordict_utils as tu

    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.advantages import (
        build_gen_flowgrpo_proto,
        fold_gen_prompt_token_ids,
    )
    from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.batch import episode_numeric_id, prepare_gen_shard

    rows = [
        dict(
            gen_group_uid="g",
            episode_uid=str(n),
            rm_score=1.0,
            prompt_token_ids=[n, 3],
            rollout_log_probs=[0.1] * n,
            all_latents=torch.ones(n + 1, 1, 2),
            all_timesteps=list(range(n, 0, -1)),
        )
        for n in (2, 1)
    ]
    proto = build_gen_flowgrpo_proto(rows)
    if fold:
        fold_gen_prompt_token_ids(proto)
        assert "prompt_token_ids" not in proto.non_tensor_batch
    batch = proto.to_tensordict()
    batch["advantages"] = torch.ones(2, 2)
    shard = prepare_gen_shard(
        batch,
        torch.tensor([episode_numeric_id("1")]),
        dp_group=None,
        micro_size=3,
        collective_device=torch.device("cpu"),
    )
    assert tu.get(shard, "prompt_token_ids") == [[1, 3]] * 3
    assert shard["gen_row_id"].tolist() == [1, -1, -2]
    assert shard["parent_episode_id"].tolist() == [episode_numeric_id("1"), -1, -1]
    assert shard["advantages"].tolist() == [[1, 0], [0, 0], [0, 0]]


def test_explicit_head_and_left_padded_positions(tmp_path):
    import json

    import torch
    from safetensors.torch import save_file

    from verl_omni.pipelines.bagel_flow_grpo.bagel_corl import BagelForCoRL, route_actor_weight_for_und_ar
    from verl_omni.pipelines.bagel_flow_grpo.bagel_model import BagelTrainingConfig

    llm = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        tie_word_embeddings=True,
    )
    (tmp_path / "config.json").write_text(json.dumps({"llm_config": llm, "max_latent_size": 2}))
    model = BagelForCoRL(BagelTrainingConfig.from_model_path(tmp_path))
    state = {route_actor_weight_for_und_ar("transformer." + k): v.contiguous() for k, v in model.state_dict().items()}
    path = tmp_path / "ema.safetensors"
    save_file(state, path)
    loaded = BagelForCoRL.from_pretrained(tmp_path, torch_dtype=torch.float32)
    torch.testing.assert_close(loaded.lm_head.weight, model.lm_head.weight)
    positions = []
    loaded.layers[0].register_forward_pre_hook(lambda module, args: positions.append(args[1].tolist()))
    ids = torch.tensor([[0, 0, 1, 2]])
    loaded.compute_und_log_prob(ids, ids.ne(0), ids.eq(2))
    assert positions[0] == [[0, 0, 0, 1]]
    del state["language_model.model.embed_tokens.weight"]
    save_file(state, path)
    with pytest.raises(ValueError, match="embed_tokens"):
        BagelForCoRL.from_pretrained(tmp_path)
