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
"""Exercise H3 Image training transport, adjacent PDD states and the policy gradient."""

import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from verl_omni.pipelines.minimax_h3_flow_grpo.common import configure_flow_scheduler
from verl_omni.pipelines.minimax_h3_image_flow_grpo import MiniMaxH3ImageFlowGRPO as Actor
from verl_omni.pipelines.minimax_h3_image_flow_grpo import MiniMaxH3ImageFlowGRPOPipeline as Rollout
from verl_omni.pipelines.minimax_h3_image_flow_grpo import vllm_omni_rollout_adapter as rollout_module
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.trainer.diffusion.diffusion_algos import FlowGRPOLoss

GRID = [1.0, 0.96752, 0.88755, 0.75, 0.53277, 0.23201, 0.0]


@pytest.fixture
def pipeline():
    """Run the native image pipeline on CPU with lightweight replacements for the model weights."""

    def transformer(pdd_step, x, img_pos_info, *, skip_mask_out_condition, **kwargs):
        assert skip_mask_out_condition is True
        video_rows = x[0, img_pos_info["position_ids"]]
        return torch.full_like(video_rows, 0.01 * pdd_step), None

    def encode_image_latent(image, *, generator, group):
        grid = rollout_module.pipeline_minimax_h3_image.minimax_h3_image_reference_grid(*image.size)
        return torch.zeros(1, 24, 1, *grid)

    pipeline = object.__new__(Rollout)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.supported_tasks = {"t2i", "edit"}
    pipeline.min_generation_area = None
    pipeline.pdd_sigmas = GRID
    pipeline.num_steps = len(GRID) - 1
    pipeline._vae_group = None
    pipeline.vae = SimpleNamespace(encode_image_latent=encode_image_latent, normalize_latent=lambda latent: latent)
    pipeline.encode_prompt = lambda prompt, references: (torch.ones(3, 8), torch.ones(3, dtype=torch.long))
    pipeline.transformer = Mock(spec=transformer, side_effect=transformer)
    return pipeline


def _request(prompt, sde_type):
    sampling = OmniDiffusionSamplingParams(
        seed=53,
        height=64,
        width=64,
        output_type="latent",
        generator_device="cpu",
        extra_args={"sde_window_range": [1, 3], "sde_window_size": 2, "noise_level": 0.8, "sde_type": sde_type},
    )
    request = OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="test")
    return DiffusionRequestBatch(requests=[request])


def test_training_rejects_edit_references_before_a_denoising_step(pipeline):
    """H3 Image can serve edits, but FlowGRPO has no slots for their reference rows."""
    prompt = {"prompt": "image", "multi_modal_data": {"image": [Image.new("RGB", (32, 32))]}}
    with pytest.raises(ValueError, match="text-to-image prompts"):
        pipeline.forward(_request(prompt, "cps"))
    pipeline.transformer.assert_not_called()


@pytest.mark.parametrize("sde_type", ["cps", "sde"])
def test_rollout_replay_and_gradient(pipeline, sde_type):
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3ImagePipeline", "flow_grpo") is Actor
    assert VllmOmniPipelineBase.get_class("MiniMaxH3ImagePipeline", "flow_grpo") is Rollout
    native = rollout_module.pipeline_minimax_h3_image
    result = pipeline.forward(_request({"prompt": "image"}, sde_type))
    assert pipeline.transformer.call_count == pipeline.num_steps
    batch = dict(result.output["metadata"]["rl"], **result.output["metadata"]["prompt_embeddings"])
    batch["all_latents"] = result.trajectory_latents
    times = result.trajectory_timesteps
    assert batch["all_latents"].shape == (1, 3, 4, 96)
    assert batch["pdd_step_indices"].tolist() == [[1, 2]]
    assert batch["prompt_embeds_mask"].tolist() == [[1, 1, 1]]
    assert pipeline._trajectory is None and pipeline._sampling is None

    # Score exactly the actions sampled above, then change the policy and score them again.
    class TestActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.offset = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, hidden_states, pdd_step_index, **kwargs):
            return (torch.ones_like(hidden_states) * (0.01 * pdd_step_index + self.offset),)

    model = TestActor()
    scheduler = FlowMatchSDEDiscreteScheduler()
    configure_flow_scheduler(scheduler, native.minimax_h3_image_run_sigmas(GRID), "cpu")
    cfg = SimpleNamespace(algo=SimpleNamespace(sde_type=sde_type, noise_level=0.8))
    for k in (0, 1):
        ins, neg = Actor.prepare_model_inputs(
            model,
            cfg,
            batch["all_latents"],
            times,
            batch["prompt_embeds"],
            batch["prompt_embeds_mask"],
            None,
            None,
            batch,
            k,
        )
        score, *_ = Actor.forward_and_sample_previous_step(model, scheduler, cfg, ins, neg, batch, k)
        old = result.trajectory_log_probs[:, k]
        torch.testing.assert_close(score, old)
        loss, metrics = FlowGRPOLoss.compute_loss(
            old_log_prob=old,
            log_prob=score,
            advantages=torch.ones_like(old),
            config=SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5, clip_ratio=0.2)),
        )
        assert all(math.isfinite(value) for value in metrics.values())
        loss.backward()
    assert torch.isfinite(model.offset.grad) and model.offset.grad.abs() > 0
    with torch.no_grad():
        model.offset.add_(0.15)
    changed, *_ = Actor.forward_and_sample_previous_step(model, scheduler, cfg, ins, neg, batch, k)
    assert not torch.allclose(changed, old)


def test_release_grid_needs_no_legacy_actor_heads(tmp_path):
    """Use the released sigma grid without loading or injecting an extra head file."""
    (tmp_path / "pdd_config.json").write_text(json.dumps({"sigmas": GRID, "num_inference_steps": 6}))
    cfg = SimpleNamespace(path=str(tmp_path), pipeline=SimpleNamespace(num_inference_steps=6))
    scheduler = FlowMatchSDEDiscreteScheduler()
    Actor.set_timesteps(scheduler, cfg, "cpu")
    torch.testing.assert_close(scheduler.sigmas, torch.tensor(GRID))
    cfg.pipeline.num_inference_steps = 5
    with pytest.raises(ValueError, match="released PDD grid"):
        Actor.set_timesteps(scheduler, cfg, "cpu")


def test_prompt_cache_keeps_native_token_ids_distinct(monkeypatch):
    """Cache the same IDs together without merging different pre-tokenized prompts."""
    from verl_omni.pipelines.minimax_h3_diffusion_nft.common import MINIMAX_H3_TOKEN_ID_NATIVE_KEY

    cache = {}

    def encode(pipeline, prompt, references):
        if prompt not in cache:
            cache[prompt] = torch.tensor(pipeline.tokenizer(prompt)["input_ids"])
        return cache[prompt], None

    monkeypatch.setattr(rollout_module.MiniMaxH3ImagePipeline, "_encode_text", encode)
    pipeline = object.__new__(Rollout)
    torch.nn.Module.__init__(pipeline)
    tokenizer = lambda text: {"input_ids": [-1]}
    pipeline.tokenizer = tokenizer
    for ids in ([11, 12], [21, 22], [11, 12]):
        request = SimpleNamespace(
            prompts=[{"prompt_ids": ids}],
            sampling_params=SimpleNamespace(extra_args={MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True}),
        )
        pipeline._ensure_prompt_text(request)
        result, _ = pipeline.encode_prompt(request.prompts[0]["prompt"], [])
        assert result.tolist() == ids
        assert pipeline.tokenizer is tokenizer
    assert len(cache) == 2
