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

"""The LTX-2.3 DiffusionART rollout must hand training the states it visited and the guidance it applied.

The training forward recomputes the rollout velocity with the ``old`` adapter, under CFG only. A rollout that
drops a state, keeps an SDE step, or applies STG / modality / rescale guidance while still looking trainable
would give a wrong ``v_old`` without any error, so the sampler configuration, the ``T + 1`` state layout and
the conditions under which ``cfg_scales`` is published are pinned here.
"""

import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.ltx2.ltx2_conditioning import LTXPromptContext
from vllm_omni.diffusion.models.ltx2.ltx2_denoise import LTXPhaseResult
from vllm_omni.diffusion.models.ltx2.ltx2_guidance import LTXGuidanceSpec, LTXModalityGuidance
from vllm_omni.diffusion.models.ltx2.ltx2_latents import LTXAVState
from vllm_omni.diffusion.models.ltx2.ltx2_recipes import LTXPhaseRecipe
from vllm_omni.diffusion.models.ltx2.ltx2_request import _resolve_guidance_spec
from vllm_omni.diffusion.models.ltx2.pipeline_ltx2 import LTX2Pipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from verl_omni.pipelines.ltx2_diffusion_art.config import LTXARTPipelineConfig
from verl_omni.pipelines.ltx2_diffusion_art.vllm_omni_rollout_adapter import LTX23DiffusionARTPipeline
from verl_omni.pipelines.ltx2_flow_grpo.common import LTX_NEUTRAL_GUIDANCE
from verl_omni.pipelines.ltx2_flow_grpo.vllm_omni_rollout_adapter import LTX23PipelineWithLogProb
from verl_omni.pipelines.ltx2_omni_nft.config import LTXDiffusionPipelineConfig
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

VIDEO_TOKENS, AUDIO_TOKENS, WIDTH = 5, 7, 8


def make_request(guidance_scale=None, **extra_args):
    # The real request marks an explicit guidance_scale (0.0 included) as provided, which the sampler reads.
    sampling_params = OmniDiffusionSamplingParams(
        output_type="pt", guidance_scale=guidance_scale, extra_args=extra_args
    )
    return OmniDiffusionRequest(prompt="a dog barks", sampling_params=sampling_params, request_id="request")


def configure(guidance_scale=None, **extra_args):
    pipeline = object.__new__(LTX23DiffusionARTPipeline)
    request = make_request(guidance_scale, **extra_args)
    pipeline._configure_flow_grpo(request)
    return pipeline, request.sampling_params.extra_args


def test_rollout_adapter_is_registered_and_keeps_the_named_media_contract():
    assert VllmOmniPipelineBase.get_class("LTX2Pipeline", "diffusion_art") is LTX23DiffusionARTPipeline
    assert issubclass(LTX23DiffusionARTPipeline, LTX23PipelineWithLogProb)
    # Decoding and the named video / audio artifacts stay the base adapter's.
    for name in ("forward", "_decode_output", "_denoise_step", "diffusion_io_spec"):
        assert name not in LTX23DiffusionARTPipeline.__dict__, name


def test_configure_runs_a_recorded_ode_with_per_modality_cfg_and_nothing_else_by_default():
    pipeline, extra_args = configure(video_cfg_scale=1.5, audio_cfg_scale=3.0)
    assert pipeline._flow_grpo_noise_level == 0.0 and pipeline._flow_grpo_logprobs is False
    assert pipeline._select_sde_steps(20, torch.device("cpu")) == list(range(20))
    assert (extra_args["video_cfg_scale"], extra_args["audio_cfg_scale"]) == (1.5, 3.0)
    # Unset STG / modality / rescale guidance is off, not the official LTX-2.3 defaults.
    assert {key: extra_args[key] for key in LTX_NEUTRAL_GUIDANCE} == LTX_NEUTRAL_GUIDANCE
    assert pipeline._art_cfg_scales == (1.5, 3.0)

    _, extra_args = configure(video_stg_scale=None, audio_rescale_scale=None)
    assert (extra_args["video_cfg_scale"], extra_args["audio_cfg_scale"]) == (1.0, 1.0)
    assert extra_args["video_stg_scale"] == 0.0 and extra_args["audio_rescale_scale"] == 0.0


@pytest.mark.parametrize(
    "guidance_scale, video_cfg_scale, audio_cfg_scale",
    list(itertools.product((None, 0.0, 1.0, 3.0), (None, 1.5, 3.0), (None, 3.0))),
)
def test_published_cfg_scales_are_the_ones_the_sampler_resolves(guidance_scale, video_cfg_scale, audio_cfg_scale):
    """An explicit ``guidance_scale`` replaces both modality scales in the sampler; a different one is rejected."""
    request = make_request(guidance_scale, video_cfg_scale=video_cfg_scale, audio_cfg_scale=audio_cfg_scale)
    pipeline = object.__new__(LTX23DiffusionARTPipeline)
    modality_scales = [scale for scale in (video_cfg_scale, audio_cfg_scale) if scale is not None]
    if guidance_scale is not None and any(scale != guidance_scale for scale in modality_scales):
        with pytest.raises(ValueError, match=f"guidance_scale={guidance_scale} to both modalities"):
            pipeline._configure_flow_grpo(request)
        return

    pipeline._configure_flow_grpo(request)
    official = LTXGuidanceSpec(video=LTXModalityGuidance(cfg_scale=3.0), audio=LTXModalityGuidance(cfg_scale=7.0))
    sampled = _resolve_guidance_spec(request.sampling_params, official, guidance_scale=None)
    assert pipeline._art_cfg_scales == (sampled.video.cfg_scale, sampled.audio.cfg_scale)
    if guidance_scale is not None:
        assert pipeline._art_cfg_scales == (guidance_scale, guidance_scale)  # 0.0 stays 0.0
    else:
        assert pipeline._art_cfg_scales == (video_cfg_scale or 1.0, audio_cfg_scale or 1.0)


@pytest.mark.parametrize(
    "key, value",
    [("video_stg_scale", 1.0), ("audio_stg_scale", 1.0), ("video_modality_scale", 3.0), ("audio_rescale_scale", 0.7)],
)
def test_guidance_beyond_cfg_still_samples_but_is_not_trainable(key, value):
    pipeline, extra_args = configure(guidance_scale=3.0, **{key: value})
    assert extra_args[key] == value  # the validation sampler's request is passed through unchanged
    assert pipeline._art_cfg_scales is None
    pipeline._flow_grpo_trajectory = {"video_seq_len": torch.tensor([VIDEO_TOKENS])}
    assert set(pipeline._training_fields()) == {"video_seq_len"}


@pytest.mark.parametrize(
    "extra_args, error, match",
    [
        ({"noise_level": 0.7}, ValueError, "noise_level=0.7"),
        ({"logprobs": True}, ValueError, "logprobs=True"),
        ({"task": "ti2va"}, NotImplementedError, "text-to-audio-video only"),
        # Unguided for the float32 training forward, guided for the float64 sampler.
        ({"audio_cfg_scale": 1.00000001}, ValueError, "audio_cfg_scale=1.00000001 is not 1 but rounds to 1"),
        ({"guidance_scale": 1.00000001}, ValueError, "video_cfg_scale=1.00000001 is not 1 but rounds to 1"),
    ],
)
def test_configure_rejects_requests_the_training_forward_cannot_reproduce(extra_args, error, match):
    with pytest.raises(error, match=match):
        configure(**extra_args)
    configure(noise_level=0.0, logprobs=False, task="t2va")


def test_denoise_step_records_every_step_as_a_deterministic_euler_step():
    pipeline, _ = configure(guidance_scale=1.0)
    pipeline._selected_sde_steps = set(pipeline._select_sde_steps(2, torch.device("cpu")))
    pipeline._current_latents, pipeline._next_latents = [], []
    pipeline._selected_timesteps, pipeline._log_probs = [], []
    pipeline._flow_grpo_video_seq_len = 0
    pipeline._flow_grpo_condition_image_latents = None
    pipeline.scheduler = MagicMock()
    pipeline.scheduler.step.return_value = (torch.ones(1, VIDEO_TOKENS + AUDIO_TOKENS, WIDTH), None, None, None)
    pipeline._predict_noise_for_step = MagicMock(
        return_value=(torch.zeros(1, VIDEO_TOKENS, WIDTH), torch.zeros(1, AUDIO_TOKENS, WIDTH))
    )
    pipeline._synchronize_guidance_parallel_step_output = MagicMock(side_effect=lambda latents, **kwargs: latents)
    forward_ctx = SimpleNamespace(
        request_inputs=SimpleNamespace(generator=None),
        guidance_parallel_ready=False,
        original_audio_num_frames=AUDIO_TOKENS,
        latent_num_frames=1,
    )
    state = LTXAVState(video=torch.randn(1, VIDEO_TOKENS, WIDTH), audio=torch.randn(1, AUDIO_TOKENS, WIDTH))
    for index, timestep in enumerate((900.0, 500.0)):
        state = pipeline._denoise_step(
            index=index,
            timestep=torch.tensor([timestep]),
            state=state,
            forward_ctx=forward_ctx,
            denoise_ctx=SimpleNamespace(latents=None, audio_latents=None, conditioning_mask=None),
        )

    assert len(pipeline._current_latents) == len(pipeline._next_latents) == 2 and not pipeline._log_probs
    for call in pipeline.scheduler.step.call_args_list:
        assert call.kwargs["noise_level"] == 0.0 and call.kwargs["return_logprobs"] is False


def test_run_phase_publishes_the_states_as_one_sequence_ending_at_the_clean_endpoint(monkeypatch):
    pipeline, _ = configure(video_cfg_scale=1.5, audio_cfg_scale=3.0)
    pipeline.device = torch.device("cpu")
    steps = 3
    visited = [torch.randn(2, VIDEO_TOKENS + AUDIO_TOKENS, WIDTH) for _ in range(steps + 1)]
    expected = LTXPhaseResult(
        forward_context=MagicMock(), video=torch.zeros(2, 4, 1, 1, 1), audio=torch.zeros(2, 2, 1, 1)
    )

    def fake_run_phase(self, *_args, **_kwargs):
        assert self._selected_sde_steps == set(range(steps))
        self._current_latents = visited[:-1]
        self._next_latents = visited[1:]
        self._selected_timesteps = [torch.tensor(value) for value in (900.0, 600.0, 300.0)]
        self._flow_grpo_video_seq_len = VIDEO_TOKENS
        self._flow_grpo_condition_image_latents = torch.zeros(2, 0, WIDTH)
        return expected

    monkeypatch.setattr(LTX2Pipeline, "run_phase", fake_run_phase)
    result = pipeline.run_phase(
        MagicMock(),
        SimpleNamespace(num_inference_steps=steps),
        noise_scale=0.0,
        sigmas=None,
        timesteps=None,
        attention_kwargs=None,
        phase_recipe=LTXPhaseRecipe(name="generate", guidance=MagicMock()),
    )

    assert result is expected
    trajectory = pipeline._flow_grpo_trajectory
    assert "all_next_latents" not in trajectory and trajectory["all_log_probs"] is None
    torch.testing.assert_close(trajectory["all_latents"], torch.stack(visited, dim=1))
    assert trajectory["all_timesteps"].tolist() == [[900.0, 600.0, 300.0]] * 2
    fields = pipeline._training_fields()
    assert set(fields) == {"video_seq_len", "cfg_scales"}
    assert fields["video_seq_len"].tolist() == [VIDEO_TOKENS] * 2
    assert fields["cfg_scales"].tolist() == [[1.5, 3.0]] * 2


def test_forward_attaches_the_art_training_fields(monkeypatch):
    pipeline = object.__new__(LTX23DiffusionARTPipeline)
    pipeline._inject_precomputed_prompt_embeds = MagicMock()
    pipeline.distributed_video_decode = False
    pipeline.vocoder = SimpleNamespace(config=SimpleNamespace(output_sampling_rate=24000))
    embeds = {
        f"{polarity}connector_{name}": torch.ones(1, 2, 3)
        for polarity in ("", "positive_", "negative_")
        for name in ("prompt_embeds", "audio_prompt_embeds")
    }
    masks = {f"{polarity}connector_attention_mask": torch.ones(1, 2) for polarity in ("", "positive_", "negative_")}
    pipeline._flow_grpo_prompt_context = LTXPromptContext(batch_size=1, **embeds, **masks)
    states = torch.randn(1, 4, VIDEO_TOKENS + AUDIO_TOKENS, WIDTH)

    def forward(self, request, **kwargs):
        self._flow_grpo_trajectory = {
            "all_latents": states,
            "all_timesteps": torch.tensor([[900.0, 600.0, 300.0]]),
            "all_log_probs": None,
            "video_seq_len": torch.tensor([VIDEO_TOKENS]),
        }
        self._flow_grpo_native_latents = (torch.zeros(1, 4, 2, 4, 4), torch.zeros(1, 8, 5, 16))
        return DiffusionOutput(output=(torch.rand(1, 5, 3, 8, 12), torch.randn(1, 2, 320)))

    monkeypatch.setattr(LTX2Pipeline, "forward", forward)
    request = SimpleNamespace(
        request_id="ltx-art",
        sampling_params=OmniDiffusionSamplingParams(
            output_type="pt", extra_args={"video_cfg_scale": 1.5, "audio_cfg_scale": 3.0}, fps=24
        ),
    )
    batch = MagicMock(spec=DiffusionRequestBatch)
    batch.num_reqs, batch.requests = 1, [request]

    output = pipeline.forward(batch)

    torch.testing.assert_close(output.trajectory_latents, states)
    assert output.trajectory_log_probs is None
    rl = output.output["metadata"]["rl"]
    assert rl["cfg_scales"].tolist() == [[1.5, 3.0]] and rl["video_seq_len"].tolist() == [VIDEO_TOKENS]
    # Fields only FlowGRPO's transition replay reads are not shipped.
    assert "all_next_latents" not in rl and "condition_image_latents" not in rl
    assert set(output.output["metadata"]["media_artifacts"]["specs"]) >= {"video_preview", "audio", "video_latent"}


def test_pipeline_config_adds_only_the_stg_scales():
    added = set(LTXARTPipelineConfig.__dataclass_fields__) - set(LTXDiffusionPipelineConfig.__dataclass_fields__)
    assert added == {"video_stg_scale", "audio_stg_scale"}
    assert LTXARTPipelineConfig().video_stg_scale is None
