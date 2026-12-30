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

"""DiffusionART trains LTX-2.3 on the NFT engine at the joint ``[video | audio]`` states the rollout visited.

``v_old`` is recomputed by the training forward, so it must see the cached state split at ``video_seq_len``
and apply exactly the per-modality CFG the rollout applied; a wrong split or scale trains without any error.
The hooks, the CFG arithmetic and the engine path are pinned with toy modules.
"""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry
from vllm_omni.diffusion.models.ltx2.ltx2_guidance import (
    LTXGuidancePlan,
    LTXGuidanceSpec,
    LTXModalityGuidance,
    combine_guided_x0,
)

from verl_omni.pipelines.ltx2_diffusion_art.diffusers_training_adapter import LTX23DiffusionART
from verl_omni.pipelines.ltx2_flow_grpo.common import apply_x0_cfg
from verl_omni.pipelines.ltx2_flow_grpo.diffusers_training_adapter import LTX23FlowGRPO
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.utils.diffusion import prepare_model_inputs
from verl_omni.workers.utils.losses import diffusion_loss

B, T, VIDEO_TOKENS, AUDIO_TOKENS, C = 4, 2, 4, 3, 8
TOKENS = VIDEO_TOKENS + AUDIO_TOKENS
SCHEDULER = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
# One latent frame of 2 x 2 rows: the geometry of VIDEO_TOKENS.
MODEL_CONFIG = SimpleNamespace(
    architecture="LTX2Pipeline",
    algorithm="diffusion_art",
    external_lib=None,
    lora_rank=0,
    pipeline=SimpleNamespace(num_frames=1, height=64, width=64, frame_rate=24.0, guidance_scale=None),
    condition_row_fields=[],
)


def make_micro_batch(cfg_scales=(1.5, 3.0), with_anchor: bool = False) -> TensorDict:
    generator = torch.Generator().manual_seed(0)
    data = {
        "train_latents": torch.randn(B, T, TOKENS, C, generator=generator),
        "train_timesteps": torch.tensor([[900.0, 500.0]] * B),
        "train_timesteps_next": torch.tensor([[500.0, 0.0]] * B),
        "art_guidance": torch.randn(B, TOKENS, C, generator=generator),
        "latents_clean": torch.randn(B, TOKENS, C, generator=generator),
        "prompt_embeds": torch.randn(B, 3, C, generator=generator),
        "prompt_embeds_mask": torch.ones(B, 3, dtype=torch.bool),
        "audio_prompt_embeds": torch.randn(B, 3, C, generator=generator),
        "negative_prompt_embeds": torch.randn(B, 3, C, generator=generator),
        "negative_prompt_embeds_mask": torch.ones(B, 3, dtype=torch.bool),
        "negative_audio_prompt_embeds": torch.randn(B, 3, C, generator=generator),
        "video_seq_len": torch.full((B,), VIDEO_TOKENS),
    }
    if cfg_scales is not None:
        data["cfg_scales"] = torch.tensor([cfg_scales] * B)
    if with_anchor:
        data["art_anchor"] = torch.tensor([[False, False], [True, False], [False, False], [False, False]])
        data["art_guidance"][1, :VIDEO_TOKENS] = 0.0
    return TensorDict(data, batch_size=[B])


def build_inputs(micro_batch, step=1):
    latents, timesteps, _ = LTX23DiffusionART.prepare_training_inputs(micro_batch, step, SCHEDULER)
    return prepare_model_inputs(
        module=None,
        model_config=MODEL_CONFIG,
        latents=latents,
        timesteps=timesteps,
        prompt_embeds=micro_batch["prompt_embeds"],
        prompt_embeds_mask=micro_batch["prompt_embeds_mask"],
        negative_prompt_embeds=micro_batch["negative_prompt_embeds"],
        negative_prompt_embeds_mask=micro_batch["negative_prompt_embeds_mask"],
        micro_batch=micro_batch,
        step=step,
    )


class _TextConditioned(torch.nn.Module):
    """Stand-in transformer whose two velocities depend on the state and on the text context."""

    def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states, audio_encoder_hidden_states, **_):
        video = hidden_states * 0.5 + encoder_hidden_states.mean(dim=1, keepdim=True)
        audio = audio_hidden_states * 2.0 - audio_encoder_hidden_states.mean(dim=1, keepdim=True)
        return video, audio


def test_adapter_is_registered_and_reuses_the_flow_grpo_input_builder():
    assert DiffusionModelBase.get_class_by_name("LTX2Pipeline", "diffusion_art") is LTX23DiffusionART
    assert issubclass(LTX23DiffusionART, LTX23FlowGRPO)
    for name in ("joint_model_inputs", "prepare_condition", "inject_condition", "_predict", "prepare_model_outputs"):
        assert name not in LTX23DiffusionART.__dict__, name
    assert not LTX23DiffusionART.uses_reference_prediction


@pytest.mark.parametrize("step", [0, 1])
def test_training_and_loss_inputs_are_the_cached_joint_state_and_its_split(step):
    micro_batch = make_micro_batch(with_anchor=True)
    latents, timesteps, context = LTX23DiffusionART.prepare_training_inputs(micro_batch, step, SCHEDULER)
    torch.testing.assert_close(latents, micro_batch["train_latents"][:, step])
    torch.testing.assert_close(timesteps, micro_batch["train_timesteps"][:, step])
    assert set(context) == {"xt", "t_expanded"} and context["xt"] is latents
    assert context["t_expanded"].shape == (B, 1, 1)

    inputs = LTX23DiffusionART.prepare_loss_inputs(micro_batch, step)
    assert set(inputs) == {"art_guidance", "sigma_next", "video_seq_len", "art_anchor"}
    torch.testing.assert_close(inputs["sigma_next"], micro_batch["train_timesteps_next"][:, step] / 1000)
    assert inputs["video_seq_len"].tolist() == [VIDEO_TOKENS] * B and inputs["art_anchor"].shape == (B, 2)


def test_model_inputs_split_the_cached_state_and_carry_the_rollout_cfg_scales():
    micro_batch = make_micro_batch()
    positive, negative = build_inputs(micro_batch, step=1)
    state = micro_batch["train_latents"][:, 1]
    torch.testing.assert_close(positive["hidden_states"], state[:, :VIDEO_TOKENS])
    torch.testing.assert_close(positive["audio_hidden_states"], state[:, VIDEO_TOKENS:])
    assert positive["timestep"].tolist() == [[500.0] * VIDEO_TOKENS] * B
    assert positive["audio_timestep"].tolist() == [[500.0] * AUDIO_TOKENS] * B
    torch.testing.assert_close(positive["_cfg_scales"], torch.tensor([[1.5, 3.0]] * B))
    torch.testing.assert_close(negative["encoder_hidden_states"], micro_batch["negative_prompt_embeds"])
    torch.testing.assert_close(negative["audio_encoder_hidden_states"], micro_batch["negative_audio_prompt_embeds"])

    # The negative branch follows the rollout's scales, not actor_rollout_ref.model.pipeline.guidance_scale.
    _, negative = build_inputs(make_micro_batch(cfg_scales=(1.0, 1.0)))
    assert negative is None
    _, negative = build_inputs(make_micro_batch(cfg_scales=(1.0, 0.5)))
    assert negative is not None


def test_model_inputs_require_a_rollout_that_applied_cfg_only():
    with pytest.raises(KeyError, match=r"\['cfg_scales'\].*STG, modality and rescale guidance are off"):
        build_inputs(make_micro_batch(cfg_scales=None))


def test_forward_applies_the_rollout_cfg_per_modality_and_returns_the_unified_layout():
    module = _TextConditioned()
    micro_batch = make_micro_batch(cfg_scales=(1.5, 3.0))
    micro_batch["cfg_scales"][0] = torch.tensor([1.0, 7.0])  # scales are per sample
    positive, negative = build_inputs(micro_batch, step=0)

    prediction = LTX23DiffusionART.forward(module, MODEL_CONFIG, positive, negative)

    assert (
        prediction.shape == (B, TOKENS, C) and prediction.dtype == torch.float32 and prediction.requires_grad is False
    )
    assert "_cfg_scales" in positive  # the engine reuses the inputs for the old and the current forward
    state = micro_batch["train_latents"][:, 0]
    sigma = torch.full((B, 1, 1), 0.9)
    for tokens, key, context_key, column in (
        (slice(0, VIDEO_TOKENS), "hidden_states", "encoder_hidden_states", 0),
        (slice(VIDEO_TOKENS, TOKENS), "audio_hidden_states", "audio_encoder_hidden_states", 1),
    ):
        velocities = []
        for inputs in (positive, negative):
            video, audio = module(
                inputs["hidden_states"],
                inputs["audio_hidden_states"],
                inputs["encoder_hidden_states"],
                inputs["audio_encoder_hidden_states"],
            )
            velocities.append((video, audio)[column])
        for row in range(B):
            scale = float(micro_batch["cfg_scales"][row, column])
            expected = apply_x0_cfg(
                state[row : row + 1, tokens],
                velocities[0][row : row + 1],
                velocities[1][row : row + 1],
                sigma[:1],
                scale,
            )
            torch.testing.assert_close(prediction[row : row + 1, tokens], expected)
    # Scale 1 leaves the conditional velocity untouched.
    torch.testing.assert_close(prediction[0, :VIDEO_TOKENS], module(**_text_inputs(positive))[0][0])

    plain_inputs, no_negative = build_inputs(make_micro_batch(cfg_scales=(1.0, 1.0)), step=0)
    video, audio = module(**_text_inputs(plain_inputs))
    torch.testing.assert_close(
        LTX23DiffusionART.forward(module, MODEL_CONFIG, plain_inputs, no_negative), torch.cat([video, audio], dim=1)
    )


def _text_inputs(model_inputs):
    keys = ("hidden_states", "audio_hidden_states", "encoder_hidden_states", "audio_encoder_hidden_states")
    return {key: model_inputs[key] for key in keys}


class _CrossModal(torch.nn.Module):
    """Stand-in transformer with cross-modal attention: each velocity also depends on the other modality's text."""

    def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states, audio_encoder_hidden_states, **_):
        video_text = encoder_hidden_states.mean(dim=1, keepdim=True)
        audio_text = audio_encoder_hidden_states.mean(dim=1, keepdim=True)
        video = hidden_states * 0.5 + video_text + 3.0 * audio_text
        audio = audio_hidden_states * 2.0 - audio_text + 5.0 * video_text
        return video, audio


def _sampler_velocity(module, micro_batch, row, step):
    """One row's guided ``[video | audio]`` velocity, composed with the pinned sampler's own guidance plan."""
    video_scale, audio_scale = (float(scale) for scale in micro_batch["cfg_scales"][row])
    spec = LTXGuidanceSpec(
        video=LTXModalityGuidance(cfg_scale=video_scale), audio=LTXModalityGuidance(cfg_scale=audio_scale)
    )
    state = micro_batch["train_latents"][row : row + 1, step]
    video_state, audio_state = state[:, :VIDEO_TOKENS], state[:, VIDEO_TOKENS:]
    sigma = micro_batch["train_timesteps"][row, step] / 1000
    x0 = {}
    for denoise_pass in LTXGuidancePlan.build(spec).passes:
        video_key = "negative_prompt_embeds" if denoise_pass.negative_video_context else "prompt_embeds"
        audio_key = "negative_audio_prompt_embeds" if denoise_pass.negative_audio_context else "audio_prompt_embeds"
        video, audio = module(
            video_state, audio_state, micro_batch[video_key][row : row + 1], micro_batch[audio_key][row : row + 1]
        )
        x0[denoise_pass.name] = (video_state - sigma * video, audio_state - sigma * audio)
    guided = [
        combine_guided_x0(
            cond=x0["cond"][column],
            uncond_text=x0["uncond"][column] if "uncond" in x0 else 0.0,
            uncond_perturbed=0.0,
            uncond_modality=0.0,
            guidance=guidance,
        )
        for column, guidance in enumerate((spec.video, spec.audio))
    ]
    return torch.cat([(video_state - guided[0]) / sigma, (audio_state - guided[1]) / sigma], dim=1)


@pytest.mark.parametrize("step", [0, 1])
def test_negative_pass_keeps_the_positive_context_of_a_unit_scale_modality_like_the_sampler(step):
    """With CFG on one modality only, the other keeps its positive text in the negative pass, per sample."""
    module = _CrossModal()
    micro_batch = make_micro_batch()
    micro_batch["cfg_scales"] = torch.tensor([[1.0, 3.0], [3.0, 1.0], [1.5, 3.0], [1.0, 1.0]])
    positive, negative = build_inputs(micro_batch, step=step)

    for key, column in (("encoder_hidden_states", 0), ("audio_encoder_hidden_states", 1)):
        for row in range(B):
            source = negative if float(micro_batch["cfg_scales"][row, column]) != 1.0 else positive
            torch.testing.assert_close(negative[key][row], source[key][row])
    torch.testing.assert_close(negative["encoder_hidden_states"][1], micro_batch["negative_prompt_embeds"][1])
    torch.testing.assert_close(negative["audio_encoder_hidden_states"][1], micro_batch["audio_prompt_embeds"][1])

    prediction = LTX23DiffusionART.forward(module, MODEL_CONFIG, positive, negative)
    for row in range(B):
        torch.testing.assert_close(
            prediction[row : row + 1], _sampler_velocity(module, micro_batch, row, step), atol=1e-5, rtol=1e-5
        )

    # Swapping both contexts, as before, gives another velocity for the rows with one unit scale.
    both_negative = dict(negative)
    both_negative["encoder_hidden_states"] = micro_batch["negative_prompt_embeds"]
    both_negative["audio_encoder_hidden_states"] = micro_batch["negative_audio_prompt_embeds"]
    mismatched = LTX23DiffusionART.forward(module, MODEL_CONFIG, positive, both_negative)
    assert not torch.allclose(mismatched[0], prediction[0], atol=1e-3)
    assert not torch.allclose(mismatched[1], prediction[1], atol=1e-3)
    torch.testing.assert_close(mismatched[2:], prediction[2:])


def test_flow_grpo_inputs_still_follow_the_training_side_guidance_scale():
    """The joint input builder was split out of FlowGRPO's ``prepare_model_inputs``; its CFG switch stays there."""
    micro_batch = make_micro_batch(cfg_scales=None)
    micro_batch["all_next_latents"] = micro_batch["train_latents"]
    arguments = dict(
        module=None,
        latents=micro_batch["train_latents"],
        timesteps=micro_batch["train_timesteps"],
        prompt_embeds=micro_batch["prompt_embeds"],
        prompt_embeds_mask=micro_batch["prompt_embeds_mask"],
        negative_prompt_embeds=micro_batch["negative_prompt_embeds"],
        negative_prompt_embeds_mask=micro_batch["negative_prompt_embeds_mask"],
        micro_batch=micro_batch,
        step=1,
    )
    for guidance_scale, with_negative in ((None, False), (1.0, False), (3.0, True)):
        config = SimpleNamespace(
            pipeline=SimpleNamespace(**{**vars(MODEL_CONFIG.pipeline), "guidance_scale": guidance_scale})
        )
        positive, negative = LTX23FlowGRPO.prepare_model_inputs(model_config=config, **arguments)
        torch.testing.assert_close(positive["hidden_states"], micro_batch["train_latents"][:, 1, :VIDEO_TOKENS])
        assert (negative is not None) == with_negative and "_cfg_scales" not in positive


class _Policies(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.tensor(value)) for name, value in (("old", 1.0), ("current", 1.5))}
        )
        self.active = "current"

    @contextmanager
    def select(self, name):
        previous = self.active
        self.active = name
        try:
            yield
        finally:
            self.active = previous

    def forward(self, hidden_states, audio_hidden_states, encoder_hidden_states, audio_encoder_hidden_states, **_):
        weight = self.weights[self.active]
        video = hidden_states * weight + encoder_hidden_states.mean(dim=1, keepdim=True)
        audio = audio_hidden_states * weight + audio_encoder_hidden_states.mean(dim=1, keepdim=True)
        return video, audio


@pytest.mark.parametrize("backend", ["fsdp", "fsdp2"])
def test_nft_engine_runs_the_joint_forward_and_the_per_modality_loss(monkeypatch, backend):
    engine_cls = EngineRegistry.get_engine_cls(model_type="diffusion_nft_model", backend=backend)
    assert engine_cls is diffusers_impl.NFTDiffusersFSDPEngine
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "_init_device_mesh", lambda self: None)
    engine_config = SimpleNamespace(
        strategy=backend, full_determinism=False, param_offload=False, optimizer_offload=False, forward_only=False
    )
    engine = engine_cls(MODEL_CONFIG, engine_config, None, None)
    engine.scheduler = SCHEDULER
    engine.use_ulysses_sp = False
    engine.module = _Policies()
    engine.use_adapter = lambda name: engine.module.select("old" if name == "old" else "current")
    engine.disable_adapter = Mock(side_effect=AssertionError("DiffusionART must not run the reference forward"))
    engine._set_adapter = Mock()
    engine.get_data_parallel_group = lambda: None
    batch = make_micro_batch(with_anchor=True)
    tu.assign_non_tensor(batch, gradient_accumulation_steps=1, sp_size=1)
    actor = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="diffusion_art")
    )

    loss, output = engine.forward_step(batch, partial(diffusion_loss, config=actor), False, step=1)

    model_output = output["model_output"]
    assert set(model_output) == {"xt", "t_expanded", "old_prediction", "forward_prediction"}
    torch.testing.assert_close(model_output["xt"], batch["train_latents"][:, 1])
    assert model_output["old_prediction"].shape == (B, TOKENS, C) and not model_output["old_prediction"].requires_grad
    reference = _Policies()
    with reference.select("old"), torch.no_grad():
        expected_old = LTX23DiffusionART.forward(reference, MODEL_CONFIG, *build_inputs(batch, step=1))
    torch.testing.assert_close(model_output["old_prediction"], expected_old)
    metrics = output["metrics"]
    assert metrics["actor/video/anchor_frac"].values == [pytest.approx(0.25)]
    assert metrics["actor/audio/anchor_frac"].values == [0.0]
    assert "actor/anchor_frac" not in metrics and "actor/audio/guidance_rms" in metrics
    loss.backward()
    assert engine.module.weights["current"].grad.abs().item() > 0
    assert engine.module.weights["old"].grad is None
    engine.disable_adapter.assert_not_called()
    engine._set_adapter.assert_not_called()
    assert engine.module.active == "current"
