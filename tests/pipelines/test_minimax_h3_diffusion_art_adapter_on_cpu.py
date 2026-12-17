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

"""MiniMax H3 DiffusionART must train on the states the official sampler visited, each at its own flow time.

H3 denoises video and audio on different sigma grids. A rollout that drops a state or publishes one schedule
for both modalities, or a training forward that feeds the audio rows the video timestep, would give a wrong
``v_old`` without any error. The recorded pass also repeats a private upstream method, so the arguments it
hands to the upstream functions are bound against their installed signatures here.
"""

import ast
import inspect
import textwrap
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

import verl_omni.pipelines.minimax_h3_diffusion_art.vllm_omni_rollout_adapter as rollout_adapter
from verl_omni.pipelines.minimax_h3_diffusion_art import MiniMaxH3DiffusionART, MiniMaxH3DiffusionARTPipeline
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    AUDIO_ROW_WIDTH,
    VIDEO_ROW_WIDTH,
    pack_video_audio_rows,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.rollout.vllm.diffusion_strategy import DiffusionStrategy
from verl_omni.workers.utils.losses import diffusion_loss

META = [4, 6, 1, 4, 4, 3]
VIDEO_ROWS, AUDIO_ROWS = 4, 6
WIDTH = VIDEO_ROWS * VIDEO_ROW_WIDTH + AUDIO_ROWS * AUDIO_ROW_WIDTH
BATCH, STEPS, TEXT_LEN, TEXT_DIM = 2, 3, 12, 16
SIGMAS_VIDEO, SIGMAS_AUDIO = [1.0, 0.9, 0.6, 0.0], [1.0, 0.7, 0.3, 0.0]
SCHEDULER = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))


def make_micro_batch():
    video = torch.tensor(SIGMAS_VIDEO[:-1]) * 1000.0
    audio = torch.tensor(SIGMAS_AUDIO[:-1]) * 1000.0
    segment = torch.stack([video, audio], dim=-1).expand(BATCH, -1, -1)
    following = torch.stack([torch.tensor(SIGMAS_VIDEO[1:]), torch.tensor(SIGMAS_AUDIO[1:])], dim=-1) * 1000.0
    return TensorDict(
        {
            "latent_meta": torch.tensor([META] * BATCH),
            "train_latents": torch.randn(BATCH, STEPS, WIDTH),
            "train_timesteps": video.expand(BATCH, -1),
            "train_timesteps_next": following[:, 0].expand(BATCH, -1),
            "train_segment_timesteps": segment,
            "train_segment_timesteps_next": following.expand(BATCH, -1, -1),
            "art_guidance": torch.randn(BATCH, WIDTH),
            "video_seq_len": torch.full((BATCH,), VIDEO_ROWS * VIDEO_ROW_WIDTH),
        },
        batch_size=BATCH,
    )


def prepare_model_inputs(micro_batch, step, adapter=MiniMaxH3DiffusionART):
    return adapter.prepare_model_inputs(
        module=MagicMock(),
        model_config=MagicMock(),
        latents=micro_batch["train_latents"][:, step],
        timesteps=micro_batch["train_timesteps"][:, step],
        prompt_embeds=torch.randn(BATCH, TEXT_LEN, TEXT_DIM),
        prompt_embeds_mask=torch.ones(BATCH, TEXT_LEN, dtype=torch.int32),
        negative_prompt_embeds=None,
        negative_prompt_embeds_mask=None,
        micro_batch=micro_batch,
        step=step,
    )[0]


def row_timesteps(model_inputs):
    """Run the forward on an echoing transformer and return the timestep it gave the video and audio rows."""
    module = MagicMock(side_effect=lambda **kwargs: (kwargs["hidden_states"], kwargs["audio_hidden_states"]))
    module.config = None
    MiniMaxH3DiffusionART.forward(module, MagicMock(), model_inputs)
    assert module.call_count == BATCH
    kwargs = module.call_args_list[0].kwargs
    per_row = kwargs["timestep"][kwargs["timestep_indices"]]
    return per_row[kwargs["video_indices"]], per_row[kwargs["audio_indices"]]


def test_adapters_are_registered_through_the_package():
    import verl_omni.pipelines as pipelines

    assert hasattr(pipelines, "minimax_h3_diffusion_art")
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3Pipeline", "diffusion_art") is MiniMaxH3DiffusionART
    rollout = VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "diffusion_art")
    assert rollout is MiniMaxH3DiffusionARTPipeline
    assert rollout.diffusion_io_spec is MiniMaxH3DiffusionNFTPipeline.diffusion_io_spec
    assert not MiniMaxH3DiffusionART.uses_reference_prediction


def test_training_inputs_are_the_cached_state_with_one_flow_time_per_modality():
    micro_batch = make_micro_batch()
    step = 1
    latents, timesteps, context = MiniMaxH3DiffusionART.prepare_training_inputs(micro_batch, step, SCHEDULER)
    assert latents is context["xt"] and torch.equal(latents, micro_batch["train_latents"][:, step])
    torch.testing.assert_close(timesteps, torch.full((BATCH,), 900.0))
    torch.testing.assert_close(context["t_expanded"], torch.full((BATCH, 1), 0.9))

    loss_inputs = MiniMaxH3DiffusionART.prepare_loss_inputs(micro_batch, step)
    assert set(loss_inputs) == {"art_guidance", "sigma_next", "video_seq_len", "art_segment_times"}
    assert set(loss_inputs) <= set(DiffusionARTLoss.required_data_keys + DiffusionARTLoss.optional_data_keys)
    torch.testing.assert_close(loss_inputs["sigma_next"], torch.full((BATCH,), 0.6))
    # [flow time, next flow time] of the video tokens, then of the audio tokens.
    torch.testing.assert_close(
        loss_inputs["art_segment_times"], torch.tensor([[0.9, 0.6], [0.7, 0.3]]).expand(BATCH, -1, -1)
    )
    micro_batch["art_anchor"] = torch.zeros(BATCH, 2, dtype=torch.bool)
    assert "art_anchor" in MiniMaxH3DiffusionART.prepare_loss_inputs(micro_batch, step)


def test_forward_gives_the_audio_rows_their_own_timestep():
    model_inputs = prepare_model_inputs(make_micro_batch(), step=1)
    # H3 reads the data fraction 1 - sigma: video 0.9 -> 0.1, audio 0.7 -> 0.3.
    torch.testing.assert_close(model_inputs["timestep"], torch.full((BATCH,), 0.1))
    torch.testing.assert_close(model_inputs["audio_timestep"], torch.full((BATCH,), 0.3))
    video, audio = row_timesteps(model_inputs)
    torch.testing.assert_close(video, torch.full((VIDEO_ROWS,), 0.1))
    torch.testing.assert_close(audio, torch.full((AUDIO_ROWS,), 0.3))

    # DiffusionNFT noises both modalities at one level and keeps giving every row the video timestep.
    nft_inputs = prepare_model_inputs(make_micro_batch(), step=1, adapter=MiniMaxH3DiffusionNFT)
    assert "audio_timestep" not in nft_inputs
    video, audio = row_timesteps(nft_inputs)
    assert video.unique().tolist() == audio.unique().tolist() == [pytest.approx(0.1)]


def test_forward_returns_the_packed_flow_match_velocity():
    micro_batch = make_micro_batch()
    module = MagicMock(side_effect=lambda **kwargs: (kwargs["hidden_states"], kwargs["audio_hidden_states"]))
    module.config = None
    velocity = MiniMaxH3DiffusionART.forward(module, MagicMock(), prepare_model_inputs(micro_batch, step=0))
    torch.testing.assert_close(velocity, -micro_batch["train_latents"][:, 0])


def test_training_rejects_a_rollout_without_recorded_segment_timesteps():
    micro_batch = make_micro_batch()
    del micro_batch["train_segment_timesteps"]
    with pytest.raises(KeyError, match="train_segment_timesteps.*sde_window_size=0"):
        prepare_model_inputs(micro_batch, step=0)


@contextmanager
def entered(log, name, value=None):
    log.append(name)
    yield value


def make_pipeline(record=True, sampler="euler", condition_rows=0, keep_steps=None, offloader=None):
    """A sampler whose upstream collaborators are stand-ins that check the arguments they are given."""
    pipeline = object.__new__(MiniMaxH3DiffusionARTPipeline)
    pipeline._art_record, pipeline._art_trajectory = record, None
    pipeline.device = torch.device("cpu")
    pipeline.transformer = SimpleNamespace(_hook_registry=MagicMock())
    pipeline._cache_dit_runtime = MagicMock()
    pipeline.calls = []
    update_mask = torch.ones(VIDEO_ROWS, dtype=torch.bool)
    update_mask[:condition_rows] = False
    inputs = {
        "branch": SimpleNamespace(
            update_mask=update_mask,
            audio_update_mask=torch.ones(AUDIO_ROWS, dtype=torch.bool),
            seq_len=VIDEO_ROWS + AUDIO_ROWS,
            used_len=VIDEO_ROWS + AUDIO_ROWS,
        ),
        "video_rows": torch.randn(VIDEO_ROWS, VIDEO_ROW_WIDTH),
        "audio_rows": torch.randn(AUDIO_ROWS, AUDIO_ROW_WIDTH),
        "cond_anchor": None,
        "audio_anchor": None,
        "sampler": sampler,
        "sigmas_video": list(SIGMAS_VIDEO),
        "sigmas_audio": list(SIGMAS_AUDIO),
        "video_edit": None,
        "audio_edit": None,
        "keep_steps": keep_steps,
    }

    def build_denoise_inputs(**kwargs):
        inspect.signature(MiniMaxH3Pipeline._build_denoise_inputs).bind(pipeline, **kwargs)
        pipeline.build_kwargs = kwargs
        return inputs

    def unpack_denoised_rows(branch, video_rows, audio_rows, **kwargs):
        inspect.signature(MiniMaxH3Pipeline._unpack_denoised_rows).bind(
            pipeline, branch, video_rows, audio_rows, **kwargs
        )
        return video_rows, audio_rows

    pipeline._build_denoise_inputs = build_denoise_inputs
    pipeline._unpack_denoised_rows = unpack_denoised_rows
    pipeline._transformer_for_task = lambda task: pipeline.transformer
    pipeline._resident_dit_layers_on_device = lambda enabled: entered(pipeline.calls, f"resident={enabled}", offloader)
    pipeline.progress = MagicMock()
    pipeline.progress_bar = lambda total: entered(pipeline.calls, f"progress={total}", pipeline.progress)
    return pipeline, inputs


def diffuse_kwargs(**overrides):
    """Every keyword ``MiniMaxH3Pipeline.forward`` may pass to ``diffuse``, so a new upstream one is noticed."""
    names = [name for name in inspect.signature(MiniMaxH3Pipeline.diffuse).parameters if name != "self"]
    kwargs = dict.fromkeys(names)
    kwargs.update(task="t2va", latent_t=1, latent_h=4, latent_w=4, audio_t=3, sampler="euler")
    kwargs["request_context"] = {"precomputed_initial_noise": "noise", "precomputed_visual_condition_noise": None}
    kwargs.update(overrides)
    return kwargs


def fake_denoise_loop(**kwargs):
    """Report one state per sigma step through ``update_progress``, as the official loop does."""
    inspect.signature(minimax_h3_denoise_loop).bind(**kwargs)
    video, audio = kwargs["initial_video_rows"], kwargs["initial_audio_rows"]
    with torch.inference_mode():
        for step in range(len(kwargs["sigmas_video"]) - 1):
            video, audio = video + 1.0, audio - 1.0
            kwargs["update_progress"](step, video, audio)
    return video, audio


def test_recorded_pass_keeps_every_state_and_both_schedules(monkeypatch):
    monkeypatch.setattr(rollout_adapter, "minimax_h3_denoise_loop", fake_denoise_loop)
    pipeline, inputs = make_pipeline()

    video, audio = pipeline._denoise(**diffuse_kwargs())

    trajectory = pipeline._art_trajectory
    initial = pack_video_audio_rows(inputs["video_rows"], inputs["audio_rows"])
    states = trajectory["all_latents"]
    assert states.shape == (1, STEPS + 1, WIDTH) and states.dtype == torch.float32
    torch.testing.assert_close(states[:, 0], initial)
    torch.testing.assert_close(states[:, -1], pack_video_audio_rows(video, audio))
    split = VIDEO_ROWS * VIDEO_ROW_WIDTH
    for step in range(STEPS + 1):
        torch.testing.assert_close(states[:, step, :split], initial[:, :split] + step)
        torch.testing.assert_close(states[:, step, split:], initial[:, split:] - step)
    torch.testing.assert_close(
        trajectory["all_segment_timesteps"], torch.tensor([[[1000.0, 1000.0], [900.0, 700.0], [600.0, 300.0]]])
    )
    assert trajectory["video_seq_len"].tolist() == [split]
    # The request-owned noise is consumed as in the official pass, and its caches are reset for this schedule.
    assert pipeline.build_kwargs["precomputed_initial_noise"] == "noise" and "request_context" not in (
        pipeline.build_kwargs
    )
    pipeline.transformer._hook_registry.reset_hook.assert_called_once()
    pipeline._cache_dit_runtime.refresh.assert_called_once_with(STEPS)
    assert pipeline.calls == ["resident=True", f"progress={STEPS}"] and pipeline.progress.update.call_count == STEPS


def denoise_loop_keywords(function) -> set[str]:
    """Keyword names of the one ``minimax_h3_denoise_loop`` call in ``function``."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "minimax_h3_denoise_loop"
    ]
    assert len(calls) == 1
    return {keyword.arg for keyword in calls[0].keywords}


def test_recorded_pass_hands_the_sampler_what_the_official_pass_hands_it():
    """The recorded pass repeats the official one, so an argument upstream starts to pass must show up here."""
    official = denoise_loop_keywords(MiniMaxH3Pipeline.diffuse)
    recorded = denoise_loop_keywords(MiniMaxH3DiffusionARTPipeline._denoise)
    # The base-layout switch is refused (``keep_steps``), so its three arguments are never passed.
    assert official - recorded == {"base", "keep_steps", "base_cond_rows"}
    assert recorded <= official


def test_recorded_pass_drives_the_layer_offloader_as_the_official_pass_does(monkeypatch):
    seen = {}

    def loop(**kwargs):
        seen["begin_step"] = kwargs["begin_step"]
        return fake_denoise_loop(**kwargs)

    monkeypatch.setattr(rollout_adapter, "minimax_h3_denoise_loop", loop)
    offloader = SimpleNamespace(begin_step=MagicMock(), cache=SimpleNamespace(workspace=7))
    pipeline, inputs = make_pipeline(offloader=offloader)
    layout = ("t2va", 1, 4, 4, 3, inputs["branch"].seq_len, inputs["branch"].used_len)
    kwargs = diffuse_kwargs()
    context = kwargs["request_context"]
    context["dit_workspace_bytes"] = {layout: 5}

    pipeline._denoise(**kwargs)

    seen["begin_step"](0, 3)
    offloader.begin_step.assert_called_once_with(0, 3, workspace=5)
    assert context["dit_workspace_bytes"] == {layout: 7}

    # Without a request context the offloader's own callback is passed; without an offloader, none.
    pipeline, _ = make_pipeline(offloader=offloader)
    pipeline._denoise(**diffuse_kwargs(request_context=None))
    assert seen["begin_step"] == offloader.begin_step
    pipeline, _ = make_pipeline()
    pipeline._denoise(**diffuse_kwargs())
    assert seen["begin_step"] is None


def test_unrecorded_pass_is_the_official_one(monkeypatch):
    official = MagicMock(return_value=("video", "audio"))
    monkeypatch.setattr(MiniMaxH3Pipeline, "diffuse", official)
    pipeline, _ = make_pipeline(record=False)
    kwargs = diffuse_kwargs()

    assert pipeline._denoise(**kwargs) == ("video", "audio")
    official.assert_called_once_with(**kwargs)
    assert pipeline._art_trajectory is None


@pytest.mark.parametrize(
    "pipeline_kwargs, overrides, error, match",
    [
        ({}, {"task": "fl2va"}, NotImplementedError, "text-to-audio-video only"),
        ({"record": False}, {"task": "ref2va"}, NotImplementedError, "text-to-audio-video only"),
        ({"sampler": "dpm"}, {}, ValueError, "Euler ODE sampler"),
        ({"condition_rows": 1}, {}, ValueError, "without condition rows"),
        ({"keep_steps": 2}, {}, ValueError, "switches to the base layout"),
    ],
)
def test_recorded_pass_rejects_what_training_cannot_reproduce(monkeypatch, pipeline_kwargs, overrides, error, match):
    monkeypatch.setattr(rollout_adapter, "minimax_h3_denoise_loop", fake_denoise_loop)
    pipeline, _ = make_pipeline(**pipeline_kwargs)
    with pytest.raises(error, match=match):
        pipeline._denoise(**diffuse_kwargs(**overrides))


def test_recorded_pass_rejects_a_second_pass_and_a_schedule_that_does_not_reach_zero(monkeypatch):
    monkeypatch.setattr(rollout_adapter, "minimax_h3_denoise_loop", fake_denoise_loop)
    pipeline, inputs = make_pipeline()
    pipeline._denoise(**diffuse_kwargs())
    with pytest.raises(NotImplementedError, match="one denoising pass per request"):
        pipeline._denoise(**diffuse_kwargs())

    pipeline, inputs = make_pipeline()
    inputs["sigmas_audio"][-1] = 0.05
    with pytest.raises(ValueError, match="end at 0"):
        pipeline._denoise(**diffuse_kwargs())

    monkeypatch.setattr(rollout_adapter, "minimax_h3_denoise_loop", lambda **kwargs: (None, None))
    pipeline, _ = make_pipeline()
    with pytest.raises(RuntimeError, match="recorded 1 states for 4 sigmas"):
        pipeline._denoise(**diffuse_kwargs())


def make_request(**extra_args):
    return SimpleNamespace(prompts=[{"prompt_ids": [1]}], sampling_params=SimpleNamespace(extra_args=extra_args))


def nft_output():
    rl = {"latents_clean": torch.zeros(1, WIDTH), "train_timesteps": torch.zeros(1, STEPS)}
    return DiffusionOutput(output={"payload": {"video": None}, "metadata": {"rl": rl}})


def test_forward_publishes_the_trajectory_next_to_the_nft_fields(monkeypatch):
    trajectory = {
        "all_latents": torch.randn(1, STEPS + 1, WIDTH),
        "all_segment_timesteps": torch.tensor([[[1000.0, 1000.0], [900.0, 700.0], [600.0, 300.0]]]),
        "video_seq_len": torch.tensor([VIDEO_ROWS * VIDEO_ROW_WIDTH]),
    }

    def nft_forward(self, request):
        assert self._art_record
        self._art_trajectory = trajectory
        return nft_output()

    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, "forward", nft_forward)
    pipeline, _ = make_pipeline(record=False)

    output = pipeline.forward(make_request(noise_level=0.0, logprobs=False, sde_window_size=None))

    assert not pipeline._art_record and pipeline._art_trajectory is None
    assert output.trajectory_latents is trajectory["all_latents"]
    torch.testing.assert_close(output.trajectory_timesteps, torch.tensor([[1000.0, 900.0, 600.0]]))
    # What the rollout strategy hands the trainer: one unbatched sample holding the NFT and the ART fields.
    strategy = SimpleNamespace(server=SimpleNamespace(global_steps=0))
    final = SimpleNamespace(
        trajectory_latents=output.trajectory_latents,
        trajectory_timesteps=output.trajectory_timesteps,
        multimodal_output=output.output,
    )
    fields = DiffusionStrategy._training_output_fields(strategy, final, context="test")
    assert fields["all_latents"].shape == (STEPS + 1, WIDTH) and fields["all_timesteps"].shape == (STEPS,)
    assert fields["all_segment_timesteps"].shape == (STEPS, 2) and fields["video_seq_len"].ndim == 0
    assert {"latents_clean", "train_timesteps"} <= set(fields)


def test_forward_records_nothing_for_a_validation_request(monkeypatch):
    def nft_forward(self, request):
        assert not self._art_record
        return "nft output"

    monkeypatch.setattr(MiniMaxH3DiffusionNFTPipeline, "forward", nft_forward)
    pipeline, _ = make_pipeline(record=False)
    assert pipeline.forward(make_request(noise_level=0.0, logprobs=False, sde_window_size=0)) == "nft output"


@pytest.mark.parametrize(
    "extra_args, match",
    [
        ({"noise_level": 1.0}, "deterministic ODE"),
        ({"noise_level": 0.0, "logprobs": True}, "deterministic ODE"),
        ({"noise_level": 0.0, "sde_window_size": 2}, "sde_window_size=2"),
    ],
)
def test_forward_rejects_sde_requests(extra_args, match):
    pipeline, _ = make_pipeline(record=False)
    with pytest.raises(ValueError, match=match):
        pipeline.forward(make_request(**extra_args))


@pytest.mark.parametrize("kind", ["image", "audio", "video"])
def test_forward_rejects_reference_media(kind):
    pipeline, _ = make_pipeline(record=False)
    request = make_request(noise_level=0.0)
    request.prompts[0]["multi_modal_data"] = {kind: [object()]}
    with pytest.raises(ValueError, match="text-to-audio-video requests only"):
        pipeline.forward(request)


class _Policies(torch.nn.Module):
    """Stand-in transformer with an ``old`` and a current weight whose velocity depends on each row's timestep."""

    def __init__(self):
        super().__init__()
        self.weights = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.tensor(value)) for name, value in (("old", 1.0), ("current", 1.5))}
        )
        self.active = "current"

    @contextmanager
    def select(self, name):
        previous, self.active = self.active, name
        try:
            yield
        finally:
            self.active = previous

    def forward(
        self, hidden_states, audio_hidden_states, timestep, timestep_indices, video_indices, audio_indices, **_
    ):
        weight, per_row = self.weights[self.active], timestep[timestep_indices]
        video = hidden_states * weight + per_row[video_indices][None, :, None]
        audio = audio_hidden_states * weight + per_row[audio_indices][None, :, None]
        return video, audio


@pytest.mark.parametrize("backend", ["fsdp", "fsdp2"])
def test_nft_engine_trains_each_modality_at_its_own_flow_time(monkeypatch, backend):
    engine_cls = EngineRegistry.get_engine_cls(model_type="diffusion_nft_model", backend=backend)
    assert engine_cls is diffusers_impl.NFTDiffusersFSDPEngine
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "_init_device_mesh", lambda self: None)
    model_config = SimpleNamespace(
        architecture="MiniMaxH3Pipeline", algorithm="diffusion_art", external_lib=None, lora_rank=0
    )
    engine_config = SimpleNamespace(
        strategy=backend, full_determinism=False, param_offload=False, optimizer_offload=False, forward_only=False
    )
    engine = engine_cls(model_config, engine_config, None, None)
    engine.scheduler = SCHEDULER
    engine.use_ulysses_sp = False
    engine.module = _Policies()
    engine.use_adapter = lambda name: engine.module.select("old" if name == "old" else "current")
    engine.disable_adapter = MagicMock(side_effect=AssertionError("DiffusionART must not run the reference forward"))
    engine._set_adapter = MagicMock()
    engine.get_data_parallel_group = lambda: None
    batch = make_micro_batch()
    batch["prompt_embeds"] = torch.randn(BATCH, TEXT_LEN, TEXT_DIM)
    batch["prompt_embeds_mask"] = torch.ones(BATCH, TEXT_LEN, dtype=torch.int32)
    tu.assign_non_tensor(batch, gradient_accumulation_steps=1, sp_size=1)
    actor = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="diffusion_art")
    )
    step = 1

    loss, output = engine.forward_step(batch, partial(diffusion_loss, config=actor), False, step=step)

    model_output = output["model_output"]
    assert set(model_output) == {"xt", "t_expanded", "old_prediction", "forward_prediction"}
    state = batch["train_latents"][:, step]
    split = VIDEO_ROWS * VIDEO_ROW_WIDTH
    # The old policy saw the cached state with the video rows at t = 1 - 0.9 and the audio rows at t = 1 - 0.7.
    old = model_output["old_prediction"]
    assert not old.requires_grad
    torch.testing.assert_close(old[:, :split], -(state[:, :split] + 0.1))
    torch.testing.assert_close(old[:, split:], -(state[:, split:] + 0.3))
    # The loss weighs and masks the video tokens on (0.9 -> 0.6) and the audio tokens on (0.7 -> 0.3).
    expected = 0.0
    for name, tokens, times in (("video", slice(0, split), (0.9, 0.6)), ("audio", slice(split, WIDTH), (0.7, 0.3))):
        terms = DiffusionARTLoss.loss_terms(
            model_output["forward_prediction"][:, tokens],
            old[:, tokens],
            batch["art_guidance"][:, tokens],
            torch.full((BATCH,), times[0]),
            torch.full((BATCH,), times[1]),
            mask_threshold=actor.diffusion_loss.art_mask_threshold,
            reference_noise_level=actor.diffusion_loss.art_reference_noise_level,
        )
        assert output["metrics"][f"actor/{name}/policy_loss"].values == [
            pytest.approx(terms["per_item_loss"].mean().item())
        ]
        expected = expected + terms["per_item_loss"].mean() / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert engine.module.weights["current"].grad.abs().item() > 0
    assert engine.module.weights["old"].grad is None
    engine.disable_adapter.assert_not_called()
