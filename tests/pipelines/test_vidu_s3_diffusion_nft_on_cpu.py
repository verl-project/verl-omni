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

"""Editing Mini DiffusionNFT contracts exercise registry dispatch, flow time, and causal conditions."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.engine.fsdp.diffusers_impl import NFTDiffusersFSDPEngine


def make_engine():
    config = SimpleNamespace(architecture="ViduS3Pipeline", algorithm="diffusion_nft", external_lib=None)
    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine.model_config = config
    engine.scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=16))
    engine.module = None
    engine.use_ulysses_sp = False
    return engine


def make_batch(frames=3):
    clean = torch.zeros(1, 2, frames, 2, 2)
    return TensorDict(
        {
            "latents_clean": clean,
            "forward_noise": torch.ones_like(clean),
            "train_timesteps": torch.tensor([[12.0]]),
            "prompt_embeds": torch.zeros(1, 2, 4),
            "prompt_embeds_mask": torch.tensor([[True, False]]),
            "vidu_source_latents": torch.full_like(clean, 2.0),
            "vidu_reference_latent": torch.zeros_like(clean[:, :, :1]),
            "vidu_second_reference_latent": torch.ones(1, 2, 1, 3, 3),
            "vidu_prefix_last_step_inputs": torch.arange(frames - 1).view(1, 1, -1, 1, 1).expand_as(clean[:, :, :-1]),
        },
        batch_size=[1],
    )


@pytest.mark.parametrize("frames", [1, 3])
def test_engine_noises_only_targets_and_passes_one_complete_clip(frames):
    engine = make_engine()
    batch = make_batch(frames)
    inputs, negative, context = engine.prepare_model_inputs(batch, step=0)
    assert negative is None
    torch.testing.assert_close(inputs["noisy"], torch.full_like(context["xt"], 0.75))
    torch.testing.assert_close(inputs["timestep"], torch.tensor([0.75]))
    lengths = []

    def actor(
        *, noisy_latent, timestep, source_latents, prefix_last_step_inputs, reference_latents, prompt, prompt_mask
    ):
        lengths.append(prefix_last_step_inputs.shape[2])
        torch.testing.assert_close(prefix_last_step_inputs, batch["vidu_prefix_last_step_inputs"])
        torch.testing.assert_close(source_latents, batch["vidu_source_latents"])
        torch.testing.assert_close(reference_latents[0], batch["vidu_reference_latent"])
        torch.testing.assert_close(reference_latents[1], batch["vidu_second_reference_latent"])
        torch.testing.assert_close(prompt_mask, batch["prompt_embeds_mask"])
        return torch.ones_like(noisy_latent)

    adapter = DiffusionModelBase.get_class(engine.model_config)
    velocity = adapter.forward(actor, engine.model_config, inputs)
    assert lengths == [frames - 1]
    torch.testing.assert_close(context["xt"] - context["t_expanded"] * velocity, batch["latents_clean"])


def test_missing_history_is_rejected():
    engine = make_engine()
    batch = make_batch()
    batch["vidu_prefix_last_step_inputs"] = batch["vidu_prefix_last_step_inputs"][:, :, :0]
    with pytest.raises(ValueError, match="preceding Editing chunk"):
        engine.prepare_model_inputs(batch, step=0)


def test_clip_forward_keeps_per_sample_conditions_and_timesteps():
    engine = make_engine()
    adapter = DiffusionModelBase.get_class(engine.model_config)
    batch = torch.cat([make_batch(), make_batch()], dim=0)
    batch["train_timesteps"][1] = 16
    for key in ("vidu_source_latents", "vidu_prefix_last_step_inputs", "vidu_reference_latent", "prompt_embeds"):
        batch[key][1].add_(3)
    batch["prompt_embeds_mask"][1] = torch.tensor([False, True])
    del batch["vidu_second_reference_latent"]
    inputs, _, _ = engine.prepare_model_inputs(batch, step=0)
    seen = []

    def actor(**kwargs):
        i = len(seen)
        one = slice(i, i + 1)
        seen.append(kwargs["timestep"].item())
        assert len(kwargs["reference_latents"]) == 1
        torch.testing.assert_close(kwargs["reference_latents"][0], batch["vidu_reference_latent"][one])
        torch.testing.assert_close(kwargs["source_latents"], batch["vidu_source_latents"][one])
        torch.testing.assert_close(kwargs["prefix_last_step_inputs"], batch["vidu_prefix_last_step_inputs"][one])
        torch.testing.assert_close(kwargs["prompt"], batch["prompt_embeds"][one])
        torch.testing.assert_close(kwargs["prompt_mask"], batch["prompt_embeds_mask"][one])
        return torch.full_like(kwargs["noisy_latent"], i + 1)

    velocity = adapter.forward(actor, engine.model_config, inputs)
    assert seen == [0.75, 1.0]
    assert velocity.shape == batch["latents_clean"].shape
    assert torch.all(velocity[0] == 1) and torch.all(velocity[1] == 2)


def test_rollout_publishes_clean_latents_and_cropped_preview(monkeypatch):
    from verl_omni.pipelines.model_base import VllmOmniPipelineBase
    from verl_omni.pipelines.vidu_s3_diffusion_nft import vllm_omni_rollout_adapter as rollout

    cls = VllmOmniPipelineBase.get_class("ViduS3Pipeline", "diffusion_nft")
    assert cls is rollout.ViduS3EditingNFTPipeline
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    model.task = "editing"
    model.device = torch.device("cpu")
    model.checkpoint = SimpleNamespace(backbone="unused")
    model.ensure_loaded = lambda: None
    model.release = lambda: None
    batch = make_batch(2)
    sample = {k: v for k, v in batch.items() if k not in ("forward_noise", "train_timesteps")}
    model.conditioning = None
    model._prepare_rollout = lambda payload, group: SimpleNamespace(
        cond=torch.cat([sample["vidu_source_latents"], sample["vidu_source_latents"][:, :, -1:]], dim=2),
        ref_latents=(sample["vidu_reference_latent"],),
        prompt_embeds=[sample["prompt_embeds"]],
        prompt_masks=[sample["prompt_embeds_mask"]],
        seed=2,
    )
    model.load_vae = lambda: SimpleNamespace(decode_chunk=lambda z: torch.zeros(1, 3, 4, 2, 2))
    monkeypatch.setattr(rollout, "get_world_group", lambda: SimpleNamespace(world_size=1))

    def build_payload(batch_request, task, cache):
        assert batch_request.prompts == ["Edit the coat"]
        assert batch_request.sampling_params is request.sampling_params
        return {"num_frames": 5}

    monkeypatch.setattr(rollout, "build_payload", build_payload)
    monkeypatch.setattr(rollout, "watermark_frames", lambda frames: frames)

    def sample_clip(source, *args):
        torch.testing.assert_close(source, sample["vidu_source_latents"])
        return dict(sample)

    model.transformer = SimpleNamespace(sample_editing_clip=sample_clip)
    item = SimpleNamespace(
        request_id="edit-1",
        is_dummy_run_request_id=lambda request_id: False,
        prompt="original",
        sampling_params=SimpleNamespace(extra_args={"vidu_editing_prompt": "Edit the coat"}, output_type="latent"),
    )
    request = rollout.DiffusionRequestBatch(requests=[item])
    output = model.forward(request).output
    assert request.prompts == ["original"]
    postprocess = rollout.pipeline_vidu_s3.get_vidu_s3_post_process_func(None)
    assert postprocess(output) is output
    assert postprocess((b"native mp4", None)) == {"video": [b"native mp4"], "fps": 24}
    media = output["payload"]["video"][0]
    assert media["video_preview"].shape == (5, 3, 2, 2)
    assert media["video_preview"].dtype == torch.uint8
    torch.testing.assert_close(media["video_latent"], sample["latents_clean"][0])
    metadata = output["metadata"]
    torch.testing.assert_close(metadata["rl"]["train_timesteps"], torch.tensor([[1000.0, 750.0]]))
    torch.testing.assert_close(metadata["rl"]["vidu_prefix_last_step_inputs"], sample["vidu_prefix_last_step_inputs"])


def test_v1_editing_prompt_keeps_media_paths_and_raw_instruction():
    import asyncio

    from verl_omni.pipelines.vidu_s3_diffusion_nft.vllm_omni_rollout_adapter import ViduS3EditingNFTPipeline

    params = {"extra_args": {"requested_outputs": ["video_preview"]}}
    content = [
        {"type": "video", "video": "/sample.mp4"},
        {"type": "image", "image": "/one.webp"},
        {"type": "text", "text": "Change the background."},
        {"type": "image", "image": "/two.png"},
    ]
    req = SimpleNamespace(
        raw_prompt=[{"role": "user", "content": content}],
        prompt_token_ids=[8, 3],
        rollout_config=SimpleNamespace(prompt_length=32),
        sampling_params=params,
    )
    prepared = asyncio.run(ViduS3EditingNFTPipeline.prepare_diffusion_prompt(req))
    extra = prepared.sampling_params["extra_args"]
    assert extra == {
        "requested_outputs": ["video_preview"],
        "video_path": "/sample.mp4",
        "reference_image_paths": ["/one.webp", "/two.png"],
        "vidu_editing_prompt": "Change the background.",
    }
    assert prepared.prompt_ids == [8, 3]
    assert prepared.videos is None and prepared.images is None
    assert params == {"extra_args": {"requested_outputs": ["video_preview"]}}


@pytest.fixture
def scalar_actor(monkeypatch):
    """Keep the actor's cache and checkpoint paths while replacing accelerator kernels."""
    from torch.utils.checkpoint import DefaultDeviceType

    from verl_omni.pipelines.vidu_s3_diffusion_nft import editing_model

    def positions(grids, start, *args, **kwargs):
        return tuple(range(start, start + grids[0][0]))

    # Checkpoint recomputation otherwise probes the default accelerator for CPU-only inputs.
    monkeypatch.setattr(DefaultDeviceType, "get_device_type", staticmethod(lambda: "cpu"))
    monkeypatch.setattr(editing_model, "video_rotary", positions)
    monkeypatch.setattr(editing_model, "temporal_rotary", lambda *args, **kwargs: None)
    actor = object.__new__(editing_model.ViduS3EditingActor)
    torch.nn.Module.__init__(actor)
    actor.dtype = torch.float32
    actor.num_heads = 1
    actor.timesteps = (0.0, 0.75, 1.0)
    actor.sink_chunks, actor.window_chunks = 1, 6
    actor.patch_embed = torch.nn.Sequential(torch.nn.Linear(1, 1, bias=False))
    torch.nn.init.ones_(actor.patch_embed[0].weight)
    actor.timestep_embed = torch.nn.Identity()
    actor._embed_prompt = lambda prompt, mask, device: prompt

    class Block(torch.nn.Module):
        def forward(self, fn, *args):
            return fn(*args)

    actor.vidu_blocks = torch.nn.ModuleList([Block()])
    actor._prefill = lambda reference_block, ref, caption, *args: (ref, caption, None)
    actor.final_layer = SimpleNamespace(
        adaln_modulation=torch.zeros_like, norm=torch.nn.Identity(), linear=torch.nn.Identity()
    )
    return actor


def test_actor_rejects_partial_clip_and_inconsistent_source(scalar_actor):
    clip = torch.ones(1, 1, 3, 1, 1)
    history = clip[:, :, :-1]
    reference = (clip[:, :, :1],)
    with pytest.raises(ValueError, match="every chunk"):
        scalar_actor._validate_clip(clip[:, :, :2], clip, reference, history)
    with pytest.raises(ValueError, match="one source frame"):
        scalar_actor._validate_clip(clip, clip[:, :, :2], reference, history)


def test_actor_replays_evicted_window_at_rollout_positions(scalar_actor):
    actor = scalar_actor
    visits = []

    def record(block, target, source, condition, history, pos, time, zero, sink):
        visits.append((tuple(history), pos.video, pos.window_video, pos.sink_chunks, time.item(), sink))
        return target, source, int(target.item()), None

    actor._predict = record
    values = torch.arange(9, dtype=torch.float32).view(1, 1, 9, 1, 1)
    result = actor(
        noisy_latent=values[:, :, -1:],
        timestep=torch.tensor(1.0),
        source_latents=torch.zeros_like(values),
        reference_latents=(values[:, :, :1],),
        prompt=torch.ones(1, 1),
        prefix_last_step_inputs=values[:, :, :-1],
    )
    assert len(visits) == 9
    assert visits[0] == ((), (0,), (), 0, 0.75, True)
    assert visits[7] == ((0, 1, 2, 3, 4, 5, 6), (7,), (1, 2, 3, 4, 5, 6), 1, 0.75, False)
    assert visits[8] == ((0, 2, 3, 4, 5, 6, 7), (7,), (1, 2, 3, 4, 5, 6), 1, 1.0, False)
    torch.testing.assert_close(result, values[:, :, -1:])


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("timestep", [0.75, 1.0])
def test_shared_replay_matches_individual_chunks_and_gradients(scalar_actor, checkpointing, timestep):
    actor = scalar_actor
    if checkpointing:
        actor.enable_gradient_checkpointing()
    visits = []

    def predict(block, target, source, condition, history, pos, time, zero, sink):
        visits.append((pos.video, len(history)))
        value = target * time + source + sum(history) * 0.1
        return value, source, value, None

    actor._predict = predict
    frames = 9
    noisy = torch.linspace(1, 2, frames).view(1, 1, frames, 1, 1).requires_grad_()
    history = torch.linspace(-1, 0, frames - 1).view(1, 1, -1, 1, 1).requires_grad_()
    params = dict(
        timestep=torch.tensor(timestep),
        source_latents=torch.ones_like(noisy[:, :, :1]),
        reference_latents=(torch.zeros_like(noisy[:, :, :1]),),
        prompt=torch.ones(1, 1),
    )
    variables = (actor.patch_embed[0].weight, history, noisy)
    separate = torch.cat(
        [
            actor(noisy_latent=noisy[:, :, i : i + 1], prefix_last_step_inputs=history[:, :, :i], **params)
            for i in range(frames)
        ],
        dim=2,
    )
    assert len(visits) == frames * (frames + 1) // 2
    expected_grads = torch.autograd.grad(separate.square().mean(), variables)
    visits.clear()
    together = actor(noisy_latent=noisy, prefix_last_step_inputs=history, **params)
    assert len(visits) == 2 * frames - 1
    torch.testing.assert_close(together, separate)
    actual_grads = torch.autograd.grad(together.square().mean(), variables)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)
        assert actual.abs().max() > 0

    changed = noisy.detach().clone()
    changed[:, :, 0] += 5
    other = actor(noisy_latent=changed, prefix_last_step_inputs=history, **params)
    torch.testing.assert_close(other[:, :, 1:], together[:, :, 1:])
