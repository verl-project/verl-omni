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

"""CPU tests for the diffusers ``__call__`` rollout on vLLM-Omni's diffusers backend.

SD3 (FlowGRPO), Qwen-Image (FlowGRPO) and FLUX (DanceGRPO) run through the diffusers pipeline's own
``__call__`` with ``TrajectoryScheduler`` swapped in. The rollout log-probs must equal what each
model's training adapter recomputes from the shipped trajectory, with and without CFG, and the
negative controls (other guidance, perturbed weights) must move that number.
"""

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
    QwenImageTransformer2DModel,
    SD3Transformer2DModel,
)
from peft import LoraConfig
from tensordict import TensorDict
from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel
from verl.utils import tensordict_utils as tu
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "special_e2e"))

from build_qwen_image_tiny_random import ensure_tiny_qwen_image_checkpoint  # noqa: E402
from build_sd3_tiny_random import (  # noqa: E402
    _build_tiny_clip_tokenizer,
    _build_tiny_t5_tokenizer,
    ensure_tiny_sd3_checkpoint,
)

from verl_omni.pipelines.diffusers_generic import (  # noqa: E402
    DiffusersRolloutPipeline,
    FluxDanceGRPODiffusersPipelineWithLogProb,
    QwenImageDiffusersPipelineWithLogProb,
    StableDiffusion3DiffusersPipelineWithLogProb,
    TrajectoryScheduler,
)
from verl_omni.pipelines.diffusers_generic import pipeline as generic_module  # noqa: E402
from verl_omni.pipelines.flux_dance_grpo import diffusers_training_adapter as flux_training  # noqa: E402
from verl_omni.pipelines.flux_dance_grpo.diffusers_training_adapter import FluxDanceGRPO  # noqa: E402
from verl_omni.pipelines.model_base import VllmOmniDiffusersPipelineBase, VllmOmniPipelineBase  # noqa: E402
from verl_omni.pipelines.qwen_image_flow_grpo.diffusers_training_adapter import (  # noqa: E402
    QwenImage,
    _build_qwen_image_scheduler,
    _configure_qwen_image_scheduler,
)
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler  # noqa: E402
from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO  # noqa: E402
from verl_omni.utils.fsdp_utils import _collect_base_weights_from_state_dict  # noqa: E402
from verl_omni.workers.engine import lora_export  # noqa: E402
from verl_omni.workers.engine.lora_adapter_mixin import cast_adapter_params_to_base  # noqa: E402
from verl_omni.workers.engine.lora_export import export_lora_for_sync  # noqa: E402

PROMPTS = ["a red circle", "a blue square on a clean white background"]
SEEDS = [11, 12]
STEPS = 4
SIZE = 64
NOISE_LEVEL = 0.7
TOL = 1e-5
# scheduler/scheduler_config.json of the SD3.5-Medium and Qwen-Image hub checkpoints.
HUB_SCHEDULERS = {
    "sd3": {"_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000, "shift": 3.0},
    "qwen": {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "base_image_seq_len": 256,
        "base_shift": 0.5,
        "invert_sigmas": False,
        "max_image_seq_len": 8192,
        "max_shift": 0.9,
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": 0.02,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    },
}
PIPELINE_CLASSES = {
    "sd3": StableDiffusion3DiffusersPipelineWithLogProb,
    "qwen": QwenImageDiffusersPipelineWithLogProb,
    "flux": FluxDanceGRPODiffusersPipelineWithLogProb,
}


def _kind(model: str) -> str:
    return model.removesuffix("_hub")


class _Cfg(dict):
    """Attribute and ``.get`` access, like the trainer's OmegaConf pipeline config."""

    __getattr__ = dict.__getitem__


def _build_tiny_flux(output_dir: str) -> str:
    hidden = 16
    torch.manual_seed(0)
    clip = CLIPTextModel(
        CLIPTextConfig(
            bos_token_id=0,
            eos_token_id=2,
            hidden_size=hidden,
            intermediate_size=hidden * 2,
            layer_norm_eps=1e-5,
            num_attention_heads=2,
            num_hidden_layers=2,
            pad_token_id=1,
            vocab_size=1000,
            hidden_act="gelu",
            projection_dim=hidden,
            max_position_embeddings=77,
        )
    )
    torch.manual_seed(1)
    t5 = T5EncoderModel(
        T5Config(
            vocab_size=1000,
            d_model=hidden,
            d_ff=hidden * 2,
            d_kv=hidden // 2,
            num_layers=2,
            num_heads=2,
            decoder_start_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
            feed_forward_proj="gated-gelu",
        )
    )
    torch.manual_seed(2)
    transformer = FluxTransformer2DModel(
        patch_size=1,
        in_channels=64,
        num_layers=1,
        num_single_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=hidden,
        pooled_projection_dim=hidden,
        guidance_embeds=True,
        axes_dims_rope=(4, 6, 6),
    )
    torch.manual_seed(3)
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
        block_out_channels=(16, 16, 16, 16),
        layers_per_block=1,
        latent_channels=16,
        norm_num_groups=4,
        use_quant_conv=False,
        use_post_quant_conv=False,
        shift_factor=0.1159,
        scaling_factor=0.3611,
    )
    FluxPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True),
        vae=vae,
        text_encoder=clip,
        tokenizer=_build_tiny_clip_tokenizer(),
        text_encoder_2=t5,
        tokenizer_2=_build_tiny_t5_tokenizer(),
        transformer=transformer,
    ).save_pretrained(output_dir)
    return output_dir


@pytest.fixture(scope="module")
def paths(tmp_path_factory) -> dict:
    out = {
        "sd3": ensure_tiny_sd3_checkpoint(
            str(tmp_path_factory.mktemp("sd3")), hidden_size=16, seed=0, dtype=torch.float32
        ),
        "qwen": ensure_tiny_qwen_image_checkpoint(
            str(tmp_path_factory.mktemp("qwen")), hidden_size=16, seed=0, dtype=torch.float32
        ),
        "flux": _build_tiny_flux(str(tmp_path_factory.mktemp("flux"))),
    }
    for model, config in HUB_SCHEDULERS.items():  # same tiny weights, the hub checkpoint's timestep schedule
        hub = str(tmp_path_factory.mktemp(f"{model}_hub") / "ckpt")
        shutil.copytree(out[model], hub)
        (Path(hub) / "scheduler" / "scheduler_config.json").write_text(json.dumps(config))
        out[f"{model}_hub"] = hub
    return out


def _od_config(path: str, dtype: torch.dtype = torch.float32) -> OmniDiffusionConfig:
    return OmniDiffusionConfig(
        model=path,
        dtype=dtype,
        diffusion_load_format="diffusers",
        diffusion_attention_config={"default": {"backend": "TORCH_SDPA"}},
    )


@pytest.fixture(scope="module")
def pipes(paths) -> dict:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generic_module, "get_local_device", lambda: torch.device("cpu"))
        return {model: PIPELINE_CLASSES[_kind(model)](od_config=_od_config(path)) for model, path in paths.items()}


def _sampling(model: str, seed: int, cfg: float | None) -> OmniDiffusionSamplingParams:
    model = _kind(model)
    extra = {"noise_level": NOISE_LEVEL, "sde_window_size": 2, "sde_window_range": [0, 3], "logprobs": True}
    if model == "flux":
        extra.update(sde_type="dance_sde", shift=3.0, timestep_sample_strategy="continuous", drop_last_transition=False)
    sampling = OmniDiffusionSamplingParams(
        height=SIZE, width=SIZE, num_inference_steps=STEPS, max_sequence_length=16, seed=seed, extra_args=extra
    )
    if model == "qwen":
        sampling.true_cfg_scale = cfg if cfg is not None else 1.0
        sampling.max_sequence_length = None
    elif cfg is not None:
        sampling.guidance_scale = cfg
        sampling.guidance_scale_provided = True
    return sampling


def _qwen_ids(pipe, text: str) -> tuple[list[int], list[int]]:
    diffusers_pipe = pipe._pipeline
    tokens = diffusers_pipe.tokenizer(
        [diffusers_pipe.prompt_template_encode.format(text)],
        max_length=diffusers_pipe.tokenizer_max_length + diffusers_pipe.prompt_template_encode_start_idx,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    return tokens.input_ids[0].tolist(), tokens.attention_mask[0].tolist()


def _request(model, pipe, index, text, seed, cfg=None, mode="ids", negative="blurry") -> OmniDiffusionRequest:
    sampling = _sampling(model, seed, cfg)
    model = _kind(model)
    diffusers_pipe = pipe._pipeline
    prompt: dict = {"prompt": text}
    use_negative = cfg is not None and model != "flux"
    if mode == "text":
        if use_negative:
            prompt["negative_prompt"] = negative
    elif model == "qwen":
        prompt["prompt_ids"], prompt["prompt_mask"] = _qwen_ids(pipe, text)
        if use_negative:
            prompt["negative_prompt_ids"], prompt["negative_prompt_mask"] = _qwen_ids(pipe, negative)
    else:
        t5_tokenizer = diffusers_pipe.tokenizer_3 if model == "sd3" else diffusers_pipe.tokenizer_2

        def ids(value: str) -> dict[str, list[int]]:
            return {
                "clip": diffusers_pipe.tokenizer(value, truncation=True, max_length=77)["input_ids"],
                "t5": t5_tokenizer(value, truncation=True, max_length=16)["input_ids"],
            }

        prompt["extra_args"] = {"extra_prompt_ids": ids(text)}
        if use_negative:
            prompt["extra_args"]["negative_extra_prompt_ids"] = ids(negative)
    return OmniDiffusionRequest(request_id=f"req-{index}", prompt=prompt, sampling_params=sampling)


def _run(pipe, requests):
    return pipe.forward(DiffusionRequestBatch(requests=requests))


def _recompute_sd3(module, path, out, cfg):
    latents, timesteps = out.trajectory_latents, out.trajectory_timesteps
    embeds = out.output["metadata"]["prompt_embeddings"]
    model_config = SimpleNamespace(
        pipeline=_Cfg(guidance_scale=cfg, height=SIZE, width=SIZE, num_inference_steps=STEPS),
        algo=SimpleNamespace(noise_level=NOISE_LEVEL, sde_type="sde"),
    )
    scheduler = FlowMatchSDEDiscreteScheduler.from_pretrained(path, subfolder="scheduler")
    StableDiffusion3FlowGRPO.set_timesteps(scheduler, model_config, "cpu")
    pooled = {k: embeds[k] for k in ("pooled_prompt_embeds", "negative_pooled_prompt_embeds") if embeds[k] is not None}
    recomputed = []
    for step in range(timesteps.shape[1]):
        inputs, negative = StableDiffusion3FlowGRPO.prepare_model_inputs(
            module,
            model_config,
            latents,
            timesteps,
            embeds["prompt_embeds"],
            embeds["prompt_embeds_mask"],
            embeds["negative_prompt_embeds"],
            embeds["negative_prompt_embeds_mask"],
            pooled,
            step,
        )
        log_prob, *_ = StableDiffusion3FlowGRPO.forward_and_sample_previous_step(
            module,
            scheduler,
            model_config,
            inputs,
            negative,
            {"all_latents": latents, "all_timesteps": timesteps},
            step,
        )
        recomputed.append(log_prob[0])
    return torch.stack(recomputed)


def _recompute_qwen(module, path, out, cfg):
    latents, timesteps = out.trajectory_latents, out.trajectory_timesteps
    embeds = out.output["metadata"]["prompt_embeddings"]
    model_config = SimpleNamespace(
        pipeline=SimpleNamespace(guidance_scale=1.0, true_cfg_scale=cfg or 1.0),
        algo=SimpleNamespace(noise_level=NOISE_LEVEL, sde_type="sde"),
    )
    scheduler = _build_qwen_image_scheduler(path)
    _configure_qwen_image_scheduler(scheduler, height=SIZE, width=SIZE, num_inference_steps=STEPS, device="cpu")
    micro = TensorDict({}, batch_size=[latents.shape[0]])
    tu.assign_non_tensor(micro, height=SIZE, width=SIZE, vae_scale_factor=8)
    recomputed = []
    for step in range(timesteps.shape[1]):
        inputs, negative = QwenImage.prepare_model_inputs(
            module,
            model_config,
            latents,
            timesteps,
            embeds["prompt_embeds"],
            embeds["prompt_embeds_mask"],
            embeds["negative_prompt_embeds"],
            embeds["negative_prompt_embeds_mask"],
            micro,
            step,
        )
        log_prob, *_ = QwenImage.forward_and_sample_previous_step(
            module,
            scheduler,
            model_config,
            inputs,
            negative if (cfg or 1.0) > 1 else None,
            {"all_latents": latents, "all_timesteps": timesteps},
            step,
        )
        recomputed.append(log_prob[0])
    return torch.stack(recomputed)


def _recompute_flux(module, path, out, cfg):
    latents, timesteps = out.trajectory_latents, out.trajectory_timesteps
    embeds = out.output["metadata"]["prompt_embeddings"]
    model_config = SimpleNamespace(
        local_path=path,
        pipeline=_Cfg(num_inference_steps=STEPS, shift=3.0, guidance_scale=cfg),
        algo=SimpleNamespace(noise_level=NOISE_LEVEL, sde_type="dance_sde"),
    )
    scheduler = FluxDanceGRPO.build_scheduler(model_config)
    next_latents = out.output["metadata"]["rl"]["all_next_latents"]
    micro = TensorDict(
        {k: embeds[k] for k in ("text_ids", "image_ids", "pooled_prompt_embeds")}, batch_size=[latents.shape[0]]
    )
    recomputed = []
    for step in range(timesteps.shape[1]):
        inputs, _ = FluxDanceGRPO.prepare_model_inputs(
            module,
            model_config,
            latents,
            timesteps,
            embeds["prompt_embeds"],
            embeds["prompt_embeds_mask"],
            None,
            None,
            micro,
            step,
        )
        trajectory = {"all_latents": latents, "all_next_latents": next_latents, "all_timesteps": timesteps}
        log_prob, *_ = FluxDanceGRPO.forward_and_sample_previous_step(
            module, scheduler, model_config, inputs, None, trajectory, step
        )
        recomputed.append(log_prob[0])
    return torch.stack(recomputed)


def _recompute(model, module, path, out, cfg):
    """Per-step log-probs of row 0, recomputed by the model's own training adapter."""
    return {"sd3": _recompute_sd3, "qwen": _recompute_qwen, "flux": _recompute_flux}[_kind(model)](
        module, path, out, cfg
    )


def _trainer_module(model, path, dtype=torch.float32):
    # The class the trainer's AutoModel resolves to; AutoModel.from_pretrained with a subfolder would leave
    # AutoModel.config_name at model_index.json for later tests.
    cls = {"sd3": SD3Transformer2DModel, "qwen": QwenImageTransformer2DModel, "flux": FluxTransformer2DModel}
    return cls[_kind(model)].from_pretrained(path, subfolder="transformer", torch_dtype=dtype)


@pytest.fixture(autouse=True)
def _flux_trainer_on_cpu(monkeypatch):
    monkeypatch.setattr(flux_training, "get_device_name", lambda: "cpu")


def test_each_pipeline_runs_with_the_trajectory_scheduler(pipes):
    for model, pipe in pipes.items():
        assert isinstance(pipe, DiffusersRolloutPipeline)
        assert isinstance(pipe._pipeline.scheduler, TrajectoryScheduler)
        assert pipe._pipeline.scheduler is pipe.scheduler
        assert pipe.transformer is pipe._pipeline.transformer
        assert pipe.scheduler.rollout is None, model
    # FLUX gets explicit shifted sigmas, so its scheduler must not shift them again.
    assert pipes["flux"].scheduler.config.shift == 1.0
    assert pipes["flux"].scheduler.config.use_dynamic_shifting is False
    assert pipes["sd3_hub"].scheduler.config.shift == 3.0


def test_registered_for_the_diffusers_backend_only():
    for (architecture, algorithm), cls in (
        (("StableDiffusion3Pipeline", "flow_grpo"), StableDiffusion3DiffusersPipelineWithLogProb),
        (("QwenImagePipeline", "flow_grpo"), QwenImageDiffusersPipelineWithLogProb),
        (("FluxPipeline", "dance_grpo"), FluxDanceGRPODiffusersPipelineWithLogProb),
    ):
        assert VllmOmniDiffusersPipelineBase.get_class(architecture, algorithm) is cls
        assert VllmOmniPipelineBase.get_class(architecture, algorithm) is not cls
        assert cls.supports_request_batch
        module, _, name = VllmOmniDiffusersPipelineBase.get_pipeline_path(architecture, algorithm).rpartition(".")
        assert getattr(__import__(module, fromlist=[name]), name) is cls  # importable by the engine worker
    assert VllmOmniDiffusersPipelineBase.get_class("WanPipeline", "dance_grpo") is None
    assert QwenImageDiffusersPipelineWithLogProb.diffusion_io_spec.artifacts["image_latent"].layout == "LC"
    assert StableDiffusion3DiffusersPipelineWithLogProb.diffusion_io_spec.artifacts["image_latent"].layout == "CHW"


CASES = [
    ("sd3", None, "ids"),
    ("sd3", 4.5, "ids"),
    ("sd3", None, "text"),
    ("sd3", 4.5, "text"),
    ("sd3_hub", 4.5, "ids"),
    ("qwen", None, "ids"),
    ("qwen", 4.0, "ids"),
    ("qwen", None, "text"),
    ("qwen", 4.0, "text"),
    ("qwen_hub", None, "ids"),
    ("qwen_hub", 4.0, "ids"),
    ("flux", 3.5, "ids"),
    ("flux", 3.5, "text"),
]


@pytest.mark.parametrize("model,cfg,mode", CASES)
def test_log_probs_match_training_recompute(pipes, paths, model, cfg, mode):
    pipe, path = pipes[model], paths[model]
    out = _run(pipe, [_request(model, pipe, 0, PROMPTS[0], SEEDS[0], cfg=cfg, mode=mode)])[0]
    latents, timesteps, log_probs = out.trajectory_latents, out.trajectory_timesteps, out.trajectory_log_probs[0]
    assert log_probs.shape == (2,) and timesteps.shape == (1, 2)
    assert latents.shape[1] == (2 if model == "flux" else 3)
    module = _trainer_module(model, path)
    with torch.no_grad():
        diff = (_recompute(model, module, path, out, cfg) - log_probs).abs().max().item()
        # Control: recompute with CFG off (FLUX: distilled guidance 1.0). A run without CFG ships no negatives.
        moved_guidance = None
        if cfg is not None:
            other = 1.0 if _kind(model) == "flux" else None
            moved_guidance = (_recompute(model, module, path, out, other) - log_probs).abs().max().item()
        # Control: weights moved by 1e-3 noise.
        torch.manual_seed(0)
        for param in module.parameters():
            param.add_(1e-3 * torch.randn_like(param))
        moved_weights = (_recompute(model, module, path, out, cfg) - log_probs).abs().max().item()
    assert diff <= TOL
    assert moved_guidance is None or moved_guidance > TOL
    assert moved_weights > TOL


@pytest.mark.parametrize("model", ["sd3", "qwen", "flux", "qwen_hub"])
def test_batch_matches_per_request(pipes, model):
    pipe = pipes[model]
    cfg = {"sd3": 4.5, "qwen": 4.0, "flux": 3.5, "qwen_hub": 4.0}[model]
    # A request keeps the generator its seed creates, so each run gets fresh requests.
    cases = list(enumerate(zip(PROMPTS, SEEDS, strict=True)))
    batched = _run(pipe, [_request(model, pipe, i, text, seed, cfg=cfg) for i, (text, seed) in cases])
    single = [_run(pipe, [_request(model, pipe, i, text, seed, cfg=cfg)])[0] for i, (text, seed) in cases]
    for b, s in zip(batched, single, strict=True):
        torch.testing.assert_close(b.trajectory_timesteps, s.trajectory_timesteps, rtol=0.0, atol=0.0)
        torch.testing.assert_close(b.trajectory_latents, s.trajectory_latents, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(b.trajectory_log_probs, s.trajectory_log_probs, rtol=1e-5, atol=1e-4)
    assert not torch.equal(batched[0].trajectory_latents, batched[1].trajectory_latents)


def test_load_weights_moves_the_rollout(pipes):
    pipe = pipes["qwen"]
    state = {name: tensor.clone() for name, tensor in pipe.transformer.state_dict().items()}

    def trajectory():
        return _run(pipe, [_request("qwen", pipe, 0, PROMPTS[0], SEEDS[0])])[0].trajectory_latents

    before = trajectory()
    try:
        pipe.load_weights((f"transformer.{name}", tensor + 0.01) for name, tensor in state.items())
        for name, tensor in pipe.transformer.state_dict().items():
            torch.testing.assert_close(tensor, state[name] + 0.01)
        assert not torch.allclose(trajectory(), before)
    finally:
        pipe.load_weights((f"transformer.{name}", tensor) for name, tensor in state.items())
    torch.testing.assert_close(trajectory(), before, rtol=0.0, atol=0.0)


def test_load_weights_rejects_unknown_or_misshaped_tensors(pipes):
    pipe = pipes["sd3"]
    name, tensor = next(iter(pipe.transformer.state_dict().items()))
    before = tensor.clone()
    with pytest.raises(KeyError, match="no matching transformer parameter"):
        pipe.load_weights([(name, tensor)])
    with pytest.raises(KeyError, match="no matching transformer parameter"):
        pipe.load_weights([(f"transformer.{name}", tensor + 1), ("transformer.not_a_param.weight", tensor)])
    with pytest.raises(ValueError, match="expected"):
        pipe.load_weights([(f"transformer.{name}", tensor + 1), (f"transformer.{name}", tensor.flatten()[:1])])
    torch.testing.assert_close(pipe.transformer.state_dict()[name], before, rtol=0.0, atol=0.0)


def test_text_warmup_request_and_plain_scheduler_outside_a_rollout(pipes):
    pipe = pipes["sd3"]
    request = OmniDiffusionRequest(
        request_id="warmup",
        prompt="a red circle",
        sampling_params=OmniDiffusionSamplingParams(height=SIZE, width=SIZE, num_inference_steps=2, seed=0),
    )
    out = _run(pipe, [request])[0]
    assert out.trajectory_latents is not None
    preview = out.output["payload"]["image"][0]["image_preview"]
    # Outside a rollout the swapped scheduler is the plain Euler step (serving path).
    image = pipe._pipeline(
        prompt="a red circle",
        height=SIZE,
        width=SIZE,
        num_inference_steps=2,
        guidance_scale=0.0,
        output_type="pt",
        return_dict=False,
    )[0]
    assert image.shape[1:] == preview.shape
    assert pipe.scheduler.rollout is None


def test_sde_windows_stay_within_the_steps(pipes):
    pipe = pipes["sd3"]
    generators = [torch.Generator().manual_seed(seed) for seed in range(16)]
    # SD3's default range is [0, 5); with 4 steps every window must still hold 2 steps.
    windows = pipe._sample_windows({"sde_window_size": 2}, generators, 4, 16)
    assert all(end - start == 2 and end <= 4 for start, end in windows)
    assert {start for start, _ in windows} == {0, 1, 2}
    with pytest.raises(ValueError, match="no 3-step window within 4 steps"):
        pipe._sample_windows({"sde_window_size": 3, "sde_window_range": [2, 9]}, generators, 4, 16)


def test_dance_grpo_keeps_log_probs_when_the_request_turns_them_off(pipes):
    pipe = pipes["flux"]
    request = _request("flux", pipe, 0, PROMPTS[0], SEEDS[0], cfg=3.5)
    request.sampling_params.extra_args["logprobs"] = False
    (out,) = _run(pipe, [request])
    assert out.trajectory_log_probs.shape == out.trajectory_timesteps.shape


@pytest.mark.parametrize("model,cfg", [("sd3", 4.5), ("qwen", 4.0)])
def test_negative_text_is_encoded_when_negative_ids_are_absent(pipes, model, cfg):
    pipe = pipes[model]
    with_ids = _request(model, pipe, 0, PROMPTS[0], SEEDS[0], cfg=cfg)
    text_only = _request(model, pipe, 0, PROMPTS[0], SEEDS[0], cfg=cfg)
    if model == "qwen":
        del text_only.prompt["negative_prompt_ids"], text_only.prompt["negative_prompt_mask"]
    else:
        del text_only.prompt["extra_args"]["negative_extra_prompt_ids"]
    text_only.prompt["negative_prompt"] = "blurry"
    expected, out = _run(pipe, [with_ids])[0], _run(pipe, [text_only])[0]
    shipped = out.output["metadata"]["prompt_embeddings"]
    # The native adapters encode the negative text in this case, so both backends run CFG against it.
    for name, tensor in expected.output["metadata"]["prompt_embeddings"].items():
        if name.startswith("negative_") and tensor is not None:
            torch.testing.assert_close(shipped[name], tensor, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(out.trajectory_latents, expected.trajectory_latents, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("model,steps,max_sequence_length", [("sd3", 28, 256), ("qwen", 50, 1024), ("flux", 16, 512)])
def test_unset_steps_and_text_length_take_the_native_adapter_defaults(
    pipes, monkeypatch, model, steps, max_sequence_length
):
    pipe = pipes[model]
    request = _request(model, pipe, 0, PROMPTS[0], SEEDS[0])
    request.sampling_params.num_inference_steps = None
    request.sampling_params.max_sequence_length = None
    calls = []

    def call_pipeline(call, state):
        calls.append(call)
        raise InterruptedError

    monkeypatch.setattr(pipe, "_call_pipeline", call_pipeline)
    with pytest.raises(InterruptedError):
        _run(pipe, [request])
    assert (calls[0]["num_inference_steps"], calls[0]["max_sequence_length"]) == (steps, max_sequence_length)


def test_token_ids_without_encoder_ids_are_refused(pipes):
    pipe = pipes["flux"]
    request = OmniDiffusionRequest(
        request_id="req-0", prompt={"prompt_ids": [4, 5, 2]}, sampling_params=_sampling("flux", SEEDS[0], 3.5)
    )
    with pytest.raises(ValueError, match="extra_tokenizers"):
        _run(pipe, [request])


def _cast_floating_inputs_to_bf16(module, args, kwargs):
    """What FSDP2's ``MixedPrecisionPolicy(cast_forward_inputs=True)`` does to the trainer's module inputs."""
    cast = {k: v.to(torch.bfloat16) for k, v in kwargs.items() if isinstance(v, torch.Tensor) and v.is_floating_point()}
    return args, {**kwargs, **cast}


@pytest.mark.parametrize("model", ["qwen", "qwen_hub"])
def test_bf16_timestep_is_rounded_where_the_trainer_rounds_it(paths, monkeypatch, model):
    """bf16 Qwen-Image builds the transformer timestep as ``t.to(latents.dtype) / 1000``. The trainer's FSDP2
    module casts ``t / 1000`` to bf16 instead, so the rollout must feed fp32 latents between steps."""
    monkeypatch.setattr(generic_module, "get_local_device", lambda: torch.device("cpu"))
    pipe = QwenImageDiffusersPipelineWithLogProb(od_config=_od_config(paths[model], torch.bfloat16))
    seen = []
    pipe.transformer.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(kwargs["timestep"]), with_kwargs=True
    )
    out = _run(pipe, [_request(model, pipe, 0, PROMPTS[0], SEEDS[0], cfg=4.0)])[0]
    timesteps = pipe.scheduler.timesteps.float()

    module = _trainer_module(model, paths[model], torch.bfloat16)
    module.register_forward_pre_hook(_cast_floating_inputs_to_bf16, with_kwargs=True)
    with torch.no_grad():
        diff = (_recompute(model, module, paths[model], out, 4.0) - out.trajectory_log_probs[0]).abs().max().item()
    rollout_side = [t[0].bfloat16().item() for t in seen[::2]]  # cond calls, after the pre-hook's cast
    trainer_side = [(t / 1000).bfloat16().item() for t in timesteps]
    assert all(t.dtype == torch.float32 for t in seen[2::2])
    assert rollout_side == trainer_side
    assert diff <= TOL
    if model == "qwen":  # the tiny schedule has a step where rounding t first gives another bf16 value
        assert [(t.bfloat16() / 1000).bfloat16().item() for t in timesteps] != trainer_side


LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def _fresh_pipe(model, path, dtype=torch.float32):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generic_module, "get_local_device", lambda: torch.device("cpu"))
        return PIPELINE_CLASSES[_kind(model)](od_config=_od_config(path, dtype))


def _trainer_lora_module(model, path, dtype=torch.float32, seed=0, init=True):
    """The trainer's module after its LoRA setup, with nonzero adapter weights."""
    module = _trainer_module(model, path, dtype)
    module.set_attention_backend("native")  # the recipes' actor attn_backend
    module.add_adapter(
        LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, init_lora_weights=init), adapter_name="default"
    )
    cast_adapter_params_to_base(module)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if ".lora_" in name:
                param.copy_(0.05 * torch.randn(param.shape, generator=generator))
    return module


def _synced(module):
    """``(peft_config, adapter tensors)`` as the trainer's weight sync exports them."""
    stream, peft_config = export_lora_for_sync(
        module,
        model_config=SimpleNamespace(lora={"merge": False}, fsdp_layer_prefixes=None),
        base_sync_done=True,
        is_diffusers=True,
        key_prefix="transformer.",
    )
    return peft_config, {name: tensor.clone() for name, tensor in stream}


def _base_export(module):
    """Base weights named as the FSDP2 actor's base-weight export names them."""
    return {
        f"transformer.{name}": tensor
        for name, tensor in _collect_base_weights_from_state_dict(module.state_dict()).items()
    }


@pytest.mark.parametrize("model,cfg", [("sd3", 4.5), ("qwen", 4.0), ("flux", 3.5)])
def test_unmerged_lora_rollout_matches_the_trainers_adapter(paths, model, cfg):
    path = paths[model]
    pipe = _fresh_pipe(model, path)
    module = _trainer_lora_module(model, path)
    peft_config, adapter = _synced(module)
    assert adapter and all(".lora_" in name for name in adapter)
    pipe.load_lora_tensors(peft_config, adapter)
    out = _run(pipe, [_request(model, pipe, 0, PROMPTS[0], SEEDS[0], cfg=cfg)])[0]
    log_probs = out.trajectory_log_probs[0]
    with torch.no_grad():
        diff = (_recompute(model, module, path, out, cfg) - log_probs).abs().max().item()
        # Control: the base model without the adapter.
        without = (_recompute(model, _trainer_module(model, path), path, out, cfg) - log_probs).abs().max().item()
    assert diff <= TOL
    assert without > TOL


def test_unmerged_lora_forward_equals_the_trainers_in_bf16_and_a_merged_sync_does_not(paths):
    path = paths["sd3"]
    module = _trainer_lora_module("sd3", path, torch.bfloat16)
    pipe = _fresh_pipe("sd3", path, torch.bfloat16)
    pipe.load_lora_tensors(*_synced(module))
    assert {param.dtype for param in pipe._lora_parameters().values()} == {torch.bfloat16}
    # The weights a model.lora.merge=True sync streams from an FSDP2 actor, computed by the same export code.
    merged_pipe = _fresh_pipe("sd3", path, torch.bfloat16)
    merged_pipe.load_weights(
        lora_export._merged_lora_stream_per_tensor(
            module, lora_export._vanilla_lora_linears(module), key_prefix="transformer."
        )
    )
    config = module.config
    generator = torch.Generator().manual_seed(1)
    inputs = {
        "hidden_states": torch.randn(2, config.in_channels, 8, 8, generator=generator).bfloat16(),
        "encoder_hidden_states": torch.randn(2, 7, config.joint_attention_dim, generator=generator).bfloat16(),
        "pooled_projections": torch.randn(2, config.pooled_projection_dim, generator=generator).bfloat16(),
        "timestep": torch.tensor([500.0, 250.0]),
        "return_dict": False,
    }
    with torch.no_grad():
        trainer = module(**inputs)[0]
        rollout = pipe.transformer(**inputs)[0]
        merged = merged_pipe.transformer(**inputs)[0]
    torch.testing.assert_close(rollout, trainer, rtol=0.0, atol=0.0)
    assert not torch.equal(merged, trainer)


def test_base_weights_keep_their_plain_names_once_the_adapter_is_loaded(paths):
    path = paths["sd3"]
    pipe = _fresh_pipe("sd3", path)
    module = _trainer_lora_module("sd3", path)
    peft_config, adapter = _synced(module)
    pipe.load_lora_tensors(peft_config, adapter)
    base = _base_export(module)
    assert "transformer.transformer_blocks.0.attn.to_q.weight" in base
    pipe.load_weights((name, tensor + 0.01) for name, tensor in base.items())
    to_q = pipe.transformer.transformer_blocks[0].attn.to_q
    torch.testing.assert_close(to_q.base_layer.weight, base["transformer.transformer_blocks.0.attn.to_q.weight"] + 0.01)
    lora = pipe._lora_parameters()
    for name, tensor in adapter.items():
        torch.testing.assert_close(lora[name.removeprefix("transformer.")], tensor, rtol=0.0, atol=0.0)
    with pytest.raises(KeyError, match="no matching transformer parameter"):
        pipe.load_weights([(next(iter(adapter)), next(iter(adapter.values())))])


def test_lora_sync_rejects_a_bad_bucket_or_another_config(paths):
    pipe = _fresh_pipe("sd3", paths["sd3"])
    peft_config, adapter = _synced(_trainer_lora_module("sd3", paths["sd3"]))
    pipe.load_lora_tensors(peft_config, adapter)
    before = {name: param.clone() for name, param in pipe._lora_parameters().items()}
    moved = {name: tensor + 1 for name, tensor in adapter.items()}
    first = next(iter(adapter))
    with pytest.raises(KeyError, match="no matching transformer parameter"):
        pipe.load_lora_tensors(peft_config, {**moved, "transformer.proj_out.lora_A.weight": adapter[first]})
    with pytest.raises(ValueError, match="unset"):
        pipe.load_lora_tensors(peft_config, {name: tensor for name, tensor in moved.items() if name != first})
    with pytest.raises(ValueError, match="expected"):
        pipe.load_lora_tensors(peft_config, {**moved, first: adapter[first].flatten()})
    with pytest.raises(ValueError, match="differs"):
        pipe.load_lora_tensors({**peft_config, "r": 8}, moved)
    for name, param in pipe._lora_parameters().items():
        torch.testing.assert_close(param, before[name], rtol=0.0, atol=0.0)


def test_the_trainers_adapter_init_does_not_rewrite_the_rollout_base(paths):
    path = paths["sd3"]
    module = _trainer_lora_module("sd3", path, init="pissa")  # PiSSA moves the top singular part out of the base
    peft_config, adapter = _synced(module)
    assert peft_config["init_lora_weights"] == "pissa"
    pipe = _fresh_pipe("sd3", path)
    pipe.load_weights(_base_export(module).items())  # a first sync sends the base, then the adapter
    pipe.load_lora_tensors(peft_config, adapter)
    trainer, rollout = module.state_dict(), pipe.transformer.state_dict()
    assert trainer.keys() <= rollout.keys()
    for name, tensor in trainer.items():
        torch.testing.assert_close(rollout[name], tensor, rtol=0.0, atol=0.0)


def test_a_failed_first_lora_sync_leaves_no_adapter(paths):
    path = paths["sd3"]
    pipe = _fresh_pipe("sd3", path)
    before = {name: tensor.clone() for name, tensor in pipe.transformer.state_dict().items()}
    peft_config, adapter = _synced(_trainer_lora_module("sd3", path))
    first = next(iter(adapter))
    with pytest.raises(ValueError, match="unset"):
        pipe.load_lora_tensors(peft_config, {name: tensor for name, tensor in adapter.items() if name != first})
    assert pipe._lora_parameters() == {}
    assert not any(".lora_" in name for name, _ in pipe.transformer.named_parameters())
    state = {name.replace(".base_layer.", "."): tensor for name, tensor in pipe.transformer.state_dict().items()}
    assert state.keys() == before.keys()
    for name, tensor in before.items():
        torch.testing.assert_close(state[name], tensor, rtol=0.0, atol=0.0)
    pipe.load_lora_tensors(peft_config, adapter)
    for name, tensor in adapter.items():
        torch.testing.assert_close(
            pipe._lora_parameters()[name.removeprefix("transformer.")], tensor, rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("override", [{"use_dora": True}, {"bias": "all"}, {"bias": "lora_only"}])
def test_a_dora_or_bias_adapter_is_refused_before_anything_is_added(paths, override):
    pipe = _fresh_pipe("sd3", paths["sd3"])
    peft_config, adapter = _synced(_trainer_lora_module("sd3", paths["sd3"]))
    with pytest.raises(NotImplementedError, match="lora.merge=True"):
        pipe.load_lora_tensors({**peft_config, **override}, adapter)
    assert pipe._lora_parameters() == {}
    assert not any(".lora_" in name for name, _ in pipe.transformer.named_parameters())


def test_the_rollout_adapter_runs_without_dropout(paths):
    pipe = _fresh_pipe("sd3", paths["sd3"])
    peft_config, adapter = _synced(_trainer_lora_module("sd3", paths["sd3"]))
    pipe.load_lora_tensors({**peft_config, "lora_dropout": 0.5}, adapter)
    assert any(isinstance(module, torch.nn.Dropout) for module in pipe.transformer.modules())
    assert not any(module.training for module in pipe.transformer.modules())
