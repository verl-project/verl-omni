#!/usr/bin/env python3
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

"""Compare latent storage dtypes on fixed Wan DanceGRPO transitions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import WanTransformer3DModel
from omegaconf import OmegaConf

from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.pipelines.wan22_dance_grpo.diffusers_training_adapter import Wan22DanceGRPO
from verl_omni.trainer.diffusion.diffusion_algos import FlowGRPOLoss
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig

STORAGE_DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn)


def _compress_and_restore(latents: torch.Tensor, storage_dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    if storage_dtype == torch.float8_e4m3fn:
        # A separate FP32 scale for each sample and endpoint, including zero endpoints.
        limit = torch.finfo(storage_dtype).max
        scale = latents.abs().amax(dim=tuple(range(2, latents.ndim)), keepdim=True).div(limit)
        scale = scale.clamp_min(torch.finfo(latents.dtype).tiny)
        encoded = (latents / scale).clamp(-limit, limit).to(storage_dtype)
        return encoded.to(latents.dtype) * scale, encoded.nbytes + scale.nbytes
    encoded = latents.to(storage_dtype)
    return encoded.to(latents.dtype), encoded.nbytes


def _prepare_inputs(model, config, latents, timesteps, prompt_embeds, step):
    positive, negative = Wan22DanceGRPO.prepare_model_inputs(
        module=model,
        model_config=config,
        latents=latents,
        timesteps=timesteps,
        prompt_embeds=prompt_embeds,
        prompt_embeds_mask=None,
        negative_prompt_embeds=None,
        negative_prompt_embeds_mask=None,
        micro_batch=None,
        step=step,
    )
    positive["hidden_states"] = positive["hidden_states"].to(model.dtype)
    return positive, negative


@torch.no_grad()
def _rollout(model, scheduler, config, prompt_embeds, shape, generator):
    timesteps = scheduler.timesteps.unsqueeze(0).expand(prompt_embeds.shape[0], -1)
    latents = [
        torch.randn(
            (prompt_embeds.shape[0], *shape),
            dtype=torch.float32,
            device=prompt_embeds.device,
            generator=generator,
        )
    ]
    log_probs = []
    transition_std = []
    for step in range(timesteps.shape[1]):
        sample = latents[-1]
        inputs, _ = _prepare_inputs(model, config, sample.unsqueeze(1), timesteps[:, step : step + 1], prompt_embeds, 0)
        prediction = model(**inputs)[0]
        next_sample, log_prob, _, std = scheduler.sample_previous_step(
            sample=sample,
            model_output=prediction.float(),
            timestep=timesteps[:, step],
            generator=generator,
            noise_level=config.algo.noise_level,
            sde_type="dance_sde",
        )
        latents.append(next_sample)
        log_probs.append(log_prob)
        transition_std.append(std.flatten()[0].item())
    return torch.stack(latents, dim=1), timesteps, torch.stack(log_probs, dim=1), transition_std


def _replay(model, scheduler, config, loss_config, data, prompt_embeds, step, advantages):
    inputs, negative = _prepare_inputs(model, config, data["all_latents"], data["all_timesteps"], prompt_embeds, step)
    log_prob, _, _, _ = Wan22DanceGRPO.forward_and_sample_previous_step(
        model, scheduler, config, inputs, negative, data, step
    )
    old_log_prob = data["old_log_probs"][:, step]
    loss, metrics = FlowGRPOLoss.compute_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        config=loss_config,
    )
    (gradient,) = torch.autograd.grad(loss, model.proj_out.weight)
    log_prob = log_prob.detach()
    ratio = (log_prob - old_log_prob).exp()
    clip = loss_config.diffusion_loss.clip_ratio
    clipped = ((ratio > 1 + clip) & (advantages > 0)) | ((ratio < 1 - clip) & (advantages < 0))
    return log_prob, ratio, clipped, loss.item(), gradient.float(), metrics["actor/pg_clipfrac"]


def _compare(replay, baseline):
    log_prob, ratio, clipped, loss, gradient, outside_clip_fraction = replay
    base_log_prob, base_ratio, base_clipped, base_loss, base_gradient, _ = baseline
    grad_norm = base_gradient.norm().item()
    grad_diff = (gradient - base_gradient).norm().item()
    return {
        "max_abs_log_prob_delta": (log_prob - base_log_prob).abs().max().item(),
        "max_abs_ratio_delta": (ratio - base_ratio).abs().max().item(),
        "outside_clip_fraction": outside_clip_fraction,
        "clipped_objective_changes": (clipped != base_clipped).sum().item(),
        "abs_loss_delta": abs(loss - base_loss),
        "projection_grad_l2_delta": grad_diff,
        "projection_grad_relative_l2": grad_diff / grad_norm if grad_norm else None,
    }


def _run_seed(model, scheduler, config, loss_config, prompt_embeds, shape, seed):
    generator = torch.Generator(device=prompt_embeds.device).manual_seed(seed)
    latents, timesteps, old_log_probs, transition_std = _rollout(
        model, scheduler, config, prompt_embeds, shape, generator
    )
    data = {"all_timesteps": timesteps, "old_log_probs": old_log_probs}
    # Opposite advantage signs exercise both clipping directions.
    advantages = torch.ones(prompt_embeds.shape[0], device=prompt_embeds.device)
    advantages[1::2] = -1
    original_model_inputs = latents[:, :-1].to(model.dtype)
    result = {
        "seed": seed,
        "latent_shape": list(latents.shape),
        "transition_std": transition_std,
        "sigmas": scheduler.sigmas[:-1].tolist(),
        "storage": {},
    }
    for dtype in STORAGE_DTYPES:
        data["all_latents"], payload_bytes = _compress_and_restore(latents, dtype)
        model_inputs = data["all_latents"][:, :-1].to(model.dtype)
        changed_input_fraction = (model_inputs != original_model_inputs).float().mean(dim=(0, 2, 3, 4, 5))
        replay = [
            _replay(model, scheduler, config, loss_config, data, prompt_embeds, step, advantages)
            for step in range(timesteps.shape[1])
        ]
        if dtype == latents.dtype:
            replay_identity_error = max((row[1] - 1).abs().max().item() for row in replay)
            if replay_identity_error > 1e-6:
                raise RuntimeError(f"Original-dtype replay did not reproduce the old policy: {replay_identity_error}")
            result["max_original_ratio_error"] = replay_identity_error
            baseline = replay
        result["storage"][str(dtype)] = {
            "latent_payload_bytes": payload_bytes,
            "changed_model_input_fraction": changed_input_fraction.tolist(),
            "steps": [_compare(row, base_row) for row, base_row in zip(replay, baseline, strict=True)],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="WanPipeline checkpoint with transformer and scheduler folders.")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--prompt-embeds", required=True, type=Path, help="Float tensor with shape [batch, tokens, dim]."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--latent-shape", nargs=3, type=int, default=(3, 32, 48), metavar=("F", "H", "W"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[21, 25, 42])
    parser.add_argument("--noise-level", type=float, default=1.2)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--clip-ratio", type=float, default=1e-4)
    args = parser.parse_args()
    if args.steps < 2 or min(args.latent_shape) < 1:
        parser.error("Use at least two steps and positive latent dimensions.")
    if not 0 < args.noise_level < float("inf") or not 0 < args.shift < float("inf") or not 0 < args.clip_ratio < 1:
        parser.error("Noise and shift must be positive and finite. Clip ratio must be between zero and one.")

    model = WanTransformer3DModel.from_pretrained(
        args.model, subfolder="transformer", revision=args.revision, torch_dtype=torch.bfloat16
    )
    model = model.to(args.device).eval().requires_grad_(False)
    model.proj_out.weight.requires_grad_(True)
    prompt_embeds = torch.load(args.prompt_embeds, map_location="cpu", weights_only=True)
    if (
        not isinstance(prompt_embeds, torch.Tensor)
        or not prompt_embeds.is_floating_point()
        or prompt_embeds.ndim != 3
        or prompt_embeds.shape[0] < 2
        or prompt_embeds.shape[1] < 1
        or prompt_embeds.shape[2] != model.config.text_dim
        or not prompt_embeds.isfinite().all()
    ):
        parser.error("Expected a finite floating-point tensor with shape [batch >= 2, tokens >= 1, model.text_dim].")
    prompt_embeds = prompt_embeds.to(device=args.device, dtype=model.dtype)
    for size, patch in zip(args.latent_shape, model.config.patch_size, strict=True):
        if size % patch:
            parser.error("Latent dimensions must be divisible by the model patch size.")

    config = SimpleNamespace(
        pipeline=OmegaConf.create({"shift": args.shift, "num_inference_steps": args.steps, "true_cfg_scale": 1.0}),
        algo=SimpleNamespace(noise_level=args.noise_level, sde_type="dance_sde"),
    )
    loss_config = SimpleNamespace(
        diffusion_loss=DiffusionLossConfig(loss_mode="dance_grpo", clip_ratio=args.clip_ratio)
    )
    scheduler = FlowMatchSDEDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler", revision=args.revision)
    Wan22DanceGRPO.set_timesteps(scheduler, config, args.device)
    shape = (model.config.in_channels, *args.latent_shape)
    trials = [_run_seed(model, scheduler, config, loss_config, prompt_embeds, shape, seed) for seed in args.seeds]
    args.output.write_text(
        json.dumps(
            {
                "model": args.model,
                "revision": args.revision,
                "device": str(args.device),
                "model_dtype": str(model.dtype),
                "projection_weight_dtype": str(model.proj_out.weight.dtype),
                "torch_version": torch.__version__,
                "noise_level": args.noise_level,
                "shift": args.shift,
                "clip_ratio": args.clip_ratio,
                "trials": trials,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
