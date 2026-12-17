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
"""Unregistered bases for the SD3 training adapters and the diffusion DPO hooks."""

from typing import Any, Optional

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, ModelMixin, SchedulerMixin
from tensordict import TensorDict

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.utils import prepare_noisy_latents
from verl_omni.workers.config import DiffusionModelConfig

__all__ = ["DiffusionDPOModelBase", "StableDiffusion3ModelBase"]


class StableDiffusion3ModelBase(DiffusionModelBase):
    """SD3 transformer input construction and forwarding on the base training hooks."""

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig):
        """Build and configure the SD3 flow-matching scheduler."""
        return FlowMatchEulerDiscreteScheduler.from_pretrained(
            pretrained_model_name_or_path=model_config.local_path,
            subfolder="scheduler",
        )

    @classmethod
    def set_timesteps(cls, scheduler: SchedulerMixin, model_config: DiffusionModelConfig, device: str):
        """No-op for SD3 training.

        Training timesteps come from the actor batch or are sampled by the adapter's
        ``prepare_training_inputs``. Rollout and offline data prep use separate diffusers
        pipelines with their own inference schedulers; they are not configured through
        this hook.
        """
        pass

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_prompt_embeds_mask: torch.Tensor,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
        """Build SD3 transformer inputs.

        Callers pass already-noised latents and the selected training timesteps.
        latents: (B, C, H, W)
        timesteps: (B,)
        """
        if prompt_embeds_mask is None:
            raise ValueError("prompt_embeds_mask is required for SD3 training.")
        assert isinstance(prompt_embeds_mask, torch.Tensor)

        pooled_prompt_embeds = micro_batch.get("pooled_prompt_embeds", None)
        negative_pooled_prompt_embeds = micro_batch.get("negative_pooled_prompt_embeds", None)
        guidance_scale = model_config.pipeline.guidance_scale
        if guidance_scale is None:
            guidance_scale = 1.0
        do_cfg = (
            guidance_scale > 1.0 and negative_prompt_embeds is not None and negative_pooled_prompt_embeds is not None
        )

        model_inputs = cls.build_transformer_inputs(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            pooled_prompt_embeds=pooled_prompt_embeds,
        )
        negative_model_inputs = None
        if do_cfg:
            negative_model_inputs = cls.build_transformer_inputs(
                latents=latents,
                timesteps=timesteps,
                prompt_embeds=negative_prompt_embeds,
                prompt_embeds_mask=negative_prompt_embeds_mask,
                pooled_prompt_embeds=negative_pooled_prompt_embeds,
            )

        # SD3 uses pooled prompt projections in addition to sequence prompt embeddings.
        if model_inputs["pooled_projections"] is None:
            raise KeyError("SD3 training requires `pooled_projections` in the micro batch.")

        return model_inputs, negative_model_inputs

    @staticmethod
    def build_transformer_inputs(
        *,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
    ) -> dict[str, Any]:
        """Create the SD3Transformer2DModel keyword arguments."""
        return {
            "hidden_states": latents,
            "encoder_hidden_states": prompt_embeds,
            "pooled_projections": pooled_prompt_embeds,
            "timestep": timesteps,
            "joint_attention_kwargs": {
                "attention_mask": prompt_embeds_mask,
            },
        }

    @classmethod
    def forward(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Run a single SD3 transformer forward and return predicted noise, with CFG when configured."""
        noise_pred = module(**model_inputs)[0]
        guidance_scale = model_config.pipeline.guidance_scale
        if guidance_scale > 1.0:
            if negative_model_inputs is None:
                raise ValueError("SD3 CFG requires negative prompt inputs when guidance_scale > 1.")
            negative_noise_pred = module(**negative_model_inputs)[0]
            noise_pred = negative_noise_pred + guidance_scale * (noise_pred - negative_noise_pred)
        return noise_pred


class DiffusionDPOModelBase(DiffusionModelBase):
    """Training hooks for diffusion DPO: one policy forward, reference from the actor batch.

    DPO trains a single policy state, so the engine runs neither the ``old``-adapter
    forward nor the adapter-disabled reference forward. The reference prediction reaches
    the loss as ``ref_noise_pred``: a separate adapter-disabled forward-only pass samples
    the shared ``noise`` and ``timesteps`` and returns them, and the trainer copies both
    into the actor batch so the training pass reuses them.
    """

    uses_old_prediction = False
    uses_reference_prediction = False

    @classmethod
    def prepare_training_inputs(
        cls,
        micro_batch: TensorDict,
        step: int,
        scheduler: SchedulerMixin,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Noise ``latents_clean`` with the batch's shared ``noise``/``timesteps``, or sample them.

        Returns:
            ``(noisy_latents, timesteps, {"noise", "latent", "timesteps"})`` where ``latent`` is
            ``latents_clean`` on the noise's device and dtype.
        """
        latents_clean = micro_batch["latents_clean"]
        noisy_latents, noise, timesteps = prepare_noisy_latents(
            latents=latents_clean,
            scheduler=scheduler,
            noise=micro_batch.get("noise", None),
            timesteps=micro_batch.get("timesteps", None),
        )
        latent = latents_clean.to(device=noise.device, dtype=noise.dtype)
        return noisy_latents, timesteps, {"noise": noise, "latent": latent, "timesteps": timesteps}

    @staticmethod
    def prepare_model_outputs(predictions: dict, loss_context: dict) -> dict:
        return {"noise_pred": predictions["forward_prediction"], **loss_context}

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict:
        return {
            key: micro_batch[key]
            for key in ("sample_level_rewards", "ref_noise_pred")
            if micro_batch.get(key, None) is not None
        }
