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
"""SD3.5 training-side adapter for FlowRDM."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import torch
from diffusers import ModelMixin
from tensordict import TensorDict
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO
from verl_omni.pipelines.sd3_flow_rdm.features import compute_flowrdm_guidance
from verl_omni.workers.config import DiffusionModelConfig

__all__ = ["StableDiffusion3FlowRDM"]


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="flow_rdm")
class StableDiffusion3FlowRDM(StableDiffusion3FlowGRPO):
    """SD3.5 velocity-matching adapter at cached rollout states for FlowRDM.

    Runs on ``NFTDiffusersFSDPEngine`` (``diffusion_nft_model``). Before iterating
    over rollout timesteps, :meth:`forward_backward_batch` computes DP-gathered
    frozen-SD3 representation guidance on ``latents_clean`` once per mini-batch.
    Each step then evaluates the ``old`` and ``default`` LoRA adapters at the
    cached trajectory state ``train_latents[:, step]`` with rollout-identical CFG,
    skipping the pretrained reference forward.
    """

    uses_reference_prediction: bool = False

    @classmethod
    def validate_engine_config(cls, engine_config: Any) -> None:
        """Require FSDP2, whose backward hooks also fire for the feature VJP."""
        if engine_config.strategy != "fsdp2":
            raise ValueError(f"FlowRDM requires actor.strategy=fsdp2, got {engine_config.strategy!r}.")

    @classmethod
    def configure_optimizers(cls, engine: Any) -> None:
        """Persist the frozen bandwidths with each rank's optimizer checkpoint."""
        engine._flowrdm_bandwidths = {}

        def save_bandwidths(_optimizer, state_dict):
            state_dict["flowrdm_bandwidths"] = engine._flowrdm_bandwidths.copy()

        def load_bandwidths(_optimizer, state_dict):
            engine._flowrdm_bandwidths = dict(state_dict.get("flowrdm_bandwidths", {}))

        engine.optimizer.register_state_dict_post_hook(save_bandwidths)
        engine.optimizer.register_load_state_dict_pre_hook(load_bandwidths)

    @classmethod
    def forward_backward_batch(
        cls,
        engine: Any,
        data: TensorDict,
        loss_function: Callable,
        forward_only: bool = False,
    ) -> dict[str, Any]:
        """Compute FlowRDM guidance once per mini-batch when absent, then run the NFT step loop."""
        rdm_metrics: dict[str, float] | None = None
        if "flowrdm_guidance" not in data:
            guidance, anchor, rdm_metrics = compute_flowrdm_guidance(engine, data)
            data["flowrdm_guidance"] = guidance
            data["flowrdm_anchor"] = anchor
        output = engine._run_forward_backward_batch(
            data,
            loss_function,
            forward_only,
            timesteps_key="train_timesteps",
        )
        if rdm_metrics is not None:
            append_to_dict(output["metrics"], rdm_metrics)
        return output

    @classmethod
    def prepare_training_inputs(
        cls,
        micro_batch: TensorDict,
        step: int,
        scheduler: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return the cached rollout state, its scheduler timestep, and ``{xt, t_expanded}``."""
        xt = micro_batch["train_latents"][:, step]
        timestep, time = cls._flow_time(micro_batch, step, scheduler)
        return xt, timestep, {"xt": xt, "t_expanded": time.view(-1, *([1] * (xt.ndim - 1)))}

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: Optional[torch.Tensor],
        negative_prompt_embeds: Optional[torch.Tensor],
        negative_prompt_embeds_mask: Optional[torch.Tensor],
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict[str, Any], Optional[dict[str, Any]]]:
        """Build SD3 transformer inputs from already-indexed 4D latents and 1D timesteps."""
        del module, prompt_embeds_mask, negative_prompt_embeds_mask, step
        if "pooled_prompt_embeds" not in micro_batch:
            raise KeyError("SD3 FlowRDM requires `pooled_prompt_embeds` from rollout.")

        model_inputs = cls.build_transformer_inputs(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=micro_batch["pooled_prompt_embeds"],
        )

        guidance_scale = model_config.pipeline.guidance_scale
        if guidance_scale is None:
            guidance_scale = 0.0
        if guidance_scale > 1.0:
            if negative_prompt_embeds is None:
                raise ValueError("SD3 CFG requires negative prompt embeds when guidance_scale > 1.")
            if "negative_pooled_prompt_embeds" not in micro_batch:
                raise KeyError("SD3 CFG requires `negative_pooled_prompt_embeds` from rollout.")
            negative_model_inputs: Optional[dict[str, Any]] = cls.build_transformer_inputs(
                latents=latents,
                timesteps=timesteps,
                prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=micro_batch["negative_pooled_prompt_embeds"],
            )
        else:
            negative_model_inputs = None

        return model_inputs, negative_model_inputs

    @classmethod
    def forward(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, Any],
        negative_model_inputs: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Predict the SD3 velocity at ``x_t``, applying CFG when ``guidance_scale > 1``."""
        noise_pred = module(**model_inputs)[0]
        guidance_scale = model_config.pipeline.guidance_scale
        if guidance_scale is not None and guidance_scale > 1.0:
            if negative_model_inputs is None:
                raise ValueError("SD3 CFG requires negative model inputs when guidance_scale > 1.")
            neg_noise_pred = module(**negative_model_inputs)[0]
            noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)
        return noise_pred

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict[str, torch.Tensor]:
        """Return FlowRDM latent guidance, next flow time ``sigma_next``, and optional restore anchors."""
        num_train_timesteps = tu.get_non_tensor_data(micro_batch, "num_train_timesteps", default=None)
        if num_train_timesteps is None:
            raise ValueError(
                "SD3 FlowRDM `prepare_loss_inputs` requires `num_train_timesteps` set by `prepare_training_inputs`."
            )
        sigma_next = micro_batch["train_timesteps_next"][:, step].float() / float(num_train_timesteps)
        inputs: dict[str, torch.Tensor] = {
            "flowrdm_guidance": micro_batch["flowrdm_guidance"],
            "sigma_next": sigma_next,
        }
        if micro_batch.get("flowrdm_anchor", None) is not None:
            inputs["flowrdm_anchor"] = micro_batch["flowrdm_anchor"]
        return inputs
