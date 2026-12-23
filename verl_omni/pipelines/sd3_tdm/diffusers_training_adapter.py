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
"""SD3.5 training adapter for TDM."""

from typing import Optional

import torch
from diffusers import ModelMixin
from tensordict import TensorDict

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="tdm")
class StableDiffusion3TDM(StableDiffusion3FlowGRPO):
    """TDM training adapter; the engine owns CFG, so the positive/negative inputs differ.

    The student rollout stays unguided, but the frozen teacher needs negative
    conditioning for its CFG. This adapter therefore returns negative model
    inputs whenever the rollout supplied negative embeddings, independent of
    the student pipeline's guidance scale.
    """

    @classmethod
    def configure_optimizers(cls, engine) -> None:
        from .actor_update import configure_optimizers

        configure_optimizers(engine)

    @classmethod
    def forward_backward_batch(cls, engine, data, loss_function, forward_only=False):
        from .actor_update import run_actor_update

        return run_actor_update(engine, data, loss_function, forward_only)

    @classmethod
    def after_optimizer_step(cls, engine, data) -> None:
        from .actor_update import after_optimizer_step

        after_optimizer_step(engine, data)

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
    ) -> tuple[dict, Optional[dict]]:
        if "pooled_prompt_embeds" not in micro_batch:
            raise KeyError("SD3 TDM requires `pooled_prompt_embeds` from rollout.")

        selected_latents = latents[:, step]
        selected_timesteps = timesteps[:, step]
        model_inputs = cls.build_transformer_inputs(
            latents=selected_latents,
            timesteps=selected_timesteps,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=micro_batch["pooled_prompt_embeds"],
        )
        if negative_prompt_embeds is None:
            return model_inputs, None
        if "negative_pooled_prompt_embeds" not in micro_batch:
            raise KeyError("SD3 TDM teacher CFG requires `negative_pooled_prompt_embeds` from rollout.")
        negative_model_inputs = cls.build_transformer_inputs(
            latents=selected_latents,
            timesteps=selected_timesteps,
            prompt_embeds=negative_prompt_embeds,
            pooled_prompt_embeds=micro_batch["negative_pooled_prompt_embeds"],
        )
        return model_inputs, negative_model_inputs
