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
"""SD3.5 vLLM-Omni rollout adapter for FlowRDM."""

from __future__ import annotations

import math
from typing import Any

import torch
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb

__all__ = ["StableDiffusion3FlowRDMPipeline"]


@VllmOmniPipelineBase.register("StableDiffusion3Pipeline", algorithm="flow_rdm")
class StableDiffusion3FlowRDMPipeline(StableDiffusion3PipelineWithLogProb):
    """SD3.5 rollout pipeline that records all ``T + 1`` trajectory states for FlowRDM.

    FlowRDM regresses the actor velocity at every state visited during rollout (for both
    deterministic ODE at ``noise_level == 0`` and stochastic SDE/CPS exploration at
    ``noise_level > 0``) while recomputing ``v_old`` through the actor's ``old`` LoRA
    adapter. The capture window is fixed to ``(0, len(timesteps))`` and per-step
    log-probability requests are rejected.
    """

    supports_request_batch = True

    def forward(
        self,
        req: OmniDiffusionRequest | DiffusionRequestBatch,
        *args: Any,
        logprobs: bool = False,
        **kwargs: Any,
    ) -> DiffusionOutput | list[DiffusionOutput]:
        """Generate with ``logprobs`` off by default, since the engine's warmup request does not set it."""
        return super().forward(req, *args, logprobs=logprobs, **kwargs)

    def diffuse(
        self,
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None,
        negative_pooled_prompt_embeds: torch.Tensor | None,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        do_cfg: bool,
        guidance_scale: float,
        noise_level: float,
        sde_window: tuple[int, int] | list[tuple[int, int]],
        sde_type: str,
        generator: torch.Generator | list[torch.Generator] | None,
        logprobs: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Capture all ``T + 1`` rollout states across the schedule without computing log-probabilities."""
        if logprobs:
            raise ValueError(
                "FlowRDM rollout does not compute log-probabilities; got "
                f"logprobs={logprobs!r} (set actor_rollout_ref.rollout.calculate_log_probs=False)."
            )
        if (
            noise_level is None
            or isinstance(noise_level, bool)
            or not isinstance(noise_level, int | float)
            or not math.isfinite(float(noise_level))
            or float(noise_level) < 0.0
        ):
            raise ValueError(f"FlowRDM rollout requires a finite noise_level >= 0.0, got {noise_level!r}.")
        del sde_window
        return super().diffuse(
            prompt_embeds,
            pooled_prompt_embeds,
            negative_prompt_embeds,
            negative_pooled_prompt_embeds,
            latents,
            timesteps,
            do_cfg,
            guidance_scale,
            noise_level,
            (0, len(timesteps)),
            sde_type,
            generator,
            False,
        )
