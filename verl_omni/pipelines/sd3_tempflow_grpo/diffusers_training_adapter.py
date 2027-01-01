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

from collections.abc import Callable
from typing import Any

import torch
from diffusers import ModelMixin
from tensordict import TensorDict

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

__all__ = ["SD3TempFlow"]


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="tempflow_grpo")
class SD3TempFlow(StableDiffusion3FlowGRPO):
    """SD3.5 TempFlow-GRPO, with one uniformly sampled transition per trajectory (Eq. 7)."""

    @classmethod
    def set_timesteps(
        cls, scheduler: FlowMatchSDEDiscreteScheduler, model_config: DiffusionModelConfig, device: str
    ) -> None:
        """Check the branching support against the same schedule used to recompute log probabilities."""
        algo = model_config.algo
        if algo.sde_type != "sde" or algo.sde_window_size != 1 or not 0 < algo.noise_level < float("inf"):
            raise ValueError("TempFlow-GRPO needs sde_type=sde, sde_window_size=1 and a positive finite noise_level.")
        window = algo.sde_window_range
        steps = model_config.pipeline.num_inference_steps
        if not window or len(window) != 2 or any(type(bound) is not int for bound in window):
            raise ValueError("sde_window_range must contain two integer bounds.")
        if not 0 <= window[0] < window[1] <= steps:
            raise ValueError("Set sde_window_range=[start,end] within the denoising schedule (end exclusive).")
        super().set_timesteps(scheduler, model_config, device)

    @staticmethod
    def noise_weights(
        scheduler: FlowMatchSDEDiscreteScheduler, model_config: DiffusionModelConfig, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Look up (B, 1) weights normalized over eligible steps, not the sampled batch."""
        start, end = model_config.algo.sde_window_range
        sigmas = scheduler.sigmas[start : end + 1]
        scales = scheduler.diffusion_coefficient(sigmas[:-1], model_config.algo.noise_level) * (-sigmas.diff()).sqrt()
        matches = timesteps[:, :1] == scheduler.timesteps[start:end].to(timesteps.device)
        if timesteps.shape[1:] != (1,) or not matches.any(dim=1).all():
            raise ValueError("TempFlow-GRPO needs one recorded timestep per row, inside sde_window_range.")
        weights = (scales / scales.mean()).to(timesteps.device)
        return weights[matches.long().argmax(dim=1, keepdim=True)]

    @classmethod
    def forward_backward_batch(
        cls, engine: Any, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> dict | None:
        """Weight a shallow minibatch copy so replay never compounds an earlier epoch's multiplier."""
        if loss_function is None:
            return None
        weights = cls.noise_weights(engine.scheduler, engine.model_config, data["all_timesteps"])
        weighted = data.clone(recurse=False)
        weighted["rollout_is_weights"] = weights * data.get("rollout_is_weights", 1)
        return engine._run_forward_backward_batch(weighted, loss_function, forward_only, timesteps_key="all_timesteps")

    @classmethod
    def forward_and_sample_previous_step(
        cls,
        module: ModelMixin,
        scheduler: FlowMatchSDEDiscreteScheduler,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: dict[str, torch.Tensor] | None,
        scheduler_inputs: TensorDict | dict[str, torch.Tensor] | None,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Give the KL loss the actual transition standard deviation, including sqrt(|dt|) (Eq. 6)."""
        log_prob, prev_sample_mean, std_dev_t, sqrt_dt = super().forward_and_sample_previous_step(
            module, scheduler, model_config, model_inputs, negative_model_inputs, scheduler_inputs, step
        )
        return log_prob, prev_sample_mean, std_dev_t * sqrt_dt.view_as(std_dev_t), sqrt_dt
