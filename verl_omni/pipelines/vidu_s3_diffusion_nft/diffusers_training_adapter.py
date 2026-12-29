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

"""DiffusionNFT actor adapter for Vidu S3 Editing Mini."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from verl.utils import tensordict_utils as tu

from verl_omni.pipelines.model_base import DiffusionModelBase

__all__ = ["ViduS3EditingNFT"]


@DiffusionModelBase.register("ViduS3Pipeline", algorithm="diffusion_nft")
class ViduS3EditingNFT(DiffusionModelBase):
    """Predict velocities for target video chunks under their rollout causal histories."""

    @classmethod
    def build_module(cls, model_config, torch_dtype):
        from .editing_model import ViduS3EditingActor

        return ViduS3EditingActor.from_pretrained(model_config.local_path, torch_dtype=torch_dtype)

    @classmethod
    def build_scheduler(cls, model_config):
        scheduler = FlowMatchEulerDiscreteScheduler()
        cls.set_timesteps(scheduler, model_config, device="cpu")
        return scheduler

    @classmethod
    def set_timesteps(cls, scheduler, model_config, device):
        scheduler.set_timesteps(sigmas=[1.0, 0.75], device=device)

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config,
        latents,
        timesteps,
        prompt_embeds,
        prompt_embeds_mask,
        negative_prompt_embeds,
        negative_prompt_embeds_mask,
        micro_batch,
        step,
    ):
        scale = tu.get_non_tensor_data(micro_batch, "num_train_timesteps", default=None)
        if scale is None or scale <= 0:
            raise ValueError("Editing Mini requires the NFT scheduler timestep scale")
        if latents.ndim != 5 or latents.shape[2] == 0:
            raise ValueError("Editing Mini expects target latents shaped [B,C,F,H,W]")
        source = micro_batch["vidu_source_latents"]
        history = micro_batch["vidu_prefix_last_step_inputs"]
        if history.shape != (*latents.shape[:2], latents.shape[2] - 1, *latents.shape[3:]):
            raise ValueError("One final-step input is required for every preceding Editing chunk")
        if source.shape != latents.shape and source.shape != latents[:, :, :1].shape:
            raise ValueError("Source must contain one frame or match the target clip")
        refs = (micro_batch["vidu_reference_latent"],)
        extra = micro_batch.get("vidu_second_reference_latent", None)
        if extra is not None:
            refs += (extra,)
        return dict(
            noisy=latents,
            timestep=timesteps.float() / float(scale),
            source=source,
            history=history,
            refs=refs,
            prompt=prompt_embeds,
            mask=prompt_embeds_mask,
        ), None

    @classmethod
    def forward(cls, module, model_config, model_inputs, negative_model_inputs=None):
        data = model_inputs
        samples = []
        for i in range(data["noisy"].shape[0]):
            one = slice(i, i + 1)
            samples.append(
                module(
                    noisy_latent=data["noisy"][one],
                    timestep=data["timestep"][one],
                    source_latents=data["source"][one],
                    prefix_last_step_inputs=data["history"][one],
                    reference_latents=tuple(ref[one] for ref in data["refs"]),
                    prompt=data["prompt"][one],
                    prompt_mask=None if data["mask"] is None else data["mask"][one],
                )
            )
        return torch.cat(samples, dim=0)

    @classmethod
    def forward_and_sample_previous_step(cls, *args, **kwargs):
        raise NotImplementedError("Editing Mini DiffusionNFT uses forward-process velocity prediction")
