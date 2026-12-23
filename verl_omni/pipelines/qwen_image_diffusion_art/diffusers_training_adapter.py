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
"""Qwen-Image training adapter for DiffusionART."""

from typing import Any

import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.qwen_image_diffusion_nft.diffusers_training_adapter import QwenImageDiffusionNFT

__all__ = ["QwenImageDiffusionART"]


@DiffusionModelBase.register("QwenImagePipeline", algorithm="diffusion_art")
class QwenImageDiffusionART(QwenImageDiffusionNFT):
    """Qwen-Image forward at the cached ODE rollout states used by DiffusionART.

    Runs on the ``diffusion_nft_model`` engine. The model inputs are built exactly as for DiffusionNFT; the
    latent is the state the rollout visited at ``train_timesteps[:, step]`` instead of a re-noised endpoint,
    so the ``old`` adapter recomputes the rollout velocity there. DiffusionART has no KL term, hence no
    reference forward.
    """

    uses_reference_prediction = False

    @classmethod
    def prepare_training_inputs(
        cls, micro_batch: TensorDict, step: int, scheduler
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return the cached rollout state, its timestep and the ``{xt, t_expanded}`` loss context."""
        xt = micro_batch["train_latents"][:, step]
        timestep, time = cls._flow_time(micro_batch, step, scheduler)
        return xt, timestep, {"xt": xt, "t_expanded": time.view(-1, *([1] * (xt.ndim - 1)))}

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict[str, torch.Tensor]:
        """Return the guidance, the next flow time ``sigma_next`` and the optional restore anchors."""
        # Stored on the micro batch by ``_flow_time`` in ``prepare_training_inputs``.
        num_train_timesteps = tu.get_non_tensor_data(micro_batch, "num_train_timesteps", default=None)
        sigma_next = micro_batch["train_timesteps_next"][:, step].float() / float(num_train_timesteps)
        inputs = {"art_guidance": micro_batch["art_guidance"], "sigma_next": sigma_next}
        if micro_batch.get("art_anchor", None) is not None:
            inputs["art_anchor"] = micro_batch["art_anchor"]
        return inputs
