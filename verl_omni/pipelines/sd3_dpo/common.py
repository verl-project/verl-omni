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
"""Hook defaults shared by the diffusion DPO training adapters."""

import torch
from diffusers import SchedulerMixin
from tensordict import TensorDict

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.utils import prepare_noisy_latents

__all__ = ["DiffusionDPOModelBase"]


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
