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

"""MiniMax H3 joint audio-video training adapter for DiffusionART."""

from typing import Any, Optional

import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import h3_dit_timestep
from verl_omni.pipelines.minimax_h3_diffusion_nft.diffusers_training_adapter import MiniMaxH3DiffusionNFT
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionModelConfig

__all__ = ["MiniMaxH3DiffusionART"]


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="diffusion_art")
class MiniMaxH3DiffusionART(MiniMaxH3DiffusionNFT):
    """MiniMax H3 forward at the cached ODE rollout states used by DiffusionART (text-to-audio-video).

    Runs on the ``diffusion_nft_model`` engine. The transformer inputs are built as for DiffusionNFT; the
    latent is the packed ``[video | audio]`` state the rollout visited at ``train_timesteps[:, step]`` instead
    of a re-noised endpoint, so the ``old`` adapter recomputes the rollout velocity there. H3 denoises audio
    on its own sigma grid, so the audio rows get the audio flow time of that state
    (``train_segment_timesteps[:, step, 1]``) and the loss receives both flow times. DiffusionART has no KL
    term, hence no reference forward.
    """

    uses_reference_prediction = False

    @classmethod
    def prepare_training_inputs(
        cls, micro_batch: TensorDict, step: int, scheduler
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return the cached rollout state, its video timestep and the ``{xt, t_expanded}`` loss context."""
        xt = micro_batch["train_latents"][:, step]
        timestep, time = cls._flow_time(micro_batch, step, scheduler)
        return xt, timestep, {"xt": xt, "t_expanded": time.view(-1, *([1] * (xt.ndim - 1)))}

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict[str, torch.Tensor]:
        """Return the guidance, the modality split, both modalities' flow times and the optional anchors."""
        # Stored on the micro batch by ``_flow_time`` in ``prepare_training_inputs``.
        scale = float(tu.get_non_tensor_data(micro_batch, "num_train_timesteps", default=None))
        segment_times = torch.stack(
            [
                micro_batch["train_segment_timesteps"][:, step].float(),
                micro_batch["train_segment_timesteps_next"][:, step].float(),
            ],
            dim=-1,
        )
        inputs = {
            "art_guidance": micro_batch["art_guidance"],
            "sigma_next": micro_batch["train_timesteps_next"][:, step].float() / scale,
            "video_seq_len": micro_batch["video_seq_len"],
            "art_segment_times": segment_times / scale,
        }
        if micro_batch.get("art_anchor", None) is not None:
            inputs["art_anchor"] = micro_batch["art_anchor"]
        return inputs

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: Optional[torch.Tensor],
        negative_prompt_embeds: Optional[torch.Tensor],
        negative_prompt_embeds_mask: Optional[torch.Tensor],
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, Optional[dict]]:
        """Build the H3 inputs at one cached state and give the audio rows their own timestep."""
        missing = [key for key in ("train_segment_timesteps", "video_seq_len") if key not in micro_batch]
        if missing:
            raise KeyError(
                f"MiniMax H3 DiffusionART rollout is missing required fields: {missing}. The diffusion_art rollout "
                "adapter publishes them with every recorded trajectory; a rollout sampled with "
                "sde_window_size=0 (validation) records none and cannot be trained on."
            )
        model_inputs, negative_model_inputs = super().prepare_model_inputs(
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
        )
        model_inputs["audio_timestep"] = h3_dit_timestep(micro_batch["train_segment_timesteps"][:, step, 1].float())
        return model_inputs, negative_model_inputs
