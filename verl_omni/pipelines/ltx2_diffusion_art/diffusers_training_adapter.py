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

"""LTX-2.3 joint audio-video training adapter for DiffusionART."""

from typing import Any, Optional

import torch
from diffusers import ModelMixin, SchedulerMixin
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.ltx2_flow_grpo.common import apply_x0_cfg
from verl_omni.pipelines.ltx2_flow_grpo.diffusers_training_adapter import LTX23FlowGRPO
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.config import DiffusionModelConfig

__all__ = ["LTX23DiffusionART"]


@DiffusionModelBase.register("LTX2Pipeline", algorithm="diffusion_art")
class LTX23DiffusionART(LTX23FlowGRPO):
    """LTX-2.3 forward at the cached ODE rollout states used by DiffusionART (text-to-audio-video).

    Runs on the ``diffusion_nft_model`` engine. The transformer inputs are built as for FlowGRPO; the latent
    is the unified ``[video | audio]`` state the rollout visited at ``train_timesteps[:, step]``, so the ``old``
    adapter recomputes the rollout velocity there, and the forward returns the same unified layout for the
    per-modality loss. Classifier-free guidance is applied in clean-sample space with the per-modality scales
    the rollout applied (``cfg_scales``), which are therefore never configured on the training side; as in the
    sampler, the negative pass swaps the text context only of the modalities whose scale is not 1.
    DiffusionART has no KL term, hence no reference forward.
    """

    uses_reference_prediction = False

    @classmethod
    def prepare_training_inputs(
        cls, micro_batch: TensorDict, step: int, scheduler: SchedulerMixin
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Return the cached rollout state, its timestep and the ``{xt, t_expanded}`` loss context."""
        xt = micro_batch["train_latents"][:, step]
        timestep, time = cls._flow_time(micro_batch, step, scheduler)
        return xt, timestep, {"xt": xt, "t_expanded": time.view(-1, *([1] * (xt.ndim - 1)))}

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict[str, torch.Tensor]:
        """Return the guidance, the next flow time ``sigma_next``, the modality split and the optional anchors."""
        # Stored on the micro batch by ``_flow_time`` in ``prepare_training_inputs``.
        num_train_timesteps = tu.get_non_tensor_data(micro_batch, "num_train_timesteps", default=None)
        sigma_next = micro_batch["train_timesteps_next"][:, step].float() / float(num_train_timesteps)
        inputs = {
            "art_guidance": micro_batch["art_guidance"],
            "sigma_next": sigma_next,
            "video_seq_len": micro_batch["video_seq_len"],
        }
        if micro_batch.get("art_anchor", None) is not None:
            inputs["art_anchor"] = micro_batch["art_anchor"]
        return inputs

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: Optional[torch.Tensor],
        negative_prompt_embeds_mask: Optional[torch.Tensor],
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, Optional[dict]]:
        """Build the joint inputs at one cached state and carry the rollout's CFG scales to ``forward``."""
        missing = [key for key in ("audio_prompt_embeds", "video_seq_len", "cfg_scales") if key not in micro_batch]
        if missing:
            raise KeyError(
                f"LTX-2.3 DiffusionART rollout is missing required fields: {missing}. `cfg_scales` is published "
                "only by rollouts whose STG, modality and rescale guidance are off (actor_rollout_ref.rollout."
                "pipeline), because the training forward reproduces CFG alone."
            )
        cfg_scales = micro_batch["cfg_scales"].float()
        guided = cfg_scales != 1.0
        model_inputs, negative_model_inputs = cls.joint_model_inputs(
            model_config,
            latents,
            timesteps,
            prompt_embeds,
            negative_prompt_embeds,
            negative_prompt_embeds_mask,
            micro_batch,
            use_cfg=bool(guided.any()),
        )
        if negative_model_inputs is not None and not bool(guided.all()):
            # The sampler's negative pass keeps the positive context of a modality whose CFG scale is 1, and
            # cross-modal attention carries that context into the other modality's prediction.
            for column, key in enumerate(("encoder_hidden_states", "audio_encoder_hidden_states")):
                negative_model_inputs[key] = torch.where(
                    guided[:, column].view(-1, 1, 1).to(model_inputs[key].device),
                    negative_model_inputs[key],
                    model_inputs[key],
                )
        model_inputs["_cfg_scales"] = cfg_scales
        return model_inputs, negative_model_inputs

    @classmethod
    def forward(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Unified ``[video | audio]`` FP32 velocity under the rollout's per-modality CFG, gradients preserved."""
        model_inputs = dict(model_inputs)
        cfg_scales = model_inputs.pop("_cfg_scales")
        video_pred, audio_pred = cls._predict(module, model_inputs)
        if negative_model_inputs is not None:
            negative_video_pred, negative_audio_pred = cls._predict(module, negative_model_inputs)
            condition_rows = int(model_inputs.get("_condition_video_seq_len", 0))
            sigma = (model_inputs["sigma"].float() / 1000.0).view(-1, 1, 1)
            video_scale, audio_scale = cfg_scales.to(sigma.device).view(-1, 2, 1, 1).unbind(dim=1)
            video_pred = apply_x0_cfg(
                model_inputs["hidden_states"][:, condition_rows:].float(),
                video_pred,
                negative_video_pred,
                sigma,
                video_scale,
            )
            audio_pred = apply_x0_cfg(
                model_inputs["audio_hidden_states"].float(), audio_pred, negative_audio_pred, sigma, audio_scale
            )
        return torch.cat([video_pred, audio_pred], dim=1)
