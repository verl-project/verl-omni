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

"""BAGEL (MoT) training-side adapter for FlowGRPO.

Registered as ``OmniBagelForConditionalGeneration`` in the DiffusionModelBase
registry.  Unlike standard diffusion models, BAGEL takes raw token IDs
(instead of prompt_embeds) and applies 3-branch CFG with global
renormalization matching the rollout pipeline exactly.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorStack
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name

from verl_omni.pipelines.bagel_flow_grpo.bagel_corl import (
    BagelForCoRL,
    dual_lora_param_groups,
    validate_disjoint_lora_targets,
)
from verl_omni.pipelines.bagel_flow_grpo.bagel_model import BagelForTraining, get_flattened_position_ids
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.config import DiffusionModelConfig

from .common import BAGEL_FLOWGRPO_CFG_DEFAULTS, setup_bagel_sigmas

logger = logging.getLogger(__name__)


def _as_token_id_list(ids: Any, *, index: int) -> list[int]:
    """Coerce one row of ``prompt_token_ids`` to a flat list of python ints.

    A row arrives as a list, a 1-D ``np.ndarray`` (sometimes ``dtype=object``), or a tensor.
    The dtype is what actually breaks the adapter: ``torch.as_tensor`` rejects an object-dtype
    array outright -- "can't convert np.ndarray of type numpy.object_" -- even when every
    element is an int, and a row sliced out of a 2-D object matrix is 1-D, so the shape alone
    is never the tell. Normalising here is what makes those rows usable.

    A row that is still 2-D after this is a genuine upstream shape bug (the payload is a batch
    of sequences, not one sequence) and is rejected loudly rather than silently flattened into
    one over-long sequence.
    """
    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1:
            raise ValueError(f"prompt_token_ids row {index} has shape {ids.shape}; expected one flat sequence")
        ids = ids.tolist()
    elif isinstance(ids, np.ndarray):
        if ids.ndim != 1:
            raise ValueError(
                f"prompt_token_ids row {index} has shape {ids.shape}; expected one flat "
                "sequence. A 2-D object array here means the per-row lists were collapsed into "
                "a matrix upstream (uniform prompt lengths), so build it 1-D instead."
            )
        ids = ids.tolist()
    try:
        return [int(token) for token in ids]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prompt_token_ids row {index} is not a flat sequence of ints: {type(ids).__name__}") from exc


@DiffusionModelBase.register("OmniBagelForConditionalGeneration", algorithm="flow_grpo")
class BagelDiffusion(DiffusionModelBase):
    """DiffusionModelBase wrapper for ``BagelForTraining`` (MoT)."""

    @classmethod
    def build_module(cls, model_config: DiffusionModelConfig, torch_dtype: torch.dtype):
        logger.info("Loading Bagel training module from %s", model_config.local_path)
        if model_config.get("composite_mode") == "bagel_corl":
            return BagelForCoRL.from_pretrained(model_config.local_path, torch_dtype=torch_dtype)
        return BagelForTraining.from_pretrained(model_config.local_path, torch_dtype=torch_dtype)

    @classmethod
    def get_optimizer_param_groups(cls, module, model_config: DiffusionModelConfig):
        """Two optimizer param groups (UND LoRA vs GEN LoRA) when Co-RL (Joint-Training) dual LoRA is enabled.

        ``lr_gen`` (model config) overrides the GEN group's LR — the UniGRPO
        per-expert pattern (text 1e-6 vs denoise 3e-5); ``None`` keeps the base
        ``actor.optim.lr`` for both groups.
        """
        if model_config.get("composite_mode") != "bagel_corl":
            return None
        return dual_lora_param_groups(module, lr_gen=model_config.get("lr_gen"))

    @classmethod
    def configure_train_mode(cls, module):
        """Match official BAGEL MoT train-mode flags while gradients stay enabled."""
        inner = module.module if hasattr(module, "module") else module
        if not hasattr(inner, "layers"):
            return
        inner.training = False
        for layer in inner.layers:
            layer_inner = layer.module if hasattr(layer, "module") else layer
            layer_inner.training = False
            if hasattr(layer_inner, "self_attn"):
                layer_inner.self_attn.training = False

    @classmethod
    def configure_trainable_params(cls, module, model_config):
        """Freeze all params except the generation (``moe_gen``) pathway.

        Bagel Co-RL (Joint-Training) dual LoRA is applied by PEFT; this hook is skipped when
        ``lora_rank > 0``. Non-LoRA Co-RL (Joint-Training) is out of PR1 scope.
        """
        if model_config.get("composite_mode") == "bagel_corl":
            targets = model_config.get("target_modules") or []
            validate_disjoint_lora_targets(targets)
            raise ValueError("Bagel CoRL PR1 requires LoRA (lora_rank > 0); shared-base training is out of scope")
        for name, param in module.named_parameters():
            param.requires_grad = "moe_gen" in name

        # cast all trainable parameters to fp32
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        if model_config.get("composite_mode") == "bagel_corl":
            targets = model_config.get("target_modules") or []
            validate_disjoint_lora_targets(targets)

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig):
        # Build on GPU so scheduler buffers are comparable with cuda timesteps in FSDP forward.
        scheduler = FlowMatchSDEDiscreteScheduler()
        cls.set_timesteps(scheduler, model_config, get_device_name())
        return scheduler

    @classmethod
    def set_timesteps(cls, scheduler: FlowMatchSDEDiscreteScheduler, model_config: DiffusionModelConfig, device: str):
        setup_bagel_sigmas(scheduler, model_config.pipeline.num_inference_steps, device=device)

    @classmethod
    def _get_latent_pos_ids(cls, model_config: DiffusionModelConfig, module, device) -> torch.Tensor:
        """Compute latent position IDs from model config / image dimensions."""
        config = module.config
        img_h = model_config.pipeline.height // (config.latent_patch_size * config.vae_downsample)
        img_w = model_config.pipeline.width // (config.latent_patch_size * config.vae_downsample)
        # Clamp to max_latent_size
        img_h = min(img_h, config.max_latent_size)
        img_w = min(img_w, config.max_latent_size)
        latent_ds = config.latent_patch_size * config.vae_downsample
        H_px = img_h * latent_ds
        W_px = img_w * latent_ds
        pos_ids = get_flattened_position_ids(H_px, W_px, latent_ds, config.max_latent_size)
        return pos_ids.to(device)

    @classmethod
    def _prompt_token_ids_to_batch(
        cls,
        micro_batch: TensorDict,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad BAGEL-native ``prompt_token_ids`` from the data pipeline.

        Args:
            micro_batch: Batch containing pre-tokenized ``prompt_token_ids``,
                one sequence per sample, already in BAGEL format.
            device: Target device for the padded tensors.

        Returns:
            ``(text_token_ids, text_attention_mask)`` with shape ``(B, max_len)``.
        """
        prompt_token_ids = micro_batch["prompt_token_ids"]
        if isinstance(prompt_token_ids, NonTensorStack):
            prompt_token_ids = [
                tu.unwrap_non_tensor_data(prompt_token_ids[i]) for i in range(micro_batch.batch_size[0])
            ]
        else:
            prompt_token_ids = tu.unwrap_non_tensor_data(prompt_token_ids)

        if isinstance(prompt_token_ids, torch.Tensor) and prompt_token_ids.ndim == 1:
            prompt_token_ids = [prompt_token_ids]

        # Normalise every row to a flat list of ints before touching torch, so ``max_len``
        # below and the copy after it measure the same thing and an object-dtype row cannot
        # reach ``torch.as_tensor``.
        prompt_token_ids = [_as_token_id_list(ids, index=index) for index, ids in enumerate(prompt_token_ids)]

        B = len(prompt_token_ids)
        max_len = max(len(ids) for ids in prompt_token_ids)
        text_token_ids = torch.zeros(B, max_len, dtype=torch.long, device=device)
        text_attention_mask = torch.zeros(B, max_len, dtype=torch.bool, device=device)
        for i, ids in enumerate(prompt_token_ids):
            n = len(ids)
            text_token_ids[i, :n] = torch.as_tensor(ids, dtype=torch.long, device=device)
            text_attention_mask[i, :n] = True
        return text_token_ids, text_attention_mask

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_prompt_embeds_mask: torch.Tensor,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, dict]:
        B = latents.shape[0]
        device = latents.device

        hidden_states = latents[:, step]
        timestep = timesteps[:, step]

        text_token_ids, text_attention_mask = cls._prompt_token_ids_to_batch(micro_batch, device)

        # Compute latent position IDs
        latent_pos_ids = cls._get_latent_pos_ids(model_config, module, device)
        latent_pos_ids = latent_pos_ids.unsqueeze(0).expand(B, -1)

        model_inputs = {
            "hidden_states": hidden_states,
            "timestep": timestep,
            "text_token_ids": text_token_ids,
            "text_attention_mask": text_attention_mask,
            "latent_pos_ids": latent_pos_ids,
        }

        # For BAGEL, unconditional pass uses text_token_ids=None
        negative_model_inputs = {
            "hidden_states": hidden_states,
            "timestep": timestep,
            "text_token_ids": None,
            "latent_pos_ids": latent_pos_ids,
        }

        return model_inputs, negative_model_inputs

    @staticmethod
    def _get_cfg_params(model_config: DiffusionModelConfig) -> dict:
        """Resolve CFG params, falling back to BAGEL flow_grpo defaults.

        Override via Hydra (set both rollout and model sides together)::

            +actor_rollout_ref.model.pipeline.cfg_text_scale=4.0
            +actor_rollout_ref.model.pipeline.cfg_img_scale=1.0

        Returns:
            Dict with ``cfg_text_scale``, ``cfg_img_scale``,
            ``cfg_renorm_type``, ``cfg_renorm_min``,
            ``cfg_interval_low``, ``cfg_interval_high``.
        """
        p = model_config.pipeline
        cfg_interval = getattr(p, "cfg_interval", BAGEL_FLOWGRPO_CFG_DEFAULTS["cfg_interval"])
        if isinstance(cfg_interval, list | tuple) and len(cfg_interval) == 2:
            interval_low, interval_high = float(cfg_interval[0]), float(cfg_interval[1])
        else:
            interval_low, interval_high = 0.0, 1.0
        return {
            "cfg_text_scale": float(getattr(p, "cfg_text_scale", BAGEL_FLOWGRPO_CFG_DEFAULTS["cfg_text_scale"])),
            "cfg_img_scale": float(getattr(p, "cfg_img_scale", BAGEL_FLOWGRPO_CFG_DEFAULTS["cfg_img_scale"])),
            "cfg_renorm_type": str(getattr(p, "cfg_renorm_type", BAGEL_FLOWGRPO_CFG_DEFAULTS["cfg_renorm_type"])),
            "cfg_renorm_min": float(getattr(p, "cfg_renorm_min", BAGEL_FLOWGRPO_CFG_DEFAULTS["cfg_renorm_min"])),
            "cfg_interval_low": interval_low,
            "cfg_interval_high": interval_high,
        }

    @staticmethod
    def _combine_cfg(
        v_t: torch.Tensor,
        cfg_text_v_t: torch.Tensor,
        cfg_img_v_t: Optional[torch.Tensor],
        cfg_text_scale: float,
        cfg_img_scale: float,
        cfg_renorm_type: str,
        cfg_renorm_min: float,
    ) -> torch.Tensor:
        """Byte-identical port of vllm-omni's ``_combine_cfg``.

        Applies BAGEL 3-branch CFG with global/channel renormalization
        so training velocity matches the rollout trajectory exactly.

        Args:
            v_t: Gen-branch velocity ``(B, L, D)``.
            cfg_text_v_t: Text-unconditional velocity.
            cfg_img_v_t: Image-unconditional velocity (or ``None``).
            cfg_text_scale: Text CFG scale (e.g. 4.0).
            cfg_img_scale: Image CFG scale (e.g. 1.0 to disable).
            cfg_renorm_type: ``"global"`` or ``"channel"``.
            cfg_renorm_min: Minimum renorm clamp.

        Returns:
            CFG-combined velocity of shape ``(B, L, D)``.
        """
        if cfg_renorm_type == "text_channel":
            v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
            norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
            norm_v_t_text_ = torch.norm(v_t_text_, dim=-1, keepdim=True)
            scale = (norm_v_t / (norm_v_t_text_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
            v_t_text = v_t_text_ * scale
            if cfg_img_scale > 1.0 and cfg_img_v_t is not None:
                return cfg_img_v_t + cfg_img_scale * (v_t_text - cfg_img_v_t)
            return v_t_text

        v_t_text_ = cfg_text_v_t + cfg_text_scale * (v_t - cfg_text_v_t)
        if cfg_img_scale > 1.0 and cfg_img_v_t is not None:
            v_t_ = cfg_img_v_t + cfg_img_scale * (v_t_text_ - cfg_img_v_t)
        else:
            v_t_ = v_t_text_

        if cfg_renorm_type == "global":
            # vLLM-Omni/BAGEL rollout handles one image per request, so its
            # "global" renorm is global over latent tokens/channels for each
            # sample.  Training is batched; keep samples independent instead
            # of mixing the whole micro-batch into one scalar norm.
            norm_dims = tuple(range(1, v_t.ndim))
            norm_v_t = torch.linalg.vector_norm(v_t, dim=norm_dims, keepdim=True)
            norm_v_t_ = torch.linalg.vector_norm(v_t_, dim=norm_dims, keepdim=True)
        elif cfg_renorm_type == "channel":
            norm_v_t = torch.norm(v_t, dim=-1, keepdim=True)
            norm_v_t_ = torch.norm(v_t_, dim=-1, keepdim=True)
        else:
            raise NotImplementedError(f"cfg_renorm_type={cfg_renorm_type!r} is not supported")

        scale = (norm_v_t / (norm_v_t_ + 1e-8)).clamp(min=cfg_renorm_min, max=1.0)
        return v_t_ * scale

    @classmethod
    def forward_and_sample_previous_step(
        cls,
        module,
        scheduler: FlowMatchSDEDiscreteScheduler,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]],
        scheduler_inputs: Optional[TensorDict | dict[str, torch.Tensor]],
        step: int,
    ):
        assert scheduler_inputs is not None
        latents = scheduler_inputs["all_latents"]
        timesteps = scheduler_inputs["all_timesteps"]

        # Gen branch (text-conditional).
        noise_pred = module(**model_inputs)[0]

        # Apply BAGEL CFG matching rollout so importance-sampling ratio
        # is unbiased. Rollout always uses cfg_text_scale=4.0 + global renorm.
        cfg = cls._get_cfg_params(model_config)
        # sigma at this denoising step (same for the entire batch in BAGEL)
        sigma_now = float(timesteps[0, step].item())
        in_cfg_interval = sigma_now > cfg["cfg_interval_low"] and sigma_now <= cfg["cfg_interval_high"]
        corl = model_config.get("composite_mode") == "bagel_corl"
        # Co-RL can pad variable-length trajectories. Keep the FSDP forward count
        # equal across ranks, then select guidance per row's actual timestep.
        apply_cfg = (corl or in_cfg_interval) and cfg["cfg_text_scale"] > 1.0

        if apply_cfg:
            assert negative_model_inputs is not None, (
                "BAGEL CFG requires negative_model_inputs (text-unconditional branch)."
            )
            # cfg_text branch: text_token_ids=None -> empty text context.
            cfg_text_pred = module(**negative_model_inputs)[0]
            # For text2img, no input image was supplied to drop, so the
            # cfg_img branch is identical to the gen branch and we can
            # reuse ``noise_pred`` instead of running a third forward.
            cfg_img_pred = noise_pred if cfg["cfg_img_scale"] > 1.0 else None

            guided_pred = cls._combine_cfg(
                v_t=noise_pred,
                cfg_text_v_t=cfg_text_pred,
                cfg_img_v_t=cfg_img_pred,
                cfg_text_scale=cfg["cfg_text_scale"],
                cfg_img_scale=cfg["cfg_img_scale"],
                cfg_renorm_type=cfg["cfg_renorm_type"],
                cfg_renorm_min=cfg["cfg_renorm_min"],
            )
            if corl:
                active = (timesteps[:, step] > cfg["cfg_interval_low"]) & (
                    timesteps[:, step] <= cfg["cfg_interval_high"]
                )
                noise_pred = torch.where(active.reshape(-1, *([1] * (noise_pred.ndim - 1))), guided_pred, noise_pred)
            else:
                noise_pred = guided_pred

        _, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = scheduler.sample_previous_step(
            sample=latents[:, step].float(),
            model_output=noise_pred.float(),
            timestep=timesteps[:, step],
            noise_level=model_config.algo.noise_level,
            prev_sample=latents[:, step + 1].float(),
            sde_type=model_config.algo.sde_type,
            return_logprobs=True,
            return_sqrt_dt=True,
            include_logprob_normalizer=False,
        )
        return log_prob, prev_sample_mean, std_dev_t, sqrt_dt
