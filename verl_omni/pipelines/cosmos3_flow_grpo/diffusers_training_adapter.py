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
"""Diffusers + FSDP2 training adapter for Cosmos3 T2I and first-frame I2V FlowGRPO."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from diffusers import ModelMixin
from tensordict import TensorDict
from verl.utils.device import get_device_name

from verl_omni.pipelines.model_base import DiffusionI2IModelBase, DiffusionModelBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.workers.config import DiffusionModelConfig

from .capabilities import (
    inspect_cosmos3_checkpoint,
    resolve_cosmos3_task,
    resolve_cosmos3_tokenizer_dir,
)
from .common import (
    build_cosmos3_transformer_inputs,
    configure_cosmos3_scheduler,
    is_cosmos3_cfg_active,
    resolve_cosmos3_flow_shift,
    resolve_cosmos3_guidance_interval,
    resolve_cosmos3_guidance_scale,
    unpad_token_ids,
    validate_cosmos3_lora_target_modules,
)

__all__ = ["Cosmos3FlowGRPO"]


def _transformer_config(module: Any) -> Any:
    inner = getattr(module, "_fsdp_wrapped_module", module)
    candidates = [inner]
    base_model = getattr(inner, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        nested_model = getattr(base_model, "model", None)
        if nested_model is not None:
            candidates.append(nested_model)
    for candidate in candidates:
        config = getattr(candidate, "config", None)
        if config is not None:
            return config
    raise AttributeError(f"Unable to read Cosmos3 transformer config from {type(module).__name__}.")


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _module_compute_dtype(module: Any, fallback: torch.dtype) -> torch.dtype:
    inner = getattr(module, "_fsdp_wrapped_module", module)
    candidates = [inner]
    base_model = getattr(inner, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        nested_model = getattr(base_model, "model", None)
        if nested_model is not None:
            candidates.append(nested_model)
    for candidate in candidates:
        for attr in ("proj_in", "embed_tokens"):
            submodule = getattr(candidate, attr, None)
            if submodule is not None:
                target = getattr(submodule, "base_layer", submodule)
                param = next(target.parameters(), None)
                if param is not None and param.is_floating_point():
                    return param.dtype
    for param in module.parameters():
        if param.is_floating_point():
            return param.dtype
    return fallback


def _extract_vision_sample(output: Any) -> torch.Tensor:
    if hasattr(output, "sample"):
        samples = output.sample
    elif isinstance(output, tuple):
        samples = output[0]
    else:
        samples = output
    if isinstance(samples, list | tuple):
        return samples[0]
    return samples


@DiffusionModelBase.register("Cosmos3OmniPipeline", algorithm="flow_grpo")
@DiffusionModelBase.register("Cosmos3OmniDiffusersPipeline", algorithm="flow_grpo")
class Cosmos3FlowGRPO(DiffusionI2IModelBase):
    """Unbatched Diffusers replay adapter for Cosmos3 T2I and first-frame I2V FlowGRPO."""

    @classmethod
    def prepare_processor_files(cls, model_path: str) -> str:
        """Validate local Cosmos3 capabilities and return ``<checkpoint>/text_tokenizer``."""
        inspect_cosmos3_checkpoint(model_path)
        return str(resolve_cosmos3_tokenizer_dir(model_path))

    @classmethod
    def validate_engine_config(cls, engine_config: Any) -> None:
        """Require SP=1 until Cosmos3 packed dual-pathway context parallelism lands."""
        sp_size = int(getattr(engine_config, "ulysses_sequence_parallel_size", 1) or 1)
        if sp_size != 1:
            raise NotImplementedError(
                f"Cosmos3 FlowGRPO currently requires actor ulysses_sequence_parallel_size=1, got {sp_size}."
            )

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        """Enforce the generation-only LoRA allowlist and Cosmos3 FSDP layer prefixes."""
        if int(getattr(model_config, "lora_rank", 0) or 0) <= 0:
            return
        validate_cosmos3_lora_target_modules(model_config.target_modules)
        raw_prefixes = getattr(model_config, "fsdp_layer_prefixes", None)
        if isinstance(raw_prefixes, str) or not isinstance(raw_prefixes, Sequence):
            raise ValueError(
                "Cosmos3 FlowGRPO LoRA requires actor_rollout_ref.model.fsdp_layer_prefixes=['layers.'] "
                f"as a sequence of prefix strings, got {raw_prefixes!r}."
            )
        prefixes = list(raw_prefixes)
        if "layers." not in prefixes:
            raise ValueError(
                "Cosmos3 FlowGRPO LoRA requires actor_rollout_ref.model.fsdp_layer_prefixes=['layers.'] "
                f"to match Cosmos3OmniTransformer's block container, got {prefixes!r}."
            )

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig) -> FlowMatchSDEDiscreteScheduler:
        """Build the shared ``[1.0 -> 0.0]`` FlowMatch SDE scheduler without loading Karras UniPC JSON."""
        scheduler = FlowMatchSDEDiscreteScheduler()
        cls.set_timesteps(scheduler, model_config, get_device_name())
        return scheduler

    @classmethod
    def set_timesteps(
        cls,
        scheduler: FlowMatchSDEDiscreteScheduler,
        model_config: DiffusionModelConfig,
        device: str,
    ) -> None:
        """Configure the Cosmos3 shifted flow grid matching the rollout adapter."""
        pipeline_config = model_config.pipeline
        task = resolve_cosmos3_task(
            _cfg_get(pipeline_config, "task", None),
            num_frames=int(_cfg_get(pipeline_config, "num_frames", 1) or 1),
        )
        flow_shift = resolve_cosmos3_flow_shift(pipeline_config, task=task)
        configure_cosmos3_scheduler(
            scheduler,
            int(_cfg_get(pipeline_config, "num_inference_steps")),
            flow_shift,
            device=device,
        )

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor | None,
        prompt_embeds_mask: torch.Tensor | None,
        negative_prompt_embeds: torch.Tensor | None,
        negative_prompt_embeds_mask: torch.Tensor | None,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Extract one rollout step's generated latents and padded positive/negative token IDs."""
        del module, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds, negative_prompt_embeds_mask
        required_fields = (
            "all_next_latents",
            "cond_input_ids",
            "cond_attention_mask",
            "uncond_input_ids",
            "uncond_attention_mask",
        )
        missing = [key for key in required_fields if key not in micro_batch]
        if missing:
            raise KeyError(f"Cosmos3 FlowGRPO micro-batch is missing required rollout fields: {missing}.")

        pipeline_config = model_config.pipeline
        has_reference = micro_batch.get("condition_image_latents", None) is not None
        task = resolve_cosmos3_task(
            _cfg_get(pipeline_config, "task", None),
            num_frames=int(_cfg_get(pipeline_config, "num_frames", 1) or 1),
            has_reference_image=has_reference,
        )
        guidance_scale = resolve_cosmos3_guidance_scale(pipeline_config, default=1.0)
        if isinstance(pipeline_config, Mapping):
            has_explicit_interval = "guidance_interval" in pipeline_config
            raw_guidance_interval = pipeline_config.get("guidance_interval")
        else:
            has_explicit_interval = hasattr(pipeline_config, "guidance_interval")
            raw_guidance_interval = getattr(pipeline_config, "guidance_interval", None)
        guidance_interval = resolve_cosmos3_guidance_interval(
            task,
            raw_guidance_interval,
            explicitly_set=has_explicit_interval,
        )
        fps = float(_cfg_get(pipeline_config, "frame_rate", 24.0) or 24.0)

        current_x_gen = latents[:, step]
        step_timesteps = timesteps[:, step]

        model_inputs: dict[str, Any] = {
            "x_gen": current_x_gen,
            "timestep": step_timesteps,
            "input_ids": micro_batch["cond_input_ids"],
            "attention_mask": micro_batch["cond_attention_mask"],
            "task": task,
            "fps": fps,
            "guidance_scale": guidance_scale,
            "guidance_interval": guidance_interval,
        }
        if guidance_scale <= 1.0:
            return model_inputs, None

        negative_model_inputs: dict[str, Any] = {
            "x_gen": current_x_gen,
            "timestep": step_timesteps,
            "input_ids": micro_batch["uncond_input_ids"],
            "attention_mask": micro_batch["uncond_attention_mask"],
            "task": task,
            "fps": fps,
            "guidance_scale": guidance_scale,
            "guidance_interval": guidance_interval,
        }
        return model_inputs, negative_model_inputs

    @classmethod
    def prepare_condition(
        cls,
        micro_batch: TensorDict,
        latents: torch.Tensor,
        step: int,
    ) -> dict[str, torch.Tensor | None]:
        """Read clean I2V first-frame latents when present."""
        del latents, step
        return {"condition_image_latents": micro_batch.get("condition_image_latents", None)}

    @classmethod
    def inject_condition(
        cls,
        model_inputs: dict[str, Any],
        negative_model_inputs: dict[str, Any] | None,
        condition: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Validate and attach clean I2V frame-0 latents to cond/uncond model inputs."""
        image_latents = condition.get("condition_image_latents") if condition else None
        task = model_inputs["task"]
        target = model_inputs["x_gen"]

        if task == "t2i":
            if image_latents is not None:
                raise ValueError("Cosmos3 T2I replay does not accept condition_image_latents.")
            return model_inputs, negative_model_inputs

        if not isinstance(image_latents, torch.Tensor):
            raise ValueError("Cosmos3 I2V replay requires `condition_image_latents` from rollout.")
        if image_latents.ndim != 5 or image_latents.shape[2] != 1:
            raise ValueError(
                "Cosmos3 condition_image_latents must have shape [B, C, 1, H_lat, W_lat], "
                f"got {tuple(image_latents.shape)}."
            )
        if (
            image_latents.shape[0] != target.shape[0]
            or image_latents.shape[1] != target.shape[1]
            or image_latents.shape[3:] != target.shape[3:]
        ):
            raise ValueError(
                "Cosmos3 condition_image_latents spatial/channel shape mismatch: "
                f"condition={tuple(image_latents.shape)}, x_gen={tuple(target.shape)}."
            )

        for branch in (model_inputs, negative_model_inputs):
            if branch is not None:
                branch["condition_image_latents"] = image_latents
        return model_inputs, negative_model_inputs

    @classmethod
    def _predict_single_sample(
        cls,
        module: ModelMixin,
        config: Any,
        *,
        sample_x_gen: torch.Tensor,
        sample_reference: torch.Tensor | None,
        timestep: torch.Tensor,
        cond_ids: torch.Tensor,
        uncond_ids: torch.Tensor | None,
        is_i2v: bool,
        fps: float,
        guidance_scale: float,
        guidance_interval: tuple[float, float] | None,
        model_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run one unbatched ``B=1`` guided forward and return generated-frame velocity in FP32."""
        if is_i2v:
            if sample_reference is None:
                raise ValueError("Cosmos3 I2V replay requires condition_image_latents.")
            full_latent = torch.cat(
                [
                    sample_reference.to(device=sample_x_gen.device, dtype=model_dtype),
                    sample_x_gen.to(dtype=model_dtype),
                ],
                dim=2,
            )
        else:
            full_latent = sample_x_gen.to(dtype=model_dtype)

        cond_kwargs = build_cosmos3_transformer_inputs(
            input_ids=cond_ids,
            vision_latent=full_latent,
            timestep=timestep,
            transformer_config=config,
            is_i2v=is_i2v,
            fps=fps,
        )
        cond_pred = _extract_vision_sample(module(**cond_kwargs)).float()

        if is_cosmos3_cfg_active(timestep, guidance_scale, guidance_interval):
            if uncond_ids is None:
                raise ValueError("Cosmos3 CFG replay requires negative token IDs.")
            uncond_kwargs = build_cosmos3_transformer_inputs(
                input_ids=uncond_ids,
                vision_latent=full_latent,
                timestep=timestep,
                transformer_config=config,
                is_i2v=is_i2v,
                fps=fps,
            )
            uncond_pred = _extract_vision_sample(module(**uncond_kwargs)).float()
            velocity = uncond_pred + float(guidance_scale) * (cond_pred - uncond_pred)
        else:
            velocity = cond_pred

        return velocity[:, :, 1:] if is_i2v else velocity

    @classmethod
    def forward_and_sample_previous_step(
        cls,
        module: ModelMixin,
        scheduler: FlowMatchSDEDiscreteScheduler,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, Any],
        negative_model_inputs: dict[str, Any] | None,
        scheduler_inputs: TensorDict | dict[str, torch.Tensor] | None,
        step: int,
    ):
        """Replay one selected Cosmos3 FlowMatch SDE transition per sample (unbatched ``B=1``)."""
        if scheduler_inputs is None or "all_next_latents" not in scheduler_inputs:
            raise ValueError("Cosmos3 FlowGRPO replay requires `all_next_latents` in scheduler_inputs.")

        config = _transformer_config(module)
        x_gen = model_inputs["x_gen"]
        timesteps = model_inputs["timestep"]
        is_i2v = model_inputs["task"] == "i2v"
        reference = model_inputs.get("condition_image_latents")
        guidance_scale = float(model_inputs["guidance_scale"])
        guidance_interval = model_inputs["guidance_interval"]
        fps = float(model_inputs["fps"])
        model_dtype = _module_compute_dtype(module, x_gen.dtype)

        policy_velocities: list[torch.Tensor] = []
        batch_size = int(x_gen.shape[0])
        for sample_index in range(batch_size):
            cond_ids = unpad_token_ids(
                model_inputs["input_ids"][sample_index],
                model_inputs["attention_mask"][sample_index],
            )
            uncond_ids = (
                unpad_token_ids(
                    negative_model_inputs["input_ids"][sample_index],
                    negative_model_inputs["attention_mask"][sample_index],
                )
                if negative_model_inputs is not None
                else None
            )
            sample_reference = (
                reference[sample_index : sample_index + 1] if (is_i2v and reference is not None) else None
            )
            policy_velocities.append(
                cls._predict_single_sample(
                    module,
                    config,
                    sample_x_gen=x_gen[sample_index : sample_index + 1],
                    sample_reference=sample_reference,
                    timestep=timesteps[sample_index],
                    cond_ids=cond_ids,
                    uncond_ids=uncond_ids,
                    is_i2v=is_i2v,
                    fps=fps,
                    guidance_scale=guidance_scale,
                    guidance_interval=guidance_interval,
                    model_dtype=model_dtype,
                )
            )

        batched_velocity = torch.cat(policy_velocities, dim=0)
        next_sample = scheduler_inputs["all_next_latents"][:, step].to(device=x_gen.device, dtype=torch.float32)

        if scheduler.sigmas.device != x_gen.device:
            scheduler.sigmas = scheduler.sigmas.to(x_gen.device)
            scheduler.timesteps = scheduler.timesteps.to(x_gen.device)

        _, log_prob, prev_sample_mean, std_dev_t, sqrt_dt = scheduler.sample_previous_step(
            sample=x_gen.float(),
            model_output=batched_velocity.float(),
            timestep=timesteps.to(device=x_gen.device, dtype=torch.float32),
            noise_level=model_config.algo.noise_level,
            prev_sample=next_sample,
            sde_type=model_config.algo.sde_type,
            return_logprobs=True,
            return_sqrt_dt=True,
        )
        return log_prob, prev_sample_mean, std_dev_t, sqrt_dt
