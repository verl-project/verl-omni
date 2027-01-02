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

"""Replay the two native MAGI-2 flow schedules in the existing OmniNFT actor."""

from pathlib import Path
from typing import Any

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from tensordict import TensorDict
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F
from verl.workers.config import FSDPEngineConfig

from verl_omni.models.magi2.checkpoint import load_magi2_actor_state
from verl_omni.models.magi2.config import Magi2Architecture, magi2_checkpoint_identity, magi2_lora_targets
from verl_omni.models.magi2.sequence import (
    AUDIO_CHANNELS,
    DENOISING_STEPS,
    TEXT_CHANNELS,
    VIDEO_CHANNELS,
    VIDEO_SHIFT,
    Magi2Geometry,
    flow_time_features,
    flow_times,
)
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan
from verl_omni.utils.misc.config import resolve_lora_config
from verl_omni.workers.config import DiffusionModelConfig


@DiffusionModelBase.register("Magi2VideoPipeline", algorithm="omni_nft")
class Magi2OmniNFT(DiffusionModelBase):
    """Train the 482B MAGI-2 actor on text-conditioned video and audio jointly."""

    @staticmethod
    def validate_engine_config(engine_config: FSDPEngineConfig) -> None:
        """Require the FSDP2 actor's phased placement and full local input sequence."""
        if engine_config.strategy != "fsdp2" or engine_config.ulysses_sequence_parallel_size != 1:
            raise ValueError("MAGI-2 OmniNFT requires FSDP2 with actor Ulysses sequence parallelism disabled")
        if engine_config.offload_policy or engine_config.forward_only:
            raise ValueError("MAGI-2 actor requires offload_policy=false and forward_only=false")
        if engine_config.reshard_after_forward is not True:
            raise ValueError("MAGI-2 actor requires reshard_after_forward=true")
        layers = engine_config.wrap_policy.get("transformer_layer_cls_to_wrap")
        if layers is not None and ({layers} if isinstance(layers, str) else set(layers)) != {"Magi2TransformerLayer"}:
            raise ValueError("MAGI-2 FSDP2 must wrap each Magi2TransformerLayer separately")

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        """Check the physical projection whitelist and supported adapter state before sharding."""
        settings = resolve_lora_config(model_config)
        if settings.rank <= 0 or settings.adapters != ("default", "old") or settings.adapter_path is not None:
            raise ValueError("MAGI-2 OmniNFT needs freshly constructed default and old LoRA adapters")
        if (
            settings.merge
            or model_config.lora_dtype not in ("fp32", "float32")
            or model_config.lora_init_weights != "gaussian"
        ):
            raise ValueError("MAGI-2 actor needs separate Gaussian-initialized FP32 LoRA adapters")
        targets = model_config.target_modules
        if isinstance(targets, str) or not targets or sorted(targets) != sorted(magi2_lora_targets()):
            raise ValueError("MAGI-2 target_modules must list exactly the 88 native LoRA projection paths")
        if model_config.target_parameters or model_config.exclude_modules:
            raise ValueError("MAGI-2 LoRA uses target_modules without target_parameters or exclude_modules")

    @classmethod
    def fsdp2_load_plan(cls, model_config: DiffusionModelConfig) -> FSDP2LoadPlan:
        """Build the flagship meta graph and fill its local shards from the base index."""
        if model_config.transformer_subfolder != "base":
            raise ValueError("MAGI-2 expects transformer_subfolder=base")
        cls.validate_lora_config(model_config)
        index = Path(model_config.local_path) / model_config.transformer_subfolder / "model.safetensors.index.json"
        rank = resolve_lora_config(model_config).rank

        def build(dtype: torch.dtype) -> nn.Module:
            from verl_omni.models.magi2.transformer import Magi2ForTraining

            if dtype != torch.bfloat16:
                raise ValueError("MAGI-2 BF16 checkpoint loading requires actor.fsdp_config.model_dtype=bfloat16")
            return Magi2ForTraining(Magi2Architecture())

        def load(module: nn.Module, mesh: DeviceMesh, seed: int) -> None:
            from verl_omni.models.magi2.transformer import Magi2ForTraining

            assert isinstance(module, Magi2ForTraining)
            load_magi2_actor_state(module, mesh, index, seed=seed, lora_rank=rank)
            identity = magi2_checkpoint_identity(index, required=False)
            if identity is not None:
                module.config.base_identity = identity

        return FSDP2LoadPlan(build, load)

    @classmethod
    def prepare_processor_files(cls, model_path: str) -> str:
        """Resolve the tokenizer and processor directory of the rollout text encoder."""
        text_encoder = Path(model_path) / "text_encoder"
        if not text_encoder.is_dir():
            raise FileNotFoundError(f"MAGI-2 text encoder files not found at {text_encoder}")
        return str(text_encoder)

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig) -> FlowMatchEulerDiscreteScheduler:
        """Create a video Euler schedule with the step ID scale shared by both streams."""
        pipeline = model_config.pipeline
        if pipeline.num_inference_steps != DENOISING_STEPS or pipeline.video_flow_shift != VIDEO_SHIFT:
            raise ValueError("MAGI-2 replay requires the native 16-step schedule with video shift 7")
        if pipeline.guidance_scale not in (None, 1.0) or pipeline.true_cfg_scale != 1.0:
            raise ValueError("MAGI-2 native replay requires CFG-free sampling")
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=DENOISING_STEPS, shift=VIDEO_SHIFT)
        cls.set_timesteps(scheduler, model_config, "cpu")
        return scheduler

    @classmethod
    def set_timesteps(
        cls, scheduler: FlowMatchEulerDiscreteScheduler, model_config: DiffusionModelConfig, device: str
    ) -> None:
        """Set the native 16 positive video times from the unshifted step IDs."""
        sigmas = [step / DENOISING_STEPS for step in range(DENOISING_STEPS, 0, -1)]
        scheduler.set_timesteps(sigmas=sigmas, device=device)

    @classmethod
    def prepare_training_inputs(
        cls, micro_batch: TensorDict, step: int, scheduler: FlowMatchEulerDiscreteScheduler
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Noise video and audio independently, preserving the original channel widths for the loss."""
        ids, _ = cls._flow_time(micro_batch, step, scheduler)
        if ids.dtype != torch.int64 or not ((ids > 0) & (ids <= DENOISING_STEPS)).all().item():
            raise ValueError("MAGI-2 train_timesteps must be int64 IDs from 1 to 16")
        video, audio = micro_batch["video_latents_clean"], micro_batch["audio_latents_clean"]
        if video.ndim != 3 or audio.ndim != 3 or video.shape[-1] != VIDEO_CHANNELS or audio.shape[-1] != AUDIO_CHANNELS:
            raise ValueError("MAGI-2 expects [B,V,48] video and [B,A,64] audio latents")
        t_video, t_audio = flow_times(ids)
        context = {
            media: cls._noise_latents(micro_batch, f"{media}_latents_clean", f"{media}_forward_noise", step, time)
            for media, time in (("video", t_video), ("audio", t_audio))
        }
        padded_video = F.pad(context["video"]["xt"], (0, AUDIO_CHANNELS - VIDEO_CHANNELS))
        return torch.cat((padded_video, context["audio"]["xt"]), dim=1), ids, context

    @classmethod
    def prepare_model_inputs(
        cls,
        module: nn.Module,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None,
        negative_prompt_embeds_mask: torch.Tensor | None,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict[str, Any], None]:
        """Pack the valid video, audio and text rows for one actor microbatch."""
        if latents.size(0) != 1 or prompt_embeds.size(0) != 1:
            raise ValueError("MAGI-2 currently requires one sample per actor microbatch")
        if prompt_embeds.shape[-1] != TEXT_CHANNELS or prompt_embeds_mask.shape != prompt_embeds.shape[:2]:
            raise ValueError("MAGI-2 requires aligned text embeddings and masks with 5120 features")
        pipe = model_config.pipeline
        geometry = Magi2Geometry.from_request(pipe.num_frames, pipe.height, pipe.width, pipe.frame_rate)
        video_rows, audio_rows = geometry.video_rows, geometry.audio_rows
        if (
            micro_batch["video_latents_clean"].size(1) != video_rows
            or micro_batch["audio_latents_clean"].size(1) != audio_rows
            or latents.size(1) != video_rows + audio_rows
        ):
            raise ValueError(
                f"MAGI-2 rollout latents do not match the requested bucket ({video_rows} video, {audio_rows} audio)"
            )
        text = prompt_embeds[0, prompt_embeds_mask[0].bool()]
        if not text.shape[0]:
            raise ValueError("MAGI-2 actor received no valid text feature rows")
        t_video, t_audio = flow_times(timesteps)
        times = torch.cat((t_video.expand(video_rows), t_audio.expand(audio_rows), t_video.new_zeros(text.shape[0])))
        modality = torch.cat(
            tuple(
                torch.full((count,), label, dtype=torch.long, device=latents.device)
                for label, count in enumerate((video_rows, audio_rows, text.size(0)))
            )
        )
        return {
            "x": F.pad(latents[0], (0, 0, 0, text.shape[0])),
            "text": text,
            "coords": geometry.coordinates(text.shape[0], latents.device),
            "modality": modality,
            "time_features": flow_time_features(times),
            "valid": times.numel(),
            "video_rows": video_rows,
            "audio_rows": audio_rows,
        }, None

    @classmethod
    def forward(
        cls,
        module: nn.Module,
        model_config: DiffusionModelConfig,
        model_inputs: dict,
        negative_model_inputs: dict | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return separate FP32 video and audio velocities as OmniNFT expects."""
        args = dict(model_inputs)
        video_rows, audio_rows = args.pop("video_rows"), args.pop("audio_rows")
        output = module(**args)
        return (
            output[None, :video_rows, :VIDEO_CHANNELS],
            output[None, video_rows : video_rows + audio_rows, :AUDIO_CHANNELS],
        )

    @staticmethod
    def prepare_model_outputs(predictions: dict, loss_context: dict) -> dict:
        """Name three velocity predictions and the noising context per modality."""
        outputs = {
            f"{media}_{name}": value for media, context in loss_context.items() for name, value in context.items()
        }
        for name, (video, audio) in predictions.items():
            outputs[f"video_{name}"], outputs[f"audio_{name}"] = video, audio
        return outputs

    @classmethod
    def forward_and_sample_previous_step(cls, *args: Any, **kwargs: Any) -> None:
        """Reject the reverse transition API for the OmniNFT actor."""
        raise NotImplementedError("MAGI-2 OmniNFT replays noised latents without reverse-transition log probabilities.")
