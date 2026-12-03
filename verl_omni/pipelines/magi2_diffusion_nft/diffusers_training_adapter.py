"""MAGI-2 Preview training adapter for DiffusionNFT."""

import json
from pathlib import Path
from typing import Iterator

import torch

from verl_omni.pipelines.magi2_diffusion_nft.common import (
    build_native_model_input,
    noise_video_audio,
    scheduler_sigma,
    validate_scheduler_pair,
)
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.utils.config import resolve_lora_config
from verl_omni.workers.config import DiffusionModelConfig

MAGI2_LORA_TARGET_PARAMETERS = (
    "linear_g.weight",
    "linear_qkv.weight",
    "linear_proj.weight",
    "up_gate_proj.weight",
    "down_proj.weight",
    "split_linear.weight",
    "merge_linear.weight",
    "shared_expert_fc1.weight",
    "shared_expert_fc2.weight",
    "modality_specific_shared_expert_fc1.weight",
    "modality_specific_shared_expert_fc2.weight",
)


def _iter_checkpoint_tensors(checkpoint_root: str | Path) -> Iterator[tuple[str, torch.Tensor]]:
    preview_dir = Path(checkpoint_root) / "preview"
    index_path = preview_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"MAGI-2 checkpoint index not found: {index_path}")

    with index_path.open(encoding="utf-8") as handle:
        weight_map = json.load(handle).get("weight_map")

    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or not all(
            isinstance(name, str) and isinstance(shard, str) and Path(shard).name == shard
            for name, shard in weight_map.items()
        )
    ):
        raise ValueError(f"Invalid MAGI-2 checkpoint weight map: {index_path}")

    from safetensors import safe_open

    seen = set()
    for shard in sorted(set(weight_map.values())):
        shard_path = preview_dir / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"MAGI-2 checkpoint shard not found: {shard_path}")

        with safe_open(str(shard_path), framework="pt", device="cpu") as archive:
            for name in archive.keys():
                if weight_map.get(name) != shard:
                    raise ValueError(f"MAGI-2 checkpoint index has an invalid shard mapping for {name!r}.")
                seen.add(name)
                yield name, archive.get_tensor(name)

    missing = set(weight_map) - seen
    if missing:
        raise ValueError(f"MAGI-2 checkpoint index references missing tensors: {sorted(missing)[:8]}")


@DiffusionModelBase.register("Magi2PreviewTransformer", algorithm="magi2_diffusion_nft")
class Magi2DiffusionNFTAdapter(DiffusionModelBase):
    @classmethod
    def use_meta_init_for_custom_module(cls) -> bool:
        return True

    @classmethod
    def preserve_module_dtype(cls) -> bool:
        return True

    @classmethod
    def uses_native_model_inputs(cls) -> bool:
        return True

    @classmethod
    def preserve_fsdp_parameter_dtypes(cls) -> bool:
        return True

    @classmethod
    def validate_engine_config(cls, engine_config) -> None:
        if engine_config.strategy != "fsdp2":
            raise NotImplementedError(f"MAGI-2 DiffusionNFT supports only FSDP2, got {engine_config.strategy!r}.")
        if int(getattr(engine_config, "ulysses_sequence_parallel_size", 1) or 1) != 1:
            raise NotImplementedError("MAGI-2 DiffusionNFT does not support Actor Ulysses sequence parallelism.")

        from verl.utils.torch_dtypes import PrecisionType

        if PrecisionType.to_dtype(getattr(engine_config, "model_dtype", "fp32")) != torch.bfloat16:
            raise ValueError("MAGI-2 requires engine model_dtype='bfloat16' to match its native configuration.")

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        if model_config.lora_rank <= 0:
            return

        settings = resolve_lora_config(model_config)
        model_config.fsdp_layer_prefixes = ["block.layers."]

        if settings.adapter_path is not None:
            raise NotImplementedError("MAGI-2 does not support loading pretrained LoRA adapters yet.")

        if settings.merge:
            raise NotImplementedError("MAGI-2 does not support merged LoRA export.")

        if not {"default", "old"}.issubset(settings.adapters):
            raise ValueError("MAGI-2 DiffusionNFT requires both default and old policy adapters.")

        if tuple(model_config.target_modules or ()):
            raise ValueError("MAGI-2 LoRA requires target_modules=[] when using target_parameters.")

        targets = tuple(model_config.target_parameters or ())
        if len(targets) != len(MAGI2_LORA_TARGET_PARAMETERS) or set(targets) != set(MAGI2_LORA_TARGET_PARAMETERS):
            raise ValueError("MAGI-2 LoRA target_parameters must exactly match MAGI2_LORA_TARGET_PARAMETERS.")

    @classmethod
    def build_lora_module(cls, module: torch.nn.Module, model_config: DiffusionModelConfig):
        from peft import LoraConfig, get_peft_model

        settings = resolve_lora_config(model_config)
        lora_config = LoraConfig(
            r=settings.rank,
            lora_alpha=settings.alpha,
            init_lora_weights=model_config.lora_init_weights,
            target_modules=[],
            target_parameters=list(MAGI2_LORA_TARGET_PARAMETERS),
            bias="none",
        )

        module = get_peft_model(module, lora_config, adapter_name="default")
        for adapter_name in settings.adapters:
            if adapter_name not in ("default", "reference"):
                module.add_adapter(adapter_name, lora_config)

        return module

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig):
        from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_GENERATION_CONFIG
        from vllm_omni.diffusion.models.magi2.sampler_magi2 import build_magi2_preview_schedulers

        return build_magi2_preview_schedulers(
            model_config.pipeline.num_inference_steps,
            device="cpu",
            shift=MAGI2_GENERATION_CONFIG.shift,
        )

    @classmethod
    def prepare_native_model_inputs(cls, module, model_config, micro_batch, step, loss_context):
        from vllm_omni.diffusion.models.magi2.preview_data_proxy import ModelInput

        del module, model_config
        return build_native_model_input(ModelInput, micro_batch, step, loss_context), None

    @staticmethod
    def forward(module, model_config, model_inputs, negative_model_inputs):
        from vllm_omni.diffusion.models.magi2.preview_data_proxy import Magi2DataProxy

        del model_config

        if negative_model_inputs is not None:
            raise ValueError("MAGI-2 DiffusionNFT training uses positive-only model inputs.")

        packed = Magi2DataProxy().process_input(model_inputs)
        output = module(*packed.model_args)
        return Magi2DataProxy.process_output(output, packed.output_layout)

    @classmethod
    def configure_gradient_checkpointing(cls, module, engine_config) -> None:
        raise NotImplementedError(
            "MAGI-2 does not implement gradient checkpointing. Set enable_gradient_checkpointing=False."
        )

    @classmethod
    def build_module(cls, model_config: DiffusionModelConfig, torch_dtype: torch.dtype):
        from vllm_omni.diffusion.models.magi2.configuration_magi2 import MAGI2_PREVIEW_CONFIG
        from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer

        module = Magi2PreviewTransformer(MAGI2_PREVIEW_CONFIG)

        if not next(module.parameters()).is_meta:
            module.load_weights(_iter_checkpoint_tensors(model_config.local_path))

        return module

    @classmethod
    def prepare_training_inputs(cls, micro_batch, step, scheduler):
        video_scheduler, audio_scheduler = scheduler
        validate_scheduler_pair(video_scheduler, audio_scheduler)

        timestep, _ = cls._flow_time(micro_batch, step, video_scheduler)

        if video_scheduler.config.num_train_timesteps != 1000:
            raise ValueError("MAGI-2 Preview requires num_train_timesteps=1000.")

        device = micro_batch["video_latents_clean"].device

        video_sigma = scheduler_sigma(video_scheduler, timestep, device)
        audio_sigma = scheduler_sigma(audio_scheduler, timestep, device)

        if torch.any(video_sigma <= 0) or torch.any(audio_sigma <= 0):
            raise ValueError("MAGI-2 training sigmas must be positive for the flow-matching loss.")

        video_noise = micro_batch.get("video_forward_noise")
        audio_noise = micro_batch.get("audio_forward_noise")

        if video_noise is None:
            video_noise = torch.randn_like(micro_batch["video_latents_clean"])
        elif video_noise.ndim == micro_batch["video_latents_clean"].ndim + 1:
            video_noise = video_noise[:, step]

        if audio_noise is None:
            audio_noise = torch.randn_like(micro_batch["audio_latents_clean"])
        elif audio_noise.ndim == micro_batch["audio_latents_clean"].ndim + 1:
            audio_noise = audio_noise[:, step]

        context = noise_video_audio(
            micro_batch["video_latents_clean"],
            micro_batch["audio_latents_clean"],
            video_noise,
            audio_noise,
            video_sigma,
            audio_sigma,
        )
        return None, timestep, context

    @staticmethod
    def prepare_model_outputs(predictions: dict, loss_context: dict) -> dict:
        outputs = {
            f"{modality}_{name}": value for modality, context in loss_context.items() for name, value in context.items()
        }
        for name, values in predictions.items():
            for modality, value in zip(("video", "audio"), values, strict=True):
                outputs[f"{modality}_{name}"] = value
        return outputs
