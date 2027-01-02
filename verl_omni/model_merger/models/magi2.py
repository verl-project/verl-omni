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

"""Publish a native MAGI-2 teacher by fusing one Stage 1 LoRA adapter."""

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_checkpoint_identity, magi2_lora_targets

from ..base_model_merger import ExportPlan
from ..diffusers_contract import canonical_config_value, weight_files_with_index
from ..utils import fingerprint, read_json, weight_files

if TYPE_CHECKING:
    from ..fsdp_model_merger import FSDPModelMerger


PIPELINE = "Magi2VideoPipeline"
_INDEX = "model.safetensors.index.json"


def _architecture(config: dict) -> Magi2Architecture:
    try:
        moe = config["moe_config"]
        architecture = Magi2Architecture(
            layers=config["num_layers"],
            hidden=config["hidden_size"],
            head_dim=config["head_dim"],
            query_heads=config["num_heads_q"],
            kv_heads=config["num_heads_kv"],
            streams=config["mhc_config"]["num_stream"],
            video_channels=config["video_in_channels"],
            audio_channels=config["audio_in_channels"],
            text_channels=config["text_in_channels"],
            dense_intermediate=config["intermediate_size"],
            modality_layers=tuple(config["mm_layers"]),
            expert_layers=tuple(moe["moe_layers"]),
            experts=Magi2Experts(
                heads=moe["num_heads"],
                count=moe["num_experts"],
                top_k=moe["top_k"],
                scale=moe["route_scale"],
                width=moe["split_merge_intermediate_size"],
                intermediate=moe["expert_intermediate_size"],
                shared_intermediate=moe["shared_expert_intermediate_size"],
                modality_intermediate=moe["modality_specific_expert_intermediate_size"],
            ),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid native MAGI-2 config: {error}") from error
    if (
        config.get("use_multimodal_rope") is not True
        or architecture.layers != Magi2Architecture.layers
        or architecture.expert_layers != Magi2Architecture.expert_layers
        or architecture.modality_layers != Magi2Architecture.modality_layers
    ):
        raise ValueError("Expected the MAGI-2 40-layer Stage 1 layout")
    return architecture


def _check_components(root: Path, architecture: Magi2Architecture) -> None:
    for name in (
        "base/audio_latent_stats.safetensors",
        "text_encoder/chat_template.jinja",
        "text_encoder/config.json",
        "text_encoder/preprocessor_config.json",
        "text_encoder/tokenizer.json",
        "text_encoder/tokenizer_config.json",
        "text_encoder/video_preprocessor_config.json",
        "turbo_vae/config.json",
        "turbo_vae/model.safetensors",
        "vae/Wan2.2_VAE.pth",
        "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ):
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing MAGI-2 pipeline asset: {name}")
    for component in ("text_encoder", "turbo_vae"):
        read_json(root / component / "config.json")
        weight_files(root / component, "model.safetensors")
    read_json(root / "text_encoder/preprocessor_config.json")
    read_json(root / "text_encoder/tokenizer_config.json")
    read_json(root / "text_encoder/video_preprocessor_config.json")
    with safe_open(root / "base/audio_latent_stats.safetensors", framework="pt", device="cpu") as stats:
        for name in ("mean", "std"):
            if name not in stats.keys() or math.prod(stats.get_slice(name).get_shape()) != architecture.audio_channels:
                raise ValueError(f"Invalid MAGI-2 audio latent statistics: {name}")
            tensor = stats.get_tensor(name)
            if not torch.isfinite(tensor).all() or (name == "std" and not (tensor > 0).all()):
                raise ValueError(f"Invalid MAGI-2 audio latent statistics: {name}")


def _native_weights(root: Path, architecture: Magi2Architecture) -> tuple[dict[str, Path], dict[str, tuple[int, ...]]]:
    """Check indexed names, dtypes and shapes on meta before reading tensor data."""
    from verl_omni.models.magi2.transformer import Magi2ForTraining

    mapping = weight_files(root, "model.safetensors", require_index=True, sidecars=("audio_latent_stats.safetensors",))
    with torch.device("meta"):
        expected = Magi2ForTraining(architecture).state_dict()
    if mapping.keys() != expected.keys():
        raise ValueError("MAGI-2 index does not cover the complete native transformer")
    metadata = read_json(root / _INDEX).get("metadata", {})
    if not isinstance(metadata, dict) or (
        "total_size" in metadata and metadata["total_size"] != sum(tensor.nbytes for tensor in expected.values())
    ):
        raise ValueError("Incorrect MAGI-2 index metadata or total_size")
    for shard in sorted(set(mapping.values())):
        with safe_open(shard, framework="pt", device="cpu") as archive:
            for name in archive.keys():
                spec = archive.get_slice(name)
                target = expected[name]
                dtype = {torch.float32: "F32", torch.bfloat16: "BF16"}[target.dtype]
                if tuple(spec.get_shape()) != tuple(target.shape) or spec.get_dtype() != dtype:
                    raise ValueError(f"Unexpected MAGI-2 shape or dtype for {name}")
    targets = {f"{module}.weight" for module in magi2_lora_targets()}
    return mapping, {name: tuple(expected[name].shape) for name in targets}


def plan_native_export(
    merger: "FSDPModelMerger",
    base: Path,
    model_root: Path,
    source_config_path: Path,
    lora_metadata: Mapping | None,
) -> ExportPlan:
    """Reconstruct LoRA factors from FSDP ranks and stream the frozen tensors in shard order."""
    if lora_metadata is None or merger.config.dtype != "preserve":
        raise ValueError("MAGI-2 requires --fuse-lora and --dtype preserve")
    pipeline = merger.config.output_format == "pipeline"
    actor = read_json(source_config_path)
    identity = magi2_checkpoint_identity(model_root / _INDEX)
    if actor.get("base_identity") != identity:
        raise ValueError("MAGI-2 base revision or index digest does not match the training checkpoint")
    architecture = _architecture(read_json(model_root / "config.json"))
    if canonical_config_value(actor.get("arch_config")) != canonical_config_value(asdict(architecture)):
        raise ValueError("MAGI-2 actor architecture differs from the native base")
    if pipeline:
        _check_components(base, architecture)
    mapping, shapes = _native_weights(model_root, architecture)

    def weights() -> Iterator[tuple[str, torch.Tensor]]:
        with merger.schema_tensors(shapes, lora_metadata, mapping) as (tensor_for, plan):
            if plan is None or plan.sources or plan.updates.keys() != shapes.keys():
                raise ValueError("Expected a LoRA-only checkpoint with all 88 MAGI-2 projection pairs")
            plan.record["base_identity"] = identity
            # Expert banks can be 16 GiB each. Keep them file-backed without ever casting them.
            for shard in sorted(set(mapping.values())):
                with safe_open(shard, framework="pt", device="cpu") as archive:
                    for name in archive.keys():
                        yield name, tensor_for(name) if name in shapes else archive.get_tensor(name)

    trained_files = weight_files_with_index(model_root, mapping)
    revision_file = model_root / "revision.txt"
    if revision_file.is_file():
        trained_files.add(revision_file)
    return ExportPlan(
        artifact_type="magi2_pipeline" if pipeline else "magi2_transformer",
        weights_name="model.safetensors",
        trained_weight_files=trained_files,
        fp32_keys=frozenset(),
        weights=weights(),
        require_index=True,
    )


def validate_native_export(root: Path, manifest: dict) -> dict[str, Path]:
    """Check the native layout and fusion record without access to the original checkpoint."""
    pipeline = manifest["artifact_type"] == "magi2_pipeline"
    directory = "base" if pipeline else "."
    if (
        manifest.get("architecture") != PIPELINE
        or manifest.get("trained_components") != ["base"]
        or manifest.get("tensor_directory") != directory
        or manifest.get("dtype") != "preserve"
    ):
        raise ValueError("Invalid MAGI-2 artifact layout")
    fusion = manifest.get("lora_fusion")
    if (
        not isinstance(fusion, dict)
        or not isinstance(fusion.get("adapter_name"), str)
        or not fusion["adapter_name"]
        or fusion.get("base_weights") != "base_model"
        or fusion.get("fused_modules") != sorted(magi2_lora_targets())
    ):
        raise ValueError("Incomplete MAGI-2 LoRA fusion record")
    identity = fusion.get("base_identity")
    base_files = manifest.get("base_files", {})
    source_files = manifest.get("source_files", {})
    actor_config = manifest.get("source_model_config", {})
    if (
        not isinstance(base_files, dict)
        or fingerprint(base_files) != manifest.get("base_fingerprint")
        or not isinstance(source_files, dict)
        or not isinstance(actor_config, dict)
        or fingerprint(source_files | {"huggingface/config.json": actor_config.get("sha256")})
        != manifest.get("source_fingerprint")
    ):
        raise ValueError("MAGI-2 source or base fingerprint mismatch")
    index_digest = base_files.get(f"base/{_INDEX}" if pipeline else _INDEX)
    if (
        not isinstance(identity, dict)
        or not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("revision")))
        or not index_digest
        or identity.get("index_sha256") != index_digest
    ):
        raise ValueError("MAGI-2 base identity conflicts with the manifest")
    model_root = root / directory
    architecture = _architecture(read_json(model_root / "config.json"))
    if pipeline:
        _check_components(root, architecture)
    mapping, _ = _native_weights(model_root, architecture)
    return mapping
