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
"""Convert Diffusers MiniMax-H3 checkpoints to the native fused layout."""

import inspect
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from ..architectures import NATIVE_TRANSFORMERS
from ..base_model_merger import ExportPlan
from ..diffusers_contract import (
    canonical_config_value,
    keeps_fp32,
    strip_veomni_metadata,
    transformer_class,
    weight_files_with_index,
)
from ..fsdp_checkpoint import read_weight, weight_shapes
from ..utils import read_json, weight_files

if TYPE_CHECKING:
    from verl_omni.model_merger.fsdp_model_merger import FSDPModelMerger

__all__ = [
    "check_native_pipeline",
    "conversion_plan",
    "iter_native_weights",
    "native_name",
    "plan_native_export",
    "source_schema",
]

_CONFIG_RENAMES = {
    "num_refiner_layers": "token_refiner_num_layers",
    "ffn_dim": "ffn_hidden_size",
    "in_channels": "latents_dim",
    "audio_in_channels": "audio_latents_dim",
    "freq_dim": "timestep_input_dim",
    "time_embed_hidden_dim": "time_embed_hidden_size",
    "rope_freq_dim": "rope_inv_freq_len",
}
_SHARED_CONFIG_FIELDS = (
    "hidden_size",
    "num_layers",
    "num_attention_heads",
    "attention_head_dim",
    "patch_size",
    "text_dim",
    "time_embed_dim",
    "norm_eps",
    "qk_norm_eps",
    "final_norm_eps",
)
_TOPLEVEL_RENAMES = (
    ("audio_proj_in", "audio_patch_proj"),
    ("audio_proj_out", "final_layer.audio_out"),
    ("proj_in", "video_patch_proj"),
    ("proj_out", "final_layer.video_out"),
    ("context_embedder", "condition_proj"),
    ("time_embedder.linear_1", "time_embedder.proj_in"),
    ("time_embedder.linear_2", "time_embedder.proj_out"),
    ("norm_out.linear", "final_layer.adaln_proj.linear"),
    ("norm_out.norm", "final_layer.norm"),
)


def native_name(name: str) -> str:
    """Map one unfused Diffusers H3 parameter name to its native equivalent."""
    name = name.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    name = name.replace("transformer_blocks.", "blocks.")
    name = name.replace(".attn.norm_q.", ".attn.q_norm.")
    name = name.replace(".attn.norm_k.", ".attn.k_norm.")
    name = name.replace(".attn.to_out.0.", ".attn.out_proj.")
    name = name.replace(".ff.net.2.", ".mlp.fc2.")
    for source, target in _TOPLEVEL_RENAMES:
        if name.startswith(source + "."):
            return target + name[len(source) :]
    return name


def source_schema(
    source_config_path: Path, native_root: Path
) -> tuple[
    dict[str, tuple[int, ...]],
    tuple[str, ...],
    dict,
    dict[str, Path],
    dict[str, tuple[int, ...]],
    bool,
]:
    """Validate equivalent Diffusers/native H3 configs and derive both tensor schemas."""
    cls = transformer_class("MiniMaxH3Pipeline")
    native_class = NATIVE_TRANSFORMERS["MiniMaxH3Pipeline"]
    raw_source_config = read_json(source_config_path)
    native_config = read_json(native_root / "config.json")
    if native_config.get("_class_name") != native_class:
        raise ValueError("MiniMax H3 requires a native MiniMaxH3DiTModel base")
    native_source = raw_source_config.get("_class_name") == native_class or (
        "_class_name" not in raw_source_config and raw_source_config.get("model_type") == native_class
    )
    if native_source:
        return _native_source_schema(raw_source_config, native_config, native_root)

    source_config = strip_veomni_metadata(raw_source_config, cls)
    if source_config.get("_class_name") != cls.__name__:
        raise ValueError("MiniMax H3 requires a Diffusers actor config or native MiniMaxH3DiTModel source")
    fields = set(inspect.signature(cls.__init__).parameters) - {"self"}
    if any(key not in fields and not key.startswith("_") for key in source_config):
        raise ValueError("Unrecognized MiniMax H3 actor config fields")
    with torch.device("meta"):
        module = cls.from_config(source_config)
    source_shapes = {key: tuple(value.shape) for key, value in module.state_dict().items()}
    keep_fp32 = tuple(getattr(module, "_keep_in_fp32_modules", None) or ())
    del module

    for name in _SHARED_CONFIG_FIELDS:
        if canonical_config_value(native_config.get(name)) != canonical_config_value(source_config.get(name)):
            raise ValueError(f"MiniMax H3 native/base config mismatch: {name}")
    for source_name, native_name in _CONFIG_RENAMES.items():
        if canonical_config_value(native_config.get(native_name)) != canonical_config_value(
            source_config.get(source_name)
        ):
            raise ValueError(f"MiniMax H3 native/base config mismatch: {native_name}")
    hidden_size = source_config.get("hidden_size")
    if native_config.get("adaln_out_features") != 18 * hidden_size:
        raise ValueError("MiniMax H3 native adaln_out_features mismatch")
    if native_config.get("final_adaln_out_features") != 2 * hidden_size:
        raise ValueError("MiniMax H3 native final_adaln_out_features mismatch")

    native_mapping = weight_files(native_root, "model.safetensors")
    native_shapes = weight_shapes(native_mapping)
    return source_shapes, keep_fp32, source_config, native_mapping, native_shapes, False


def _native_source_schema(
    raw_source_config: dict, native_config: dict, native_root: Path
) -> tuple[dict[str, tuple[int, ...]], tuple[str, ...], dict, Mapping[str, Path], dict[str, tuple[int, ...]], bool]:
    hidden_size = raw_source_config.get("hidden_size")
    if not isinstance(hidden_size, int):
        raise ValueError("MiniMax H3 native source config is missing hidden_size")
    for field in ("num_attention_heads", "attention_head_dim", "ffn_hidden_size", "rope_inv_freq_len"):
        if not isinstance(raw_source_config.get(field), int):
            raise ValueError(f"MiniMax H3 native source config is missing {field}")
    for name in (*_SHARED_CONFIG_FIELDS, *_CONFIG_RENAMES.values()):
        if name not in native_config:
            if name in ("norm_eps", "qk_norm_eps", "final_norm_eps") and raw_source_config.get(name) is not None:
                raise ValueError(f"MiniMax H3 native/base config is missing {name}")
            continue
        if canonical_config_value(native_config.get(name)) != canonical_config_value(raw_source_config.get(name)):
            raise ValueError(f"MiniMax H3 native/base config mismatch: {name}")
    if native_config.get("adaln_out_features") != 18 * hidden_size:
        raise ValueError("MiniMax H3 native adaln_out_features mismatch")
    if native_config.get("final_adaln_out_features") != 2 * hidden_size:
        raise ValueError("MiniMax H3 native final_adaln_out_features mismatch")
    native_mapping = weight_files(native_root, "model.safetensors")
    native_shapes = weight_shapes(native_mapping)
    if "rope.inv_freq" not in native_shapes:
        raise ValueError("MiniMax H3 native base is missing rope.inv_freq")
    if native_shapes["rope.inv_freq"] != (raw_source_config["rope_inv_freq_len"],):
        raise ValueError("MiniMax H3 native base rope.inv_freq shape does not match the actor config")
    rope_len = raw_source_config["rope_inv_freq_len"]
    rope_theta = float(raw_source_config.get("rope_theta", 10000.0))
    expected_rope = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_len, 2, dtype=torch.float32) / (2 * rope_len)))
    if not torch.equal(expected_rope, read_weight(native_mapping, "rope.inv_freq")):
        raise ValueError("MiniMax H3 base rope.inv_freq conflicts with the actor config")
    source_shapes = {key: shape for key, shape in native_shapes.items() if key != "rope.inv_freq"}
    iteration_config = {
        "num_attention_heads": raw_source_config.get("num_attention_heads"),
        "attention_head_dim": raw_source_config.get("attention_head_dim"),
        "ffn_dim": raw_source_config.get("ffn_hidden_size"),
        "rope_freq_dim": raw_source_config.get("rope_inv_freq_len"),
        "rope_theta": raw_source_config.get("rope_theta", 10000.0),
    }
    return source_shapes, (), iteration_config, native_mapping, native_shapes, True


def _fp32_weight_keys(mapping: Mapping[str, Path]) -> set[str]:
    keys = set()
    for path in set(mapping.values()):
        with safe_open(path, framework="pt", device="cpu") as archive:
            for key in archive.keys():
                if archive.get_slice(key).get_dtype() == "F32":
                    keys.add(key)
    return keys


def _h3_source_fp32_keys(
    source_shapes: Mapping[str, tuple[int, ...]],
    keep_fp32: tuple[str, ...],
    native_mapping: Mapping[str, Path],
    native_source: bool,
) -> set[str]:
    if native_source:
        return _fp32_weight_keys(native_mapping)
    return {
        target
        for target, (_, names) in conversion_plan(source_shapes).items()
        if any(keeps_fp32(name, keep_fp32) for name in names)
    }


def conversion_plan(source_shapes: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Plan the complete Diffusers-to-native H3 tensor conversion."""
    plan: dict[str, tuple[str, tuple[str, ...]]] = {}
    qkv: dict[str, dict[str, str]] = {}
    for name in source_shapes:
        if name.endswith((".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight")):
            block, projection = name.rsplit(".attn.to_", 1)
            target = f"{native_name(block)}.attn.qkv_proj.weight"
            qkv.setdefault(target, {})[projection[0]] = name
            continue
        if name.endswith(".ff.net.0.proj.weight"):
            target = native_name(name).replace(".ff.net.0.proj.", ".mlp.fc1.")
            kind = "geglu"
        else:
            target = native_name(name)
            kind = "identity"
        if target in plan:
            raise ValueError(f"Duplicate MiniMax H3 native target: {target}")
        plan[target] = (kind, (name,))
    for target, parts in qkv.items():
        if set(parts) != {"q", "k", "v"} or target in plan:
            raise ValueError(f"Incomplete MiniMax H3 QKV group: {target}")
        plan[target] = ("qkv", tuple(parts[name] for name in ("q", "k", "v")))
    return plan


def iter_native_weights(
    native_shapes: Mapping[str, tuple[int, ...]],
    source_shapes: Mapping[str, tuple[int, ...]],
    source_config: Mapping,
    native_mapping: Mapping[str, Path],
    tensor_for: Callable[[str], torch.Tensor],
    native_source: bool = False,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield native MiniMax H3 tensors from a Diffusers or VeOmni-native actor checkpoint."""
    if native_source:
        if set(source_shapes) != set(native_shapes) - {"rope.inv_freq"}:
            raise ValueError("MiniMax H3 native source schema does not match the native base")
        for target in sorted(native_shapes):
            if target == "rope.inv_freq":
                value = read_weight(native_mapping, target)
            else:
                value = tensor_for(target)
            value = value.contiguous()
            if tuple(value.shape) != native_shapes[target]:
                raise ValueError(f"MiniMax H3 native tensor shape mismatch: {target}")
            yield target, value
        return

    plan = conversion_plan(source_shapes)
    if set(plan) | {"rope.inv_freq"} != set(native_shapes):
        raise ValueError(
            "MiniMax H3 conversion does not cover the native schema: "
            f"missing={sorted(set(native_shapes) - set(plan) - {'rope.inv_freq'})[:8]}, "
            f"unexpected={sorted(set(plan) - set(native_shapes))[:8]}"
        )
    heads = int(source_config["num_attention_heads"])
    head_dim = int(source_config["attention_head_dim"])
    ff_half = int(source_config["ffn_dim"])
    rope_len = int(source_config["rope_freq_dim"])
    rope_theta = float(source_config.get("rope_theta", 10000.0))
    for target in sorted(native_shapes):
        if target == "rope.inv_freq":
            # Same expression as Diffusers: theta ** -x rounds differently in float32.
            value = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_len, 2, dtype=torch.float32) / (2 * rope_len)))
            if not torch.equal(value, read_weight(native_mapping, target)):
                raise ValueError("MiniMax H3 base rope.inv_freq conflicts with the actor config")
        else:
            kind, names = plan[target]
            values = [tensor_for(name) for name in names]
            if kind == "qkv":
                if any(value.shape[0] != heads * head_dim for value in values):
                    raise ValueError(f"MiniMax H3 QKV shape mismatch: {target}")
                value = torch.stack([tensor.reshape(heads, head_dim, -1) for tensor in values], dim=1).reshape(
                    heads * 3 * head_dim, -1
                )
            elif kind == "geglu":
                if values[0].shape[0] != 2 * ff_half:
                    raise ValueError(f"MiniMax H3 GEGLU shape mismatch: {target}")
                up, gate = values[0].split(ff_half, dim=0)
                value = torch.cat([gate, up], dim=0)
            else:
                value = values[0]
        value = value.contiguous()
        if tuple(value.shape) != native_shapes[target]:
            raise ValueError(f"MiniMax H3 native tensor shape mismatch: {target}")
        yield target, value


def plan_native_export(
    merger: "FSDPModelMerger",
    base: Path,
    model_root: Path,
    source_config_path: Path,
    lora_metadata: Mapping | None,
) -> ExportPlan:
    """Plan one native MiniMax H3 publication without opening rank files."""
    check_native_pipeline(base)
    source_shapes, keep_fp32, source_config, native_mapping, native_shapes, native_source = source_schema(
        source_config_path, model_root
    )
    if native_source:
        if set(source_shapes) != set(native_shapes) - {"rope.inv_freq"}:
            raise ValueError("MiniMax H3 native source schema does not match the native base")
    else:
        plan = conversion_plan(source_shapes)
        if set(plan) | {"rope.inv_freq"} != set(native_shapes):
            raise ValueError(
                "MiniMax H3 conversion does not cover the native schema: "
                f"missing={sorted(set(native_shapes) - set(plan) - {'rope.inv_freq'})[:8]}, "
                f"unexpected={sorted(set(plan) - set(native_shapes))[:8]}"
            )
    fp32_keys = frozenset(_h3_source_fp32_keys(source_shapes, keep_fp32, native_mapping, native_source))

    def weights():
        with merger.schema_tensors(source_shapes, lora_metadata) as (tensor_for, lora_plan):
            if lora_plan is not None and not lora_plan.sources:
                raise ValueError("LoRA-only checkpoints cannot be fused into a native MiniMax H3 pipeline")
            yield from iter_native_weights(
                native_shapes, source_shapes, source_config, native_mapping, tensor_for, native_source
            )

    return ExportPlan(
        artifact_type="minimax_h3_pipeline",
        weights_name="model.safetensors",
        trained_weight_files=weight_files_with_index(model_root, native_mapping),
        fp32_keys=fp32_keys,
        weights=weights(),
    )


def check_native_pipeline(base: Path) -> None:
    """Validate the fixed native MiniMax H3 package boundary without importing GPU runtime code."""
    index = read_json(base / "model_index.json")
    expected = {
        "transformer": "MiniMaxH3DiTModel",
        "text_encoder": "MiniMaxH3Qwen3VLHFEncoder",
        "video_vae": "MiniMaxH3VideoVAE",
        "audio_vae": "MiniMaxH3AudioVAE",
        "processor": "Qwen3VLProcessor",
    }
    for component, class_name in expected.items():
        value = index.get(component)
        if not isinstance(value, list) or len(value) != 2 or value[1] != class_name:
            raise ValueError(f"Invalid MiniMax H3 component declaration: {component}")
        root = base / component
        if root.is_symlink() or not root.is_dir() or not (root / "config.json").is_file():
            raise ValueError(f"Missing MiniMax H3 component: {component}")
        read_json(root / "config.json")
    tokenizer = index.get("tokenizer")
    if (
        not isinstance(tokenizer, list)
        or len(tokenizer) != 2
        or tokenizer[1]
        not in {
            "Qwen2Tokenizer",
            "Qwen2TokenizerFast",
        }
    ):
        raise ValueError("Invalid MiniMax H3 tokenizer declaration")
    if not (base / "tokenizer/tokenizer_config.json").is_file():
        raise ValueError("Missing MiniMax H3 tokenizer assets")
    if index.get("scheduler") not in (None, [None, None]):
        raise ValueError("MiniMax H3 native pipeline must not declare an external scheduler")
    if not isinstance(index.get("_minimax_h3"), dict):
        raise ValueError("Missing MiniMax H3 release metadata")
    weight_files(base / "transformer", "model.safetensors")
