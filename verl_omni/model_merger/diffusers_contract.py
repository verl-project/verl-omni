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
"""Validate a Diffusers base model against its pipeline and transformer classes."""

import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .architectures import _PIPELINES, _TRANSFORMERS, NATIVE_TRANSFORMERS
from .utils import read_json, weight_files

__all__ = [
    "canonical_config_value",
    "check_pipeline",
    "keeps_fp32",
    "pipeline_class",
    "portable_config",
    "resolve_architecture",
    "strip_veomni_metadata",
    "transformer_class",
    "transformer_schema",
    "weight_files_with_index",
]

_BOOGU_MODULE_ALIASES = {
    "transformer_boogu": "boogu.models.transformers.transformer_boogu",
    "scheduling_flow_match_euler_discrete_time_shifting": (
        "boogu.schedulers.scheduling_flow_match_euler_discrete_time_shifting"
    ),
}


def transformer_class(architecture: str) -> type:
    """Return the Diffusers transformer class of one supported architecture."""
    if architecture not in _TRANSFORMERS:
        raise ValueError(f"Unsupported publishing architecture: {architecture}")
    module = "boogu.models.transformers.transformer_boogu" if architecture == "BooguImagePipeline" else "diffusers"
    from importlib import import_module

    return getattr(import_module(module), _TRANSFORMERS[architecture])


def pipeline_class(architecture: str) -> type:
    """Return the Diffusers pipeline class of one supported architecture."""
    if architecture == "BooguImagePipeline":
        from boogu.pipelines.boogu.pipeline_boogu import BooguImagePipeline

        return BooguImagePipeline
    import diffusers

    return getattr(diffusers, architecture)


def keeps_fp32(name: str, keep_fp32: tuple[str, ...]) -> bool:
    """Report whether one tensor keeps FP32 when an output cast is requested."""
    return any(part in name.split(".") for part in keep_fp32)


def weight_files_with_index(model_root: Path, weights: Mapping[str, Path]) -> set[Path]:
    """Return the base weight files plus the shard index files that reference them."""
    files = set(weights.values())
    for suffix in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
        if (model_root / suffix).is_file():
            files.add(model_root / suffix)
    return files


def resolve_architecture(index: dict | None, config: dict) -> str:
    """Infer the architecture from the base artifact without a user-selected model name."""
    if index is not None:
        architecture = index.get("_class_name")
    else:
        model_class = config.get("_class_name")
        # Qwen Image and Qwen Image Edit share one standalone transformer class;
        # the component artifact does not need to guess which parent pipeline it came from.
        architecture = next((key for key, value in _TRANSFORMERS.items() if value == model_class), None)
    if architecture not in _TRANSFORMERS:
        raise ValueError(f"Unsupported publishing architecture: {architecture}")
    expected = (
        NATIVE_TRANSFORMERS[architecture]
        if index is not None and architecture in NATIVE_TRANSFORMERS
        else _TRANSFORMERS[architecture]
    )
    if config.get("_class_name") != expected:
        raise ValueError(f"Expected {expected} for {architecture}, got {config.get('_class_name')}")
    return architecture


def canonical_config_value(value: Any) -> Any:
    """Normalize JSON-equivalent containers before comparing model behavior."""
    if isinstance(value, Mapping):
        return tuple(sorted((key, canonical_config_value(item)) for key, item in value.items()))
    if isinstance(value, list | tuple):
        return tuple(canonical_config_value(item) for item in value)
    return value


def portable_config(config: dict) -> dict:
    """Remove only location metadata; never rewrite behavior-affecting values."""
    result = {}
    for key, value in config.items():
        if key in {"_name_or_path", "name_or_path"}:
            continue
        result[key] = portable_config(value) if isinstance(value, dict) else value
    return result


_VEOMNI_CONFIG_METADATA_KEYS = frozenset(
    {"model_type", "transformers_version", "ops_implementation", "encoder_data_balance", "tie_word_embeddings"}
)


def strip_veomni_metadata(config: dict, cls: type) -> dict:
    """Drop VeOmni/Transformers serialization metadata when it mirrors a Diffusers config."""
    if config.get("_class_name") == cls.__name__ and config.get("model_type") == cls.__name__:
        return {key: value for key, value in config.items() if key not in _VEOMNI_CONFIG_METADATA_KEYS}
    return config


def transformer_schema(
    base: Path, source_config_path: Path, architecture: str
) -> tuple[dict[str, tuple[int, ...]], tuple[str, ...]]:
    """Derive the base transformer schema and validate the actor config against it."""
    cls = transformer_class(architecture)
    base_config = strip_veomni_metadata(read_json(base / "config.json"), cls)
    source_config = strip_veomni_metadata(read_json(source_config_path), cls)
    fields = set(inspect.signature(cls.__init__).parameters) - {"self"}
    for config in (base_config, source_config):
        if config.get("_class_name") != cls.__name__:
            raise ValueError(f"Expected {cls.__name__} config")
        if any(key not in fields and not key.startswith("_") for key in config):
            raise ValueError("Unrecognized transformer config fields")
    with torch.device("meta"):
        base_module = cls.from_config(base_config)
        source_module = cls.from_config(source_config)
    if any(
        canonical_config_value(base_module.config[key]) != canonical_config_value(source_module.config[key])
        for key in fields
    ):
        raise ValueError("Checkpoint/base transformer configuration mismatch")
    shapes = {key: tuple(value.shape) for key, value in base_module.state_dict().items()}
    keep_fp32 = tuple(getattr(base_module, "_keep_in_fp32_modules", None) or ())
    del base_module, source_module
    mapping = weight_files(base)
    if set(mapping) != set(shapes):
        raise ValueError("Base transformer weights do not match its config schema")
    for path in set(mapping.values()):
        with safe_open(path, framework="pt", device="cpu") as archive:
            for key in archive.keys():
                if tuple(archive.get_slice(key).get_shape()) != shapes[key]:
                    raise ValueError(f"Base tensor shape mismatch: {key}")
    return shapes, keep_fp32


def _pipeline_option_is_valid(value: object, expected: tuple) -> bool | None:
    """Validate JSON constructor options, returning None for component parameters."""
    if all(kind in (bool, int, float, str, type(None)) for kind in expected):
        return type(value) in expected
    if list[float] in expected and all(kind in (list[float], type(None)) for kind in expected):
        if value is None:
            return type(None) in expected
        return isinstance(value, list) and all(type(item) in (int, float) and math.isfinite(item) for item in value)
    return None


def _component_class(architecture: str, library: str, name: str, key: str) -> type:
    import diffusers
    import transformers

    modules = {"diffusers": diffusers, "transformers": transformers, "ltx2": diffusers.pipelines.ltx2}
    module = modules.get(library)
    if module is None and architecture == "BooguImagePipeline":
        from importlib import import_module

        module_name = _BOOGU_MODULE_ALIASES.get(library, library if library.startswith("boogu.") else None)
        if module_name is not None:
            module = import_module(module_name)
    if module is None or not isinstance(actual := getattr(module, name, None), type):
        raise ValueError(f"Unsupported component class: {key}")
    return actual


def _audit_component_assets(base: Path, key: str, actual: type, name: str) -> None:
    from diffusers import ModelMixin, SchedulerMixin
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

    root = base / key
    if issubclass(actual, ModelMixin | PreTrainedModel):
        model_config = read_json(root / "config.json")
        if model_config.get("quantization_config") or model_config.get("auto_map"):
            raise ValueError("Quantized/custom-code components are unsupported")
        weight_files(root, "model.safetensors" if issubclass(actual, PreTrainedModel) else None)
    elif issubclass(actual, SchedulerMixin):
        if read_json(root / "scheduler_config.json").get("_class_name") != name:
            raise ValueError("Scheduler config conflicts with pipeline index")
    elif issubclass(actual, PreTrainedTokenizerBase):
        read_json(root / "tokenizer_config.json")
        if not any(
            (root / asset).is_file() for asset in ("tokenizer.json", "spiece.model", "tokenizer.model")
        ) and not all((root / asset).is_file() for asset in ("vocab.json", "merges.txt")):
            raise ValueError("Missing tokenizer vocabulary assets")
    else:
        # Processor / image processor assets are copied unchanged, never reconstructed.
        assets = [root / name for name in ("config.json", "processor_config.json", "preprocessor_config.json")]
        if not any(path.is_file() for path in assets):
            raise ValueError(f"Missing processor config: {key}")
        for path in assets:
            if path.is_file():
                read_json(path)


def check_pipeline(base: Path, architecture: str, component: str) -> None:
    """Validate the base pipeline package and the component selected for training."""
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    if architecture not in _PIPELINES or architecture in NATIVE_TRANSFORMERS:
        raise ValueError(f"Unsupported standard Diffusers pipeline: {architecture}")
    config = read_json(base / "model_index.json")
    cls = pipeline_class(architecture)
    signature = inspect.signature(cls.__init__).parameters
    types = cls._get_signature_types()
    optional = cls._optional_components
    if config.get("_module") or any(not key.startswith("_") and key not in signature for key in config):
        raise ValueError("Unknown pipeline components or custom pipeline module")
    for key, parameter in signature.items():
        if key == "self":
            continue
        if key not in config:
            if parameter.default is inspect.Parameter.empty:
                raise ValueError(f"Missing pipeline component: {key}")
            continue
        value = config[key]
        expected = types[key]
        # Pipeline options (e.g. Wan boundary_ratio) are not component descriptors.
        if (valid_option := _pipeline_option_is_valid(value, expected)) is not None:
            if not valid_option:
                raise ValueError(f"Invalid pipeline option: {key}")
            continue
        if value == [None, None] and key in optional and key != component:
            continue
        if not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, str) for v in value):
            raise ValueError(f"Invalid pipeline component: {key}")
        library, name = value
        actual = _component_class(architecture, library, name, key)
        tokenizer_match = issubclass(actual, PreTrainedTokenizerBase) and (
            AutoTokenizer in expected
            or any(name.removesuffix("Fast") == kind.__name__.removesuffix("Fast") for kind in expected)
        )
        boogu_mllm_match = (
            architecture == "BooguImagePipeline"
            and key == "mllm"
            and name in {"Qwen3VLModel", "Qwen3VLForConditionalGeneration"}
        )
        if not issubclass(actual, expected) and not tokenizer_match and not boogu_mllm_match:
            raise ValueError(f"Component class conflicts with pipeline: {key}")
        _audit_component_assets(base, key, actual, name)
    if config.get(component) in (None, [None, None]):
        raise ValueError(f"Selected trained component is absent: {component}")
    if architecture == "WanPipeline" and config.get("transformer_2") not in (None, [None, None]):
        ratio = config.get("boundary_ratio")
        if not isinstance(ratio, float | int) or isinstance(ratio, bool) or not 0 < ratio < 1:
            raise ValueError("Dual-transformer Wan requires a boundary_ratio in (0, 1)")
