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
"""Structural local checkpoint inspection and task/media capability guards for Cosmos3."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "COSMOS3_ARCHITECTURES",
    "COSMOS3_EDGE_BACKBONE_TYPE",
    "COSMOS3_QWEN3_BACKBONE_TYPE",
    "COSMOS3_SUPPORTED_TASKS",
    "Cosmos3CheckpointCapabilities",
    "inspect_cosmos3_checkpoint",
    "resolve_cosmos3_task",
    "resolve_cosmos3_tokenizer_dir",
    "validate_cosmos3_task_and_media",
]

COSMOS3_ARCHITECTURES: tuple[str, ...] = (
    "Cosmos3OmniPipeline",
    "Cosmos3OmniDiffusersPipeline",
)
COSMOS3_EDGE_BACKBONE_TYPE = "cosmos3_edge_nemotron_dense"
COSMOS3_QWEN3_BACKBONE_TYPE = "qwen3_vl_text"
COSMOS3_SUPPORTED_TASKS: frozenset[str] = frozenset({"t2i", "i2v"})

_DISTILLED_SCHEDULER_CLASS = "FlowMatchEulerDiscreteScheduler"
_QUANTIZATION_KEYS = ("quantization_config", "quant_method")


@dataclass(frozen=True)
class Cosmos3CheckpointCapabilities:
    """Resolved capabilities for a local BF16 non-distilled Cosmos3 checkpoint."""

    variant: str
    pipeline_class: str
    backbone_type: str
    hidden_act: str
    num_hidden_layers: int
    hidden_size: int
    base_fps: float
    supported_tasks: frozenset[str]
    is_tiny_random: bool
    default_use_system_prompt: bool
    default_use_resolution_template: bool
    action_gen: bool = False
    sound_gen: bool = False


def _read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Cosmos3 {description} not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Cosmos3 {description} must be a JSON object, got {type(data).__name__}: {path}")
    return data


def _has_quantization_marker(transformer_config: dict[str, Any]) -> bool:
    for key in _QUANTIZATION_KEYS:
        if transformer_config.get(key):
            return True
    dtype_hint = str(transformer_config.get("dtype") or transformer_config.get("torch_dtype") or "").lower()
    return "fp8" in dtype_hint or "float8" in dtype_hint


def _is_distilled_scheduler(scheduler_config: dict[str, Any]) -> bool:
    if scheduler_config.get("_class_name") == _DISTILLED_SCHEDULER_CLASS:
        return True
    return bool(scheduler_config.get("fixed_step_sampler_config"))


def inspect_cosmos3_checkpoint(model_path: str | Path) -> Cosmos3CheckpointCapabilities:
    """Inspect local Cosmos3 metadata files and fail fast on unsupported variants.

    Validates ``model_index.json``, ``transformer/config.json``, and
    ``scheduler/scheduler_config.json`` without loading model weights. Rejects
    quantized FP8 checkpoints, distilled 4Step checkpoints, and unknown backbones,
    while allowing synthetic tiny-random checkpoints for CI.

    Args:
        model_path: Local directory containing a Diffusers-layout Cosmos3 checkpoint.

    Returns:
        Structured capability descriptor for the checkpoint.

    Raises:
        FileNotFoundError: Required local metadata JSON files are missing.
        ValueError: The checkpoint is FP8, distilled 4Step, or uses an unsupported
            architecture/backbone configuration.
    """
    root = Path(model_path).expanduser()
    model_index = _read_json(root / "model_index.json", "model_index.json")
    transformer_cfg = _read_json(root / "transformer" / "config.json", "transformer/config.json")
    scheduler_cfg = _read_json(root / "scheduler" / "scheduler_config.json", "scheduler/scheduler_config.json")

    pipeline_class = str(model_index.get("_class_name") or "")
    if pipeline_class not in COSMOS3_ARCHITECTURES:
        raise ValueError(
            f"Unsupported Cosmos3 pipeline class {pipeline_class!r} in {root / 'model_index.json'}; "
            f"expected one of {COSMOS3_ARCHITECTURES}."
        )

    if _has_quantization_marker(transformer_cfg):
        raise ValueError(
            "Quantized / FP8 Cosmos3 checkpoints are not supported by Cosmos3 FlowGRPO "
            f"(found quantization metadata in {root / 'transformer' / 'config.json'}). "
            "Use a BF16 non-distilled Cosmos3 checkpoint."
        )

    if _is_distilled_scheduler(scheduler_cfg):
        raise ValueError(
            "Distilled 4Step Cosmos3 checkpoints (FlowMatchEulerDiscreteScheduler / "
            "fixed_step_sampler_config) are not supported by Cosmos3 FlowGRPO. "
            "Use a non-distilled BF16 Cosmos3 checkpoint."
        )

    raw_backbone = transformer_cfg.get("backbone_type")
    default_act = "relu2" if raw_backbone == COSMOS3_EDGE_BACKBONE_TYPE else "silu"
    hidden_act = str(transformer_cfg.get("hidden_act") or default_act)
    if raw_backbone not in (None, COSMOS3_EDGE_BACKBONE_TYPE, COSMOS3_QWEN3_BACKBONE_TYPE):
        raise ValueError(
            f"Unsupported Cosmos3 transformer backbone_type={raw_backbone!r}; "
            f"expected None, {COSMOS3_EDGE_BACKBONE_TYPE!r}, or {COSMOS3_QWEN3_BACKBONE_TYPE!r}."
        )
    if hidden_act not in ("silu", "relu2"):
        raise ValueError(f"Unsupported Cosmos3 transformer hidden_act={hidden_act!r}; expected 'silu' or 'relu2'.")

    is_edge = raw_backbone == COSMOS3_EDGE_BACKBONE_TYPE or hidden_act == "relu2"
    backbone_type = COSMOS3_EDGE_BACKBONE_TYPE if is_edge else COSMOS3_QWEN3_BACKBONE_TYPE
    num_hidden_layers = int(transformer_cfg.get("num_hidden_layers", 36))
    hidden_size = int(transformer_cfg.get("hidden_size", 4096))
    if num_hidden_layers <= 0 or hidden_size <= 0:
        raise ValueError(
            f"Cosmos3 transformer num_hidden_layers ({num_hidden_layers}) and hidden_size ({hidden_size}) "
            f"must be positive in {root / 'transformer' / 'config.json'}."
        )
    base_fps = float(transformer_cfg.get("base_fps", 24.0))
    if not math.isfinite(base_fps) or base_fps <= 0:
        raise ValueError(
            f"Cosmos3 transformer base_fps must be finite and positive, got {base_fps!r} "
            f"in {root / 'transformer' / 'config.json'}."
        )
    action_gen = bool(transformer_cfg.get("action_gen", False))
    sound_gen = bool(transformer_cfg.get("sound_gen", False))
    is_tiny_random = num_hidden_layers < 28 or hidden_size < 2048

    default_use_system_prompt = bool(model_index.get("default_use_system_prompt", not is_edge))
    default_use_resolution_template = True

    if is_tiny_random:
        variant = "tiny_edge" if is_edge else "tiny_qwen3"
        supported_tasks = COSMOS3_SUPPORTED_TASKS
    elif is_edge:
        variant = "edge"
        supported_tasks = COSMOS3_SUPPORTED_TASKS
    elif num_hidden_layers == 36 and hidden_size == 4096:
        variant = "nano"
        supported_tasks = COSMOS3_SUPPORTED_TASKS
    elif num_hidden_layers == 64 and hidden_size == 5120:
        if not action_gen and sound_gen:
            variant = "super_t2i"
            supported_tasks = frozenset({"t2i"})
            default_use_resolution_template = False
        elif not action_gen and not sound_gen:
            variant = "super_i2v"
            supported_tasks = frozenset({"i2v"})
            default_use_resolution_template = False
        else:
            variant = "super"
            supported_tasks = COSMOS3_SUPPORTED_TASKS
    else:
        variant = "custom_qwen3"
        supported_tasks = COSMOS3_SUPPORTED_TASKS

    return Cosmos3CheckpointCapabilities(
        variant=variant,
        pipeline_class=pipeline_class,
        backbone_type=backbone_type,
        hidden_act=hidden_act,
        num_hidden_layers=num_hidden_layers,
        hidden_size=hidden_size,
        base_fps=base_fps,
        supported_tasks=supported_tasks,
        is_tiny_random=is_tiny_random,
        default_use_system_prompt=default_use_system_prompt,
        default_use_resolution_template=default_use_resolution_template,
        action_gen=action_gen,
        sound_gen=sound_gen,
    )


def resolve_cosmos3_tokenizer_dir(model_path: str | Path) -> Path:
    """Resolve and validate ``<model_path>/text_tokenizer`` and its chat template.

    Args:
        model_path: Local Cosmos3 checkpoint directory.

    Returns:
        Validated path to ``<model_path>/text_tokenizer``.

    Raises:
        FileNotFoundError: ``text_tokenizer/`` is missing.
        ValueError: ``chat_template.jinja`` is present but blank, or
            ``text_tokenizer/`` has neither ``chat_template.jinja`` nor a
            non-empty ``chat_template`` entry in ``tokenizer_config.json``.
    """
    tokenizer_dir = Path(model_path).expanduser() / "text_tokenizer"
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(
            f"Cosmos3 requires a text_tokenizer/ subfolder, not found at {tokenizer_dir}. "
            "Set actor_rollout_ref.model.tokenizer_path=<checkpoint>/text_tokenizer."
        )

    jinja_file = tokenizer_dir / "chat_template.jinja"
    if jinja_file.is_file():
        if not jinja_file.read_text(encoding="utf-8").strip():
            raise ValueError(
                f"Cosmos3 chat template file {jinja_file} is blank. Remove it or provide a non-empty template."
            )
        return tokenizer_dir

    has_config_template = False
    config_file = tokenizer_dir / "tokenizer_config.json"
    if config_file.is_file():
        with config_file.open(encoding="utf-8") as handle:
            tokenizer_cfg = json.load(handle)
        if isinstance(tokenizer_cfg, dict):
            raw_template = tokenizer_cfg.get("chat_template")
            if isinstance(raw_template, str) and bool(raw_template.strip()):
                has_config_template = True

    if not has_config_template:
        raise ValueError(
            f"Cosmos3 tokenizer directory {tokenizer_dir} is missing a chat template "
            "(expected chat_template.jinja or tokenizer_config.json['chat_template']). "
            "Point actor_rollout_ref.model.tokenizer_path to <checkpoint>/text_tokenizer."
        )
    return tokenizer_dir


def resolve_cosmos3_task(
    task: str | None,
    *,
    num_frames: int = 1,
    has_reference_image: bool = False,
) -> str:
    """Normalize and validate a Cosmos3 FlowGRPO task label (``'t2i'`` or ``'i2v'``)."""
    if task is None or not str(task).strip():
        return "i2v" if (has_reference_image or int(num_frames) > 1) else "t2i"
    normalized = str(task).strip().lower()
    if normalized not in COSMOS3_SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported Cosmos3 FlowGRPO task={task!r}; expected one of {sorted(COSMOS3_SUPPORTED_TASKS)}."
        )
    return normalized


def validate_cosmos3_task_and_media(
    capabilities: Cosmos3CheckpointCapabilities | None,
    task: str,
    *,
    num_images: int = 0,
    has_video: bool = False,
    has_audio: bool = False,
) -> None:
    """Validate that the requested task and reference media match Cosmos3 FlowGRPO scope.

    Args:
        capabilities: Optional checkpoint capabilities from ``inspect_cosmos3_checkpoint``.
        task: Normalized task (``"t2i"`` or ``"i2v"``).
        num_images: Count of attached reference images.
        has_video: Whether any reference video was provided.
        has_audio: Whether any reference audio was provided.

    Raises:
        ValueError: Task is unsupported for this checkpoint or reference media violates
            T2I (zero images) / first-frame I2V (exactly one image, no video/audio).
    """
    normalized_task = resolve_cosmos3_task(task)
    if has_video or has_audio:
        raise ValueError(f"Cosmos3 FlowGRPO task={normalized_task!r} does not accept reference video or audio inputs.")
    if capabilities is not None and normalized_task not in capabilities.supported_tasks:
        raise ValueError(
            f"Cosmos3 checkpoint variant={capabilities.variant!r} supports tasks "
            f"{sorted(capabilities.supported_tasks)}, not {normalized_task!r}."
        )
    if num_images < 0:
        raise ValueError(f"Cosmos3 FlowGRPO num_images must be non-negative, got {num_images}.")
    if normalized_task == "t2i" and num_images != 0:
        raise ValueError(
            f"Cosmos3 FlowGRPO T2I does not accept reference images (received {num_images}). "
            "Use task='i2v' for image-conditioned video generation."
        )
    if normalized_task == "i2v" and num_images != 1:
        raise ValueError(f"Cosmos3 FlowGRPO first-frame I2V requires exactly 1 reference image, got {num_images}.")
