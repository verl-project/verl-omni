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
"""Prompt inputs shared by the diffusion agent loop and rollout prompt hooks."""

from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DiffusionPreparedPrompt",
    "DiffusionPromptRequest",
    "pretokenized_prompt",
    "resolve_diffusion_architecture",
]


@dataclass
class DiffusionPromptRequest:
    """Inputs ``diffusion_single_turn_agent`` passes to a prompt preparer.

    ``ensure_multimodal_supported`` is the shared loop's check that multimodal
    prompts have a processor-backed Continuous Token builder. Call it after
    media extraction. Skip it only when the pipeline transports media without
    that builder.

    ``extract_multimodal`` is the shared loop's media extraction. Use it when
    the architecture keeps the default extractor for a configured processor.
    """

    sampling_params: dict[str, Any]
    raw_prompt: Any
    raw_negative_prompt: Any
    prompt_token_ids: list[int] | None
    tokenizer: Any
    processor: Any
    dataset_cls: Any
    data_config: Any
    rollout_config: Any
    loop: Any
    ensure_multimodal_supported: Callable[[bool], None]
    extract_multimodal: Callable[[Any], Awaitable[dict[str, Any]]]


@dataclass
class DiffusionPreparedPrompt:
    """Prompt ids, media, and sampling params ready for one diffusion generate call."""

    prompt_ids: list[int]
    negative_prompt_ids: list[int] | None
    images: Any
    videos: Any
    audios: Any
    sampling_params: dict[str, Any]


def resolve_diffusion_architecture(model: Any) -> str | None:
    """Return the architecture name passed to ``VllmOmniPipelineBase.get_class``.

    ``model.architecture`` wins when it is set. Otherwise ``_class_name`` is read
    from ``<model.path>/model_index.json`` when ``model.path`` is already a local
    directory. A non-local path leaves the name unset; set ``model.architecture``
    for that run.

    Args:
        model: ``actor_rollout_ref.model``, or None.

    Returns:
        Architecture string, or None when the shared Continuous Token path applies.

    Raises:
        ValueError: ``model.path`` is a local directory with no usable ``_class_name``.
    """
    if model is None:
        return None
    architecture = getattr(model, "architecture", None)
    if architecture:
        return str(architecture)
    path = getattr(model, "path", None)
    if not isinstance(path, str) or not path:
        return None
    local_path = os.path.expanduser(path)
    if not os.path.isdir(local_path):
        return None
    index_path = os.path.join(local_path, "model_index.json")
    if not os.path.isfile(index_path):
        raise ValueError(f"Diffusion model path {local_path} has no model_index.json, and model.architecture is unset.")
    with open(index_path) as handle:
        name = json.load(handle).get("_class_name")
    if not name:
        raise ValueError(f"{index_path} has no _class_name.")
    return str(name)


def pretokenized_prompt(request: DiffusionPromptRequest) -> tuple[list[int], dict[str, Any]] | None:
    """Return dataset-supplied prompt ids and sampling params marked token-id-native.

    Args:
        request: Prompt inputs for one sample.

    Returns:
        Prompt ids and updated sampling params, or None when the dataset did not
        set ``prompt_token_ids``.

    Raises:
        ValueError: The supplied ids are longer than ``rollout.prompt_length``.
    """
    if request.prompt_token_ids is None:
        return None
    prompt_ids = list(request.prompt_token_ids)
    prompt_length = request.rollout_config.prompt_length
    if len(prompt_ids) > prompt_length:
        raise ValueError("Pre-tokenized prompt exceeds rollout.prompt_length; do not truncate its framing.")
    return prompt_ids, {**request.sampling_params, "native_prompt_tokens": True}
