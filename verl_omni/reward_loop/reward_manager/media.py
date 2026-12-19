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
"""Shared generated-media projection for visual and audio reward managers."""

from collections.abc import Mapping

import numpy as np
import torch

from verl_omni.pipelines.rollout_media import (
    ARTIFACT_CONTEXT,
    ARTIFACT_PREFIX,
    ARTIFACT_SPECS,
    PREVIEW_ARTIFACT,
    PRIMARY_ARTIFACT,
    ArtifactContractError,
    artifacts_from_fields,
)


def _metadata_mapping(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(f"Reward media metadata must be a mapping, got {type(value).__name__}.")
    return dict(value)


def _preview_artifact_fields(sources) -> dict:
    selectors = [source[PREVIEW_ARTIFACT] for source in sources if PREVIEW_ARTIFACT in source]
    if not selectors:
        return {}
    if any(value != selectors[0] for value in selectors[1:]):
        raise ValueError(f"Conflicting rollout media field {PREVIEW_ARTIFACT!r} in batch and tool_extra_fields")
    return {PREVIEW_ARTIFACT: selectors[0]}


def reward_extra_info(data_item) -> dict:
    """Copy metadata and project generated media, rejecting conflicting sources."""
    return _reward_extra_info(data_item)


def _reward_extra_info(data_item) -> dict:
    """Copy metadata and project generated media, rejecting conflicting sources."""
    extra_info = _metadata_mapping(data_item.non_tensor_batch.get("extra_info"))
    audio_layout = extra_info.get("audio_layout")
    tool_extra_fields = _metadata_mapping(data_item.non_tensor_batch.get("tool_extra_fields"))
    tensor_fields = data_item.batch if data_item.batch is not None else {}
    sources = (tensor_fields, data_item.non_tensor_batch, tool_extra_fields)
    artifact_keys = {key for fields in sources for key in fields.keys() if key.startswith(ARTIFACT_PREFIX)}
    generated_media_keys = {
        "audio",
        "audio_sample_rate",
        "media_kind",
        ARTIFACT_SPECS,
        PRIMARY_ARTIFACT,
        PREVIEW_ARTIFACT,
        ARTIFACT_CONTEXT,
        *artifact_keys,
    }
    for key in generated_media_keys:
        extra_info.pop(key, None)
    extra_info.update({key: value for key, value in tool_extra_fields.items() if key not in generated_media_keys})
    for key in generated_media_keys - {PREVIEW_ARTIFACT}:
        tool_value = tool_extra_fields.get(key)
        candidates = (tensor_fields.get(key), data_item.non_tensor_batch.get(key), tool_value)
        value = next((candidate for candidate in candidates if candidate is not None), None)
        if value is None:
            continue
        if tool_value is not None and tool_value is not value:
            if isinstance(value, torch.Tensor) and isinstance(tool_value, torch.Tensor):
                matches = value.device == tool_value.device and torch.equal(value, tool_value)
            else:
                matches = np.array_equal(value, tool_value)
            if not matches:
                raise ArtifactContractError(f"Conflicting rollout media field {key!r} in batch and tool_extra_fields")
        extra_info[key] = value
    try:
        extra_info.update(_preview_artifact_fields(sources))
        artifacts = artifacts_from_fields(extra_info, context="reward entry")
    except (TypeError, ValueError) as error:
        raise ArtifactContractError(str(error)) from error
    if artifacts:
        extra_info["media_artifacts"] = artifacts
    if "audio" not in artifacts and extra_info.get("audio") is not None:
        for fields in sources:
            declared_layout = fields.get("audio_layout")
            if declared_layout is None:
                continue
            if audio_layout is not None and not np.array_equal(audio_layout, declared_layout):
                raise ArtifactContractError("Conflicting rollout media field 'audio_layout'")
            audio_layout = declared_layout
        if audio_layout is not None:
            extra_info["audio_layout"] = audio_layout
    return extra_info
