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

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from verl_omni.pipelines.rollout_media import MediaArtifact


def _map_media(value: Any, convert: Callable[[torch.Tensor | np.ndarray], Any]) -> Any:
    if isinstance(value, torch.Tensor):
        return convert(value)
    if isinstance(value, np.ndarray):
        if value.dtype != object:
            return convert(value)
        mapped = np.empty_like(value)
        for index, item in np.ndenumerate(value):
            mapped[index] = _map_media(item, convert)
        return mapped
    if isinstance(value, MediaArtifact):
        return replace(value, data=convert(value.data))
    if isinstance(value, list):
        return [_map_media(item, convert) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_media(item, convert) for item in value)
    return value


def _can_pack(value: torch.Tensor) -> bool:
    return value.layout == torch.strided and not value.is_quantized and value.numel() > 0


def pack_cpu_media(*values: Any) -> tuple[Any, ...]:
    """Snapshot one background export job into CPU slabs grouped by dtype.

    Tensor views occupy disjoint ranges and share the lifetime of the export job.
    Copies complete before the caller can release or mutate the input media.
    """
    elements_by_dtype: dict[torch.dtype, int] = defaultdict(int)

    def count(value: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(value, torch.Tensor) and _can_pack(value):
            elements_by_dtype[value.dtype] += value.numel()
        return value

    _map_media(values, count)
    slabs = {dtype: torch.empty(size, dtype=dtype, device="cpu") for dtype, size in elements_by_dtype.items()}
    offsets: dict[torch.dtype, int] = defaultdict(int)

    def copy(value: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        if isinstance(value, np.ndarray):
            return value.copy()
        value = value.detach()
        if not _can_pack(value):
            return value.to(device="cpu", copy=True)
        start = offsets[value.dtype]
        size = value.numel()
        offsets[value.dtype] += size
        snapshot = slabs[value.dtype].narrow(0, start, size).view(value.shape)
        snapshot.copy_(value)
        return snapshot

    return _map_media(values, copy)


def media_value_for_save(value: Any) -> Any:
    """Compact media views so torch.save writes only the bytes for the selected sample."""
    if not isinstance(value, torch.Tensor):
        return value
    value = value.detach()
    if value.layout != torch.strided:
        return value.cpu()
    if value.device.type != "cpu":
        return value.to(device="cpu", memory_format=torch.contiguous_format)
    if not value.is_contiguous() or value.untyped_storage().nbytes() > value.nbytes:
        return value.clone(memory_format=torch.contiguous_format)
    return value
