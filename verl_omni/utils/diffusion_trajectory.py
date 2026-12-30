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

"""Exact endpoint storage for diffusion TransferQueue rows."""

from typing import Any

import torch
from tensordict import TensorDict

_CURRENT = "all_latents"
_NEXT = "all_next_latents"
_STEP_IDS = "trajectory_step_ids"
_ENDPOINTS = "trajectory_endpoints"
_INDICES = "trajectory_endpoint_indices"


def pack_trajectory_endpoints(row: dict[str, Any]) -> None:
    """Replace an opted-in row's paired endpoints with a joint pool and a (steps, 2) index."""
    if _STEP_IDS not in row:
        return

    step_ids = row[_STEP_IDS]
    current = row[_CURRENT]
    following = row[_NEXT]
    if (
        step_ids.ndim != 1
        or step_ids.dtype != torch.long
        or current.ndim < 2
        or current.shape != following.shape
        or current.dtype != following.dtype
        or current.shape[0] != step_ids.numel()
        or not step_ids.numel()
    ):
        raise ValueError("Invalid indexed diffusion trajectory shape or dtype.")

    endpoints = []
    indices = []
    previous_step = -2
    for step, start, end in zip(step_ids.tolist(), current.unbind(0), following.unbind(0), strict=True):
        if step < 0 or (indices and step <= previous_step):
            raise ValueError("Diffusion trajectory step IDs must be nonnegative and strictly increasing.")
        # Compare the replay bytes after the rollout's casts and guidance synchronization.
        if step != previous_step + 1 or not torch.equal(
            endpoints[-1].contiguous().view(torch.uint8), start.contiguous().view(torch.uint8)
        ):
            endpoints.append(start)
        indices.append((len(endpoints) - 1, len(endpoints)))
        endpoints.append(end)
        previous_step = step
    row[_ENDPOINTS] = torch.stack(endpoints)
    row[_INDICES] = step_ids.new_tensor(indices)
    del row[_CURRENT], row[_NEXT]


def trajectory_endpoint_projection(fields: list[str] | None) -> list[str] | None:
    """Include indexed columns when a projected read requests either paired endpoint."""
    if fields is None or not {_CURRENT, _NEXT}.intersection(fields):
        return fields
    return list(dict.fromkeys((*fields, _ENDPOINTS, _INDICES)))


def restore_trajectory_endpoints(batch: TensorDict, fields: list[str] | None) -> None:
    """Restore the dense paired tensors expected by existing training consumers."""
    if _ENDPOINTS not in batch and _INDICES not in batch:
        return
    if _ENDPOINTS not in batch or _INDICES not in batch or _CURRENT in batch or _NEXT in batch:
        raise ValueError("Expected a batch of indexed diffusion trajectory rows with both storage columns.")

    indices = batch[_INDICES]
    if indices.is_nested:
        # TransferQueue can return even fixed-length index rows as a jagged tensor.
        indices = torch.stack(indices.unbind())
    if indices.dtype != torch.long or indices.ndim != 3 or indices.shape[-1] != 2 or (indices < 0).any():
        raise ValueError("Expected nonnegative int64 endpoint indices shaped (batch, steps, 2).")

    endpoints = batch.pop(_ENDPOINTS)
    batch.pop(_INDICES)
    if fields is None or _STEP_IDS not in fields:
        batch.pop(_STEP_IDS, None)
    for column, field in enumerate((_CURRENT, _NEXT)):
        if fields is not None and field not in fields:
            continue
        if endpoints.is_nested:
            # Pool lengths can differ across rows even when the replay step count is fixed.
            batch[field] = torch.stack(
                [
                    pool.index_select(0, row_indices[:, column])
                    for pool, row_indices in zip(endpoints.unbind(), indices.unbind(), strict=True)
                ]
            )
        else:
            rows = torch.arange(len(batch), device=endpoints.device)[:, None]
            batch[field] = endpoints[rows, indices[:, :, column]]
