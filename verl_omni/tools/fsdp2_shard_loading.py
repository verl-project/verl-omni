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

"""Load an indexed safetensors checkpoint into materialized FSDP2 shards."""

import json
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


@dataclass(frozen=True)
class FSDP2LoadPlan:
    """Build on meta and initialize local state after the engine shards the model.

    The engine attaches adapters before sharding. The load callback fills the
    already allocated parameters and buffers, including adapter state and
    buffers absent from the base checkpoint. Keep both callbacks local to
    this rank because the engine handles failures across ranks. The load callback
    receives the same configured seed on all ranks.
    """

    build_module: Callable[[torch.dtype], nn.Module]
    load_local_state: Callable[[nn.Module, DeviceMesh, int], None]


@contextmanager
def fsdp2_load_step(mesh: DeviceMesh) -> Iterator[None]:
    """Keep all ranks out of the next phase when one rank fails a local load step."""
    failed = torch.zeros((), dtype=torch.int32, device=mesh.device_type)
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
        failed.fill_(1)
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=mesh.get_group())
    if error is not None:
        raise error
    if failed.item():
        raise RuntimeError("FSDP2 checkpoint initialization failed on a peer rank")


def _local_rows(key: str, tensor: torch.Tensor, mesh: DeviceMesh) -> tuple[torch.Tensor, int]:
    if not isinstance(tensor, DTensor):
        return tensor, 0
    if tensor.device_mesh != mesh or tensor.placements not in ((Shard(0),), (Replicate(),)):
        raise ValueError(f"{key}: expected Shard(0) or Replicate on the load mesh, got {tensor.placements}")

    local = tensor.to_local()
    local_shape, offset = compute_local_shape_and_global_offset(tensor.shape, mesh, tensor.placements)
    if tuple(local.shape) != tuple(local_shape):
        raise ValueError(f"{key}: expected local shape {local_shape}, got {tuple(local.shape)}")
    return local, offset[0] if offset else 0


def _copy_checkpoint_rows(
    archive: safe_open, key: str, tensor: torch.Tensor, mesh: DeviceMesh, max_chunk_bytes: int
) -> None:
    local, start = _local_rows(key, tensor, mesh)
    source = archive.get_slice(key)
    if tuple(source.get_shape()) != tuple(tensor.shape):
        raise ValueError(f"{key}: checkpoint shape {source.get_shape()} != model shape {tuple(tensor.shape)}")
    if local.is_meta:
        raise ValueError(f"{key}: destination is still on meta")
    sample = source[:0] if tensor.ndim else archive.get_tensor(key)
    if sample.dtype != local.dtype:
        raise ValueError(f"{key}: checkpoint dtype {sample.dtype} != model dtype {local.dtype}")
    if not tensor.ndim:
        local.copy_(sample)
    elif local.numel():
        row_bytes = prod(tensor.shape[1:]) * local.element_size()
        chunk_rows = max(1, max_chunk_bytes // row_bytes)
        for row in range(0, local.shape[0], chunk_rows):
            count = min(chunk_rows, local.shape[0] - row)
            local[row : row + count].copy_(source[start + row : start + row + count])


@torch.no_grad()
def load_indexed_safetensors(
    index_path: Path,
    tensors: Mapping[str, torch.Tensor],
    mesh: DeviceMesh,
    *,
    max_chunk_bytes: int = 64 * 1024**2,
) -> None:
    """Copy indexed weights in place using checkpoint keys and destination tensors.

    The mapping must cover the full index. It may point to DTensor parameters
    with Shard(0) or Replicate and to ordinary replicated tensors such as
    persistent buffers. Reads use one file at a time and at most one row when
    a row exceeds the chunk budget. The caller initializes non-checkpoint state.
    """
    if mesh.ndim != 1 or mesh.get_coordinate() is None:
        raise ValueError("Indexed FSDP2 loading requires a 1D mesh containing this rank")
    if max_chunk_bytes < 1:
        raise ValueError("max_chunk_bytes must be positive")

    with index_path.open(encoding="utf-8") as index_file:
        weight_map = json.load(index_file)["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{index_path}: weight_map must be a nonempty mapping")
    missing, unexpected = tensors.keys() - weight_map.keys(), weight_map.keys() - tensors.keys()
    if missing or unexpected:
        raise ValueError(f"{index_path}: missing keys {sorted(missing)}, unexpected keys {sorted(unexpected)}")

    keys_by_file = defaultdict(list)
    for key, name in weight_map.items():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"{index_path}: invalid shard filename {name!r} for {key}")
        keys_by_file[name].append(key)

    for name, keys in sorted(keys_by_file.items()):
        with safe_open(index_path.parent / name, framework="pt", device="cpu") as archive:
            if set(archive.keys()) != set(keys):
                raise ValueError(f"{name}: tensor keys do not match the index")
            for key in sorted(keys):
                _copy_checkpoint_rows(archive, key, tensors[key], mesh, max_chunk_bytes)
