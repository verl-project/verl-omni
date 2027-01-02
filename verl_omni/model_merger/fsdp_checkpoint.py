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
"""Read FSDP2 rank checkpoints and reconstruct dense tensors."""

from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Replicate, Shard

from .utils import read_json

__all__ = ["local_tensor", "model_rank_files", "read_weight", "reconstruct_tensor", "weight_shapes"]


def model_rank_files(root: Path) -> list[Path]:
    """Require exactly one model shard per declared rank, ignoring optimizer state."""
    metadata = read_json(root / "fsdp_config.json")
    world_size = metadata.get("world_size")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("fsdp_config.json must declare a positive integer world_size")
    if type(metadata.get("FSDP_version")) is not int or metadata["FSDP_version"] != 2:
        raise ValueError("Only FSDP2 checkpoints are supported")
    expected = [root / f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)]
    if set(root.glob("model_world_size_*_rank_*.pt")) != set(expected) or not all(p.is_file() for p in expected):
        raise ValueError("Missing or unexpected model rank files")
    return expected


def local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return the validated dense local shard of one rank tensor."""
    local = value.to_local() if isinstance(value, DTensor) else value
    if type(local) is not torch.Tensor:
        raise ValueError("Only plain tensors and one-dimensional DTensors are supported; ShardedTensor is unsupported")
    if local.device.type != "cpu" or local.layout != torch.strided or local.is_quantized or local.is_complex():
        raise ValueError("Expected a dense, real, non-quantized CPU tensor")
    if local.is_floating_point() and not torch.isfinite(local).all():
        raise ValueError("Checkpoint contains non-finite weights")
    return local


def _merged_plain_replicas(local: list[torch.Tensor], shape: tuple[int, ...]) -> torch.Tensor:
    if any(tuple(tensor.shape) != shape for tensor in local):
        raise ValueError("Plain tensors must have the full schema shape; ambiguous plain sharding is unsupported")
    if any(not torch.equal(local[0], tensor) for tensor in local[1:]):
        raise ValueError("Plain tensor replicas disagree")
    return local[0].clone().contiguous()


def _merged_dtensor_replicas(local: list[torch.Tensor], shape: tuple[int, ...]) -> torch.Tensor:
    if any(tuple(tensor.shape) != shape or not torch.equal(local[0], tensor) for tensor in local):
        raise ValueError("DTensor replicas disagree with shape or values")
    return local[0].clone().contiguous()


def _merged_shards(ordered: list[torch.Tensor], shape: tuple[int, ...], dim: int) -> torch.Tensor:
    chunk = (shape[dim] + len(ordered) - 1) // len(ordered)
    extents = []
    for coordinate, tensor in enumerate(ordered):
        expected = list(shape)
        expected[dim] = max(0, min(chunk, shape[dim] - coordinate * chunk))
        if tuple(tensor.shape) != tuple(expected):
            raise ValueError("Invalid local shard extent (including uneven/empty shards)")
        extents.append(expected[dim])
    merged = torch.cat(ordered, dim=dim).contiguous()
    offset = 0
    for tensor, extent in zip(ordered, extents, strict=True):
        if not torch.equal(merged.narrow(dim, offset, extent), tensor):
            raise ValueError("Source shard round-trip failed")
        offset += extent
    return merged


def reconstruct_tensor(values: list[torch.Tensor], shape: tuple[int, ...]) -> torch.Tensor:
    """Reconstruct a tensor and verify exact pre-cast round-trip to every local shard."""
    local = [local_tensor(value) for value in values]
    if len({tensor.dtype for tensor in local}) != 1:
        raise ValueError("Dtype disagreement across ranks")
    distributed = [isinstance(value, DTensor) for value in values]
    if any(distributed) and not all(distributed):
        raise ValueError("Mixed DTensor/plain representation across ranks")
    if not any(distributed):
        return _merged_plain_replicas(local, shape)

    first = values[0]
    mesh = first.device_mesh.mesh
    placements = first.placements
    if mesh.ndim != 1 or len(placements) != 1 or sorted(mesh.tolist()) != list(range(len(values))):
        raise ValueError("Only a one-dimensional FSDP mesh covering every rank is supported")
    if first.device_mesh.mesh_dim_names and "tp" in first.device_mesh.mesh_dim_names:
        raise ValueError("Tensor-parallel checkpoints are unsupported")
    placement = placements[0]
    if type(placement) not in (Shard, Replicate):
        raise ValueError(f"Unsupported DTensor placement: {placement}")
    for value in values:
        if (
            tuple(value.shape) != shape
            or value.dtype != local[0].dtype
            or value.placements != placements
            or not torch.equal(value.device_mesh.mesh, mesh)
            or value.device_mesh.mesh_dim_names != first.device_mesh.mesh_dim_names
            or value.device_mesh.device_type != first.device_mesh.device_type
            or value.stride() != first.stride()
        ):
            raise ValueError("DTensor shape, mesh or placement disagreement")

    if isinstance(placement, Replicate):
        return _merged_dtensor_replicas(local, shape)
    dim = placement.dim
    if not 0 <= dim < len(shape):
        raise ValueError("Invalid sharding dimension")
    return _merged_shards([local[rank] for rank in mesh.tolist()], shape, dim)


def weight_shapes(mapping: Mapping[str, Path]) -> dict[str, tuple[int, ...]]:
    """Read one schema shape per tensor from the base safetensors files."""
    shapes = {}
    for path in sorted(set(mapping.values())):
        with safe_open(path, framework="pt", device="cpu") as archive:
            for key in archive.keys():
                shapes[key] = tuple(archive.get_slice(key).get_shape())
    return shapes


def read_weight(mapping: Mapping[str, Path], key: str) -> torch.Tensor:
    """Read one complete tensor from the base safetensors files."""
    with safe_open(mapping[key], framework="pt", device="cpu") as archive:
        return archive.get_tensor(key)
