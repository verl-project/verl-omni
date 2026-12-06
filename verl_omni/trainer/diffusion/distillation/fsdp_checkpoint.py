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
"""Read verl FSDP rank checkpoints outside a distributed job."""

import re
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor, Placement

__all__ = ["merge_placement", "read_fsdp_model_state"]

_RANK_FILE_RE = re.compile(r"model_world_size_(\d+)_rank_(\d+)\.pt$")


def merge_placement(shards: list[torch.Tensor], placement: Placement) -> torch.Tensor:
    """Merge one DTensor entry across ranks for its placement.

    Replicated shards must be identical; sharded shards are concatenated along
    the placement dimension.
    """
    if placement.is_replicate():
        reference = shards[0]
        for rank, shard in enumerate(shards[1:], start=1):
            if shard.shape != reference.shape or not torch.equal(shard, reference):
                raise ValueError(f"Replicated FSDP shard differs on rank {rank}.")
        return reference
    if placement.is_shard():
        return torch.cat(shards, dim=placement.dim).contiguous()
    raise NotImplementedError(f"Unsupported DTensor placement {placement!r}.")


def _merge_state_dicts(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    merged = {}
    for key in state_dicts[0]:
        values = [state[key] for state in state_dicts]
        if isinstance(values[0], DTensor):
            placements = tuple(values[0].placements)
            rank_indices = list(range(len(values)))
            mesh_shape = tuple(values[0].device_mesh.mesh.shape)
            if len(placements) == 2 and placements[0].is_replicate() and len(mesh_shape) == 2:
                # Ranks are replica-major, shard-minor: keep one replica's shards
                # and verify the dropped copies match.
                replica_count, shard_count = mesh_shape
                if replica_count * shard_count != len(values):
                    raise ValueError(f"Mesh {mesh_shape} does not match {len(values)} rank states.")
                rank_indices = list(range(shard_count))
                for replica in range(1, replica_count):
                    for shard_index in rank_indices:
                        kept = values[shard_index].to_local()
                        dropped = values[replica * shard_count + shard_index].to_local()
                        if kept.shape != dropped.shape or not torch.equal(kept, dropped):
                            raise ValueError(f"Replica state for {key!r} differs on rank {replica}.")
                placements = placements[1:]
            if len(placements) != 1:
                raise NotImplementedError(f"Unsupported DTensor placements {placements!r} for {key!r}.")
            merged[key] = merge_placement([values[index].to_local() for index in rank_indices], placements[0])
        else:
            reference = values[0]
            for rank, value in enumerate(values[1:], start=1):
                if value.shape != reference.shape or not torch.equal(value, reference):
                    raise ValueError(f"Replicated FSDP entry {key!r} differs on rank {rank}.")
            merged[key] = reference
    return merged


def read_fsdp_model_state(checkpoint_path: str) -> dict[str, torch.Tensor]:
    """Load a model state dict from any rank file, merging all ranks when sharded."""
    path = Path(checkpoint_path)
    match = _RANK_FILE_RE.search(path.name)
    if match is None:
        raise ValueError(f"Not a verl FSDP rank checkpoint: {path}")
    world_size = int(match.group(1))
    if world_size == 1:
        return _merge_state_dicts([torch.load(path, map_location="cpu", weights_only=True)])
    states = [
        torch.load(
            path.with_name(f"model_world_size_{world_size}_rank_{rank}.pt"),
            map_location="cpu",
            weights_only=True,
        )
        for rank in range(world_size)
    ]
    return _merge_state_dicts(states)
