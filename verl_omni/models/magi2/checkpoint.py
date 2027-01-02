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

"""Load the MAGI-2 482B base and initialize its separate policy adapters."""

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from verl_omni.models.magi2.config import magi2_lora_targets
from verl_omni.tools.fsdp2_shard_loading import load_indexed_safetensors

if TYPE_CHECKING:
    from verl_omni.models.magi2.transformer import Magi2ForTraining

_LORA_FACTOR = re.compile(r"(.+)\.lora_([AB])\.(default|old)\.weight")


def _split_checkpoint_state(
    state: Mapping[str, torch.Tensor], targets: set[str]
) -> tuple[dict[str, torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
    base = {}
    factors = {}
    for key, tensor in state.items():
        if match := _LORA_FACTOR.fullmatch(key):
            path, factor, adapter = match.groups()
            if path not in targets:
                raise ValueError(f"{key}: MAGI-2 LoRA is limited to the 88 attention and dense matrices")
            factors[path, factor, adapter] = tensor
            continue

        path, marker, _ = key.rpartition(".base_layer.")
        if marker:
            if path not in targets or key != f"{path}.base_layer.weight":
                raise ValueError(f"{key}: unsupported MAGI-2 PEFT base weight")
            key = f"{path}.weight"
        if key in base:
            raise ValueError(f"{key}: duplicate MAGI-2 base checkpoint destination")
        base[key] = tensor
    return base, factors


def _local_factor(tensor: torch.Tensor, mesh: DeviceMesh) -> tuple[torch.Tensor, int]:
    if not isinstance(tensor, DTensor) or tensor.device_mesh != mesh or tensor.placements != (Shard(0),):
        raise ValueError("MAGI-2 LoRA factors must be sharded on dim 0 of the actor mesh")
    shape, offset = compute_local_shape_and_global_offset(tensor.shape, mesh, tensor.placements)
    local = tensor.to_local()
    if tuple(local.shape) != tuple(shape) or local.dtype != torch.float32 or local.is_meta:
        raise ValueError("MAGI-2 LoRA factors must have materialized FP32 storage with the expected local shape")
    return local, offset[0]


def _init_factors(
    base: Mapping[str, torch.Tensor],
    factors: Mapping[tuple[str, str, str], torch.Tensor],
    targets: set[str],
    mesh: DeviceMesh,
    seed: int,
    rank: int,
) -> None:
    expected = {
        (target, factor, adapter) for target in targets for factor in ("A", "B") for adapter in ("default", "old")
    }
    if factors.keys() != expected:
        raise ValueError(
            f"MAGI-2 policy factors do not match the target list. Missing {sorted(expected - factors.keys())}. "
            f"Unexpected {sorted(factors.keys() - expected)}."
        )
    for target in sorted(targets):
        weight = base.get(f"{target}.weight")
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError(f"{target}: expected a BF16 matrix in the MAGI-2 base")
        out_features, in_features = weight.shape
        name_seed = int.from_bytes(hashlib.sha256(f"{seed}/{target}".encode()).digest()[:8], "little")
        generator = torch.Generator(device="cpu").manual_seed(name_seed)
        a = torch.empty(rank, in_features, device="cpu", dtype=torch.float32)
        a.normal_(std=1 / rank, generator=generator)
        for factor, shape in (("A", (rank, in_features)), ("B", (out_features, rank))):
            for adapter in ("default", "old"):
                tensor = factors[target, factor, adapter]
                if tuple(tensor.shape) != shape:
                    raise ValueError(
                        f"{target}: {adapter} LoRA {factor} has shape {tuple(tensor.shape)}, expected {shape}"
                    )
                local, row = _local_factor(tensor, mesh)
                if factor == "A":
                    local.copy_(a[row : row + local.shape[0]])
                else:
                    local.zero_()


@torch.no_grad()
def load_magi2_actor_state(
    module: "Magi2ForTraining", mesh: DeviceMesh, index_path: Path, *, seed: int, lora_rank: int
) -> None:
    """Load the base checkpoint and initialize FP32 default and old LoRA factors.

    Call after the actor has attached the two adapters, wrapped the layers with
    FSDP2 and allocated local storage. The index starts from the base DiT's
    checkpoint keys. PEFT's base-layer wrapper and the two named policies are
    runtime details. Resume restores adapter weights separately.
    """
    targets = set(magi2_lora_targets())
    base, factors = _split_checkpoint_state(module.state_dict(), targets)
    _init_factors(base, factors, targets, mesh, seed, lora_rank)
    load_indexed_safetensors(index_path, base, mesh)
    module.reset_buffers()
