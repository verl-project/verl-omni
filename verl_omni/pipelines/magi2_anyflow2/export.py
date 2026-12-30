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
"""CPU reference export of the two absolute FP32 output projections for each MAGI-2 interval."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor

from .readout import RAW_GRID, SHIFTS, Magi2Readout, ReadoutSpec

_TARGETS = (("final_linear_video", 48), ("final_linear_audio", 64))


def _manifest(spec: ReadoutSpec, base_id: str, revision: str) -> dict[str, str]:
    if not base_id.strip() or not revision.strip():
        raise ValueError("Both the base model ID and its revision are required.")
    shapes = {}
    for name, channels in _TARGETS:
        shapes[f"{name}.a"] = [spec.rank, spec.width]
        shapes[f"{name}.b"] = [spec.num_basis, channels, spec.rank]
        shapes[f"{name}.weight"] = [len(RAW_GRID) - 1, channels, spec.width]
    return {
        "format": "magi2-anyflow2-absolute-fp32-v1",
        "base": base_id,
        "revision": revision,
        "basis": "triangular(1-u), averaged in shifted sigma",
        "grid": json.dumps(RAW_GRID),
        "shifts": json.dumps(SHIFTS),
        "spec": json.dumps(asdict(spec) | {"alpha": float(spec.alpha)}, sort_keys=True),
        "shapes": json.dumps(shapes, sort_keys=True),
    }


@torch.no_grad()
def _fold(weight: Tensor, head: Magi2Readout, channels: int) -> Tensor:
    if weight.shape != (channels, head.spec.width) or head.b.size(1) != channels:
        raise ValueError("Expected the original video and audio projections, not previously folded weights.")
    if any(t.dtype != torch.float32 or t.device.type != "cpu" for t in (weight, head.a, head.b)):
        raise ValueError("Reference folding requires FP32 weights and factors on CPU.")
    grid = torch.tensor(RAW_GRID, dtype=torch.float64)
    with torch.autocast("cpu", enabled=False):
        folded = weight + head.mixed_b(grid.unfold(0, 2, 1)) @ head.a
    if not torch.isfinite(folded).all():
        raise ValueError("Nonfinite folded projection.")
    return folded


def save_readouts(
    path: Path,
    weights: tuple[Tensor, Tensor],
    heads: tuple[Magi2Readout, Magi2Readout],
    *,
    base_id: str,
    revision: str,
) -> None:
    """Save unfused factors and four absolute projections per modality, in video/audio order."""
    if heads[0].spec != heads[1].spec:
        raise ValueError("Both modalities must have the same readout specification.")
    tensors = {}
    for (name, channels), weight, head in zip(_TARGETS, weights, heads, strict=True):
        tensors[f"{name}.a"] = head.a.detach().contiguous()
        tensors[f"{name}.b"] = head.b.detach().contiguous()
        tensors[f"{name}.weight"] = _fold(weight, head, channels)
    save_file(tensors, path, metadata=_manifest(heads[0].spec, base_id, revision))


def load_readouts(
    path: Path, weights: tuple[Tensor, Tensor], spec: ReadoutSpec, *, base_id: str, revision: str
) -> tuple[Tensor, Tensor]:
    """Verify against the frozen originals. Return absolute [4, C, H] weights, never additive deltas."""
    manifest = _manifest(spec, base_id, revision)
    shapes = json.loads(manifest["shapes"])
    with safe_open(path, framework="pt", device="cpu") as file:
        if file.metadata() != manifest or set(file.keys()) != set(shapes):
            raise ValueError("Readout manifest or projection keys do not match the requested model and schedule.")
        tensors = {key: file.get_tensor(key) for key in shapes}
    for key, tensor in tensors.items():
        if list(tensor.shape) != shapes[key] or tensor.dtype != torch.float32:
            raise ValueError(f"Unexpected shape or dtype for {key}.")

    projections = []
    for (name, channels), weight in zip(_TARGETS, weights, strict=True):
        with torch.device("meta"):
            head = Magi2Readout(spec, channels)
        head.load_state_dict({k: tensors[f"{name}.{k}"] for k in ("a", "b")}, assign=True)
        folded = tensors[f"{name}.weight"]
        if not torch.equal(folded, _fold(weight, head, channels)):
            raise ValueError(f"{name} does not match one application of the saved factors in interval order.")
        projections.append(folded)
    return projections[0], projections[1]
