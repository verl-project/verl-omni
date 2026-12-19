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

"""Small, position-sensitive publication diagnostics (not a full-model hash)."""

import math

import torch


def weight_fingerprint(tensor: torch.Tensor) -> float:
    """Fingerprint finite weights with bounded temporary storage.

    Accumulate in float64 and weight positions to detect cancelling changes that a
    plain sum misses. The comparison tolerates normal fp16/bf16 transport rounding;
    changes below that tolerance are deliberately not a parity guarantee.
    """
    data = tensor.detach()
    flat = data.view(-1) if data.is_contiguous() else None
    total = torch.zeros((), device=data.device, dtype=torch.float64)
    finite = torch.ones((), device=data.device, dtype=torch.bool)
    for start in range(0, data.numel(), 65536):
        end = min(start + 65536, data.numel())
        indices = torch.arange(start, end, device=data.device, dtype=torch.int64)
        chunk = flat[start:end] if flat is not None else data[torch.unravel_index(indices, data.shape)]
        finite.logical_and_(torch.isfinite(chunk).all())
        weights = ((indices * 17 + 13) % 251).to(torch.float64) / 125 - 1
        total += (chunk.to(torch.float64) * weights).sum()
    if not bool(finite):
        raise ValueError("weight fingerprint requires finite tensor values")
    return total.item() / math.sqrt(max(1, data.numel()))


def fingerprints_match(sent: float, received: float) -> bool:
    """Allow 0.5% relative / 1e-4 absolute fp16/bf16 rounding; reject NaN/Inf."""
    return math.isfinite(sent) and math.isfinite(received) and math.isclose(sent, received, rel_tol=0.005, abs_tol=1e-4)
