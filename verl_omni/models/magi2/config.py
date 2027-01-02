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

"""Architecture of the MAGI-2 482B checkpoint and its small test variants."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass(frozen=True)
class Magi2Experts:
    """Head-major routed experts and the two shared feed-forward branches."""

    heads: int = 16
    count: int = 256
    top_k: int = 8
    scale: float = 5.16
    width: int = 8192
    intermediate: int = 2048
    shared_intermediate: int = 2048
    modality_intermediate: int = 2048


@dataclass(frozen=True)
class Magi2Architecture:
    """Logical tensor layout of the flagship model before FSDP sharding."""

    layers: int = 40
    hidden: int = 6144
    head_dim: int = 128
    query_heads: int = 64
    kv_heads: int = 8
    streams: int = 4
    video_channels: int = 48
    audio_channels: int = 64
    text_channels: int = 5120
    dense_intermediate: int = 16384
    modality_layers: tuple[int, ...] = (0, 1, 38, 39)
    expert_layers: tuple[int, ...] = tuple(range(2, 38))
    experts: Magi2Experts = field(default_factory=Magi2Experts)

    @property
    def rope_bands(self) -> int:
        """Frequencies per axis, based on the residual width per query head."""
        return self.hidden // self.query_heads // 8

    def __post_init__(self) -> None:
        if min(self.layers, self.hidden, self.streams, self.head_dim, self.query_heads, self.kv_heads) <= 0:
            raise ValueError("MAGI-2 layer, width, stream and attention dimensions must be positive")
        if self.query_heads % self.kv_heads or self.hidden % self.query_heads:
            raise ValueError("MAGI-2 query and KV head counts must divide their corresponding dimensions")
        if self.rope_bands <= 0 or 8 * self.rope_bands > self.head_dim:
            raise ValueError("MAGI-2 RoPE must rotate a positive number of features within the head")
        if not set(self.modality_layers + self.expert_layers) <= set(range(self.layers)):
            raise ValueError("MAGI-2 layer index lies outside the model")
        experts = self.experts
        if experts.heads <= 0 or experts.width <= 0 or experts.width % experts.heads:
            raise ValueError("MAGI-2 routed width must divide evenly across expert heads")
        if not 0 < experts.top_k <= experts.count:
            raise ValueError("MAGI-2 expert top-k must lie between one and the expert count")


def magi2_lora_targets() -> tuple[str, ...]:
    """Return the 88 native attention and dense projection paths for the 482B checkpoint."""
    attention = ("attention.linear_qkv", "attention.linear_proj")
    dense = ("mlp.gate_up_proj", "mlp.down_proj")
    return tuple(
        f"block.layers.{layer}.{name}"
        for layer in range(Magi2Architecture.layers)
        for name in (attention if layer in Magi2Architecture.expert_layers else attention + dense)
    )


def magi2_checkpoint_identity(index: Path, *, required: bool = True) -> dict[str, str] | None:
    """Record a pinned MAGI-2 revision together with its exact shard index digest."""
    # Resolve the directory rather than the index, which may link into blobs/.
    base = index.parent.resolve()
    revisions = {p.name.lower() for p in (base, base.parent) if p.parent.name == "snapshots"}
    metadata = Path(".cache/huggingface/download")
    for source in (
        base / metadata / f"{index.name}.metadata",
        base.parent / metadata / base.name / f"{index.name}.metadata",
        base / "revision.txt",
    ):
        if source.is_file():
            with source.open(encoding="utf-8") as stream:
                revisions.add(stream.readline().strip().lower())
    if not revisions and not required:
        return None
    if len(revisions) != 1 or not re.fullmatch(r"[0-9a-f]{40}", revision := next(iter(revisions))):
        raise ValueError(
            f"Expected one MAGI-2 base revision for {index}. Use a pinned Hub download or record its "
            f"40-character commit SHA in {base / 'revision.txt'}."
        )
    return {"revision": revision, "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest()}


def magi2_rope_bands(count: int) -> torch.Tensor:
    """Match the native CPU rounding of the reciprocal frequencies before device transfer."""
    exponent = torch.arange(count, dtype=torch.float32, device="cpu") / count
    return 1.0 / (10000.0**exponent)
