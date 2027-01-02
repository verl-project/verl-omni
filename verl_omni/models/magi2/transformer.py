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

"""Training implementation of the MAGI-2 single-stream DiT.

Architecture reference
https://github.com/SandAI-org/MAGI-2/blob/7d76568cc97cae2c9788b4173a9a31cbf7e2f91c/inference/model/magi2.py
The module names and mixed-precision tensor layout match the 482B checkpoint.
FSDP owns actor sharding. One forward consumes the entire valid sequence.
"""

from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig

from verl_omni.models.magi2.attention import attention_with_sinks
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_rope_bands
from verl_omni.models.magi2.projections import project_by_modality
from verl_omni.pipelines.non_diffusers_model_base import NonDiffusersModelBase


@dataclass(frozen=True)
class _ModalityOrder:
    sort: torch.Tensor
    restore: torch.Tensor
    counts: tuple[int, int, int]

    @classmethod
    def from_labels(cls, labels: torch.Tensor) -> "_ModalityOrder":
        counts = torch.bincount(labels, minlength=3).tolist()
        if len(counts) != 3:
            raise ValueError("MAGI-2 modality IDs must be 0 for video, 1 for audio and 2 for text")
        perm = labels.argsort(stable=True)
        return cls(perm, perm.argsort(), (counts[0], counts[1], counts[2]))


def _rms_fp32(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)


class _Norm(nn.Module):
    def __init__(self, width: int, groups: int, out_dtype: torch.dtype | None = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(groups * width, dtype=torch.float32))
        self.groups = groups
        self.out_dtype = out_dtype

    def forward(self, x: torch.Tensor, order: _ModalityOrder) -> torch.Tensor:
        z = _rms_fp32(x)
        if self.groups == 1:
            norm = z * self.weight
        else:
            norm = torch.cat(
                [rows * w for rows, w in zip(z.split(order.counts), self.weight.chunk(self.groups), strict=True)]
            )
        return norm.to(self.out_dtype or x.dtype)


def _linear(in_channels: int, out_channels: int, groups: int = 1, dtype: torch.dtype = torch.bfloat16) -> nn.Linear:
    return nn.Linear(in_channels, groups * out_channels, bias=False, dtype=dtype)


def _rotate(x: torch.Tensor, trig: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    sine, cosine = trig
    half = sine.size(-1)
    left, right, rest = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((left * cosine - right * sine, left * sine + right * cosine, rest), dim=-1).bfloat16()


class _Attention(nn.Module):
    def __init__(self, cfg: Magi2Architecture, groups: int):
        super().__init__()
        self.groups = groups
        self.head_dim = cfg.head_dim
        self.q_width = cfg.query_heads * cfg.head_dim
        self.kv_width = cfg.kv_heads * cfg.head_dim
        self.pre_norm = _Norm(cfg.hidden, groups)
        self.linear_qkv = _linear(cfg.hidden, self.q_width + 2 * self.kv_width, groups)
        self.linear_proj = _linear(self.q_width, cfg.hidden, groups)
        self.linear_g = _linear(cfg.hidden, cfg.query_heads, groups, torch.float32)
        self.sinks = nn.Parameter(torch.zeros(cfg.query_heads, dtype=torch.float32))
        self.q_norm = _Norm(cfg.head_dim, groups, torch.float32)
        self.k_norm = _Norm(cfg.head_dim, groups, torch.float32)

    def forward(self, x: torch.Tensor, order: _ModalityOrder, trig: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        z = self.pre_norm(x, order)
        qkv = project_by_modality(self.linear_qkv, z, order.counts, self.groups)
        q, k, v = (
            t.unflatten(-1, (-1, self.head_dim)) for t in qkv.split((self.q_width, self.kv_width, self.kv_width), -1)
        )
        q = _rotate(self.q_norm(q, order)[order.restore], trig)
        k = _rotate(self.k_norm(k, order)[order.restore], trig)
        attended = attention_with_sinks(q, k, v[order.restore], self.sinks)[order.sort]
        gate = project_by_modality(self.linear_g, z.float(), order.counts, self.groups).sigmoid().unsqueeze(-1)
        attenuated = (attended.float() * gate).flatten(1).to(z.dtype)
        return project_by_modality(self.linear_proj, attenuated, order.counts, self.groups)


def _swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = gate.clamp(max=7)
    return (gate * (1.702 * gate).sigmoid() * (up.clamp(-7, 7) + 1)).to(gate_up.dtype)


class _Dense(nn.Module):
    def __init__(self, hidden: int, intermediate: int, groups: int):
        super().__init__()
        self.groups = groups
        self.pre_norm = _Norm(hidden, groups)
        self.gate_up_proj = _linear(hidden, 2 * intermediate, groups)
        self.down_proj = _linear(intermediate, hidden, groups)

    def forward(self, x: torch.Tensor, order: _ModalityOrder) -> torch.Tensor:
        z = self.pre_norm(x, order)
        hidden = _swiglu(project_by_modality(self.gate_up_proj, z, order.counts, self.groups))
        return project_by_modality(self.down_proj, hidden, order.counts, self.groups)


class _Router(nn.Module):
    def __init__(self, cfg: Magi2Experts):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cfg.heads * cfg.count, cfg.width // cfg.heads, dtype=torch.float32))
        self.register_buffer("expert_bias", torch.zeros(cfg.heads * cfg.count, dtype=torch.float32))


class _RoutedExperts(nn.Module):
    def __init__(self, cfg: Magi2Experts):
        super().__init__()
        self.cfg = cfg
        head_width = cfg.width // cfg.heads
        self.router = _Router(cfg)
        self.W_gate_up = nn.Parameter(
            torch.empty(cfg.heads * cfg.count, 2 * cfg.intermediate, head_width, dtype=torch.bfloat16)
        )
        self.W_down = nn.Parameter(
            torch.empty(cfg.heads * cfg.count, head_width, cfg.intermediate, dtype=torch.bfloat16)
        )

    def _mix_experts(self, tokens: torch.Tensor, head: int) -> torch.Tensor:
        cfg = self.cfg
        bank = slice(head * cfg.count, (head + 1) * cfg.count)
        scores = F.linear(tokens.float(), self.router.weight[bank]).sigmoid()
        ids = (scores + self.router.expert_bias[bank]).topk(cfg.top_k, dim=-1).indices
        probabilities = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * cfg.scale

        experts, order = ids.flatten().sort(stable=True)
        offsets = torch.searchsorted(experts, torch.arange(cfg.count, device=tokens.device), right=True, out_int32=True)
        inputs = tokens[order // cfg.top_k]
        gate_up = F.grouped_mm(inputs, self.W_gate_up[bank].transpose(1, 2), offs=offsets)
        values = F.grouped_mm(_swiglu(gate_up), self.W_down[bank].transpose(1, 2), offs=offsets)
        by_token = values[order.argsort()].view(tokens.size(0), cfg.top_k, -1)
        return (by_token.float() * probabilities.unsqueeze(-1)).sum(dim=1).to(tokens.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A single full-sequence FP32 gate would take 46 GiB at 540p. Checkpoint
        # each head in 4096-token chunks to bound the gate to 256 MiB in backward.
        heads = []
        for head, rows in enumerate(x.chunk(self.cfg.heads, dim=-1)):
            chunks = []
            for part in rows.split(4096):
                if torch.is_grad_enabled():
                    y = checkpoint(self._mix_experts, part, head, use_reentrant=False, preserve_rng_state=False)
                else:
                    y = self._mix_experts(part, head)
                chunks.append(y)
            heads.append(torch.cat(chunks))
        return torch.cat(heads, dim=-1)


class _MoE(nn.Module):
    def __init__(self, cfg: Magi2Architecture):
        super().__init__()
        c, e = cfg.hidden, cfg.experts
        self.pre_norm = _Norm(c, 3)
        self.split_linear = _linear(c, e.width)
        self.merge_linear = _linear(e.width, c)
        self.moe_mlp = _RoutedExperts(e)
        self.shared_gate_up_proj = _linear(c, 2 * e.shared_intermediate)
        self.shared_down_proj = _linear(e.shared_intermediate, c)
        self.modality_gate_up_proj = _linear(c, 2 * e.modality_intermediate, 3)
        self.modality_down_proj = _linear(e.modality_intermediate, c, 3)

    def forward(self, x: torch.Tensor, order: _ModalityOrder) -> torch.Tensor:
        z = self.pre_norm(x, order)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(z)))
        shared = self.shared_down_proj(_swiglu(self.shared_gate_up_proj(z)))
        hidden = _swiglu(project_by_modality(self.modality_gate_up_proj, z, order.counts, 3))
        specific = project_by_modality(self.modality_down_proj, hidden, order.counts, 3)
        return routed + (shared + specific)


class _HyperConnection(nn.Module):
    def __init__(self, cfg: Magi2Architecture, groups: int):
        super().__init__()
        n = cfg.streams
        self.streams, self.groups = n, groups
        self.proj = _linear(n * cfg.hidden, n * (n + 2), groups, torch.float32)
        self.bias = nn.Parameter(torch.zeros(n * (n + 2), dtype=torch.float32))

    def forward(self, streams: torch.Tensor, order: _ModalityOrder) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.streams
        z = _rms_fp32(streams.flatten(1))
        coeffs = project_by_modality(self.proj, z, order.counts, self.groups) + self.bias
        pre, post, res = coeffs.split((n, n, n * n), dim=-1)
        mix = res.unflatten(-1, (n, n)).softmax(dim=-1) + 1e-12
        for _ in range(20):
            mix = mix / (mix.sum(dim=-2, keepdim=True) + 1e-12)
            mix = mix / (mix.sum(dim=-1, keepdim=True) + 1e-12)
        dtype = streams.dtype
        combined = torch.einsum("tn,tnc->tc", pre.sigmoid().to(dtype).float(), streams.float()).to(dtype)
        return combined, (2 * post.sigmoid()).to(dtype), mix.to(dtype)

    @staticmethod
    def combine(streams: torch.Tensor, branch: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        residual = torch.bmm(mix.float(), streams.float())
        return (residual + post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)).to(streams.dtype)


class Magi2TransformerLayer(nn.Module):
    """Mix the residual streams around the attention and feed-forward branches."""

    def __init__(self, cfg: Magi2Architecture, layer: int):
        super().__init__()
        groups = 3 if layer in cfg.modality_layers else 1
        self.attention = _Attention(cfg, groups)
        self.mlp = _MoE(cfg) if layer in cfg.expert_layers else _Dense(cfg.hidden, cfg.dense_intermediate, groups)
        self.mhc_attn = _HyperConnection(cfg, groups)
        self.mhc_mlp = _HyperConnection(cfg, groups)

    def forward(
        self, streams: torch.Tensor, order: _ModalityOrder, trig: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        """Update ordered video, audio and text streams with shared sequence attention."""
        z, post, mix = self.mhc_attn(streams, order)
        streams = self.mhc_attn.combine(streams, self.attention(z, order, trig), post, mix)
        z, post, mix = self.mhc_mlp(streams, order)
        return self.mhc_mlp.combine(streams, self.mlp(z, order), post, mix)


class _Rope(nn.Module):
    def __init__(self, bands: int):
        super().__init__()
        self.register_buffer("bands", magi2_rope_bands(bands).to(torch.get_default_device()), persistent=False)

    def forward(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        text_axis, positions, size, reference = coords.split((1, 3, 3, 3), dim=-1)
        delta = size - 1
        both_single = (size == 1) & (reference == 1)
        scale = torch.where(both_single, 1.0, (reference - 1) / torch.where(both_single, 1.0, delta))
        center = F.pad(0.5 * delta[:, 1:], (1, 0))
        four_axes = torch.cat((text_axis, (positions - center) * scale), dim=-1)
        phase = (four_axes.unsqueeze(-1) * self.bands).flatten(1).unsqueeze(1)
        return phase.sin(), phase.cos()


class _InputAdapter(nn.Module):
    def __init__(self, cfg: Magi2Architecture):
        super().__init__()
        width = cfg.hidden * cfg.streams
        self.video_embedder = nn.Linear(cfg.video_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(cfg.audio_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(cfg.text_channels, width, dtype=torch.float32)
        self.rope = _Rope(cfg.rope_bands)

    def forward(self, x: torch.Tensor, text: torch.Tensor, order: _ModalityOrder) -> torch.Tensor:
        v, a, _ = x[order.sort].split(order.counts)
        return torch.cat(
            (
                self.video_embedder(v[:, : self.video_embedder.in_features].float()),
                self.audio_embedder(a[:, : self.audio_embedder.in_features].float()),
                self.text_embedder(text.float()),
            )
        ).bfloat16()


class _OutputAdapter(nn.Module):
    def __init__(self, cfg: Magi2Architecture):
        super().__init__()
        width = cfg.hidden * cfg.streams
        self.final_linear_video = _linear(width, cfg.video_channels, dtype=torch.float32)
        self.final_linear_audio = _linear(width, cfg.audio_channels, dtype=torch.float32)
        self.channels = max(cfg.video_channels, cfg.audio_channels)

    def forward(self, streams: torch.Tensor, order: _ModalityOrder) -> torch.Tensor:
        v, a, t = streams.flatten(1).split(order.counts)
        v = self.final_linear_video(_rms_fp32(v))
        a = self.final_linear_audio(_rms_fp32(a))
        ordered = torch.cat(
            (
                F.pad(v, (0, self.channels - v.size(-1))),
                F.pad(a, (0, self.channels - a.size(-1))),
                v.new_zeros(t.size(0), self.channels),
            )
        )
        return ordered[order.restore]


class Magi2ForTraining(NonDiffusersModelBase):
    """Differentiable actor for a packed MAGI-2 text, video and audio sequence."""

    _no_split_modules = ["Magi2TransformerLayer"]
    _supports_gradient_checkpointing = True

    def __init__(self, architecture: Magi2Architecture):
        super().__init__()
        self.config = PretrainedConfig(
            _class_name=type(self).__name__, tie_word_embeddings=False, arch_config=asdict(architecture)
        )
        self.streams = architecture.streams
        self.pre_adapter = _InputAdapter(architecture)
        self.post_adapter = _OutputAdapter(architecture)
        self.block = nn.Module()
        self.block.layers = nn.ModuleList(Magi2TransformerLayer(architecture, i) for i in range(architecture.layers))

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "Magi2ForTraining":
        """Require the engine's indexed, rank-local loading path for the actor."""
        raise NotImplementedError("Use the MAGI-2 FSDP2 load plan to load the actor checkpoint.")

    def reset_buffers(self) -> None:
        """Restore nonpersistent RoPE frequencies after materializing the actor with to_empty."""
        bands = self.pre_adapter.rope.bands
        bands.copy_(magi2_rope_bands(bands.numel()))

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Return FP32 per-token velocities in input order with zeros on text and padded rows.

        x and time_features have one row per input token. coords has columns
        for text position, three spatial/temporal coordinates, grid shape and
        reference grid shape. text has one feature row per valid text token.
        """
        if not 0 < valid <= min(x.size(0), coords.size(0), modality.size(0), time_features.size(0)):
            raise ValueError("MAGI-2 requires x, coords, modality and time_features to cover all valid rows")
        order = _ModalityOrder.from_labels(modality[:valid])
        _, _, text_rows = order.counts
        if text.shape[0] != text_rows:
            raise ValueError("MAGI-2 text features do not match the valid text rows")
        trig = self.pre_adapter.rope(coords[:valid].float())
        hidden = self.pre_adapter(x[:valid], text, order)
        if time_features.size(-1) > hidden.size(-1):
            raise ValueError("MAGI-2 time_features cannot exceed the packed hidden width")
        time = time_features[:valid][order.sort].to(hidden.dtype)
        streams = torch.cat((time, hidden[:, time.size(-1) :]), dim=-1).unflatten(-1, (self.streams, -1))
        del hidden
        # A layer checkpoint still saves all four residual streams (over 2 GiB
        # at 540p). Keep only those inputs on the host while the next layers run.
        offload = self.gradient_checkpointing and torch.is_grad_enabled()
        with torch.autograd.graph.save_on_cpu() if offload else nullcontext():
            for layer in self.block.layers:
                streams = self._checkpointed_call(layer, streams, order, trig)
            output = self._checkpointed_call(self.post_adapter, streams, order)
        return F.pad(output, (0, 0, 0, x.shape[0] - valid))
