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

"""MiniMax-H3 T2VA rollout rows to VeOmni native DiT and back."""

from __future__ import annotations

import torch
from diffusers import MiniMaxH3Transformer3DModel

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import h3_ulysses_forward

FUSED_TARGETS = {
    "qkv_proj": ("to_q", "to_k", "to_v"),
    "out_proj": ("out_proj",),
    "fc1": ("fc1_0", "fc1_1"),
    "fc2": ("fc2",),
}


class MiniMaxH3VeOmniMixin:
    """VeOmni engine hooks for the registered H3 FlowGRPO adapter."""

    @classmethod
    def validate_engine_config(cls, engine_config) -> None:
        """Keep H3 timestep and position metadata in FP32 through the native forward."""
        if (
            engine_config.strategy == "veomni"
            and engine_config.mixed_precision
            and engine_config.mixed_precision_cast_forward_inputs
            and engine_config.mixed_precision_param_dtype in ("bfloat16", "float16", "half")
        ):
            raise ValueError(
                "MiniMax H3 requires FP32 timesteps and positions. Set "
                "veomni_config.mixed_precision_cast_forward_inputs=False for actor and ref."
            )

    @classmethod
    def veomni_export_fp32_module_names(cls, transformer: torch.nn.Module) -> set[str]:
        """Discover the native transformer's FP32 projections before FSDP wrapping."""
        from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import MiniMaxH3FP32Linear

        return {name for name, layer in transformer.named_modules() if isinstance(layer, MiniMaxH3FP32Linear)}

    @staticmethod
    def veomni_export_weight_keys(params: dict[str, torch.Tensor], module: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Strip the H3 training wrapper's leading ``dit.`` from rollout weight names."""
        return {name.removeprefix("dit."): tensor for name, tensor in params.items()}

    @staticmethod
    def _predict_velocities(
        module: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        *,
        sp_size: int | None,
        target_only_trajectory: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Inspect the base type but run the forward through the original FSDP/LoRA wrapper.
        base = getattr(module, "_fsdp_wrapped_module", module)
        base = getattr(base, "_orig_mod", base)
        if hasattr(base, "get_base_model"):
            base = base.get_base_model()
        if isinstance(base, MiniMaxH3Transformer3DModel):
            return h3_ulysses_forward(module, inputs, sp_size)

        from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.modeling_minimax_h3_transformer import (
            MiniMaxH3DiTModel,
        )

        if isinstance(base, MiniMaxH3DiTModel):
            return predict_row_velocities(module, inputs, target_only_trajectory=target_only_trajectory)
        raise TypeError(f"Unsupported MiniMax H3 transformer: {type(base).__name__}")


def predict_row_velocities(module, inputs, *, target_only_trajectory=False):
    """Replay trajectories with a shared layout in one wrapped DiT forward."""
    if target_only_trajectory:
        raise ValueError("VeOmni H3 T2VA replay does not support target-only trajectories.")

    from veomni.models.diffusers.minimax_h3.minimax_h3_core.minimax_h3_dit import pack_audio, patchify_video

    video, audio, text = (inputs[key] for key in ("hidden_states", "audio_hidden_states", "encoder_hidden_states"))
    batch = video.size(0)
    if not batch or audio.size(0) != batch or text.size(0) != batch:
        raise ValueError("H3 velocity replay requires the same nonempty video, audio and text batch.")
    positions = inputs["position_ids"]
    length = len(positions)
    vi, ai, ti = (inputs[key].long() for key in ("video_indices", "audio_indices", "text_indices"))
    if (vi.numel(), ai.numel(), ti.numel()) != (video.size(1), audio.size(1), text.size(1)):
        raise ValueError("H3 velocity replay row counts disagree with the three modality index arrays.")

    def segment(n):
        bounds = (0, n)
        return {"cu_seqlens_q": vi.new_tensor(bounds, dtype=torch.int32), "cu_seqlens_host": bounds, "max_seqlen_q": n}

    video_rows = video.new_zeros(batch, length, video.size(-1)).index_copy_(1, vi, video)
    audio_rows = audio.new_zeros(batch, length, audio.size(-1)).index_copy_(1, ai, audio)
    # Lists select VeOmni's packed forward. It isolates attention and refiner context per trajectory.
    output = module(
        x=video_rows if batch == 1 else list(video_rows.split(1)),
        audio_x=audio_rows if batch == 1 else list(audio_rows.split(1)),
        prompt_embeds=text[0] if batch == 1 else list(text.unbind()),
        img_position_ids=positions.unsqueeze(0),
        unique_timesteps=inputs["timestep"],
        inverse_indices=inputs["timestep_indices"],
        token_tags=inputs["token_tags"],
        img_pos_info={"position_ids": vi},
        audio_pos_info={"position_ids": ai},
        text_pos_info={"position_ids": ti},
        img_pos_for_infer_output_info={"position_ids": vi},
        packed_seq_params=segment(length),
        refiner_packed_seq_params=segment(ti.numel()),
        # These shapes are consumed only by the final unpatchify/unpack. The actual
        # spatial and temporal coordinates went into the DiT through img_position_ids.
        video_latent_shape=(vi.numel(), 1, 1),
        audio_latent_shape=(1, ai.numel()),
        skip_mask_out_condition=True,
    )
    video_pred, audio_pred = output.predictions
    if batch == 1:
        return -patchify_video(video_pred).unsqueeze(0), -pack_audio(audio_pred).unsqueeze(0)
    return -torch.stack([patchify_video(v) for v in video_pred]), -torch.stack([pack_audio(a) for a in audio_pred])


def map_fused_lora(tensors, targets, component, arch):
    """Convert native PEFT matrices into vLLM logical Q/K/V and gate/up slices."""
    mapped = {}
    pairs = {}
    for name, tensor in tensors.items():
        path, _, weight = name.rpartition(".")
        path, _, kind = path.rpartition(".")
        if not path or weight != "weight" or kind not in ("lora_A", "lora_B"):
            raise ValueError(f"Unexpected H3 adapter tensor {name}")
        path = path.removeprefix("transformer.").removeprefix("base_model.model.").removeprefix("dit.")
        parent, _, leaf = path.rpartition(".")
        if leaf not in targets or not parent.startswith(("blocks.", "token_refiner.blocks.")):
            raise ValueError(f"Unbound H3 LoRA target {name}")
        if tensor.ndim != 2:
            raise ValueError(f"Expected a matrix for H3 LoRA tensor {name}, got {tuple(tensor.shape)}")
        pair = pairs.setdefault(path, {})
        if kind in pair:
            raise ValueError(f"Duplicate H3 LoRA tensor for {path}.{kind}: {name}")
        pair[kind] = tensor

    heads, dim = arch.num_attention_heads, arch.attention_head_dim
    hidden, ffn = arch.hidden_size, arch.ffn_hidden_size
    widths = {
        "qkv_proj": (hidden, 3 * heads * dim),
        "out_proj": (heads * dim, hidden),
        "fc1": (hidden, 2 * ffn),
        "fc2": (ffn, hidden),
    }
    if not pairs or any(len(pair) != 2 for pair in pairs.values()):
        raise ValueError("H3 adapter sync requires an A/B pair for each supplied module.")
    for path, pair in pairs.items():
        parent, _, leaf = path.rpartition(".")
        a, b = pair["lora_A"], pair["lora_B"]
        in_features, out_features = widths[leaf]
        rank = a.size(0)
        if not rank or a.size(1) != in_features or b.shape != (out_features, rank):
            raise ValueError(f"Invalid H3 LoRA shapes for {path}: A={tuple(a.shape)}, B={tuple(b.shape)}")
        if leaf == "qkv_proj":
            parts = [p.reshape(heads * dim, rank) for p in b.reshape(heads, 3, dim, rank).unbind(1)]
        elif leaf == "fc1":
            parts = b.chunk(2, dim=0)
        else:
            parts = (b,)
        for target, part in zip(FUSED_TARGETS[leaf], parts, strict=True):
            prefix = f"{component}.{parent}.{target}"
            mapped[f"{prefix}.lora_A.weight"] = a.contiguous()
            mapped[f"{prefix}.lora_B.weight"] = part.contiguous()
    return mapped
