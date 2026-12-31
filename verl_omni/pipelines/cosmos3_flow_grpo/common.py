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
"""Shared geometry, FlowMatch SDE schedule, prompt, mRoPE, and LoRA helpers for Cosmos3 FlowGRPO."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

__all__ = [
    "COSMOS3_DIFFUSERS_TO_VLLM_LORA_PROJ",
    "COSMOS3_DIFFUSERS_TO_VLLM_LORA_REGEX",
    "COSMOS3_DURATION_TEMPLATE",
    "COSMOS3_IMAGE_RESOLUTION_TEMPLATE",
    "COSMOS3_INVERSE_DURATION_TEMPLATE",
    "COSMOS3_INVERSE_IMAGE_RESOLUTION_TEMPLATE",
    "COSMOS3_INVERSE_RESOLUTION_TEMPLATE",
    "COSMOS3_LATENT_PATCH_SIZE",
    "COSMOS3_LORA_TARGET_MODULES",
    "COSMOS3_RESOLUTION_TEMPLATE",
    "COSMOS3_SPATIAL_DIVISOR",
    "COSMOS3_SYSTEM_PROMPT",
    "COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL",
    "COSMOS3_T2I_SYSTEM_PROMPT",
    "COSMOS3_TOKEN_ID_NATIVE_KEY",
    "COSMOS3_VAE_SPATIAL_FACTOR",
    "COSMOS3_VAE_TEMPORAL_FACTOR",
    "COSMOS3_VLLM_LORA_TARGET_REGEX",
    "apply_cosmos3_metadata_templates",
    "build_cosmos3_flow_schedule",
    "build_cosmos3_transformer_inputs",
    "configure_cosmos3_scheduler",
    "format_cosmos3_prompts",
    "get_3d_mrope_ids_text_tokens",
    "get_3d_mrope_ids_vae_tokens",
    "is_cosmos3_cfg_active",
    "map_cosmos3_lora_tensors",
    "map_cosmos3_lora_update_to_engine",
    "normalize_cosmos3_token_ids",
    "pad_token_ids_to_length",
    "resolve_cosmos3_flow_shift",
    "resolve_cosmos3_guidance_interval",
    "resolve_cosmos3_guidance_scale",
    "snap_cosmos3_geometry",
    "tokenize_cosmos3_prompt",
    "unpad_token_ids",
    "validate_cosmos3_lora_target_modules",
]

COSMOS3_VAE_SPATIAL_FACTOR = 16
COSMOS3_VAE_TEMPORAL_FACTOR = 4
COSMOS3_LATENT_PATCH_SIZE = 2
COSMOS3_SPATIAL_DIVISOR = COSMOS3_VAE_SPATIAL_FACTOR * COSMOS3_LATENT_PATCH_SIZE

COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL: tuple[float, float] = (400.0, 1000.0)
COSMOS3_T2I_DEFAULT_FLOW_SHIFT = 3.0
COSMOS3_I2V_DEFAULT_FLOW_SHIFT = 10.0

# Match NVIDIA's training prompts verbatim (intentional "give" spelling).
COSMOS3_SYSTEM_PROMPT = "You are a helpful assistant who will generate videos from a give prompt."
COSMOS3_T2I_SYSTEM_PROMPT = "You are a helpful assistant who will generate images from a give prompt."
COSMOS3_DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
COSMOS3_RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."
COSMOS3_IMAGE_RESOLUTION_TEMPLATE = "This image is of {height}x{width} resolution."
COSMOS3_INVERSE_DURATION_TEMPLATE = "The video is not {duration:.1f} seconds long and is not of {fps:.0f} FPS."
COSMOS3_INVERSE_RESOLUTION_TEMPLATE = "This video is not of {height}x{width} resolution."
COSMOS3_INVERSE_IMAGE_RESOLUTION_TEMPLATE = "This image is not of {height}x{width} resolution."

COSMOS3_TOKEN_ID_NATIVE_KEY = "cosmos3_token_id_native"

COSMOS3_LORA_TARGET_MODULES: frozenset[str] = frozenset(
    {
        "add_q_proj",
        "add_k_proj",
        "add_v_proj",
        "to_add_out",
        "mlp_moe_gen.gate_proj",
        "mlp_moe_gen.up_proj",
        "mlp_moe_gen.down_proj",
    }
)
COSMOS3_DIFFUSERS_TO_VLLM_LORA_PROJ: dict[str, str] = {
    "add_q_proj": "to_q",
    "add_k_proj": "to_k",
    "add_v_proj": "to_v",
    "to_add_out": "to_out",
}
COSMOS3_DIFFUSERS_TO_VLLM_LORA_REGEX: dict[str, str] = {
    "add_q_proj": r"cross_attention\.to_q",
    "add_k_proj": r"cross_attention\.to_k",
    "add_v_proj": r"cross_attention\.to_v",
    "to_add_out": r"cross_attention\.to_out",
    "mlp_moe_gen.gate_proj": r"gen_layers\.\d+\.mlp\.gate_proj",
    "mlp_moe_gen.up_proj": r"gen_layers\.\d+\.mlp\.up_proj",
    "mlp_moe_gen.down_proj": r"gen_layers\.\d+\.mlp\.down_proj",
}
COSMOS3_VLLM_LORA_TARGET_REGEX: tuple[str, ...] = (
    r"cross_attention\.to_q",
    r"cross_attention\.to_k",
    r"cross_attention\.to_v",
    r"cross_attention\.to_out",
)

_LORA_KEY_RE = re.compile(
    r"^(?:transformer\.)?(?:base_model\.model\.)?(?:transformer\.)?(?:model\.)?"
    r"layers\.(\d+)\."
    r"(?:self_attn\.(add_q_proj|add_k_proj|add_v_proj|to_add_out)|mlp_moe_gen\.(gate_proj|up_proj|down_proj))\."
    r"(lora_A|lora_B)(?:\.[^.]+)?\.(weight|bias)$"
)
_VISION_START_TOKEN = "<|vision_start|>"


def snap_cosmos3_geometry(
    height: int,
    width: int,
    num_frames: int,
    *,
    task: str,
    spatial_divisor: int = COSMOS3_SPATIAL_DIVISOR,
    temporal_factor: int = COSMOS3_VAE_TEMPORAL_FACTOR,
) -> tuple[int, int, int]:
    """Snap Cosmos3 canvas dimensions to multiples of 32 and I2V frames to ``4k + 1``.

    Args:
        height: Requested pixel height.
        width: Requested pixel width.
        num_frames: Requested pixel frame count.
        task: Normalized task (``"t2i"`` or ``"i2v"``).
        spatial_divisor: Spatial alignment divisor (default 32 = 16 VAE * 2 patch).
        temporal_factor: Causal VAE temporal compression factor (default 4).

    Returns:
        ``(snapped_height, snapped_width, snapped_num_frames)``.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Cosmos3 height and width must be positive, got {height}x{width}.")
    if spatial_divisor <= 0 or temporal_factor <= 0:
        raise ValueError(
            f"Cosmos3 spatial_divisor and temporal_factor must be positive, got {spatial_divisor}, {temporal_factor}."
        )
    snapped_h = max(spatial_divisor, math.ceil(int(height) / spatial_divisor) * spatial_divisor)
    snapped_w = max(spatial_divisor, math.ceil(int(width) / spatial_divisor) * spatial_divisor)

    if task == "t2i":
        return snapped_h, snapped_w, 1
    if task != "i2v":
        raise ValueError(f"Unsupported Cosmos3 task={task!r}; expected 't2i' or 'i2v'.")
    if int(num_frames) <= 1:
        raise ValueError(
            f"Cosmos3 first-frame I2V requires num_frames >= {temporal_factor + 1} "
            f"(at least one generated latent frame after frame 0), got {num_frames}."
        )
    latent_frames = max(1, math.ceil((int(num_frames) - 1) / temporal_factor))
    snapped_frames = latent_frames * temporal_factor + 1
    return snapped_h, snapped_w, snapped_frames


def build_cosmos3_flow_schedule(
    num_inference_steps: int,
    flow_shift: float,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the shared ``[1.0 -> 0.0]`` shifted flow-matching schedule in FP32.

    Starts at exact ``sigma = 1.0`` so ``FlowMatchSDEDiscreteScheduler`` activates its
    step-0 singularity guard instead of amplifying ``sqrt(sigma / (1 - sigma))``.
    Never loads Cosmos3's Karras ``UniPCMultistepScheduler`` JSON (``sigma_max=200.0``).

    Args:
        num_inference_steps: Number of denoising steps ``N >= 1``.
        flow_shift: Positive flow shift ``s > 0`` (e.g. 3.0 for T2I, 10.0-12.0 for I2V).
        device: Target torch device for the returned tensors.

    Returns:
        ``(sigmas, timesteps)`` with shapes ``[N + 1]`` (ending at ``0.0``) and ``[N]``
        scaled to ``[0, 1000]``.
    """
    steps = int(num_inference_steps)
    shift = float(flow_shift)
    if steps < 1:
        raise ValueError(f"Cosmos3 num_inference_steps must be >= 1, got {steps}.")
    if not math.isfinite(shift) or shift <= 0.0:
        raise ValueError(f"Cosmos3 flow_shift must be finite and positive, got {shift}.")

    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64, device=device)[:-1]
    sigmas_core = (shift * base) / (1.0 + (shift - 1.0) * base)
    sigmas_core = sigmas_core.to(torch.float32)
    sigmas_core[0] = 1.0
    timesteps = sigmas_core * 1000.0
    sigmas = torch.cat([sigmas_core, torch.zeros(1, dtype=torch.float32, device=device)], dim=0)
    return sigmas, timesteps


def configure_cosmos3_scheduler(
    scheduler: FlowMatchSDEDiscreteScheduler,
    num_inference_steps: int,
    flow_shift: float,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Install the Cosmos3 ``[1.0 -> 0.0]`` shifted flow grid onto an SDE scheduler."""
    sigmas, timesteps = build_cosmos3_flow_schedule(num_inference_steps, flow_shift, device=device)
    scheduler.num_inference_steps = int(num_inference_steps)
    scheduler.sigmas = sigmas
    scheduler.timesteps = timesteps
    scheduler._step_index = None
    scheduler._begin_index = None
    return sigmas, timesteps


def resolve_cosmos3_flow_shift(pipeline_config: Any, *, task: str) -> float:
    """Resolve flow shift from pipeline config or sampling extra args.

    Reads ``flow_shift`` first and falls back to ``video_flow_shift`` for both
    ``t2i`` and ``i2v`` because ``DiffusionPipelineConfig`` exposes
    ``video_flow_shift`` (default ``12.0``) as its Hydra schema field. T2I
    recipes must explicitly set ``video_flow_shift=3.0`` to override that
    schema default; standalone callers omitting both fields fall back to
    ``COSMOS3_T2I_DEFAULT_FLOW_SHIFT`` (3.0) or
    ``COSMOS3_I2V_DEFAULT_FLOW_SHIFT`` (10.0).
    """
    for attr in ("flow_shift", "video_flow_shift"):
        value = (
            pipeline_config.get(attr) if isinstance(pipeline_config, Mapping) else getattr(pipeline_config, attr, None)
        )
        if value is not None:
            shift = float(value)
            if not math.isfinite(shift) or shift <= 0:
                raise ValueError(f"Cosmos3 {attr} must be finite and positive, got {value!r}.")
            return shift
    return COSMOS3_T2I_DEFAULT_FLOW_SHIFT if task == "t2i" else COSMOS3_I2V_DEFAULT_FLOW_SHIFT


def resolve_cosmos3_guidance_scale(pipeline_config: Any, *, default: float = 1.0) -> float:
    """Resolve guidance scale, preferring ``guidance_scale`` over ``true_cfg_scale``."""
    if isinstance(pipeline_config, Mapping):
        guidance_scale = pipeline_config.get("guidance_scale", None)
        true_cfg_scale = pipeline_config.get("true_cfg_scale", None)
    else:
        guidance_scale = getattr(pipeline_config, "guidance_scale", None)
        true_cfg_scale = getattr(pipeline_config, "true_cfg_scale", None)
    if guidance_scale is not None:
        return float(guidance_scale)
    if true_cfg_scale is not None:
        return float(true_cfg_scale)
    return float(default)


def resolve_cosmos3_guidance_interval(
    task: str,
    configured: Any = None,
    *,
    explicitly_set: bool = False,
) -> tuple[float, float] | None:
    """Resolve the closed ``[lo, hi]`` CFG timestep window shared by rollout and actor."""
    if configured is None:
        if explicitly_set:
            return None
        return COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL if task == "t2i" else None
    if isinstance(configured, Sequence) and not isinstance(configured, str):
        if len(configured) == 0:
            return None
        if len(configured) == 2:
            lo, hi = float(configured[0]), float(configured[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"Cosmos3 guidance_interval bounds must be finite with lo <= hi, got {(lo, hi)}.")
            return (lo, hi)
    raise ValueError(f"Cosmos3 guidance_interval must be None or a 2-element sequence, got {configured!r}.")


def is_cosmos3_cfg_active(
    timestep: float | torch.Tensor,
    guidance_scale: float,
    guidance_interval: tuple[float, float] | None,
) -> bool:
    """Return whether CFG is active at ``timestep`` under the closed ``[lo, hi]`` window."""
    if float(guidance_scale) <= 1.0:
        return False
    if guidance_interval is None:
        return True
    t_scalar = float(timestep.item()) if isinstance(timestep, torch.Tensor) else float(timestep)
    lo, hi = guidance_interval
    return lo <= t_scalar <= hi


def apply_cosmos3_metadata_templates(
    prompt: str,
    num_frames: int,
    frame_rate: float,
    height: int,
    width: int,
    *,
    duration_template: str | None = COSMOS3_DURATION_TEMPLATE,
    resolution_template: str | None = COSMOS3_RESOLUTION_TEMPLATE,
    force_duration_template: bool = False,
) -> str:
    """Append Cosmos3 duration and resolution metadata templates matching vLLM-Omni."""
    prompt = prompt.strip()
    if duration_template is None and resolution_template is None:
        return prompt

    parts: list[str] = []
    head = prompt.rstrip(".").strip()
    if head:
        parts.append(head)
    if duration_template is not None and (num_frames > 1 or force_duration_template):
        fps_value = float(frame_rate)
        if not math.isfinite(fps_value) or fps_value <= 0:
            raise ValueError(f"Cosmos3 frame_rate must be finite and positive, got {frame_rate!r}.")
        duration = float(num_frames) / fps_value
        parts.append(duration_template.format(duration=duration, fps=fps_value).rstrip("."))
    if resolution_template is not None:
        parts.append(resolution_template.format(height=int(height), width=int(width)).rstrip("."))
    if not parts:
        return ""
    return ". ".join(parts) + "."


def format_cosmos3_prompts(
    prompt: str,
    negative_prompt: str,
    *,
    task: str,
    height: int,
    width: int,
    num_frames: int,
    frame_rate: float,
    use_duration_template: bool = False,
    use_resolution_template: bool = False,
    negative_metadata_mode: str = "inverse",
) -> tuple[str, str]:
    """Format positive and negative text prompts using snapped geometry and explicit flags."""
    mode = negative_metadata_mode.strip().lower()
    if mode not in {"none", "same", "inverse"}:
        raise ValueError(f"Cosmos3 negative_metadata_mode must be 'none', 'same', or 'inverse', got {mode!r}.")

    is_t2i = task == "t2i"
    dur_tmpl = COSMOS3_DURATION_TEMPLATE if (use_duration_template and not is_t2i) else None
    if use_resolution_template:
        res_tmpl = COSMOS3_IMAGE_RESOLUTION_TEMPLATE if is_t2i else COSMOS3_RESOLUTION_TEMPLATE
    else:
        res_tmpl = None

    formatted_pos = apply_cosmos3_metadata_templates(
        prompt,
        num_frames,
        frame_rate,
        height,
        width,
        duration_template=dur_tmpl,
        resolution_template=res_tmpl,
    )

    if mode == "none":
        neg_dur_tmpl = None
        neg_res_tmpl = None
    elif mode == "same":
        neg_dur_tmpl = dur_tmpl
        neg_res_tmpl = res_tmpl
    else:
        neg_dur_tmpl = COSMOS3_INVERSE_DURATION_TEMPLATE if dur_tmpl else None
        if res_tmpl is None:
            neg_res_tmpl = None
        elif is_t2i:
            neg_res_tmpl = COSMOS3_INVERSE_IMAGE_RESOLUTION_TEMPLATE
        else:
            neg_res_tmpl = COSMOS3_INVERSE_RESOLUTION_TEMPLATE

    formatted_neg = apply_cosmos3_metadata_templates(
        negative_prompt,
        num_frames,
        frame_rate,
        height,
        width,
        duration_template=neg_dur_tmpl,
        resolution_template=neg_res_tmpl,
        force_duration_template=(mode == "inverse" and neg_dur_tmpl is not None),
    )
    return formatted_pos, formatted_neg


def normalize_cosmos3_token_ids(tokenized_output: object) -> list[int]:
    """Normalize any Hugging Face tokenizer output into a flat ``list[int]``."""
    token_ids = tokenized_output
    while True:
        if isinstance(token_ids, Mapping) and "input_ids" in token_ids:
            token_ids = token_ids["input_ids"]
        elif hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        elif hasattr(token_ids, "ids"):
            token_ids = token_ids.ids
        elif hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        elif isinstance(token_ids, tuple):
            token_ids = list(token_ids)
        elif isinstance(token_ids, list) and len(token_ids) == 1:
            first = token_ids[0]
            if isinstance(first, list | tuple):
                token_ids = list(first)
            elif hasattr(first, "ids") or hasattr(first, "input_ids"):
                token_ids = first
            elif hasattr(first, "tolist"):
                first_list = first.tolist()
                if isinstance(first_list, list | tuple):
                    token_ids = list(first_list)
                else:
                    break
            else:
                break
        else:
            break

    if not isinstance(token_ids, list):
        raise TypeError(f"Cosmos3 tokenizer must return list-like token IDs, got {type(token_ids).__name__}.")
    return [int(token.item() if hasattr(token, "item") else token) for token in token_ids]


def tokenize_cosmos3_prompt(
    tokenizer: Any,
    text: str,
    *,
    max_sequence_length: int,
    use_system_prompt: bool = False,
    system_prompt: str | None = None,
    is_t2i: bool = False,
) -> list[int]:
    """Apply Cosmos3's chat template and append ``[eos_token_id, <|vision_start|>]``.

    Reserves two trailing slots inside ``max_sequence_length`` so truncation never
    drops the EOS / vision-start framing required by the understanding branch.
    """
    if int(max_sequence_length) < 3:
        raise ValueError(f"Cosmos3 max_sequence_length must be >= 3, got {max_sequence_length}.")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            "Cosmos3 tokenizer is missing `chat_template`. "
            "Load it from <checkpoint>/text_tokenizer (actor_rollout_ref.model.tokenizer_path)."
        )

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if eos_token_id is None:
        raise ValueError("Cosmos3 tokenizer must define eos_token_id.")
    vision_start_id = tokenizer.convert_tokens_to_ids(_VISION_START_TOKEN)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if vision_start_id is None or (
        unk_token_id is not None
        and vision_start_id == unk_token_id
        and _VISION_START_TOKEN not in (getattr(tokenizer, "get_vocab", lambda: {})() or {})
    ):
        raise ValueError(f"Cosmos3 tokenizer must define {_VISION_START_TOKEN!r}.")

    conversations: list[dict[str, str]] = []
    if use_system_prompt:
        default_sys = COSMOS3_T2I_SYSTEM_PROMPT if is_t2i else COSMOS3_SYSTEM_PROMPT
        conversations.append({"role": "system", "content": system_prompt or default_sys})
    conversations.append({"role": "user", "content": text})

    token_ids = normalize_cosmos3_token_ids(
        tokenizer.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True)
    )
    max_body_tokens = int(max_sequence_length) - 2
    token_ids = token_ids[:max_body_tokens]
    token_ids.append(int(eos_token_id))
    token_ids.append(int(vision_start_id))
    return token_ids


def pad_token_ids_to_length(
    token_ids: Sequence[int] | torch.Tensor,
    max_length: int,
    *,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad one token sequence to ``[1, max_length]`` with a boolean validity mask."""
    ids = normalize_cosmos3_token_ids(token_ids)
    seq_len = len(ids)
    if seq_len == 0:
        raise ValueError("Cosmos3 token sequence must be non-empty.")
    if seq_len > int(max_length):
        raise ValueError(f"Cosmos3 token sequence length {seq_len} exceeds max_sequence_length={max_length}.")
    padded = torch.full((1, int(max_length)), int(pad_token_id), dtype=torch.long)
    mask = torch.zeros((1, int(max_length)), dtype=torch.bool)
    padded[0, :seq_len] = torch.tensor(ids, dtype=torch.long)
    mask[0, :seq_len] = True
    return padded, mask


def unpad_token_ids(padded_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Recover a single sample's unpadded 1D ``int64`` token IDs from a padded row."""
    if padded_ids.ndim != 1 or attention_mask.ndim != 1:
        raise ValueError(
            "unpad_token_ids expects 1D tensors per sample, "
            f"got ids={tuple(padded_ids.shape)}, mask={tuple(attention_mask.shape)}."
        )
    if padded_ids.shape[0] != attention_mask.shape[0]:
        raise ValueError(
            f"Padded token IDs ({padded_ids.shape[0]}) and mask ({attention_mask.shape[0]}) lengths disagree."
        )
    valid = attention_mask.to(dtype=torch.bool)
    unpadded = padded_ids[valid].to(dtype=torch.long)
    if unpadded.numel() == 0:
        raise ValueError("Cosmos3 sample has an all-False attention mask; expected at least one valid token.")
    return unpadded


def get_3d_mrope_ids_text_tokens(
    num_tokens: int,
    temporal_offset: int | float = 0,
    *,
    use_float_positions: bool = False,
) -> tuple[torch.Tensor, int | float]:
    """Generate ``[3, num_tokens]`` 3D mRoPE position IDs for Cosmos3 text tokens."""
    if use_float_positions:
        ids = torch.arange(num_tokens, dtype=torch.float32) + float(temporal_offset)
        next_offset: int | float = float(temporal_offset) + num_tokens
    else:
        ids = torch.arange(num_tokens, dtype=torch.long) + int(temporal_offset)
        next_offset = int(temporal_offset) + num_tokens
    return ids.unsqueeze(0).expand(3, -1).contiguous(), next_offset


def get_3d_mrope_ids_vae_tokens(
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_offset: int | float,
    *,
    reset_spatial_indices: bool = True,
    fps: float | None = None,
    base_fps: float = 24.0,
    temporal_compression_factor: int = COSMOS3_VAE_TEMPORAL_FACTOR,
    enable_fps_modulation: bool = True,
    start_frame_offset: int = 0,
) -> tuple[torch.Tensor, int | float]:
    """Generate ``[3, grid_t * grid_h * grid_w]`` 3D mRoPE position IDs for Cosmos3 VAE patches."""
    if int(temporal_compression_factor) <= 0:
        raise ValueError(f"Cosmos3 temporal_compression_factor must be positive, got {temporal_compression_factor!r}.")
    fps_modulation_enabled = bool(enable_fps_modulation) and fps is not None and int(grid_t) > 1
    if fps_modulation_enabled:
        fps_value = float(fps)
        base_fps_value = float(base_fps)
        if not math.isfinite(fps_value) or fps_value <= 0:
            raise ValueError(f"Cosmos3 fps must be finite and positive when fps modulation is enabled, got {fps!r}.")
        if not math.isfinite(base_fps_value) or base_fps_value <= 0:
            raise ValueError(
                f"Cosmos3 base_fps must be finite and positive when fps modulation is enabled, got {base_fps!r}."
            )
        tps = fps_value / float(temporal_compression_factor)
        base_tps = base_fps_value / float(temporal_compression_factor)
        frame_indices = torch.arange(grid_t, dtype=torch.float32)
        scaled_t = (frame_indices + float(start_frame_offset)) / tps * base_tps + float(temporal_offset)
        t_index = scaled_t.view(-1, 1).expand(-1, grid_h * grid_w).flatten()
    else:
        t_index = (
            torch.arange(grid_t, dtype=torch.long).view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            + int(temporal_offset)
            + int(start_frame_offset)
        )

    h_index = torch.arange(grid_h, dtype=torch.long).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
    w_index = torch.arange(grid_w, dtype=torch.long).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()

    if not reset_spatial_indices:
        spatial_offset = int(temporal_offset)
        h_index = h_index + spatial_offset
        w_index = w_index + spatial_offset

    if fps_modulation_enabled:
        mrope_ids = torch.stack([t_index, h_index.to(torch.float32), w_index.to(torch.float32)], dim=0)
    else:
        mrope_ids = torch.stack([t_index, h_index, w_index], dim=0)

    next_temporal_offset = math.ceil(float(mrope_ids.max().item())) + 1
    return mrope_ids, next_temporal_offset


def build_cosmos3_transformer_inputs(
    *,
    input_ids: torch.Tensor,
    vision_latent: torch.Tensor,
    timestep: torch.Tensor,
    transformer_config: Any,
    is_i2v: bool,
    fps: float | None,
    temporal_compression_factor: int = COSMOS3_VAE_TEMPORAL_FACTOR,
) -> dict[str, Any]:
    """Assemble unbatched ``B=1`` inputs for ``diffusers.Cosmos3OmniTransformer.forward``.

    Args:
        input_ids: Unpadded 1D ``int64`` token IDs ``[und_len]`` on the target device.
        vision_latent: Full 5D latent ``[1, C, T_lat, H_lat, W_lat]`` (including clean
            frame 0 for I2V).
        timestep: Scalar or 1-element raw scheduler timestep in ``[0, 1000]``.
        transformer_config: ``Cosmos3OmniTransformer.config`` carrying ``base_fps``,
            ``latent_patch_size``, ``enable_fps_modulation``,
            ``unified_3d_mrope_reset_spatial_ids``, and
            ``unified_3d_mrope_temporal_modality_margin``.
        is_i2v: When True, latent frame 0 is clean conditioned context and only frames
            ``1..T_lat-1`` receive timestep embeddings and MSE velocity readouts.
        fps: Runtime video frame rate (ignored for single-frame T2I).
        temporal_compression_factor: Causal VAE temporal compression factor (default 4).

    Returns:
        Keyword arguments dict ready for ``Cosmos3OmniTransformer(**kwargs)``.
    """
    if input_ids.ndim != 1 or input_ids.numel() == 0:
        raise ValueError(f"Cosmos3 replay input_ids must be non-empty 1D, got shape {tuple(input_ids.shape)}.")
    if vision_latent.ndim != 5 or vision_latent.shape[0] != 1:
        raise ValueError(
            f"Cosmos3 replay vision_latent must have shape [1, C, T, H, W], got {tuple(vision_latent.shape)}."
        )

    device = vision_latent.device
    input_ids = input_ids.to(device=device, dtype=torch.long)
    und_len = int(input_ids.shape[0])

    latent_patch_size = int(getattr(transformer_config, "latent_patch_size", COSMOS3_LATENT_PATCH_SIZE))
    enable_fps_modulation = bool(getattr(transformer_config, "enable_fps_modulation", True))
    reset_spatial_ids = bool(getattr(transformer_config, "unified_3d_mrope_reset_spatial_ids", True))
    temporal_margin = int(getattr(transformer_config, "unified_3d_mrope_temporal_modality_margin", 15000))
    base_fps = float(getattr(transformer_config, "base_fps", 24.0))

    _, _, latent_t, latent_h, latent_w = vision_latent.shape
    patch_h = math.ceil(latent_h / latent_patch_size)
    patch_w = math.ceil(latent_w / latent_patch_size)
    num_vision_tokens = latent_t * patch_h * patch_w
    frame_token_stride = patch_h * patch_w

    if is_i2v:
        if latent_t < 2:
            raise ValueError(f"Cosmos3 I2V requires at least 2 latent frames (clean + generated), got {latent_t}.")
        noisy_frame_indexes = torch.arange(1, latent_t, dtype=torch.long, device=device)
    else:
        noisy_frame_indexes = torch.arange(0, latent_t, dtype=torch.long, device=device)

    mse_loss_indexes: list[int] = []
    for frame_idx in noisy_frame_indexes.tolist():
        frame_start = und_len + frame_idx * frame_token_stride
        mse_loss_indexes.extend(range(frame_start, frame_start + frame_token_stride))
    num_noisy_tokens = len(mse_loss_indexes)

    text_mrope_ids, next_offset = get_3d_mrope_ids_text_tokens(
        und_len,
        temporal_offset=0,
        use_float_positions=enable_fps_modulation,
    )
    vision_mrope_ids, _ = get_3d_mrope_ids_vae_tokens(
        grid_t=latent_t,
        grid_h=patch_h,
        grid_w=patch_w,
        temporal_offset=next_offset + temporal_margin,
        reset_spatial_indices=reset_spatial_ids,
        fps=fps if (enable_fps_modulation and latent_t > 1) else None,
        base_fps=base_fps,
        temporal_compression_factor=temporal_compression_factor,
        enable_fps_modulation=enable_fps_modulation,
    )
    position_ids = torch.cat([text_mrope_ids, vision_mrope_ids], dim=1).to(device=device)

    t_value = timestep.reshape(-1)[0].to(device=device, dtype=torch.float32)
    vision_timesteps = t_value.expand(num_noisy_tokens)

    return {
        "input_ids": input_ids,
        "text_indexes": torch.arange(und_len, dtype=torch.long, device=device),
        "position_ids": position_ids,
        "und_len": und_len,
        "sequence_length": und_len + num_vision_tokens,
        "vision_tokens": [vision_latent],
        "vision_token_shapes": [(latent_t, patch_h, patch_w)],
        "vision_sequence_indexes": torch.arange(und_len, und_len + num_vision_tokens, dtype=torch.long, device=device),
        "vision_mse_loss_indexes": torch.tensor(mse_loss_indexes, dtype=torch.long, device=device),
        "vision_timesteps": vision_timesteps,
        "vision_noisy_frame_indexes": [noisy_frame_indexes],
        "return_dict": False,
    }


def validate_cosmos3_lora_target_modules(target_modules: Any) -> list[str]:
    """Validate that LoRA targets stay strictly within the Cosmos3 generation allowlist.

    Prevents LoRA from attaching to frozen understanding projections (``to_q``,
    ``to_k``, ``to_v``, ``to_out``), understanding MLPs (``mlp.*`` or unqualified
    ``gate_proj``/``up_proj``/``down_proj``), ``lm_head``, or unused sound/action
    heads. Explicit ``mlp_moe_gen.{gate_proj,up_proj,down_proj}`` targets enable
    generation-only MLP adaptation on SwiGLU variants (Nano / Super) while
    keeping the frozen understanding pathway untouched.
    """
    if target_modules is None:
        raise ValueError(
            "Cosmos3 FlowGRPO LoRA requires explicit target_modules from "
            f"{sorted(COSMOS3_LORA_TARGET_MODULES)}; got None."
        )
    if isinstance(target_modules, str):
        if target_modules == "all-linear":
            raise ValueError(
                "Cosmos3 FlowGRPO rejects target_modules='all-linear' because it attaches LoRA to "
                "frozen understanding layers, lm_head, and unused heads. "
                f"Use a subset of {sorted(COSMOS3_LORA_TARGET_MODULES)}."
            )
        raise ValueError(
            "Cosmos3 FlowGRPO requires target_modules as a sequence of module names, not a string "
            f"({target_modules!r}); PEFT treats a string as a full-path regex. "
            f"Use target_modules=[{target_modules!r}] instead."
        )
    if isinstance(target_modules, Sequence | set | frozenset):
        modules = list(target_modules)
    else:
        raise TypeError(
            f"Cosmos3 target_modules must be a sequence or set of strings, got {type(target_modules).__name__}."
        )

    if not modules:
        raise ValueError(
            f"Cosmos3 FlowGRPO requires at least one LoRA target from {sorted(COSMOS3_LORA_TARGET_MODULES)}."
        )
    if any(not isinstance(item, str) for item in modules):
        raise TypeError("All Cosmos3 target_modules entries must be strings.")

    invalid = sorted(set(modules) - COSMOS3_LORA_TARGET_MODULES)
    if invalid:
        raise ValueError(
            f"Unsupported Cosmos3 LoRA target_modules={invalid}. "
            f"Allowed generation-side targets: {sorted(COSMOS3_LORA_TARGET_MODULES)}."
        )
    return list(dict.fromkeys(modules))


def map_cosmos3_lora_tensors(
    tensors: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Remap Diffusers generation attention and ``mlp_moe_gen`` LoRA keys to vLLM-Omni ``gen_layers`` keys."""
    mapped: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        match = _LORA_KEY_RE.match(name)
        if match is None:
            if strict:
                raise ValueError(
                    f"Cosmos3 LoRA sync received unsupported tensor key {name!r}; expected Diffusers "
                    f"generation targets {sorted(COSMOS3_LORA_TARGET_MODULES)}."
                )
            mapped[name] = tensor
            continue
        layer_idx, attn_proj, mlp_proj, lora_part, param_leaf = match.groups()
        if attn_proj is not None:
            vllm_proj = COSMOS3_DIFFUSERS_TO_VLLM_LORA_PROJ[attn_proj]
            target_key = f"transformer.gen_layers.{layer_idx}.cross_attention.{vllm_proj}.{lora_part}.{param_leaf}"
        else:
            target_key = f"transformer.gen_layers.{layer_idx}.mlp.{mlp_proj}.{lora_part}.{param_leaf}"
        mapped[target_key] = tensor
    return mapped


def map_cosmos3_lora_update_to_engine(
    tensors: Mapping[str, torch.Tensor],
    peft_config: Mapping[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Translate actor Diffusers LoRA tensors and ``peft_config`` to vLLM-Omni Cosmos3 layout."""
    new_config = dict(peft_config) if peft_config is not None else {}
    mapped_tensors = map_cosmos3_lora_tensors(tensors, strict=True)
    configured_targets = new_config.get("target_modules")
    if configured_targets is not None:
        validated = validate_cosmos3_lora_target_modules(configured_targets)
        vllm_targets = [COSMOS3_DIFFUSERS_TO_VLLM_LORA_REGEX[target] for target in validated]
    else:
        vllm_targets = list(COSMOS3_VLLM_LORA_TARGET_REGEX)
        for mlp_proj in ("gate_proj", "up_proj", "down_proj"):
            if any(f".mlp.{mlp_proj}." in key for key in mapped_tensors):
                vllm_targets.append(COSMOS3_DIFFUSERS_TO_VLLM_LORA_REGEX[f"mlp_moe_gen.{mlp_proj}"])

    new_config["target_modules"] = vllm_targets
    return mapped_tensors, new_config
