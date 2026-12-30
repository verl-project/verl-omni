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
"""Frozen-SD3 text-stream feature extraction, fp32 VJP pullback, and DP guidance for FlowRDM.

Adapted from https://github.com/vita-epfl/FlowRDM (Apache-2.0) and arXiv:2612.16508.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from verl.utils.distributed.device import get_device_id, get_device_name, is_device_available
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO
from verl_omni.trainer.diffusion.diffusion_algos import FlowRDMLoss

__all__ = [
    "SD3_CLIP_TOKENS",
    "SD3_DEFAULT_ENTRIES",
    "SD3_NOISE_SEED_BASE",
    "SD3FeatureEntry",
    "compute_flowrdm_guidance",
]

SD3_CLIP_TOKENS: int = 77
SD3_NOISE_SEED_BASE: int = 20261105


@dataclass(frozen=True)
class SD3FeatureEntry:
    """Representation entry specification for SD3 FlowRDM feature matching.

    Attributes:
        key: Unique identifier used for bandwidth caching and diagnostic metrics.
        block: Zero-based ``SD3Transformer2DModel.transformer_blocks`` index, or ``None``
            for the flattened clean-latent entry.
        noise_level: Re-noising interpolation factor ``s`` in ``x_s = (1 - s) x + s eps``.
        weight: Entry weight applied when combining pulled-back directions.
    """

    key: str
    block: int | None
    noise_level: float
    weight: float = 1.0


SD3_DEFAULT_ENTRIES: tuple[SD3FeatureEntry, ...] = (
    SD3FeatureEntry(key="text_b6_s65", block=6, noise_level=0.65, weight=1.0),
    SD3FeatureEntry(key="text_b8_s50", block=8, noise_level=0.50, weight=1.0),
    SD3FeatureEntry(key="text_b12_s80", block=12, noise_level=0.80, weight=1.0),
    SD3FeatureEntry(key="latent", block=None, noise_level=0.0, weight=1.0),
)


@contextmanager
def _no_tf32() -> Iterator[None]:
    prev_matmul_precision = torch.get_float32_matmul_precision()
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(prev_matmul_precision)
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _disable_autocast(device: torch.device) -> Any:
    if torch.amp.is_autocast_available(device.type):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _execution_device(engine: Any, fallback: torch.device) -> torch.device:
    module = getattr(engine, "module", None)
    if isinstance(module, nn.Module):
        for param in module.parameters():
            if param.device.type == "meta":
                continue
            if (
                param.device.type == "cpu"
                and getattr(engine, "_uses_fsdp2_cpu_offload_policy", False)
                and is_device_available()
            ):
                return torch.device(get_device_name(), get_device_id())
            return param.device
    if is_device_available():
        return torch.device(get_device_name(), get_device_id())
    return fallback


def _module_input_dtype(module: nn.Module) -> torch.dtype:
    for param in module.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float32


def _unwrap_base_transformer(module: nn.Module) -> nn.Module:
    current: nn.Module = module
    visited: set[int] = set()
    while id(current) not in visited:
        visited.add(id(current))
        fsdp_inner = getattr(current, "_fsdp_wrapped_module", None)
        if isinstance(fsdp_inner, nn.Module) and fsdp_inner is not current:
            current = fsdp_inner
            continue
        get_base = getattr(current, "get_base_model", None)
        if callable(get_base):
            peft_inner = get_base()
            if isinstance(peft_inner, nn.Module) and peft_inner is not current:
                current = peft_inner
                continue
        break
    return current


def _unwrap_transformer_blocks(module: nn.Module) -> nn.ModuleList:
    base = _unwrap_base_transformer(module)
    blocks = getattr(base, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise AttributeError(f"Expected ModuleList `transformer_blocks` on {type(base).__name__}.")
    return blocks


def _deterministic_noise(shape: tuple[int, ...], noise_level: float, device: torch.device) -> torch.Tensor:
    seed = SD3_NOISE_SEED_BASE + int(round(float(noise_level) * 100))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((1, *shape), generator=generator, dtype=torch.float32).to(device=device)


def _clip_text_feature(text_states: torch.Tensor) -> torch.Tensor:
    if text_states.ndim != 3 or text_states.shape[1] < SD3_CLIP_TOKENS:
        raise ValueError(
            f"Expected SD3 encoder_hidden_states with shape (B, >={SD3_CLIP_TOKENS}, D), "
            f"got {tuple(text_states.shape)}."
        )
    clip_tokens = text_states[:, :SD3_CLIP_TOKENS].float()
    return F.layer_norm(clip_tokens, (clip_tokens.shape[-1],)).flatten(1)


def _group_entries_by_noise_level(
    entries: Sequence[SD3FeatureEntry],
) -> list[tuple[float, list[SD3FeatureEntry]]]:
    grouped: dict[float, list[SD3FeatureEntry]] = {}
    for entry in entries:
        grouped.setdefault(float(entry.noise_level), []).append(entry)
    return list(grouped.items())


def _require_no_ulysses_sp(engine: Any) -> None:
    sp_size = (
        int(getattr(engine, "ulysses_sequence_parallel_size", 1)) if getattr(engine, "use_ulysses_sp", False) else 1
    )
    if sp_size > 1:
        raise NotImplementedError(
            f"SD3 FlowRDM text-stream feature extraction requires ulysses_sequence_parallel_size == 1, got {sp_size}."
        )


@contextmanager
def _frozen_sd3_session(
    engine: Any,
    entries: Sequence[SD3FeatureEntry],
) -> Iterator[dict[int, torch.Tensor]]:
    _require_no_ulysses_sp(engine)
    base = _unwrap_base_transformer(engine.module)
    blocks = _unwrap_transformer_blocks(engine.module)
    num_blocks = len(blocks)
    needed_blocks: list[int] = []
    for entry in entries:
        if entry.block is None:
            continue
        if entry.block < 0 or entry.block >= num_blocks:
            raise ValueError(
                f"Entry {entry.key!r} requests block {entry.block}, but transformer has {num_blocks} blocks."
            )
        if entry.block not in needed_blocks:
            needed_blocks.append(entry.block)

    captured: dict[int, torch.Tensor] = {}
    saved_grad_ckpt: list[tuple[nn.Module, bool]] = []
    handles: list[Any] = []

    def _make_hook(block_idx: int) -> Any:
        def _hook(_mod: nn.Module, _inputs: Any, output: Any) -> None:
            if not isinstance(output, tuple) or len(output) < 2:
                raise RuntimeError(f"Expected SD3 block {block_idx} to return (encoder_hidden_states, hidden_states).")
            text_states = output[0]
            if text_states is not None:
                captured[block_idx] = text_states

        return _hook

    with _no_tf32():
        try:
            for submodule in base.modules():
                flag = getattr(submodule, "gradient_checkpointing", None)
                if isinstance(flag, bool) and flag:
                    saved_grad_ckpt.append((submodule, flag))
                    submodule.gradient_checkpointing = False
            for block_idx in sorted(needed_blocks):
                handles.append(blocks[block_idx].register_forward_hook(_make_hook(block_idx)))
            with engine.disable_adapter():
                yield captured
        finally:
            for handle in handles:
                handle.remove()
            captured.clear()
            for submodule, flag in saved_grad_ckpt:
                submodule.gradient_checkpointing = flag


def _extract_text_features(
    engine: Any,
    latents_clean: torch.Tensor,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    entries: Sequence[SD3FeatureEntry],
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    text_entries = [entry for entry in entries if entry.block is not None]
    if not text_entries:
        return {}
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

    exec_device = _execution_device(engine, latents_clean.device)
    param_dtype = _module_input_dtype(engine.module)
    sample_count = int(latents_clean.shape[0])
    latent_shape = tuple(latents_clean.shape[1:])
    grouped_levels = _group_entries_by_noise_level(text_entries)
    collected: dict[str, list[torch.Tensor]] = {entry.key: [] for entry in text_entries}

    with _frozen_sd3_session(engine, text_entries) as captured, torch.no_grad():
        for level, level_entries in grouped_levels:
            eps = _deterministic_noise(latent_shape, level, exec_device)
            for start in range(0, sample_count, chunk_size):
                end = min(start + chunk_size, sample_count)
                x_chunk = latents_clean[start:end].detach().to(device=exec_device, dtype=torch.float32)
                pe_chunk = prompt_embeds[start:end].detach().to(device=exec_device, dtype=param_dtype)
                pp_chunk = pooled_prompt_embeds[start:end].detach().to(device=exec_device, dtype=param_dtype)
                noised = ((1.0 - level) * x_chunk + level * eps).to(dtype=param_dtype)
                timesteps = torch.full((end - start,), level * 1000.0, device=exec_device, dtype=torch.float32)
                model_inputs = StableDiffusion3FlowGRPO.build_transformer_inputs(
                    latents=noised,
                    timesteps=timesteps,
                    prompt_embeds=pe_chunk,
                    pooled_prompt_embeds=pp_chunk,
                )
                captured.clear()
                engine.module(**model_inputs)
                for entry in level_entries:
                    if entry.block is None or entry.block not in captured:
                        raise ValueError(
                            f"SD3 block {entry.block} for entry {entry.key!r} returned no text hidden states."
                        )
                    collected[entry.key].append(_clip_text_feature(captured[entry.block]).detach())
                captured.clear()

    return {key: torch.cat(parts, dim=0) for key, parts in collected.items()}


def _pull_back_text_directions(
    engine: Any,
    latents_clean: torch.Tensor,
    prompt_embeds: torch.Tensor,
    pooled_prompt_embeds: torch.Tensor,
    live_entries: Sequence[SD3FeatureEntry],
    feature_directions: Mapping[str, torch.Tensor],
    chunk_size: int,
) -> torch.Tensor:
    selected = [entry for entry in live_entries if entry.block is not None and entry.key in feature_directions]
    if not selected:
        return torch.zeros_like(latents_clean, dtype=torch.float32)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

    exec_device = _execution_device(engine, latents_clean.device)
    param_dtype = _module_input_dtype(engine.module)
    sample_count = int(latents_clean.shape[0])
    latent_shape = tuple(latents_clean.shape[1:])
    grouped_levels = _group_entries_by_noise_level(selected)
    noise_by_level = {level: _deterministic_noise(latent_shape, level, exec_device) for level, _ in grouped_levels}
    chunks: list[torch.Tensor] = []

    with _frozen_sd3_session(engine, selected) as captured:
        for start in range(0, sample_count, chunk_size):
            end = min(start + chunk_size, sample_count)
            x_chunk = (
                latents_clean[start:end]
                .detach()
                .to(device=exec_device, dtype=torch.float32)
                .clone()
                .requires_grad_(True)
            )
            pe_chunk = prompt_embeds[start:end].detach().to(device=exec_device, dtype=param_dtype)
            pp_chunk = pooled_prompt_embeds[start:end].detach().to(device=exec_device, dtype=param_dtype)
            with torch.enable_grad(), _disable_autocast(exec_device):
                grad_x = torch.zeros_like(x_chunk)
                for level, level_entries in grouped_levels:
                    noised = ((1.0 - level) * x_chunk + level * noise_by_level[level]).to(dtype=param_dtype)
                    timesteps = torch.full((end - start,), level * 1000.0, device=exec_device, dtype=torch.float32)
                    model_inputs = StableDiffusion3FlowGRPO.build_transformer_inputs(
                        latents=noised,
                        timesteps=timesteps,
                        prompt_embeds=pe_chunk,
                        pooled_prompt_embeds=pp_chunk,
                    )
                    captured.clear()
                    prediction = engine.module(**model_inputs)[0]
                    objective: torch.Tensor | None = None
                    for entry in level_entries:
                        if entry.block is None or entry.block not in captured:
                            raise ValueError(
                                f"SD3 block {entry.block} for entry {entry.key!r} returned no text hidden states."
                            )
                        phi = _clip_text_feature(captured[entry.block])
                        direction_chunk = (
                            feature_directions[entry.key][start:end]
                            .detach()
                            .to(device=exec_device, dtype=torch.float32)
                            .reshape(phi.shape)
                        )
                        term = float(entry.weight) * (phi * direction_chunk).sum()
                        objective = term if objective is None else objective + term
                    captured.clear()
                    assert objective is not None
                    # FSDP2 unshards root weights from the output's backward hook. A zero cotangent
                    # triggers it without adding the velocity prediction to the feature gradient.
                    (level_grad,) = torch.autograd.grad(
                        (objective, prediction), x_chunk, grad_outputs=(None, torch.zeros_like(prediction))
                    )
                    grad_x.add_(level_grad)
            chunks.append(grad_x.detach().to(dtype=torch.float32))

    return torch.cat(chunks, dim=0).to(device=latents_clean.device, dtype=torch.float32)


def _gather_across_dp(tensor: torch.Tensor, dp_group: Any) -> tuple[torch.Tensor, int, int]:
    local_count = int(tensor.shape[0])
    if dp_group is None:
        return tensor, 0, local_count
    if dp_group is torch.distributed.group.WORLD and not torch.distributed.is_initialized():
        return tensor, 0, local_count
    world_size = int(torch.distributed.get_world_size(group=dp_group))
    if world_size <= 1:
        return tensor, 0, local_count
    rank = int(torch.distributed.get_rank(group=dp_group))
    contig = tensor.contiguous()
    gathered = [torch.empty_like(contig) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, contig, group=dp_group)
    start = rank * local_count
    return torch.cat(gathered, dim=0), start, start + local_count


def _resolve_bandwidths(
    engine: Any,
    features: Mapping[str, torch.Tensor],
    window_group_id: torch.Tensor,
    group_count: int,
    *,
    kernel: str,
    multiplier: float,
    fixed_bandwidths: Mapping[str, float] | None,
    entry_keys: Sequence[str],
) -> dict[str, float | None]:
    if kernel == "linear":
        return {key: None for key in entry_keys}
    if kernel != "gaussian":
        raise ValueError(f"Unsupported flowrdm_kernel: {kernel!r}.")
    if fixed_bandwidths is not None:
        if not isinstance(fixed_bandwidths, Mapping):
            raise ValueError("flowrdm_fixed_bandwidths must be a mapping when provided.")
        resolved: dict[str, float | None] = {}
        for key in entry_keys:
            if key not in fixed_bandwidths:
                raise ValueError(f"flowrdm_fixed_bandwidths is missing entry {key!r}.")
            raw = fixed_bandwidths[key]
            if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw) or float(raw) <= 0:
                raise ValueError(f"flowrdm_fixed_bandwidths[{key!r}] must be a finite positive float, got {raw!r}.")
            resolved[key] = float(raw)
        return resolved

    cache = getattr(engine, "_flowrdm_bandwidths", None)
    if not isinstance(cache, dict):
        cache = {}
        engine._flowrdm_bandwidths = cache
    for key in entry_keys:
        if key not in cache:
            cache[key] = FlowRDMLoss.median_bandwidth(
                features[key],
                window_group_id,
                group_count,
                multiplier=multiplier,
            )
    return {key: float(cache[key]) for key in entry_keys}


def _prepare_sd3_conditioning(engine: Any, data: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
    _require_no_ulysses_sp(engine)
    if "prompt_embeds" not in data.keys():
        raise KeyError("SD3 FlowRDM feature extraction requires `prompt_embeds` in the actor batch.")
    if "pooled_prompt_embeds" not in data.keys():
        raise KeyError("SD3 FlowRDM feature extraction requires `pooled_prompt_embeds` in the actor batch.")

    prompt_embeds = data["prompt_embeds"]
    prompt_embeds_mask = data.get("prompt_embeds_mask", None)
    if prompt_embeds.is_nested:
        if not isinstance(prompt_embeds_mask, torch.Tensor) or not prompt_embeds_mask.is_nested:
            lengths = prompt_embeds.offsets().diff().tolist()
            prompt_embeds_mask = torch.nested.as_nested_tensor(
                [torch.ones(int(length), dtype=torch.bool, device=prompt_embeds.device) for length in lengths],
                layout=torch.jagged,
            )
        prompt_embeds, _ = engine._unpad_nested_embeds(prompt_embeds, prompt_embeds_mask)

    return prompt_embeds, data["pooled_prompt_embeds"]


def _resolve_guidance_options(
    engine: Any,
    data: TensorDict,
    entries: tuple[SD3FeatureEntry, ...] | None,
) -> tuple[tuple[SD3FeatureEntry, ...], str, float, int, int, Mapping[str, float] | None]:
    loss_cfg = getattr(engine, "diffusion_loss", None)

    def _opt(key: str, default: Any) -> Any:
        val = tu.get_non_tensor_data(data, key, default=None)
        if val is not None:
            return val
        if loss_cfg is not None and hasattr(loss_cfg, key):
            cfg_val = getattr(loss_cfg, key)
            if cfg_val is not None:
                return cfg_val
        return default

    kernel = str(_opt("flowrdm_kernel", "gaussian"))
    multiplier = float(_opt("flowrdm_bandwidth_multiplier", 0.5))
    representation_mode = str(_opt("flowrdm_representation_mode", "dit_text_latent"))
    feature_chunk = int(_opt("flowrdm_feature_chunk", 8))
    pull_back_chunk = int(_opt("flowrdm_pull_back_chunk", 4))
    fixed_bandwidths = _opt("flowrdm_fixed_bandwidths", None)

    if entries is not None:
        if not entries:
            raise ValueError("entries must be non-empty when provided.")
        resolved_entries = tuple(entries)
    elif representation_mode == "dit_text_latent":
        resolved_entries = SD3_DEFAULT_ENTRIES
    elif representation_mode == "latent":
        resolved_entries = tuple(entry for entry in SD3_DEFAULT_ENTRIES if entry.block is None)
    else:
        raise ValueError(f"Unsupported flowrdm_representation_mode: {representation_mode!r}.")

    return resolved_entries, kernel, multiplier, feature_chunk, pull_back_chunk, fixed_bandwidths


def _combine_entry_directions(
    *,
    latent_entry: SD3FeatureEntry | None,
    text_entries: Sequence[SD3FeatureEntry],
    feature_directions: Mapping[str, torch.Tensor],
    directed: Mapping[str, torch.Tensor],
    global_text_vjp: torch.Tensor | None,
    latent_shape: tuple[int, ...],
    window_group_id: torch.Tensor,
    group_count: int,
    active: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    global_count = int(window_group_id.numel())
    combined = torch.zeros((global_count, *latent_shape), device=device, dtype=torch.float32)

    if latent_entry is not None:
        raw_latent = feature_directions[latent_entry.key].to(device=device).reshape(global_count, *latent_shape)
        norm_latent, _ = FlowRDMLoss.normalize_group_rms(
            raw_latent,
            window_group_id,
            group_count,
            active=directed[latent_entry.key],
        )
        combined = combined + float(latent_entry.weight) * norm_latent

    if global_text_vjp is not None and text_entries:
        group_text_weights = torch.zeros(group_count, device=device, dtype=torch.float32)
        any_text_directed = torch.zeros(group_count, device=device, dtype=torch.bool)
        for entry in text_entries:
            dir_mask = directed[entry.key].to(device=device, dtype=torch.bool)
            any_text_directed = any_text_directed | dir_mask
            group_text_weights = group_text_weights + torch.where(dir_mask, float(entry.weight), 0.0)
        norm_text, _ = FlowRDMLoss.normalize_group_rms(
            global_text_vjp.to(device=device),
            window_group_id,
            group_count,
            active=active.to(device=device, dtype=torch.bool) & any_text_directed,
        )
        view_shape = (global_count, *([1] * len(latent_shape)))
        combined = combined + group_text_weights[window_group_id].view(view_shape) * norm_text

    global_guidance, _ = FlowRDMLoss.normalize_group_rms(
        combined,
        window_group_id,
        group_count,
        active=active,
    )
    return global_guidance


def compute_flowrdm_guidance(
    engine: Any,
    data: TensorDict,
    *,
    entries: tuple[SD3FeatureEntry, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute DP-gathered, unit-group-RMS FlowRDM latent guidance and restore-anchor flags.

    Args:
        engine: Diffusers FSDP training engine holding ``module``, ``disable_adapter()``,
            ``_unpad_nested_embeds()``, and ``get_data_parallel_group()``.
        data: Rank-local mini-batch ``TensorDict`` containing ``latents_clean`` of shape
            ``(B_local, C, H, W)``, ``flowrdm_rewards`` of shape ``(B_local,)``,
            ``flowrdm_group_id`` of shape ``(B_local,)``, and (when transformer entries are
            used) ``prompt_embeds`` and ``pooled_prompt_embeds``.
        entries: Optional custom tuple of :class:`SD3FeatureEntry` entries overriding
            ``flowrdm_representation_mode``.

    Returns:
        Tuple ``(guidance, anchor, metrics)`` where ``guidance`` has shape
        ``(B_local, C, H, W)`` in float32 on ``data["latents_clean"].device``,
        ``anchor`` has shape ``(B_local,)`` in bool on the same device, and ``metrics``
        reports ``flowrdm/active_groups``, ``flowrdm/directed_samples``,
        ``flowrdm/guidance_rms``, and ``flowrdm/bandwidth/<entry.key>``.
    """
    for required_key in ("latents_clean", "flowrdm_rewards", "flowrdm_group_id"):
        if required_key not in data.keys():
            raise KeyError(f"FlowRDM guidance requires `{required_key}` in the actor batch.")

    latents_clean = data["latents_clean"]
    out_device = latents_clean.device
    exec_device = _execution_device(engine, out_device)
    latent_shape = tuple(latents_clean.shape[1:])

    resolved_entries, kernel, multiplier, feature_chunk, pull_back_chunk, fixed_bandwidths = _resolve_guidance_options(
        engine, data, entries
    )
    latent_entries = [entry for entry in resolved_entries if entry.block is None]
    if len(latent_entries) > 1:
        raise ValueError("At most one latent (block=None) entry may be configured.")
    latent_entry = latent_entries[0] if latent_entries else None
    text_entries = [entry for entry in resolved_entries if entry.block is not None]

    get_dp_group = getattr(engine, "get_data_parallel_group", None)
    dp_group = get_dp_group() if callable(get_dp_group) else None
    local_group_id = data["flowrdm_group_id"].detach().to(device=exec_device, dtype=torch.long).reshape(-1)
    local_rewards = data["flowrdm_rewards"].detach().to(device=exec_device, dtype=torch.float32).reshape(-1)
    global_group_id, start, end = _gather_across_dp(local_group_id, dp_group)
    global_rewards, _, _ = _gather_across_dp(local_rewards, dp_group)
    unique_groups, window_group_id = torch.unique(global_group_id, sorted=True, return_inverse=True)
    group_count = int(unique_groups.numel())
    alpha, active = FlowRDMLoss.centered_weights(global_rewards, window_group_id, group_count)
    active_count = int(active.sum().item())
    if kernel == "gaussian" and fixed_bandwidths is None and active_count == 0:
        guidance = torch.zeros_like(latents_clean, dtype=torch.float32)
        anchor = torch.zeros(latents_clean.shape[0], dtype=torch.bool, device=out_device)
        metrics = {"flowrdm/active_groups": 0.0, "flowrdm/directed_samples": 0.0, "flowrdm/guidance_rms": 0.0}
        cache = getattr(engine, "_flowrdm_bandwidths", {})
        for entry in resolved_entries:
            if entry.key in cache:
                metrics[f"flowrdm/bandwidth/{entry.key}"] = cache[entry.key]
        return guidance, anchor, metrics

    local_features: dict[str, torch.Tensor] = {}
    if latent_entry is not None:
        local_features[latent_entry.key] = latents_clean.detach().to(device=exec_device, dtype=torch.float32).flatten(1)

    prompt_embeds: torch.Tensor | None = None
    pooled_prompt_embeds: torch.Tensor | None = None
    if text_entries:
        prompt_embeds, pooled_prompt_embeds = _prepare_sd3_conditioning(engine, data)
        local_features.update(
            _extract_text_features(
                engine,
                latents_clean,
                prompt_embeds,
                pooled_prompt_embeds,
                text_entries,
                feature_chunk,
            )
        )

    global_features = {
        entry.key: _gather_across_dp(local_features[entry.key], dp_group)[0] for entry in resolved_entries
    }
    bandwidths = _resolve_bandwidths(
        engine,
        global_features,
        window_group_id,
        group_count,
        kernel=kernel,
        multiplier=multiplier,
        fixed_bandwidths=fixed_bandwidths,
        entry_keys=[entry.key for entry in resolved_entries],
    )

    feature_directions: dict[str, torch.Tensor] = {}
    directed: dict[str, torch.Tensor] = {}
    for entry in resolved_entries:
        raw_dir, mmd2 = FlowRDMLoss.witness_gradient(
            global_features[entry.key],
            alpha,
            window_group_id,
            group_count,
            kernel=kernel,
            bandwidth=bandwidths[entry.key],
        )
        entry_directed = (mmd2 > 0.0) & active.to(device=mmd2.device)
        directed[entry.key] = entry_directed
        feature_directions[entry.key] = torch.where(entry_directed[window_group_id][:, None], raw_dir, 0.0).float()

    live_text_entries = [entry for entry in text_entries if bool(directed[entry.key].any())]
    global_text_vjp: torch.Tensor | None = None
    if live_text_entries:
        assert prompt_embeds is not None and pooled_prompt_embeds is not None
        local_feature_dirs = {entry.key: feature_directions[entry.key][start:end] for entry in live_text_entries}
        local_text_vjp = _pull_back_text_directions(
            engine,
            latents_clean,
            prompt_embeds,
            pooled_prompt_embeds,
            live_text_entries,
            local_feature_dirs,
            pull_back_chunk,
        ).to(device=exec_device, dtype=torch.float32)
        global_text_vjp, _, _ = _gather_across_dp(local_text_vjp, dp_group)

    global_guidance = _combine_entry_directions(
        latent_entry=latent_entry,
        text_entries=text_entries,
        feature_directions=feature_directions,
        directed=directed,
        global_text_vjp=global_text_vjp,
        latent_shape=latent_shape,
        window_group_id=window_group_id,
        group_count=group_count,
        active=active,
        device=exec_device,
    )

    has_direction = global_guidance.flatten(1).square().sum(dim=1) > 0.0
    global_anchor = active.to(device=exec_device)[window_group_id] & (~has_direction)

    metrics = {
        "flowrdm/active_groups": float(active_count),
        "flowrdm/directed_samples": float(int(has_direction.sum().item())),
        "flowrdm/guidance_rms": (
            float(global_guidance.double().square().mean().sqrt().item()) if global_guidance.numel() > 0 else 0.0
        ),
    }
    for entry in resolved_entries:
        bw = bandwidths[entry.key]
        if bw is not None:
            metrics[f"flowrdm/bandwidth/{entry.key}"] = float(bw)

    local_guidance = global_guidance[start:end].to(device=out_device, dtype=torch.float32)
    local_anchor = global_anchor[start:end].to(device=out_device, dtype=torch.bool)
    return local_guidance, local_anchor, metrics
