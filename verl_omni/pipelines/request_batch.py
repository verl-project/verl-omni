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

"""Helpers for request-level diffusion batching in vLLM-Omni rollout adapters."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from verl_omni.pipelines.rollout_request import prompt_ids_from_payload

__all__ = [
    "collate_prompt_mask",
    "collate_prompt_rows",
    "make_rollout_generators",
    "sample_per_sample_sde_windows",
    "sde_window_generator_for_step",
    "sde_window_seed_for_step",
    "split_diffusion_output_by_request",
]


def requested_outputs_for_batch(request_batch: Any) -> list[str]:
    """Keep every request's required artifacts when a shared decode serves a packed batch."""
    from verl_omni.protocol.rollout_media import requested_artifact_names

    names = {}
    for request in request_batch.requests:
        requested = (request.sampling_params.extra_args or {}).get("requested_outputs")
        for name in requested_artifact_names(requested, context=f"request_id={request.request_id}"):
            names[name] = None
    return list(names)


def sample_per_sample_sde_windows(
    *,
    sde_window_size: int | None,
    sde_window_range: tuple[int, int] | list[int],
    num_timesteps: int,
    batch_size: int,
    generator: torch.Generator | list[torch.Generator] | None,
    device: torch.device | str,
) -> list[tuple[int, int]]:
    """Sample one SDE window per batch row (serial ``B=1`` seed semantics under packing)."""
    if sde_window_size is None:
        return [(0, num_timesteps - 1)] * batch_size

    low = int(sde_window_range[0])
    high = int(sde_window_range[1]) - int(sde_window_size) + 1

    def _one(gen: torch.Generator | None) -> tuple[int, int]:
        start = int(torch.randint(low, high, (1,), generator=gen, device=device).item())
        return (start, start + int(sde_window_size))

    if isinstance(generator, list):
        if len(generator) != batch_size:
            raise ValueError(f"Expected {batch_size} generators for SDE windows, got {len(generator)}.")
        return [_one(gen) for gen in generator]
    return [_one(generator)] * batch_size


def sde_window_seed_for_step(base_seed: int | None, global_steps: int) -> int | None:
    """Window seed for one training step, or ``None`` to keep per-request seeds.

    Advancing the launcher seed by the step gives every request in a prompt group
    the same window and replays it across runs, matching the MixGRPO /
    MiniMax-H3 ``seed + (step - 1)`` convention.
    """
    if base_seed is None:
        return None
    return int(base_seed) + max(int(global_steps) - 1, 0)


def sde_window_generator_for_step(
    extra_args: Mapping[str, Any],
    *,
    fallback: torch.Generator | list[torch.Generator] | None,
    fallback_device: torch.device | str,
) -> tuple[torch.Generator | list[torch.Generator] | None, torch.device | str]:
    """Window draw source for one step, or the per-request ``fallback`` when unseeded."""
    seed = sde_window_seed_for_step(extra_args.get("sde_window_seed"), extra_args.get("global_steps", 1))
    if seed is None:
        return fallback, fallback_device
    return torch.Generator().manual_seed(seed), "cpu"


def make_rollout_generators(
    batch: Any,
    *,
    generator: torch.Generator | list[torch.Generator] | None,
    device: torch.device | str,
) -> tuple[
    torch.Generator | list[torch.Generator] | None,
    torch.Generator | list[torch.Generator] | None,
    torch.device | str,
]:
    """Return latent and window generators and the window device, leaving action noise on the caller's RNG.

    Requests with an ``initial_seed`` replay it and draw the window from a separate CPU stream derived from it.
    This takes precedence over a round-wide window seed and is independent of latent shape and packing.
    """
    requests = [sampling.extra_args or {} for sampling in batch.sampling_params_list]
    seeds = [extra_args.get("initial_seed") for extra_args in requests]
    if all(seed is None for seed in seeds):
        window, window_device = sde_window_generator_for_step(requests[0], fallback=generator, fallback_device=device)
        return generator, window, window_device

    settings = ("noise_level", "sde_window_size", "sde_window_range", "sde_type", "logprobs")
    if None in seeds or any(extra.get(name) != requests[0].get(name) for extra in requests for name in settings):
        raise ValueError(f"Requests packed with a seed group must all set initial_seed and share {settings}.")
    if any(sampling.num_outputs_per_prompt > 1 for sampling in batch.sampling_params_list):
        raise ValueError("Requests of a seed group must keep num_outputs_per_prompt=1.")
    window_seeds = [int(np.random.SeedSequence(seed).generate_state(1)[0]) for seed in seeds]
    latents = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    return latents, [torch.Generator().manual_seed(seed) for seed in window_seeds], "cpu"


def _to_prompt_row(value: Any, *, device: torch.device, field_name: str) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = value.to(device=device) if isinstance(value, torch.Tensor) else torch.tensor(value, device=device)
    if tensor.ndim == 1:
        return tensor
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        return tensor[0]
    raise ValueError(f"Request-batch {field_name} must be 1D or single-row 2D, got shape={tuple(tensor.shape)}.")


def _get_prompt_field(prompt: Any, aliases: tuple[str, ...]) -> Any:
    if isinstance(prompt, str) or not hasattr(prompt, "get"):
        return None
    for name in aliases:
        value = prompt_ids_from_payload(prompt) if name == "prompt_ids" else prompt.get(name)
        if value is None:
            additional = prompt.get("additional_information")
            if isinstance(additional, dict):
                value = additional.get(name)
        if value is not None:
            return value
    return None


def _rows_from_default(
    value: torch.Tensor | list[int] | None,
    *,
    device: torch.device,
    field_name: str,
) -> tuple[torch.Tensor | None, list[int] | None]:
    if value is None:
        return None, None
    tensor = value.to(device=device) if isinstance(value, torch.Tensor) else torch.tensor(value, device=device)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"{field_name} must be 1D or 2D, got shape={tuple(tensor.shape)}.")
    return tensor, [int(tensor.shape[1])] * int(tensor.shape[0])


def collate_prompt_rows(
    prompts: list[Any],
    aliases: tuple[str, ...],
    default_value: torch.Tensor | list[int] | list[list[int]] | None,
    *,
    device: torch.device,
    field_name: str,
    pad_value: int = 0,
    preserve_lists: bool = False,
) -> tuple[torch.Tensor | list[list[int]] | None, list[int] | None]:
    """Pad and stack per-request 1D prompt fields into batched rows.

    Looks up each field via ``aliases`` on the prompt (or its
    ``additional_information``). When ``default_value`` is set it is used for
    the whole batch instead. By default rows are returned as a tensor on
    ``device``; set ``preserve_lists=True`` to preserve list inputs for a
    caller that must process them before tensorization. Explicit tensor inputs
    retain the original tensor collation path. Returns ``(None, None)`` if no
    request provides the field.
    """
    if preserve_lists:
        if default_value is None:
            rows = [_get_prompt_field(prompt, aliases) for prompt in prompts]
        elif isinstance(default_value, list):
            rows = default_value if default_value and isinstance(default_value[0], list) else [default_value]
        elif isinstance(default_value, torch.Tensor):
            return collate_prompt_rows(
                prompts,
                aliases,
                default_value,
                device=device,
                field_name=field_name,
                pad_value=pad_value,
            )
        else:
            raise TypeError(f"Request-batch {field_name} must be a tensor or list.")

        if not any(row is not None for row in rows):
            return None, None
        if not all(row is not None for row in rows):
            raise ValueError(f"Cannot batch requests with a mix of provided and missing {field_name}.")
        if any(isinstance(row, torch.Tensor) for row in rows):
            return collate_prompt_rows(
                prompts,
                aliases,
                default_value,
                device=device,
                field_name=field_name,
                pad_value=pad_value,
            )
        if any(not isinstance(row, list) or (row and isinstance(row[0], list)) for row in rows):
            raise TypeError(f"Request-batch {field_name} rows must be flat lists.")
        if len(prompts) > 1 and len(rows) != len(prompts):
            raise ValueError(
                f"Batched {field_name} default must have one row per request; "
                f"got {len(rows)} rows for {len(prompts)} requests."
            )

        typed_rows = [list(row) for row in rows if row is not None]
        target_len = max(len(row) for row in typed_rows)
        lengths = [len(row) for row in typed_rows]
        return [row + [pad_value] * (target_len - len(row)) for row in typed_rows], lengths

    default_rows, default_lengths = _rows_from_default(default_value, device=device, field_name=field_name)
    if default_rows is not None:
        if len(prompts) > 1 and default_rows.shape[0] != len(prompts):
            raise ValueError(
                f"Batched {field_name} default must have one row per request; "
                f"got {default_rows.shape[0]} rows for {len(prompts)} requests."
            )
        return default_rows, default_lengths

    rows = [
        _to_prompt_row(
            _get_prompt_field(prompt, aliases),
            device=device,
            field_name=field_name,
        )
        for prompt in prompts
    ]
    if not any(row is not None for row in rows):
        return None, None
    if not all(row is not None for row in rows):
        raise ValueError(f"Cannot batch requests with a mix of provided and missing {field_name}.")

    typed_rows = [row for row in rows if row is not None]
    target_len = max(int(row.shape[0]) for row in typed_rows)
    result = torch.full(
        (len(typed_rows), target_len),
        pad_value,
        dtype=typed_rows[0].dtype,
        device=typed_rows[0].device,
    )
    lengths: list[int] = []
    for idx, row in enumerate(typed_rows):
        row_len = int(row.shape[0])
        result[idx, :row_len] = row
        lengths.append(row_len)
    return result, lengths


def collate_prompt_mask(
    prompts: list[Any],
    aliases: tuple[str, ...],
    default_value: torch.Tensor | list[int] | list[bool] | list[list[int]] | list[list[bool]] | None,
    *,
    device: torch.device,
    field_name: str,
    token_lengths: list[int] | None,
    target_seq_len: int | None,
    preserve_lists: bool = False,
) -> torch.Tensor | list[list[bool]] | None:
    """Build a boolean attention mask for a packed request batch.

    Prefers an explicit mask field from ``prompts`` / ``default_value``. If
    that is missing, synthesizes a left-aligned mask from ``token_lengths``
    and ``target_seq_len``. Returns ``None`` when neither source is available.
    """
    mask, _ = collate_prompt_rows(
        prompts,
        aliases,
        default_value,
        device=device,
        field_name=field_name,
        pad_value=0,
        preserve_lists=preserve_lists,
    )
    if mask is not None:
        if isinstance(mask, list):
            mask = [[value != 0 for value in row] for row in mask]
            if target_seq_len is not None:
                mask = [row[:target_seq_len] + [False] * max(target_seq_len - len(row), 0) for row in mask]
            return mask

        mask = mask != 0
        if target_seq_len is not None:
            if mask.shape[1] < target_seq_len:
                padded = torch.zeros((mask.shape[0], target_seq_len), dtype=torch.bool, device=mask.device)
                padded[:, : mask.shape[1]] = mask
                mask = padded
            elif mask.shape[1] > target_seq_len:
                mask = mask[:, :target_seq_len]
        return mask

    if token_lengths is None or target_seq_len is None:
        return None

    if preserve_lists:
        return [[column < row_len for column in range(target_seq_len)] for row_len in token_lengths]

    mask = torch.zeros((len(token_lengths), target_seq_len), dtype=torch.bool, device=device)
    for idx, row_len in enumerate(token_lengths):
        mask[idx, :row_len] = True
    return mask


def _slice_batch_value(value: Any, start: int, stop: int, expected_batch_size: int) -> Any:
    # These fields declare a leading batch axis; a mismatched size is not a shared tensor.
    if isinstance(value, torch.Tensor | np.ndarray):
        if value.ndim == 0:
            return value
        if value.shape[0] != expected_batch_size:
            raise ValueError(f"Expected rollout batch size {expected_batch_size}, got shape={tuple(value.shape)}")
        return value[start:stop]
    if isinstance(value, dict):
        return {key: _slice_batch_value(item, start, stop, expected_batch_size) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_slice_batch_value(item, start, stop, expected_batch_size) for item in value)
    if isinstance(value, list):
        if len(value) != expected_batch_size:
            raise ValueError(f"Expected {expected_batch_size} rollout samples, got {len(value)}")
        return value[start:stop]
    return value


def _slice_rollout_output(output: Any, start: int, stop: int, batch_size: int) -> Any:
    if not isinstance(output, dict) or "payload" not in output:
        return _slice_batch_value(output, start, stop, batch_size)
    metadata = dict(output.get("metadata") or {})
    for group in ("prompt_embeddings", "rl"):
        if group in metadata:
            metadata[group] = _slice_batch_value(metadata[group], start, stop, batch_size)
    # Declarations, context and other model metadata are request-independent, not batch tensors.
    return {**output, "payload": _slice_batch_value(output["payload"], start, stop, batch_size), "metadata": metadata}


def split_diffusion_output_by_request(
    result: Any,
    req: Any,
    *,
    num_outputs_per_prompt: int,
) -> list[Any]:
    """Split a packed ``DiffusionOutput`` into one output per request.

    Payload samples, native trajectory fields and training groups explicitly carry
    a leading batch axis. Static declarations and non-training metadata are shared;
    no tensor is classified as shared merely because its first dimension differs.
    """
    outputs: list[Any] = []
    expected_batch_size = req.num_reqs * num_outputs_per_prompt
    for idx in range(req.num_reqs):
        start = idx * num_outputs_per_prompt
        stop = (idx + 1) * num_outputs_per_prompt
        outputs.append(
            result.__class__(
                output=_slice_rollout_output(result.output, start, stop, expected_batch_size),
                trajectory_timesteps=_slice_batch_value(result.trajectory_timesteps, start, stop, expected_batch_size),
                trajectory_latents=_slice_batch_value(result.trajectory_latents, start, stop, expected_batch_size),
                trajectory_log_probs=_slice_batch_value(result.trajectory_log_probs, start, stop, expected_batch_size),
                trajectory_decoded=_slice_batch_value(result.trajectory_decoded, start, stop, expected_batch_size),
                error=result.error,
                error_status_code=result.error_status_code,
                error_type=result.error_type,
                aborted=result.aborted,
                abort_message=result.abort_message,
                post_process_func=result.post_process_func,
                finished=result.finished,
                chunk_index=result.chunk_index,
                total_chunks=result.total_chunks,
                started_event_ids=result.started_event_ids,
                active_event_ids=result.active_event_ids,
                completed_event_ids=result.completed_event_ids,
                stage_durations=dict(result.stage_durations),
                peak_memory_mb=result.peak_memory_mb,
                to_cpu=result.to_cpu,
            )
        )
    return outputs
