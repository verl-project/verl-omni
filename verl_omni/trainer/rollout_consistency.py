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
"""Rollout and training policy diagnostics for dense steps and masked responses."""

from __future__ import annotations

from typing import Any

import torch
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics

__all__ = ["compute_rollout_corr_metrics_from_batch", "compute_rollout_corr_metrics_from_logprobs"]


def compute_rollout_corr_metrics_from_logprobs(
    log_prob: torch.Tensor,
    rollout_log_prob: torch.Tensor,
    response_mask: torch.Tensor | None = None,
    *,
    timesteps: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compare aligned (B,) or (B, T) log probabilities over valid tokens or denoising steps."""
    if log_prob.shape != rollout_log_prob.shape:
        raise ValueError(
            f"log_prob shape {log_prob.shape} does not match rollout_log_prob shape {rollout_log_prob.shape}"
        )
    if log_prob.dim() == 1:
        log_prob = log_prob.unsqueeze(-1)
        rollout_log_prob = rollout_log_prob.unsqueeze(-1)
        if response_mask is not None and response_mask.dim() == 1:
            response_mask = response_mask.unsqueeze(-1)
        if timesteps is not None and timesteps.dim() == 1:
            timesteps = timesteps.unsqueeze(-1)

    if response_mask is None:
        mask_bool = torch.ones(log_prob.shape, dtype=torch.bool, device=log_prob.device)
    else:
        if response_mask.shape != log_prob.shape:
            raise ValueError(
                f"response_mask shape {response_mask.shape} does not match log_prob shape {log_prob.shape}"
            )
        mask_bool = response_mask.to(device=log_prob.device, dtype=torch.bool)
    if not mask_bool.any():
        return {}

    work_dtype = torch.promote_types(torch.promote_types(log_prob.dtype, rollout_log_prob.dtype), torch.float32)
    log_prob = log_prob.to(dtype=work_dtype)
    rollout_log_prob = rollout_log_prob.to(device=log_prob.device, dtype=work_dtype)
    offpolicy = compute_offpolicy_metrics(
        old_log_prob=log_prob, rollout_log_prob=rollout_log_prob, response_mask=mask_bool.to(dtype=work_dtype)
    )
    metrics = {
        f"rollout_corr/{key}": value.item() if isinstance(value, torch.Tensor) else float(value)
        for key, value in offpolicy.items()
    }
    abs_diff = (log_prob - rollout_log_prob).abs()
    valid_abs_diff = abs_diff[mask_bool]
    metrics["rollout_corr/logprob_abs_diff_mean"] = valid_abs_diff.mean().item()
    metrics["rollout_corr/logprob_abs_diff_max"] = valid_abs_diff.max().item()
    if timesteps is not None and timesteps.shape == log_prob.shape:
        valid_timesteps = timesteps.to(device=log_prob.device)[mask_bool]
        chunks_by_key: dict[str, list[torch.Tensor]] = {}
        for ts in torch.unique(valid_timesteps):
            key = f"rollout_corr/logprob_abs_diff/ts_{ts.item():.4g}"
            chunks_by_key.setdefault(key, []).append(valid_abs_diff[valid_timesteps == ts])
        for key, chunks in chunks_by_key.items():
            metrics[key] = torch.cat(chunks).mean().item()
    return metrics


def compute_rollout_corr_metrics_from_batch(
    batch: Any, *, bypass_mode: bool, use_response_mask: bool = True
) -> dict[str, float]:
    """Compare batch log probabilities when an independent training anchor is available."""
    if bypass_mode or batch is None:
        return {}
    tensors = getattr(batch, "batch", batch)
    if tensors is None or "old_log_probs" not in tensors or "rollout_log_probs" not in tensors:
        return {}
    return compute_rollout_corr_metrics_from_logprobs(
        tensors["old_log_probs"],
        tensors["rollout_log_probs"],
        response_mask=tensors.get("response_mask", None) if use_response_mask else None,
        timesteps=tensors.get("all_timesteps", None),
    )
