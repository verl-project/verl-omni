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
"""Distillation loss dispatch for the omni hidden-state (nitrobrew) path."""

import logging
import math
import os
from collections.abc import Callable
from functools import partial
from typing import Any

import torch
from tensordict import NonTensorData, NonTensorStack, TensorDictBase
from verl.trainer.distillation import (
    distillation_loss,
    distillation_ppo_loss,
    register_distillation_loss,
)
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.padding import no_padding_2_padding
from verl.workers.utils.losses import ppo_loss

from verl_omni.trainer.distillation.nitrobrew_loss import (
    compute_nitrobrew_multi_kl,
    compute_nitrobrew_multi_reverse_kl,
    hidden_token_count,
)
from verl_omni.workers.config.omni.distillation import (
    HIDDEN_STATE_LOSS_MODES,
    OmniDistillationLossSettings,
    is_self_distillation_enabled,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register_distillation_loss(
    OmniDistillationLossSettings(names=["nitrobrew", "nitrobrew_reverse_kl"], use_hidden_states=True)
)  # type: ignore[arg-type]
def compute_nitrobrew_loss_aggregate(
    config,
    distillation_config,
    model_output: dict,
    data,
):
    """Aggregate per-token nitrobrew KL computed in the logits processor."""
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == response_mask_bool.shape

    # log_prob_min_clamp makes the computed KL no longer a true divergence; it
    # can go negative where the student locally outperforms the teacher on
    # clamped tokens. Floor at zero to prevent negative losses acting as reward.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, {}


def _compute_nitrobrew_in_logits_processor(
    distillation_config,
    data,
    student_logits: torch.Tensor,
    data_format: str,
) -> dict[str, torch.Tensor]:
    """Compute packed Nitrobrew losses for the rows consumed by the aggregate."""

    loss_mode = distillation_config.distillation_loss.loss_mode
    reverse = loss_mode == "nitrobrew_reverse_kl"

    teacher_hidden_states = data["teacher_hidden_states"]
    # NonTensorData flattened by tensordict on read-back.
    unembeds_map = data["teacher_unembeds"]
    key_to_id = data["teacher_key_to_id"]

    # Rearrange unembeds to be keyed by int teacher id (MOPD-aware).
    unembeds = {int(key_to_id[k]): W for k, W in unembeds_map.items()}

    key_ids = _per_token_teacher_key_ids(data, teacher_hidden_states, key_to_id)
    rollout_temperature = _per_token_rollout_temperature(data, teacher_hidden_states)

    fn = compute_nitrobrew_multi_reverse_kl if reverse else compute_nitrobrew_multi_kl
    return fn(
        student_logits=student_logits,
        teacher_hidden_states=teacher_hidden_states,
        teacher_key_ids=key_ids,
        teacher_unembeds=unembeds,
        config=distillation_config,
        data_format=data_format,
        response_rows=_response_prediction_mask(data, key_ids),
        student_logit_scale=rollout_temperature,
    )


def _expand_per_seq_values(per_seq: torch.Tensor, teacher_hidden_states: torch.Tensor) -> torch.Tensor:
    if teacher_hidden_states.is_nested:
        # unbind rather than offsets(): CPU nested tensors use the slow-path
        # layout and do not expose offsets().
        seq_lens = torch.tensor([t.shape[0] for t in teacher_hidden_states.unbind()], device=per_seq.device)
        return torch.repeat_interleave(per_seq, seq_lens)
    return per_seq.repeat_interleave(teacher_hidden_states.shape[1])


def _per_token_rollout_temperature(data, teacher_hidden_states: torch.Tensor) -> float | torch.Tensor:
    temperature = data.get("temperature", None)
    if isinstance(temperature, NonTensorData):
        temperature = temperature.data
    if isinstance(temperature, NonTensorStack):
        temperature = [item.data if isinstance(item, NonTensorData) else item for item in temperature]
    if temperature is None:
        return 1.0
    if isinstance(temperature, list | tuple):
        temperature = torch.as_tensor(temperature, dtype=torch.float64)
    if isinstance(temperature, torch.Tensor) and temperature.ndim != 0:
        if temperature.ndim != 1 or temperature.shape[0] != teacher_hidden_states.shape[0]:
            raise ValueError("rollout temperature must be a scalar or have one value per sequence")
        if not (torch.isfinite(temperature) & (temperature > 0)).all():
            raise ValueError("rollout temperature must be finite and positive")
        temperature = (
            temperature.to(device=teacher_hidden_states.device, dtype=torch.float64)
            .clamp(min=1e-8)
            .to(dtype=torch.float32)
        )
        if not (torch.isfinite(temperature) & (temperature > 0)).all():
            raise ValueError("rollout temperature must be finite and positive")
        return _expand_per_seq_values(temperature, teacher_hidden_states)

    temperature = float(temperature)
    if not (math.isfinite(temperature) and temperature > 0.0 and temperature <= torch.finfo(torch.float32).max):
        raise ValueError("rollout temperature must be finite and positive")
    return temperature


def _response_prediction_mask(data, key_ids: torch.Tensor) -> torch.Tensor | None:
    """Select the left-shifted response spans used by no_padding_2_padding."""
    prompts, responses = data.get("prompts"), data.get("responses")
    if prompts is None or responses is None:
        return None
    if prompts.is_nested:
        prompt_lens = prompts.offsets().diff()
        response_lens = responses.offsets().diff()
    else:
        attention_mask = data.get("attention_mask")
        if attention_mask is None or attention_mask.is_nested:
            return None
        prompt_lens = attention_mask[:, : prompts.shape[1]].sum(dim=1)
        response_lens = attention_mask[:, prompts.shape[1] :].sum(dim=1)

    ends = (prompt_lens + response_lens).cumsum(0)
    positions = torch.arange(key_ids.numel(), device=ends.device)
    seq = torch.searchsorted(ends[:-1], positions, right=True)
    stop = ends[seq] - 1
    return ((positions >= stop - response_lens[seq]) & (positions < stop)).to(key_ids.device)


def _per_seq_teacher_keys(data) -> list[str] | None:
    per_seq = data.get("teacher_key", None)
    if per_seq is None:
        return None
    if isinstance(per_seq, NonTensorStack):
        per_seq = list(per_seq)
    elif not isinstance(per_seq, list | tuple):
        per_seq = [per_seq]
    return [item.data if isinstance(item, NonTensorData) else item for item in per_seq]


def _per_token_teacher_key_ids(data, teacher_hidden_states, key_to_id):
    """[T] teacher ids over the packed token layout; single teacher -> all zeros."""
    device = teacher_hidden_states.device
    T = hidden_token_count(teacher_hidden_states)
    if len(key_to_id) <= 1:
        return torch.zeros(T, dtype=torch.long, device=device)

    keys = _per_seq_teacher_keys(data)
    if keys is None:
        logger.warning("multi-teacher hidden OPD without per-sequence teacher_key; routing all tokens to id 0")
        return torch.zeros(T, dtype=torch.long, device=device)

    unknown = sorted(set(keys) - set(key_to_id))
    if unknown:
        raise ValueError(f"teacher_key values {unknown} have no id mapping; known keys: {sorted(key_to_id)}.")
    per_seq_ids = torch.tensor([key_to_id[k] for k in keys], dtype=torch.long, device=device)
    return _expand_per_seq_values(per_seq_ids, teacher_hidden_states)


def _mask_like_response_mask(raw_response_mask: torch.Tensor, padded_bool_mask: torch.Tensor) -> torch.Tensor:
    """Convert a padded boolean mask back to the layout and dtype of ``raw_response_mask``."""
    if raw_response_mask.is_nested:
        pieces = [
            padded_bool_mask[i, : piece.size(0)].to(dtype=raw_response_mask.dtype)
            for i, piece in enumerate(raw_response_mask.unbind())
        ]
        return torch.nested.as_nested_tensor(pieces, layout=torch.jagged)
    return padded_bool_mask.to(dtype=raw_response_mask.dtype)


def _differentiable_zero(model_output: dict, fallback_device: torch.device) -> torch.Tensor:
    """Return a scalar zero anchored to the autograd graph when model outputs require grad."""
    for key in ("log_probs", "distillation_losses"):
        tensor = model_output.get(key)
        if isinstance(tensor, torch.Tensor):
            vals = tensor.values() if tensor.is_nested else tensor
            return vals.reshape(-1)[:0].sum(dtype=torch.float32)
    return torch.zeros((), dtype=torch.float32, device=fallback_device)


def _self_distillation_masks(
    raw_response_mask: torch.Tensor, sample_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    response_mask = raw_response_mask.bool()
    if response_mask.is_nested:
        response_mask = response_mask.to_padded_tensor(False)

    sample_mask = sample_mask.bool()
    if sample_mask.is_nested:
        sample_mask = sample_mask.to_padded_tensor(False)
    sample_mask = sample_mask.to(device=response_mask.device)
    if sample_mask.ndim == 1:
        sample_mask = sample_mask.unsqueeze(1).expand_as(response_mask)
    return response_mask, sample_mask


def count_self_distillation_targets(raw_response_mask: torch.Tensor, sample_mask: torch.Tensor) -> tuple[int, int]:
    """Count distilled response tokens and sequences containing at least one distilled token."""
    response_mask, sample_mask_2d = _self_distillation_masks(raw_response_mask, sample_mask)
    distill_mask = response_mask & sample_mask_2d
    return int(distill_mask.sum().item()), int(distill_mask.any(dim=-1).sum().item())


def prepare_self_distillation_batch_info(
    data: TensorDictBase, *, dp_group: torch.distributed.ProcessGroup | None = None, dp_size: int = 1
) -> dict[str, int]:
    """Recompute global distilled token and sequence counts for the current batch."""
    if "self_distill_mask" not in data.keys() or "response_mask" not in data.keys():
        return {}
    tokens, seqs = count_self_distillation_targets(data["response_mask"], data["self_distill_mask"])
    if dp_group is not None and dp_size > 1 and torch.distributed.is_initialized():
        counts = torch.tensor([tokens, seqs], dtype=torch.long, device=data["response_mask"].device)
        torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM, group=dp_group)
        tokens, seqs = int(counts[0].item()), int(counts[1].item())
    return {"self_distill_batch_num_tokens": tokens, "self_distill_global_batch_size": seqs}


def _clone_data_with_response_mask(
    data: TensorDictBase | dict[str, Any],
    new_mask: torch.Tensor,
    *,
    batch_num_tokens: int | None = None,
    global_batch_size: int | None = None,
) -> TensorDictBase | dict[str, Any]:
    """Shallow-copy data with a new response mask and optional loss denominators."""
    is_tensordict = isinstance(data, TensorDictBase)
    cloned = data.clone(recurse=False) if is_tensordict else dict(data)
    cloned["response_mask"] = new_mask
    for key, value in (("batch_num_tokens", batch_num_tokens), ("global_batch_size", global_batch_size)):
        if value is not None:
            cloned[key] = NonTensorData(value) if is_tensordict else value
    return cloned


def _compute_self_distillation_ppo_loss(
    config,
    distillation_config,
    model_output: dict,
    data,
    dp_group=None,
):
    """Combine per-sample self-distillation with optional GSPO/GRPO fallback on groups lacking context."""
    raw_response_mask = data["response_mask"]
    response_mask, sample_mask_2d = _self_distillation_masks(raw_response_mask, data["self_distill_mask"])

    distill_mask = response_mask & sample_mask_2d
    loss_cfg = distillation_config.distillation_loss
    fallback_to_pg = bool(distillation_config.self_teacher.fallback_to_pg)
    if loss_cfg.use_task_rewards:
        pg_mask = response_mask
    elif fallback_to_pg:
        pg_mask = response_mask & ~sample_mask_2d
    else:
        pg_mask = torch.zeros_like(response_mask)

    zero_scalar = _differentiable_zero(model_output, response_mask.device)
    zero_metric = torch.zeros((), dtype=torch.float32, device=response_mask.device)

    metrics: dict = {}
    batch_info = tu.get_non_tensor_data(data, "loss_batch_info", default=None) or {}
    if distill_mask.any():
        subset_tokens = subset_seqs = None
        if loss_cfg.use_task_rewards or not fallback_to_pg:
            if tu.get_non_tensor_data(data, "batch_num_tokens", default=None) is not None:
                subset_tokens = batch_info.get("self_distill_batch_num_tokens")
                if subset_tokens is None:
                    raise ValueError(
                        "self_distill_batch_num_tokens is required in loss_batch_info for subset normalization. "
                        "Set prepare_batch_fn to prepare_self_distillation_batch_info."
                    )
            if tu.get_non_tensor_data(data, "global_batch_size", default=None) is not None:
                subset_seqs = batch_info.get("self_distill_global_batch_size")
                if subset_seqs is None:
                    raise ValueError(
                        "self_distill_global_batch_size is required in loss_batch_info for subset normalization. "
                        "Set prepare_batch_fn to prepare_self_distillation_batch_info."
                    )
        distill_data = _clone_data_with_response_mask(
            data,
            _mask_like_response_mask(raw_response_mask, distill_mask),
            batch_num_tokens=subset_tokens,
            global_batch_size=subset_seqs,
        )
        distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, distill_data)
        metrics.update(distill_metrics)
    else:
        distill_loss = zero_scalar

    if pg_mask.any():
        pg_data = _clone_data_with_response_mask(data, _mask_like_response_mask(raw_response_mask, pg_mask))
        policy_loss, policy_metrics = ppo_loss(config, model_output, pg_data, dp_group)
        metrics.update(policy_metrics)
    else:
        policy_loss = zero_scalar

    distill_coef = loss_cfg.distillation_loss_coef if loss_cfg.use_task_rewards else 1.0
    total_loss = policy_loss + distill_loss * distill_coef
    dp_size = int(tu.get_non_tensor_data(data, "dp_size", default=1))
    metrics["distillation/loss"] = Metric(value=distill_loss.detach(), aggregation=AggregationType.SUM)
    metrics["self_distillation/distilled_tokens"] = Metric(
        value=distill_mask.sum().to(dtype=torch.float32) * dp_size, aggregation=AggregationType.SUM
    )
    metrics["self_distillation/fallback_tokens"] = Metric(
        value=(response_mask & ~sample_mask_2d).sum().to(dtype=torch.float32) * dp_size
        if fallback_to_pg and not loss_cfg.use_task_rewards
        else zero_metric,
        aggregation=AggregationType.SUM,
    )
    return total_loss, metrics


def build_omni_loss(config: Any, distillation_config: Any) -> tuple[Callable, Callable | None]:
    """Bind the actor loss and select its mini-batch preparation callback."""
    loss_fn = partial(omni_distillation_ppo_loss, config=config, distillation_config=distillation_config)
    prepare_batch_fn = (
        prepare_self_distillation_batch_info if is_self_distillation_enabled(distillation_config) else None
    )
    return loss_fn, prepare_batch_fn


def omni_distillation_ppo_loss(
    config,
    distillation_config,
    model_output: dict | None = None,
    data=None,
    dp_group=None,
    student_logits: torch.Tensor | None = None,
    data_format: str = "thd",
    **kwargs,
):
    """Same entry as verl's ``distillation_ppo_loss``: logits processor + final
    policy loss, with hidden modes dispatched to the chunked nitrobrew kernel
    and self-distillation fallback masking handled when ``self_distill_mask``
    is present."""
    loss_mode = distillation_config.distillation_loss.loss_mode
    use_hidden = loss_mode in HIDDEN_STATE_LOSS_MODES

    if student_logits is not None and use_hidden:
        return _compute_nitrobrew_in_logits_processor(distillation_config, data, student_logits, data_format)

    if (
        student_logits is None
        and data is not None
        and is_self_distillation_enabled(distillation_config)
        and "self_distill_mask" in data
    ):
        return _compute_self_distillation_ppo_loss(
            config=config,
            distillation_config=distillation_config,
            model_output=model_output,
            data=data,
            dp_group=dp_group,
        )

    return distillation_ppo_loss(
        config,
        distillation_config,
        model_output,
        data,
        dp_group,
        student_logits,
        data_format=data_format,
        **kwargs,
    )
