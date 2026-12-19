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
"""Composite UND + GEN loss helpers for Bagel Co-RL."""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric

logger = logging.getLogger(__name__)


def _bagel_corl_view(data: TensorDict, key: str):
    """Unwrap ``bagel_corl_{und,gen}`` NonTensorData views; never invent a fallback."""
    return tu.get_non_tensor_data(data, key, default=None)


_LANE_SCALAR_TYPES = (bool, int, float, str, type(None))


def _inherit_micro_batch_scalars(outer: TensorDict, view) -> None:
    """Copy non-tensor scalars from the outer micro-batch onto a lane view."""
    if outer is None or view is None or not isinstance(view, TensorDict):
        return
    try:
        keys = list(outer.keys())
    except Exception:
        return
    for key in keys:
        with contextlib.suppress(Exception):
            value = tu.get_non_tensor_data(outer, key, default=None)
            if not isinstance(value, _LANE_SCALAR_TYPES):
                continue
            if tu.get_non_tensor_data(view, key, default=None) is not None:
                continue
            tu.assign_non_tensor(view, **{key: value})


def _first_tensor_device(payload, depth: int = 2) -> torch.device | None:
    """Device of the first ``torch.Tensor`` reachable from ``payload`` within ``depth`` levels."""
    if isinstance(payload, torch.Tensor):
        return payload.device
    if depth <= 0 or payload is None:
        return None
    if isinstance(payload, dict) or hasattr(payload, "keys"):
        try:
            keys = list(payload.keys())
        except Exception:
            return None
        for key in keys:
            child = None
            with contextlib.suppress(Exception):
                child = payload.get(key) if hasattr(payload, "get") else payload[key]
            found = _first_tensor_device(child, depth - 1)
            if found is not None:
                return found
    return None


def _align_view_to_device(view, device: torch.device | None) -> None:
    """Move every tensor inside a non-tensor-stashed loss view onto ``device``, in place."""
    if view is None or device is None:
        return
    try:
        keys = list(view.keys())
    except Exception:
        return
    for key in keys:
        with contextlib.suppress(Exception):
            value = view.get(key) if hasattr(view, "get") else view[key]
            if isinstance(value, torch.Tensor) and value.device != device:
                view[key] = value.to(device)


def _bagel_lane_weight(config, key: str, *, default: float | str = 1.0, cast=float):
    """Read a Bagel Co-RL lane knob from ``config.diffusion_loss``."""
    try:
        raw = config.diffusion_loss.get(key, default)
    except (AttributeError, TypeError):
        raw = default
    return cast(raw)


def _singleton_loss_tensor(value, index):
    """Keep a batch dimension without unsupported jagged batch slicing or detaching gradients."""
    if value.is_nested:
        return torch.nested.as_nested_tensor([value.unbind(0)[index]], layout=value.layout)
    return value[index : index + 1]


def bagel_und_episode_loss(config, model_output, data, dp_group=None):
    """Average each episode's token objective before global episode normalization."""
    from verl.utils.py_functional import append_to_dict
    from verl.workers.utils.losses import ppo_loss

    normalizer = float(tu.get_non_tensor_data(data, "und_episode_normalizer", default=1.0))
    if normalizer <= 0:
        raise ValueError("UND episode normalizer must be positive")
    terms, metrics = [], {}
    for i in range(len(data)):
        tensor_keys = [key for key, value in data.items() if isinstance(value, torch.Tensor)]
        row = data.exclude(*tensor_keys)[i : i + 1].clone(recurse=False)
        for key in tensor_keys:
            row[key] = _singleton_loss_tensor(data[key], i)
        output = {
            key: _singleton_loss_tensor(value, i)
            for key, value in model_output.items()
            if isinstance(value, torch.Tensor)
        }
        valid = bool(row["response_mask"].any())
        if not valid:
            row["response_mask"] = torch.ones_like(row["response_mask"])
            for key in ("old_log_probs", "advantages", "ref_log_prob", "rollout_is_weights"):
                if key in row.keys():
                    row[key] = torch.zeros_like(row[key])
            metric_output = {key: torch.zeros_like(value) for key, value in output.items()}
        else:
            metric_output = output
        term, row_metrics = ppo_loss(config, metric_output, row, dp_group=dp_group)
        if not valid:
            raw = output["log_probs"]
            raw = raw.values() if raw.is_nested else raw
            term = torch.nan_to_num(raw).sum() * 0.0
        terms.append(term)
        append_to_dict(metrics, row_metrics)
        for key, value in row_metrics.items():
            leaf = {
                "actor/pg_loss": "pg_loss",
                "actor/ppo_kl": "update_kl",
                "kl_loss": "ref_kl",
                "actor/entropy_loss": "entropy",
            }.get(key)
            if leaf:
                raw_value = float(value.aggregate()) if isinstance(value, Metric) else float(value)
                metric = Metric(value=raw_value * int(valid) / normalizer, aggregation=AggregationType.SUM)
                append_to_dict(metrics, {f"actor/und/{leaf}": metric})
    return torch.stack(terms).sum() / normalizer, metrics


def _compute_und_lane_loss(
    config, model_output: dict, data: TensorDict, lane_device: torch.device | None, dp_group=None
) -> tuple[torch.Tensor | None, dict, Any]:
    from verl.workers.utils.losses import ppo_loss

    gradient_accumulation_steps = tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=None)
    und_output = model_output.get("und")
    und_data = _bagel_corl_view(data, "bagel_corl_und")
    _align_view_to_device(und_data, lane_device)
    _inherit_micro_batch_scalars(data, und_data)
    if und_output is None and und_data is not None and "log_probs" in model_output:
        und_output = model_output
    if und_output is None and und_data is None and model_output.get("modality") == "und":
        und_output = model_output
        und_data = data
    if und_data is None and und_output is not None and "bagel_corl_gen" not in data.keys():
        und_data = data

    metrics: dict = {}
    loss_value = None
    if und_output is not None and und_data is not None and "log_probs" in und_output:
        if tu.get_non_tensor_data(und_data, "und_episode_normalizer", default=None) is not None:
            und_loss, und_metrics = bagel_und_episode_loss(config, und_output, und_data, dp_group=dp_group)
        else:
            und_loss, und_metrics = ppo_loss(config, und_output, und_data, dp_group=dp_group)
            if gradient_accumulation_steps:
                und_loss = und_loss / gradient_accumulation_steps
        loss_value = und_loss * _bagel_lane_weight(config, "loss_weight_und")
        metrics.update(und_metrics)
        for key, value in und_metrics.items():
            leaf = {
                "actor/pg_loss": "pg_loss",
                "actor/ppo_kl": "update_kl",
                "kl_loss": "ref_kl",
                "actor/entropy_loss": "entropy",
            }.get(key)
            if leaf:
                metrics.setdefault(f"actor/und/{leaf}", value)
    return loss_value, metrics, und_output


def _record_gen_lane_metrics(metrics: dict, gen_metrics: dict, data: TensorDict, gen_loss: torch.Tensor) -> None:
    metrics.update(gen_metrics)
    normalized = bool(tu.get_non_tensor_data(data, "corl_loss_normalized", default=False))
    metric_weight = 1.0
    if normalized:
        normalizer = float(tu.get_non_tensor_data(data, "loss_normalizer", default=None))
        metric_weight = float(data["loss_unit_weight"].sum().item()) / normalizer
    for key, value in gen_metrics.items():
        leaf = {
            "actor/loss": "pg_loss",
            "actor/pg_clipfrac": "clipfrac",
            "actor/ratio_std": "ratio_std",
            "actor/ratio_mean": "ratio_mean",
            "actor/ratio_square_mean": "ratio_square_mean",
            "actor/ppo_kl": "update_kl",
            "actor/kl_loss": "ref_kl",
        }.get(key)
        if leaf:
            raw_value = float(value.aggregate()) if isinstance(value, Metric) else float(value)
            metrics[f"actor/gen/{leaf}"] = (
                Metric(value=raw_value * metric_weight, aggregation=AggregationType.SUM) if normalized else value
            )
    if "actor/gen/pg_loss" not in metrics:
        metrics["actor/gen/pg_loss"] = Metric(value=gen_loss.detach().item(), aggregation=AggregationType.SUM)
    metrics["actor/gen/total_loss"] = Metric(value=gen_loss.detach().item(), aggregation=AggregationType.SUM)
    metrics["gen/skipped_no_groups"] = Metric(value=0.0, aggregation=AggregationType.MEAN)


def bagel_composite_loss(config, model_output, data, dp_group=None):
    """Composite Co-RL loss: UND token PPO + GEN FlowGRPO on separate advantage views."""
    has_complete = bool(tu.get_non_tensor_data(data, "has_complete_gen_groups", default=False))
    skip_gen = bool(tu.get_non_tensor_data(data, "skip_gen", default=not has_complete))
    num_gen_rows = tu.get_non_tensor_data(data, "num_gen_rows", default=0) or 0

    model_output = model_output if isinstance(model_output, dict) else {}
    lane_device = _first_tensor_device(model_output) or _first_tensor_device(data)
    loss_value, metrics, und_output = _compute_und_lane_loss(config, model_output, data, lane_device, dp_group=dp_group)

    gen_data = _bagel_corl_view(data, "bagel_corl_gen")
    if tu.get_non_tensor_data(data, "bagel_corl_lane", default=None) == "gen":
        gen_data = data
    elif gen_data is not None and model_output.get("gen") is None and und_output is None:
        raise ValueError("GEN timestep loss requires row-aligned tagged data, not the full bagel_corl_gen view")
    _align_view_to_device(gen_data, lane_device)
    _inherit_micro_batch_scalars(data, gen_data)
    if skip_gen and und_output is not None:
        return loss_value, metrics
    if skip_gen or not has_complete or int(num_gen_rows) <= 0 or gen_data is None:
        metrics["gen/skipped_no_groups"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        if gen_data is None and has_complete and not skip_gen and int(num_gen_rows) > 0:
            metrics["gen/missing_flowgrpo_view"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        return (torch.zeros((), requires_grad=True) if loss_value is None else loss_value), metrics

    gen_output = model_output.get("gen")
    if gen_output is None and "log_probs" in model_output and und_output is None:
        gen_output = model_output
    if gen_output is None or "log_probs" not in gen_output:
        metrics["gen/skipped_no_groups"] = Metric(value=1.0, aggregation=AggregationType.MEAN)
        return (torch.zeros((), requires_grad=True) if loss_value is None else loss_value), metrics

    if not hasattr(gen_data, "keys") or "advantages" not in gen_data.keys():
        raise ValueError("bagel_corl_gen must carry FlowGRPO advantages for MoT GEN")

    if _bagel_lane_weight(config, "gen_regularizer", default="latent_kl", cast=str) == "velocity_mse":
        raise NotImplementedError(
            "gen_regularizer='velocity_mse' (UniGRPO Eq. 8) lands in Phase 2; use 'latent_kl' for now"
        )

    use_gen_kl = _bagel_lane_weight(config, "use_gen_kl_loss", default=False, cast=bool)
    if use_gen_kl and (
        "ref_prev_sample_mean" not in gen_data.keys()
        or any(key not in gen_output for key in ("prev_sample_mean", "std_dev_t"))
    ):
        raise ValueError("GEN reference KL requires ref_prev_sample_mean, prev_sample_mean, and std_dev_t")

    tu.assign_non_tensor(gen_data, pg_loss_metric_key="actor/gen/pg_loss")
    diffusion_loss_fn = globals().get("diffusion_loss")
    if diffusion_loss_fn is None:
        from verl_omni.workers.utils.losses import diffusion_loss as diffusion_loss_fn

    gen_loss, gen_metrics = diffusion_loss_fn(config, gen_output, gen_data, dp_group=dp_group, use_kl_loss=use_gen_kl)
    _record_gen_lane_metrics(metrics, gen_metrics, data, gen_loss)
    weighted_gen = gen_loss * _bagel_lane_weight(config, "loss_weight_gen")
    return (weighted_gen if loss_value is None else loss_value + weighted_gen), metrics
