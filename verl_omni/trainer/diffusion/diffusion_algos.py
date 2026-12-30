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
"""Diffusion-specific loss functions and KL penalties."""

import hashlib
import logging
import math
import random
import zlib
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.trainer.diffusion.diffusion_trainer_utils import group_index_from_uid, old_policy_decay
from verl_omni.trainer.diffusion.distillation.pdmd import pdmd_loss
from verl_omni.trainer.diffusion.distillation.tdm import (
    effective_huber_c,
    flow_revised_x0,
    tdm_fake_score_loss,
    tdm_surrogate_loss,
)
from verl_omni.workers.config import DiffusionActorConfig

logger = logging.getLogger(__name__)


@dataclass
class DiffusionLossResult:
    """Output from a batch-aware diffusion loss function."""

    loss: torch.Tensor
    metrics: dict[str, Any]
    add_loss_metric: bool = False


def _format_available_keys(mapping: Any) -> str:
    try:
        keys = sorted(str(key) for key in mapping.keys())
    except AttributeError:
        return f"<{type(mapping).__name__} has no keys()>"
    return "[" + ", ".join(keys) + "]"


def _require_positive_std_dev_t(std_dev_t: torch.Tensor, loss_name: str) -> None:
    if (std_dev_t <= 0).any():
        raise ValueError(
            f"{loss_name} divides by std_dev_t, which must be positive, but a training timestep has std_dev_t <= 0. "
            "A deterministic step, such as the final CPS step, cannot be a training timestep: keep it out of "
            "actor_rollout_ref.rollout.algo.sde_window_range."
        )


class DiffusionLossFn(ABC):
    """Abstract base for worker-side diffusion loss functions."""

    # Keys that must be present in ``model_output`` (tensors from the actor
    # forward pass, e.g. ``log_probs``). Subclasses override this so
    # ``validate_inputs`` can fail fast with a clear error when a pipeline
    # adapter does not populate everything the loss needs.
    required_model_output_keys: tuple[str, ...] = ()
    # Keys that must be present in ``data`` (batch tensors from rollout /
    # trainer, e.g. ``old_log_probs``, ``advantages``). Same early-check
    # contract as ``required_model_output_keys`` for batch-side inputs.
    required_data_keys: tuple[str, ...] = ()
    # Whether the loss trains against the LoRA ``old`` adapter that the rollout samples with.
    uses_old_adapter: bool = False
    # Extra EMA snapshots: (adapter name, algorithm config prefix).
    extra_ema_adapters: tuple[tuple[str, str], ...] = ()
    # Whether the loss reduces over whole rollout groups inside a micro batch, so the
    # trainer must not shuffle samples across micro batches.
    requires_whole_groups: bool = False
    # Whether the loss needs rollouts that share an initial seed; other losses refuse ``rollout.seed_group_size``.
    uses_seed_groups: bool = False

    def validate_inputs(
        self,
        *,
        loss_name: str,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> None:
        """Validate that the worker batch contains inputs required by this loss."""

        missing_model_output = [key for key in self.required_model_output_keys if key not in model_output]
        missing_data = [key for key in self.required_data_keys if key not in data]
        if not missing_model_output and not missing_data:
            return

        details = [f"Diffusion loss `{loss_name}` is missing required inputs."]
        if missing_model_output:
            details.append(f"Missing model_output keys: {missing_model_output}.")
            details.append(f"Available model_output keys: {_format_available_keys(model_output)}.")
        if missing_data:
            details.append(f"Missing data keys: {missing_data}.")
            details.append(f"Available data keys: {_format_available_keys(data)}.")
        raise KeyError(" ".join(details))

    @classmethod
    @abstractmethod
    def compute_loss(cls, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the pure mathematical loss and related metrics.

        Subclasses define concrete tensor arguments (e.g. ``old_log_prob``,
        ``log_prob``, ``advantages``) in their implementation.
        """
        raise NotImplementedError

    @abstractmethod
    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        """Compute loss and metrics from the worker batch."""
        raise NotImplementedError

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
    ) -> DataProto:
        """Prepare rollout outputs for actor update when the trainer has not already done so.

        Reverse-process policy-gradient losses such as FlowGRPO can keep the batch
        unchanged because their trainer path has already added ``old_log_probs`` and
        ``advantages``. Offline DPO can also keep
        the batch unchanged because offline preference data plus reference
        predictions provide the loss inputs directly. Forward-process online
        losses such as DiffusionNFT, and online DPO override this hook to turn final-latent
        rollouts and rewards into loss-specific actor tensors. Hooks that draw
        random values on the V1 driver can opt into deterministic replay by
        declaring an optional keyword-only ``actor_batch_generator``.
        """
        return batch

    @staticmethod
    def validate_trainer_config(config: Any) -> None:
        """Fail at trainer start on settings this loss cannot honour.

        Called by the direct-preference trainers at start. DGPO, AWM and CRD consume
        ``algorithm.train_timestep_range`` and ``algorithm.train_timestep_count``, so the other direct-preference
        losses reject them instead of silently ignoring them.
        """
        algorithm_cfg = config.algorithm
        for key in ("train_timestep_range", "train_timestep_count"):
            if getattr(algorithm_cfg, key, None) is not None:
                raise ValueError(f"algorithm.{key} is only used by the dgpo, awm and crd losses.")


DIFFUSION_LOSS_REGISTRY: dict[str, DiffusionLossFn] = {}


def register_diffusion_loss(name: str) -> Callable[[type[DiffusionLossFn]], type[DiffusionLossFn]]:
    """Register a worker-side diffusion loss function class."""

    def decorator(cls: type[DiffusionLossFn]) -> type[DiffusionLossFn]:
        DIFFUSION_LOSS_REGISTRY[name] = cls()
        return cls

    return decorator


def get_diffusion_loss_fn(name: str) -> DiffusionLossFn:
    """Get a worker-side diffusion loss function by name."""
    if name not in DIFFUSION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported diffusion loss mode: {name}. Supported modes are: {list(DIFFUSION_LOSS_REGISTRY.keys())}"
        )
    return DIFFUSION_LOSS_REGISTRY[name]


class DiffusionAdvantageEstimator(str, Enum):
    """Advantage estimators specific to diffusion-based training."""

    FLOW_GRPO = "flow_grpo"
    DANCE_GRPO = "dance_grpo"


DIFFUSION_ADV_ESTIMATOR_REGISTRY: dict[str, Any] = {}
ESTIMATOR_FIELDS_REGISTRY: dict[str, tuple[str, ...]] = {}


def register_diffusion_adv_est(
    name_or_enum: str | DiffusionAdvantageEstimator, *, trajectory_fields: tuple[str, ...] = ()
) -> Any:
    """Register a diffusion advantage estimator function with the given name.

    Args:
        name_or_enum: `(str)` or `(DiffusionAdvantageEstimator)`
            The name or enum of the advantage estimator.
        trajectory_fields: Additional row fields to pass as keyword arguments, including on padded V1 batches.

    """

    def decorator(fn):
        name = name_or_enum.value if isinstance(name_or_enum, Enum) else name_or_enum
        if name in DIFFUSION_ADV_ESTIMATOR_REGISTRY and DIFFUSION_ADV_ESTIMATOR_REGISTRY[name] != fn:
            raise ValueError(
                f"Diffusion adv estimator {name} has already been registered: "
                f"{DIFFUSION_ADV_ESTIMATOR_REGISTRY[name]} vs {fn}"
            )
        ESTIMATOR_FIELDS_REGISTRY[name] = trajectory_fields
        DIFFUSION_ADV_ESTIMATOR_REGISTRY[name] = fn
        return fn

    return decorator


def get_diffusion_adv_estimator_fn(name_or_enum):
    """Get the diffusion advantage estimator function with a given name."""
    name = name_or_enum.value if isinstance(name_or_enum, Enum) else name_or_enum
    if name not in DIFFUSION_ADV_ESTIMATOR_REGISTRY:
        raise ValueError(
            f"Unknown diffusion advantage estimator: {name}. Supported: {list(DIFFUSION_ADV_ESTIMATOR_REGISTRY.keys())}"
        )
    return DIFFUSION_ADV_ESTIMATOR_REGISTRY[name]


@register_diffusion_adv_est(DiffusionAdvantageEstimator.FLOW_GRPO)
@register_diffusion_adv_est(DiffusionAdvantageEstimator.DANCE_GRPO)
def compute_flow_grpo_outcome_advantage(
    sample_level_rewards: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-4,
    norm_adv_by_std_in_grpo: bool = True,
    global_std: bool = True,
    config: Optional[DictConfig] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute advantage for GRPO, operating only on Outcome reward
    (with only one scalar reward for each response).

    Args:
        sample_level_rewards: `(torch.Tensor)`
            shape is (bs, response_length)
        index: `(np.ndarray)`
            index array for grouping
        epsilon: `(float)`
            small value to avoid division by zero
        norm_adv_by_std_in_grpo: `(bool)`
            whether to scale the GRPO advantage
        global_std: `(bool)`
            whether to use global std for advantage normalization
        config: `(Optional[DictConfig])`
            algorithm configuration object

    Note:
        If norm_adv_by_std_in_grpo is True, the advantage is scaled by the std, as in the original GRPO.
        If False, the advantage is not scaled, as in Dr.GRPO (https://arxiv.org/abs/2503.20783).

    Returns:
        advantages: `(torch.Tensor)`
            shape is (bs, response_length)
        Returns: `(torch.Tensor)`
            shape is (bs, response_length)
    """
    scores = sample_level_rewards.clone()
    assert scores.ndim == 2
    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        if global_std:
            batch_std = scores.std(unbiased=scores.numel() > 1)
        else:
            batch_std = None

        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])
        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = id2score[idx][0]
                if global_std:
                    id2std[idx] = batch_std
                else:
                    id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                if global_std:
                    id2std[idx] = batch_std
                else:
                    id2std[idx] = torch.std(scores_tensor)
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]

    return scores, scores


@register_diffusion_loss("flow_grpo")
@register_diffusion_loss("dance_grpo")
class FlowGRPOLoss(DiffusionLossFn):
    """Flow-GRPO clipped policy objective."""

    required_model_output_keys = ("log_probs",)
    required_data_keys = ("old_log_probs", "advantages")

    @classmethod
    def compute_loss(
        cls,
        *,
        old_log_prob: torch.Tensor,
        log_prob: torch.Tensor,
        advantages: torch.Tensor,
        config: DiffusionActorConfig,
        rollout_is_weights: Optional[torch.Tensor] = None,
        defer_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the clipped policy objective and related metrics for FlowGRPO.

        Adapted from
        https://github.com/yifan123/flow_grpo/blob/main/scripts/train_sd3_fast.py#L885

        Args:
            old_log_prob (torch.Tensor):
                Log-probabilities of actions under the old policy, shape (batch_size,).
            log_prob (torch.Tensor):
                Log-probabilities of actions under the current policy, shape (batch_size,).
            advantages (torch.Tensor):
                Advantage estimates for each action, shape (batch_size,).
            config (verl_omni.workers.config.DiffusionActorConfig):
                Config for the actor.
            rollout_is_weights (Optional[torch.Tensor]):
                Optional Rollout Correction multiplier (same shape as ``log_prob``) combining
                IS weights and RS rejection (rejected samples have weight 0). When provided,
                the per-element policy loss is multiplied by these (detached) weights before
                the mean reduction.
            defer_metrics (bool): Keep metrics as detached scalars on the input device.
        """
        assert config is not None, "config is required for FlowGRPOLoss!"
        loss_cfg = config.diffusion_loss
        advantages = torch.clamp(
            advantages,
            -loss_cfg.adv_clip_max,
            loss_cfg.adv_clip_max,
        )
        log_ratio = log_prob - old_log_prob
        ratio = torch.exp(log_ratio)
        unclipped_loss = -advantages * ratio
        clipped_loss = -advantages * torch.clamp(
            ratio,
            1.0 - loss_cfg.clip_ratio,
            1.0 + loss_cfg.clip_ratio,
        )
        per_elem_loss = torch.maximum(unclipped_loss, clipped_loss)
        if rollout_is_weights is not None:
            per_elem_loss = per_elem_loss * rollout_is_weights.detach()
        pg_loss = torch.mean(per_elem_loss)

        with torch.no_grad():
            ppo_kl = torch.mean(-log_ratio)
            pg_clipfrac = torch.mean((torch.abs(ratio - 1.0) > loss_cfg.clip_ratio).float())
            pg_clipfrac_higher = torch.mean((ratio - 1.0 > loss_cfg.clip_ratio).float())
            pg_clipfrac_lower = torch.mean((1.0 - ratio > loss_cfg.clip_ratio).float())
            ratio_mean = ratio.mean()
            ratio_std = ratio.std(unbiased=ratio.numel() > 1)

        pg_metrics = {
            "actor/ppo_kl": ppo_kl,
            "actor/pg_clipfrac": pg_clipfrac,
            "actor/pg_clipfrac_higher": pg_clipfrac_higher,
            "actor/pg_clipfrac_lower": pg_clipfrac_lower,
            "actor/ratio_mean": ratio_mean,
            "actor/ratio_std": ratio_std,
        }
        if defer_metrics:
            return pg_loss, pg_metrics
        return pg_loss, {key: value.item() for key, value in pg_metrics.items()}

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            old_log_prob=data["old_log_probs"],
            log_prob=model_output["log_probs"],
            advantages=data["advantages"],
            config=config,
            rollout_is_weights=data.get("rollout_is_weights", None),
            defer_metrics=tu.get_non_tensor_data(data, "defer_diffusion_metrics", default=False),
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)


@register_diffusion_loss("flow_dppo")
class FlowDPPOLoss(DiffusionLossFn):
    """Flow-DPPO policy objective with an exact divergence trust-region mask."""

    required_model_output_keys = ("log_probs", "prev_sample_mean", "std_dev_t", "sqrt_dt")
    required_data_keys = ("old_log_probs", "advantages", "old_prev_sample_mean")

    @staticmethod
    def _broadcast_sqrt_dt(sqrt_dt: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if sqrt_dt.ndim == 0:
            return sqrt_dt.reshape(1, *([1] * (target.ndim - 1)))
        return sqrt_dt.reshape(sqrt_dt.shape[0], *([1] * (target.ndim - 1)))

    @classmethod
    def compute_loss(
        cls,
        *,
        old_log_prob: torch.Tensor,
        log_prob: torch.Tensor,
        advantages: torch.Tensor,
        config: DiffusionActorConfig,
        old_prev_sample_mean: torch.Tensor,
        prev_sample_mean: torch.Tensor,
        std_dev_t: torch.Tensor,
        sqrt_dt: torch.Tensor,
        rollout_is_weights: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute Flow-DPPO's asymmetric KL-mask policy objective.

        Flow-DPPO replaces PPO ratio clipping with an exact Gaussian KL
        trust-region mask. Updates are masked only when they both exceed the
        divergence threshold and move farther from the old policy.
        """
        assert config is not None, "config is required for FlowDPPOLoss!"
        loss_cfg = config.diffusion_loss
        advantages = advantages.detach()

        log_ratio = log_prob - old_log_prob
        ratio = torch.exp(log_ratio)
        unclipped_loss = -advantages * ratio

        mean_diff_sq = (prev_sample_mean - old_prev_sample_mean).pow(2)
        if getattr(loss_cfg, "add_kl_coefficient", True):
            _require_positive_std_dev_t(std_dev_t, "FlowDPPOLoss")
            sigma_t = std_dev_t * cls._broadcast_sqrt_dt(sqrt_dt, std_dev_t)
            kl_per_elem = mean_diff_sq / (2 * sigma_t.pow(2))
        else:
            kl_per_elem = mean_diff_sq / 2
        if kl_per_elem.ndim > 1:
            kl_per_sample = kl_per_elem.mean(dim=tuple(range(1, kl_per_elem.ndim)))
        else:
            kl_per_sample = kl_per_elem

        kl_mask_threshold = loss_cfg.kl_mask_threshold
        high_kl_mask = kl_per_sample >= kl_mask_threshold
        pos_rm_mask = high_kl_mask & (ratio > 1.0) & (advantages > 0)
        neg_rm_mask = high_kl_mask & (ratio < 1.0) & (advantages < 0)
        rm_mask = pos_rm_mask | neg_rm_mask
        keep_mask = (~rm_mask).detach()

        zero = torch.zeros((), dtype=unclipped_loss.dtype, device=unclipped_loss.device)
        per_elem_loss = torch.where(keep_mask, unclipped_loss, zero)
        if rollout_is_weights is not None:
            per_elem_loss = per_elem_loss * rollout_is_weights.detach()
        pg_loss = torch.mean(per_elem_loss)

        with torch.no_grad():
            ratio_std = ratio.std(unbiased=False)
            pg_metrics = {
                "actor/ppo_kl": torch.mean(-log_ratio).detach().item(),
                "actor/approx_kl": (0.5 * log_ratio.pow(2)).mean().detach().item(),
                "actor/ratio_mean": ratio.mean().detach().item(),
                "actor/ratio_std": ratio_std.detach().item(),
                "actor/ratio_min": ratio.min().detach().item(),
                "actor/ratio_max": ratio.max().detach().item(),
                "actor/kl_new_old_mean": kl_per_sample.mean().detach().item(),
                "actor/kl_new_old_max": kl_per_sample.max().detach().item(),
                "actor/kl_mask_fraction": high_kl_mask.float().mean().detach().item(),
                "actor/pos_rm_fraction": pos_rm_mask.float().mean().detach().item(),
                "actor/neg_rm_fraction": neg_rm_mask.float().mean().detach().item(),
                "actor/masked_fraction": rm_mask.float().mean().detach().item(),
                "actor/unmasked_fraction": keep_mask.float().mean().detach().item(),
            }
        return pg_loss, pg_metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            old_log_prob=data["old_log_probs"],
            log_prob=model_output["log_probs"],
            advantages=data["advantages"],
            old_prev_sample_mean=data["old_prev_sample_mean"],
            prev_sample_mean=model_output["prev_sample_mean"],
            std_dev_t=model_output["std_dev_t"],
            sqrt_dt=model_output["sqrt_dt"],
            config=config,
            rollout_is_weights=data.get("rollout_is_weights", None),
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)


@register_diffusion_loss("grpo_guard")
class GRPOGuardLoss(DiffusionLossFn):
    """GRPO-Guard clipped policy objective with reverse-SDE mean drift."""

    required_model_output_keys = ("log_probs", "prev_sample_mean", "std_dev_t", "sqrt_dt")
    required_data_keys = ("old_log_probs", "advantages", "old_prev_sample_mean")

    @staticmethod
    def _reduce_per_sample(tensor: torch.Tensor, batch_size: int, name: str) -> torch.Tensor:
        """Reduce a scalar or per-sample tensor ``(B, ...)`` to shape ``(B,)``."""
        if tensor.ndim == 0:
            return tensor.expand(batch_size)
        if tensor.shape[0] == 1 and batch_size > 1:
            reduced = tensor if tensor.ndim == 1 else tensor.reshape(1, -1).mean(dim=1)
            return reduced.expand(batch_size)
        if tensor.shape[0] != batch_size:
            raise ValueError(f"{name} batch size mismatch: expected {batch_size} or 1, got {tensor.shape[0]}.")
        if tensor.ndim == 1:
            return tensor
        return tensor.reshape(batch_size, -1).mean(dim=1)

    @classmethod
    def compute_loss(
        cls,
        *,
        old_log_prob: torch.Tensor,
        log_prob: torch.Tensor,
        advantages: torch.Tensor,
        config: DiffusionActorConfig,
        old_prev_sample_mean: torch.Tensor,
        prev_sample_mean: torch.Tensor,
        std_dev_t: torch.Tensor,
        sqrt_dt: torch.Tensor,
        rollout_is_weights: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the GRPO-Guard policy objective.

        GRPO-Guard (https://arxiv.org/abs/2510.22319) augments the standard
        Flow-GRPO importance ratio with a "ratio-mean bias" term that explicitly
        penalises drift in the reverse-SDE proposal mean of the current policy
        relative to the rollout policy. The mean drift is then projected onto the
        same scale as ``log_prob - old_log_prob`` via the per-step diffusion
        coefficient ``sqrt_dt * sigma_t``, and the final policy loss is rescaled
        by ``1 / sqrt_dt**2`` so that gradients have a consistent magnitude across
        timesteps.

        Args:
            old_log_prob (torch.Tensor): Log-probabilities under the old policy,
                shape ``(B,)``.
            log_prob (torch.Tensor): Log-probabilities under the current policy,
                shape ``(B,)``.
            advantages (torch.Tensor): Advantage estimates, shape ``(B,)``.
            config: Actor configuration; ``diffusion_loss.clip_ratio`` and
                ``diffusion_loss.adv_clip_max`` are read from it.
            old_prev_sample_mean (torch.Tensor): Reverse-SDE mean from the rollout
                policy, shape ``(B, ...)``.
            prev_sample_mean (torch.Tensor): Reverse-SDE mean from the current
                policy, shape ``(B, ...)``.
            std_dev_t (torch.Tensor): Per-step SDE standard deviation, shape
                ``(B, 1, 1, ...)`` or scalar.
            sqrt_dt (torch.Tensor): ``sqrt(-dt)`` for the current denoising step,
                shape ``(B,)`` or scalar.
            rollout_is_weights (Optional[torch.Tensor]):
                Optional Rollout Correction multiplier (same shape as ``log_prob``) combining
                IS weights and RS rejection (rejected samples have weight 0). When provided,
                the per-element policy loss is multiplied by these (detached) weights before
                the mean reduction.
        """
        loss_cfg = config.diffusion_loss
        advantages = torch.clamp(
            advantages,
            -loss_cfg.adv_clip_max,
            loss_cfg.adv_clip_max,
        )

        _require_positive_std_dev_t(std_dev_t, "GRPOGuardLoss")
        batch_size = log_prob.shape[0]
        sigma_t = cls._reduce_per_sample(std_dev_t, batch_size, "std_dev_t")
        sqrt_dt_per_sample = cls._reduce_per_sample(sqrt_dt, batch_size, "sqrt_dt")
        scale = sqrt_dt_per_sample * sigma_t  # per-sample (B,)

        # mean over all non-batch dimensions: (B, ...) -> (B,)
        mean_diff_sq = (prev_sample_mean - old_prev_sample_mean).pow(2)
        if mean_diff_sq.ndim > 1:
            mean_diff_sq = mean_diff_sq.mean(dim=tuple(range(1, mean_diff_sq.ndim)))
        ratio_mean_bias = mean_diff_sq / (2 * scale.pow(2))

        log_ratio = log_prob - old_log_prob
        ratio = torch.exp((log_ratio + ratio_mean_bias) * scale)

        unclipped_loss = -advantages * ratio
        clipped_loss = -advantages * torch.clamp(
            ratio,
            1.0 - loss_cfg.clip_ratio,
            1.0 + loss_cfg.clip_ratio,
        )
        per_elem_loss = torch.maximum(unclipped_loss, clipped_loss)
        if rollout_is_weights is not None:
            per_elem_loss = per_elem_loss * rollout_is_weights.detach()
        pg_loss = torch.mean(per_elem_loss / sqrt_dt_per_sample.pow(2))

        with torch.no_grad():
            ppo_kl = torch.mean(-log_ratio)
            pg_clipfrac = torch.mean((torch.abs(ratio - 1.0) > loss_cfg.clip_ratio).float())
            pg_clipfrac_higher = torch.mean((ratio - 1.0 > loss_cfg.clip_ratio).float())
            pg_clipfrac_lower = torch.mean((1.0 - ratio > loss_cfg.clip_ratio).float())
            ratio_mean = ratio.mean()
            ratio_std = ratio.std(unbiased=False)

        pg_metrics = {
            "actor/ppo_kl": ppo_kl.detach().item(),
            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
            "actor/pg_clipfrac_higher": pg_clipfrac_higher.detach().item(),
            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
            "actor/ratio_mean": ratio_mean.detach().item(),
            "actor/ratio_std": ratio_std.detach().item(),
        }
        return pg_loss, pg_metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            old_log_prob=data["old_log_probs"],
            log_prob=model_output["log_probs"],
            advantages=data["advantages"],
            old_prev_sample_mean=data["old_prev_sample_mean"],
            prev_sample_mean=model_output["prev_sample_mean"],
            std_dev_t=model_output["std_dev_t"],
            sqrt_dt=model_output["sqrt_dt"],
            config=config,
            rollout_is_weights=data.get("rollout_is_weights", None),
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)


@register_diffusion_loss("dpo")
class DPOLoss(DiffusionLossFn):
    """DPO loss with win/reward optimization."""

    required_model_output_keys = ("noise", "latent", "noise_pred")
    required_data_keys = ("ref_noise_pred", "sample_level_rewards")

    @staticmethod
    def build_online_dpo_pair_indices(
        *,
        uids: np.ndarray,
        scores: torch.Tensor,
    ) -> list[int]:
        """Build one adjacent top-vs-bottom chosen/rejected pair per prompt."""

        flat_scores = scores.squeeze(-1) if scores.ndim > 1 else scores
        score_values = flat_scores.detach().cpu().float().tolist()
        uid_values = np.asarray(uids, dtype=object).reshape(-1)
        if len(uid_values) != len(score_values):
            raise ValueError(
                f"Online DPO pairing expects one uid per score, got {len(uid_values)} vs {len(score_values)}."
            )

        uid_to_indices: dict[Any, list[int]] = defaultdict(list)
        for idx, uid in enumerate(uid_values):
            uid_to_indices[uid].append(idx)

        selected_indices: list[int] = []
        for group_indices in uid_to_indices.values():
            if len(group_indices) < 2:
                continue

            sorted_indices = sorted(group_indices, key=lambda idx: score_values[idx], reverse=True)
            selected_indices.extend([sorted_indices[0], sorted_indices[-1]])

        return selected_indices

    @staticmethod
    def _select_dataproto_indices(batch: DataProto, selected_indices: list[int]) -> DataProto:
        selected_non_tensor = {}
        for key, value in batch.non_tensor_batch.items():
            try:
                if len(value) == len(batch):
                    values = np.empty(len(value), dtype=object)
                    values[:] = list(value)
                    selected_non_tensor[key] = values[selected_indices]
                else:
                    selected_non_tensor[key] = value
            except TypeError:
                selected_non_tensor[key] = value

        selected_tensor = torch.as_tensor(selected_indices, dtype=torch.long)
        return DataProto(
            batch=batch.batch[selected_tensor],
            non_tensor_batch=selected_non_tensor,
            meta_info=batch.meta_info,
        )

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
    ) -> DataProto:
        """Offline: no-op. Online: pick top/bottom reward pair per prompt uid."""
        rewards = reward_tensor.squeeze(-1).float() if reward_tensor.ndim > 1 else reward_tensor.float()
        if config.algorithm.sample_source == "offline":
            return batch

        if "uid" not in batch.non_tensor_batch:
            raise KeyError("Online DPO pairing requires `uid` in non_tensor_batch.")

        selected_indices = DPOLoss.build_online_dpo_pair_indices(
            uids=batch.non_tensor_batch["uid"],
            scores=rewards,
        )
        if not selected_indices:
            raise RuntimeError("Online DPO could not build preference pairs; increase actor_rollout_ref.rollout.n.")

        batch = DPOLoss._select_dataproto_indices(batch, selected_indices)
        batch.meta_info["prepare_actor_batch_selected_indices"] = selected_indices
        return batch

    @classmethod
    def _dpo_adjacent_pairs_share_prompt_uid(cls, index: Any, n: int) -> bool:
        """Return True if each adjacent (chosen, rejected) pair shares the same prompt uid.

        Avoids slicing or ``np.asarray`` on TensorDict / TensorClass handles (batch_dims==0), which
        cannot be indexed like a plain tensor.
        """
        if isinstance(index, torch.Tensor):
            flat = index.reshape(-1)[:n]
            return bool(torch.all(flat[0::2] == flat[1::2]).item())
        if isinstance(index, np.ndarray):
            flat = np.asarray(index).reshape(-1)[:n]
            return bool(np.all(flat[0::2] == flat[1::2]))
        if isinstance(index, list | tuple):
            flat = np.asarray(index, dtype=object).reshape(-1)[:n]
            return bool(np.all(flat[0::2] == flat[1::2]))
        tolist = getattr(index, "tolist", None)
        if callable(tolist):
            try:
                raw = tolist()
            except (RuntimeError, TypeError, ValueError):
                raw = None
            if raw is not None and not isinstance(raw, str | bytes | bytearray):
                flat = np.asarray(raw, dtype=object).reshape(-1)[:n]
                return bool(np.all(flat[0::2] == flat[1::2]))
        raise TypeError(
            f"DPO `index` (prompt uid) has unsupported type {type(index)}. "
            "Use a torch.Tensor, numpy.ndarray, list, or tuple (or pass uids via non_tensor batch)."
        )

    @classmethod
    def compute_loss(
        cls,
        noise: torch.Tensor,
        latent: torch.Tensor,
        model_noise_pred: torch.Tensor,
        ref_noise_pred: torch.Tensor,
        sample_level_rewards: torch.Tensor,
        config: Optional[DictConfig | DiffusionActorConfig] = None,
        *,
        index: Optional[np.ndarray | torch.Tensor | list[Any]] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute DPO loss from adjacent ``chosen, rejected`` sample pairs.
        Adapted from https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/dpo/loss.py
        """
        assert config is not None
        assert isinstance(config, DiffusionActorConfig)

        scores = sample_level_rewards.squeeze(-1) if sample_level_rewards.ndim > 1 else sample_level_rewards
        if scores.shape[0] < 2 or scores.shape[0] % 2 != 0:
            raise ValueError("DPO loss expects an even batch of adjacent chosen/rejected pairs.")
        if index is not None:
            n = int(scores.shape[0])
            if not cls._dpo_adjacent_pairs_share_prompt_uid(index, n):
                raise ValueError("DPO loss expects each adjacent chosen/rejected pair to share the same prompt uid.")

        chosen_scores = scores[0::2]
        rejected_scores = scores[1::2]
        if torch.any(chosen_scores < rejected_scores).item():
            raise ValueError("DPO loss expects each chosen sample reward to be >= its rejected pair reward.")

        beta = config.diffusion_loss.dpo_beta
        target = noise.float() - latent.float()
        model_err = ((model_noise_pred.float() - target) ** 2).flatten(1).mean(dim=1)
        ref_err = ((ref_noise_pred.float() - target) ** 2).flatten(1).mean(dim=1)

        model_w_err = model_err[0::2]
        model_l_err = model_err[1::2]
        ref_w_err = ref_err[0::2]
        ref_l_err = ref_err[1::2]
        w_diff = model_w_err - ref_w_err
        l_diff = model_l_err - ref_l_err
        inside_term = -0.5 * beta * (w_diff - l_diff)
        implicit_acc = (inside_term > 0).sum().float() / inside_term.size(0)
        dpo_loss = -F.logsigmoid(inside_term).mean()

        with torch.no_grad():
            implicit_reward_chosen = -0.5 * beta * w_diff
            implicit_reward_rejected = -0.5 * beta * l_diff
            reward_margins = implicit_reward_chosen - implicit_reward_rejected
            metrics = {
                "actor/dpo_loss": dpo_loss.detach().item(),
                "actor/implicit_acc": implicit_acc.detach().item(),
                "rewards/chosen": implicit_reward_chosen.mean().detach().item(),
                "rewards/rejected": implicit_reward_rejected.mean().detach().item(),
                "rewards/margins": reward_margins.mean().detach().item(),
            }
        return dpo_loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            noise=model_output["noise"],
            latent=model_output["latent"],
            model_noise_pred=model_output["noise_pred"],
            ref_noise_pred=data["ref_noise_pred"],
            sample_level_rewards=data["sample_level_rewards"],
            config=config,
            index=tu.get_non_tensor_data(data, "uid", default=None),
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)


@register_diffusion_loss("diffusion_nft")
class DiffusionNFTLoss(DiffusionLossFn):
    """DiffusionNFT forward-process direct-preference objective."""

    uses_old_adapter = True
    required_model_output_keys = (
        "forward_prediction",
        "old_prediction",
        "ref_forward_prediction",
        "x0",
        "xt",
        "t_expanded",
    )
    required_data_keys = ("reward_prob",)

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        ref_forward_prediction: torch.Tensor,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t_expanded: torch.Tensor,
        reward_prob: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the DiffusionNFT policy loss and auxiliary metrics.

        `dL/dv_theta` decomposes into exactly two parts, because `old` is detached and only
        `v_theta` moves both x0 estimates (with `dx0_pos/dv_theta = -t*beta` and
        `dx0_neg/dv_theta = +t*beta`, which cancels the `1/beta` in the loss):

            dL/dv_theta  ~  A*2/w * ( [ beta * t * (v_theta - v_old) ]  -  [ 2*(r-0.5) * (x0_old - x0) ] )
                                      \\____________ A * beta ____________/     \\_______ adv, no A _______/

        Only the first term grows with `A * beta`; the second is the whole learning signal, and
        `A` cancels out of it because `r - 0.5 = adv / (2*A)`. `log10_signal_ratio` reports the
        two scales separately, since the `1/beta` scaling of the loss values hides that balance.
        """
        loss_cfg = config.diffusion_loss
        beta = loss_cfg.mix_beta

        old_prediction = old_prediction.detach()
        ref_forward_prediction = ref_forward_prediction.detach()
        reward_weight = reward_prob
        if reward_weight.ndim > 1:
            reward_weight = reward_weight.flatten(1).mean(dim=1)
        reward_weight = reward_weight.to(device=x0.device, dtype=x0.dtype)

        reduce_dims = tuple(range(1, x0.ndim))
        positive_prediction = beta * forward_prediction + (1.0 - beta) * old_prediction
        implicit_negative_prediction = (1.0 + beta) * old_prediction - beta * forward_prediction

        x0_prediction = xt - t_expanded * positive_prediction
        negative_x0_prediction = xt - t_expanded * implicit_negative_prediction

        with torch.no_grad():
            positive_weight = (
                torch.abs(x0_prediction.double() - x0.double())
                .mean(dim=reduce_dims, keepdim=True)
                .clip(min=loss_cfg.adaptive_weight_min)
                .to(dtype=x0_prediction.dtype)
            )
            negative_weight = (
                torch.abs(negative_x0_prediction.double() - x0.double())
                .mean(dim=reduce_dims, keepdim=True)
                .clip(min=loss_cfg.adaptive_weight_min)
                .to(dtype=negative_x0_prediction.dtype)
            )

        positive_loss = ((x0_prediction - x0) ** 2 / positive_weight).mean(dim=reduce_dims)
        negative_loss = ((negative_x0_prediction - x0) ** 2 / negative_weight).mean(dim=reduce_dims)
        policy_loss_per_sample = (reward_weight * positive_loss / beta) + ((1.0 - reward_weight) * negative_loss / beta)
        policy_loss = (policy_loss_per_sample * loss_cfg.adv_clip_max).mean()

        ref_kl_loss = ((forward_prediction - ref_forward_prediction) ** 2).mean(dim=reduce_dims).mean()
        loss = policy_loss + loss_cfg.ref_kl_coef * ref_kl_loss

        with torch.no_grad():
            # The two gradient-scale terms of the decomposition in the docstring: the reward-free
            # contraction onto `v_old`, and the reward term, from which `adv_clip_max` cancels.
            x0_old = xt - t_expanded * old_prediction
            reward_weight_col = reward_weight.view(-1, *([1] * (x0.ndim - 1)))
            contraction = loss_cfg.adv_clip_max * beta * t_expanded * (forward_prediction - old_prediction)
            reward_term = loss_cfg.adv_clip_max * 2.0 * (reward_weight_col - 0.5) * (x0_old - x0)
            contraction_scale = contraction.abs().mean()
            reward_term_scale = reward_term.abs().mean()
            metrics = {
                "actor/policy_loss": policy_loss.detach().item(),
                "actor/positive_loss": positive_loss.mean().detach().item(),
                "actor/negative_loss": negative_loss.mean().detach().item(),
                "actor/contraction_scale": contraction_scale.detach().item(),
                "actor/reward_term_scale": reward_term_scale.detach().item(),
                "actor/log10_signal_ratio": (
                    (torch.log10(reward_term_scale.clamp(min=1e-30)) - torch.log10(contraction_scale.clamp(min=1e-30)))
                    .detach()
                    .item()
                ),
                "actor/ref_kl_loss": ref_kl_loss.detach().item(),
                "actor/ref_kl_contribution": (loss_cfg.ref_kl_coef * ref_kl_loss).detach().item(),
                "actor/old_deviate": ((forward_prediction - old_prediction) ** 2).mean().detach().item(),
                "actor/reward_prob_mean": reward_weight.mean().detach().item(),
                "actor/total_loss": loss.detach().item(),
            }
        return loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            forward_prediction=model_output["forward_prediction"],
            old_prediction=model_output["old_prediction"],
            ref_forward_prediction=model_output["ref_forward_prediction"],
            x0=model_output["x0"],
            xt=model_output["xt"],
            t_expanded=model_output["t_expanded"],
            reward_prob=data["reward_prob"],
            config=config,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    # ------------------------------------------------------------------
    # Trainer-side helpers (batch preparation)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_group_advantages(
        rewards: torch.Tensor,
        uid: np.ndarray,
        norm_by_std: bool,
        global_std: bool,
        epsilon: float = 1e-4,
    ) -> torch.Tensor:
        """Group-normalize raw rewards for DiffusionNFT optimality probability.
        This is not the same as the policy gradient advantages for loss computation.

        Per prompt ``c`` (``uid``), DiffusionNFT Sec. 3.3 / Algo. 1 steps 4--5:

            r_norm = r^raw(x_0, c) - E_pi_old[r^raw | c]
            r_norm /= Z_c   (if ``norm_by_std``; ``Z_c`` = per-group or global reward std)

        Optimality reward: r = 1/2 + 1/2 * clip(r_norm / Z_c, -1, 1)  (clip/map in
        ``_advantage_to_reward_prob``). ``reward_prob`` weights the forward-process loss.
        """
        rewards = rewards.detach().float()
        advantages = rewards.clone()
        id2score: dict[Any, list[torch.Tensor]] = defaultdict(list)
        batch_std = torch.std(rewards, unbiased=rewards.numel() > 1) if global_std else None

        for idx, group_id in enumerate(uid):
            id2score[group_id].append(rewards[idx])

        id2mean: dict[Any, torch.Tensor] = {}
        id2std: dict[Any, torch.Tensor] = {}
        for group_id, group_scores in id2score.items():
            scores_tensor = torch.stack(group_scores)
            id2mean[group_id] = scores_tensor.mean()
            if global_std:
                id2std[group_id] = batch_std
            elif len(group_scores) > 1:
                id2std[group_id] = scores_tensor.std()
            else:
                id2std[group_id] = torch.tensor(1.0, device=rewards.device)

        for idx, group_id in enumerate(uid):
            advantages[idx] = rewards[idx] - id2mean[group_id]
            if norm_by_std:
                advantages[idx] = advantages[idx] / (id2std[group_id] + epsilon)
        return advantages

    @staticmethod
    def _advantage_to_reward_prob(
        advantages: torch.Tensor,
        adv_clip_max: float,
        adv_mode: str,
    ) -> torch.Tensor:
        advantages = torch.clamp(advantages, -adv_clip_max, adv_clip_max)
        if adv_mode == "positive_only":
            advantages = torch.clamp(advantages, 0, adv_clip_max)
        elif adv_mode == "negative_only":
            advantages = torch.clamp(advantages, -adv_clip_max, 0)
        elif adv_mode == "one_only":
            advantages = torch.where(advantages > 0, torch.ones_like(advantages), torch.zeros_like(advantages))
        elif adv_mode == "binary":
            advantages = torch.sign(advantages)
        reward_prob = (advantages / adv_clip_max) / 2.0 + 0.5
        return torch.clamp(reward_prob, 0, 1)

    @staticmethod
    def _select_train_timesteps(
        train_timesteps: torch.Tensor,
        timestep_fraction: float,
        seed: int | None = None,
    ) -> torch.Tensor:
        if train_timesteps.ndim != 2:
            raise ValueError(f"`train_timesteps` must have shape [B, T], got {train_timesteps.shape}.")
        num_timesteps = train_timesteps.shape[1]
        num_train = max(1, int(num_timesteps * timestep_fraction))
        generator = None
        if seed is not None:
            generator = torch.Generator(device=train_timesteps.device)
            generator.manual_seed(int(seed))
        permuted = []
        for row in train_timesteps:
            perm = torch.randperm(num_timesteps, device=train_timesteps.device, generator=generator)
            permuted.append(row[perm[:num_train]])
        return torch.stack(permuted, dim=0).long()

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
    ) -> DataProto:
        """Prepare final-latent rollout data for DiffusionNFT actor updates."""

        algorithm_cfg = config.algorithm
        actor_cfg = config.actor_rollout_ref.actor
        adv_clip_max = actor_cfg.diffusion_loss.adv_clip_max
        timestep_shuffle_seed = actor_cfg.data_loader_seed

        rollout_batch = {key: batch.batch[key] for key in batch.batch.keys()}
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("DiffusionNFT actor batch requires `uid` in non_tensor_batch.")
        rollout_batch["uid"] = batch.non_tensor_batch["uid"]

        for key in ("latents_clean", "train_timesteps"):
            if key not in rollout_batch:
                raise ValueError(f"DiffusionNFT actor batch requires `{key}` from rollout.")

        advantages = DiffusionNFTLoss._compute_group_advantages(
            rewards=reward_tensor,
            uid=rollout_batch["uid"],
            norm_by_std=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        reward_prob = DiffusionNFTLoss._advantage_to_reward_prob(
            advantages, adv_clip_max=adv_clip_max, adv_mode=algorithm_cfg.adv_mode
        )
        train_timesteps = DiffusionNFTLoss._select_train_timesteps(
            rollout_batch["train_timesteps"],
            timestep_fraction=algorithm_cfg.timestep_fraction,
            seed=timestep_shuffle_seed,
        )
        if reward_prob.ndim == 1 and train_timesteps.ndim == 2:
            reward_prob = reward_prob[:, None].expand(-1, train_timesteps.shape[1])

        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["advantages"] = advantages[:, None].expand(-1, train_timesteps.shape[1])
        batch.batch["reward_prob"] = reward_prob
        batch.batch["returns"] = batch.batch["advantages"]
        batch.batch["sample_level_rewards"] = reward_tensor[:, None].expand(-1, train_timesteps.shape[1])
        return batch


@register_diffusion_loss("omni_nft")
class OmniNFTLoss(DiffusionNFTLoss):
    """Two-branch DiffusionNFT objective for joint audio-video generation."""

    @classmethod
    def validate_trainer_config(cls, config: Any) -> None:
        """Reject single-latent timestep staging before starting OmniNFT workers."""
        super().validate_trainer_config(config)
        if config.actor_rollout_ref.actor.get("enable_timestep_staging", False):
            raise ValueError(
                "OmniNFT does not support timestep staging for joint video/audio inputs; "
                "set actor_rollout_ref.actor.enable_timestep_staging=False."
            )

    required_model_output_keys = (
        "video_forward_prediction",
        "video_old_prediction",
        "video_ref_forward_prediction",
        "video_x0",
        "video_xt",
        "video_t_expanded",
        "audio_forward_prediction",
        "audio_old_prediction",
        "audio_ref_forward_prediction",
        "audio_x0",
        "audio_xt",
        "audio_t_expanded",
    )
    required_data_keys = ("reward_prob",)

    @staticmethod
    def _compute_modality_loss(
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        ref_forward_prediction: torch.Tensor,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t_expanded: torch.Tensor,
        reward_prob: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute NFT policy loss and reference velocity MSE for one modality.

        Adaptive weights use detached FP64 mean absolute errors. Only current
        predictions carry gradients; ``ref_kl_loss`` is the legacy MSE metric name.
        """
        loss_cfg = config.diffusion_loss
        beta = loss_cfg.mix_beta
        old_prediction = old_prediction.detach()
        ref_forward_prediction = ref_forward_prediction.detach()

        reward_weight = reward_prob
        if reward_weight.ndim > 1:
            reward_weight = reward_weight.flatten(1).mean(dim=1)
        reward_weight = reward_weight.to(device=x0.device, dtype=x0.dtype)

        reduce_dims = tuple(range(1, x0.ndim))
        positive_prediction = beta * forward_prediction + (1.0 - beta) * old_prediction
        negative_prediction = (1.0 + beta) * old_prediction - beta * forward_prediction
        positive_x0 = xt - t_expanded * positive_prediction
        negative_x0 = xt - t_expanded * negative_prediction

        with torch.no_grad():
            positive_weight = (
                torch.abs(positive_x0.double() - x0.double())
                .mean(dim=reduce_dims, keepdim=True)
                .clamp_min(loss_cfg.adaptive_weight_min)
                .to(dtype=positive_x0.dtype)
            )
            negative_weight = (
                torch.abs(negative_x0.double() - x0.double())
                .mean(dim=reduce_dims, keepdim=True)
                .clamp_min(loss_cfg.adaptive_weight_min)
                .to(dtype=negative_x0.dtype)
            )

        positive_loss = ((positive_x0 - x0).square() / positive_weight).mean(dim=reduce_dims)
        negative_loss = ((negative_x0 - x0).square() / negative_weight).mean(dim=reduce_dims)
        policy_per_sample = reward_weight * positive_loss / beta + (1.0 - reward_weight) * negative_loss / beta
        policy_loss = (policy_per_sample * loss_cfg.adv_clip_max).mean()
        ref_loss = (forward_prediction - ref_forward_prediction).square().mean()
        details = {
            "positive_loss": positive_loss.mean(),
            "negative_loss": negative_loss.mean(),
            "ref_kl_loss": ref_loss,
            "old_deviate": (forward_prediction - old_prediction).square().mean(),
            "reward_prob_mean": reward_weight.mean(),
        }
        return policy_loss, ref_loss, details

    @classmethod
    def compute_loss(
        cls,
        *,
        video_forward_prediction: torch.Tensor,
        video_old_prediction: torch.Tensor,
        video_ref_forward_prediction: torch.Tensor,
        video_x0: torch.Tensor,
        video_xt: torch.Tensor,
        video_t_expanded: torch.Tensor,
        video_reward_prob: torch.Tensor,
        audio_forward_prediction: torch.Tensor,
        audio_old_prediction: torch.Tensor,
        audio_ref_forward_prediction: torch.Tensor,
        audio_x0: torch.Tensor,
        audio_xt: torch.Tensor,
        audio_t_expanded: torch.Tensor,
        audio_reward_prob: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Combine modality policy losses and reference MSEs with separate coefficients.

        Modality loss weights are independent of reward-routing weights.
        """
        video_policy, video_ref, video_details = cls._compute_modality_loss(
            forward_prediction=video_forward_prediction,
            old_prediction=video_old_prediction,
            ref_forward_prediction=video_ref_forward_prediction,
            x0=video_x0,
            xt=video_xt,
            t_expanded=video_t_expanded,
            reward_prob=video_reward_prob,
            config=config,
        )
        audio_policy, audio_ref, audio_details = cls._compute_modality_loss(
            forward_prediction=audio_forward_prediction,
            old_prediction=audio_old_prediction,
            ref_forward_prediction=audio_ref_forward_prediction,
            x0=audio_x0,
            xt=audio_xt,
            t_expanded=audio_t_expanded,
            reward_prob=audio_reward_prob,
            config=config,
        )
        loss_cfg = config.diffusion_loss
        modality_weight_sum = max(loss_cfg.video_weight + loss_cfg.audio_weight, 1e-8)
        total_loss = (
            loss_cfg.video_weight * (video_policy + loss_cfg.video_ref_kl_coef * video_ref)
            + loss_cfg.audio_weight * (audio_policy + loss_cfg.audio_ref_kl_coef * audio_ref)
        ) / modality_weight_sum

        metrics = {
            "actor/video/policy_loss": video_policy.detach().item(),
            "actor/audio/policy_loss": audio_policy.detach().item(),
            "actor/total_loss": total_loss.detach().item(),
        }
        for modality, details in (("video", video_details), ("audio", audio_details)):
            for name, value in details.items():
                metrics[f"actor/{modality}/{name}"] = value.detach().item()
        return total_loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        """Validate single-step ``reward_prob[B, 2]`` and dispatch video/audio losses."""
        self.validate_inputs(loss_name="omni_nft", model_output=model_output, data=data)
        reward_prob = data["reward_prob"]
        if reward_prob.ndim != 2 or reward_prob.shape[1] != 2:
            raise ValueError(
                "OmniNFT reward_prob must have shape [B, 2] with columns ordered as video, audio; "
                f"got {tuple(reward_prob.shape)}."
            )
        loss, metrics = self.compute_loss(
            **{key: model_output[key] for key in self.required_model_output_keys},
            video_reward_prob=reward_prob[:, 0],
            audio_reward_prob=reward_prob[:, 1],
            config=config,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def _compute_component_advantages(
        scores: torch.Tensor,
        uid: Sequence[Any],
        *,
        norm_by_std: bool,
        global_std: bool,
        epsilon: float = 1e-4,
    ) -> torch.Tensor:
        """Center each reward component by prompt group and optionally normalize it.

        Use population standard deviation, either per group or across the full
        batch. Normalize components before routing them to video/audio.
        """
        if scores.ndim != 2:
            raise ValueError(f"OmniNFT reward scores must have shape [B, K], got {tuple(scores.shape)}.")
        if scores.shape[1] == 0:
            raise ValueError("OmniNFT reward scores must contain at least one component.")
        if len(uid) != scores.shape[0]:
            raise ValueError(f"OmniNFT uid count {len(uid)} does not match reward batch size {scores.shape[0]}.")
        if epsilon <= 0:
            raise ValueError(f"OmniNFT advantage epsilon must be positive, got {epsilon}.")

        scores = scores.detach().float()
        groups: dict[Any, list[int]] = defaultdict(list)
        for index, group_id in enumerate(uid):
            groups[group_id].append(index)

        advantages = torch.empty_like(scores)
        batch_std = scores.std(dim=0, correction=0) if global_std and norm_by_std else None
        for indices in groups.values():
            index_tensor = torch.tensor(indices, device=scores.device)
            group_scores = scores.index_select(0, index_tensor)
            centered = group_scores - group_scores.mean(dim=0, keepdim=True)
            if norm_by_std:
                std = batch_std if batch_std is not None else group_scores.std(dim=0, correction=0)
                centered = centered / (std.unsqueeze(0) + epsilon)
            advantages.index_copy_(0, index_tensor, centered)
        return advantages

    @staticmethod
    def _build_reward_routing_matrix(
        *,
        reward_names: Sequence[str],
        reward_functions: Mapping[str, Any],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build routing weights in reward_names order with video/audio columns.

        Return ``[K, 2]`` on the requested device/dtype. Reward names must be
        unique and exactly match configuration keys; each row requires
        nonnegative video/audio weights with at least one nonzero entry.
        Weights are not normalized.
        """
        reward_names = list(reward_names)
        if not reward_names or len(reward_names) != len(set(reward_names)):
            raise ValueError("OmniNFT reward_names must be non-empty and unique.")
        if set(reward_functions) != set(reward_names):
            raise ValueError("OmniNFT reward_names must match reward.reward_functions keys.")

        rows: list[list[float]] = []
        for name in reward_names:
            entry = reward_functions[name]
            routing_weights = entry.get("routing_weights")
            if routing_weights is None:
                raise ValueError(f"Reward '{name}' must define routing_weights.video and routing_weights.audio.")
            row = []
            for modality in ("video", "audio"):
                value = routing_weights.get(modality)
                if value is None:
                    raise ValueError(f"Reward '{name}' must define routing_weights.{modality}.")
                if value < 0:
                    raise ValueError(f"Reward '{name}' routing weight for {modality} must be non-negative.")
                row.append(float(value))
            if not any(row):
                raise ValueError(f"Reward '{name}' must route to at least one modality.")
            rows.append(row)
        return torch.tensor(rows, device=device, dtype=dtype)

    @classmethod
    def prepare_actor_batch(cls, batch: DataProto, reward_tensor: torch.Tensor, config: Any) -> DataProto:
        """Normalize reward components, route them to modalities, and select timesteps.

        Store per-step video/audio reward probabilities for the actor, plus
        reward summaries, advantages, and returns for existing metric consumers.
        """
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("OmniNFT actor batch requires `uid` in non_tensor_batch.")
        for key in ("video_latents_clean", "audio_latents_clean", "train_timesteps"):
            if key not in batch.batch:
                raise ValueError(f"OmniNFT actor batch requires `{key}` from rollout.")
        if "rm_scores" not in batch.batch:
            raise ValueError("OmniNFT actor batch requires `rm_scores` from the batch Reward Manager.")

        scores = batch.batch["rm_scores"].detach().float()
        if reward_tensor.ndim == 1 and scores.ndim == 2 and scores.shape[1] == 1:
            reward_tensor = reward_tensor.unsqueeze(-1)
        if reward_tensor.shape != scores.shape:
            raise ValueError(
                f"OmniNFT extracted reward shape {tuple(reward_tensor.shape)} does not match "
                f"rm_scores {tuple(scores.shape)}."
            )
        valid_mask = batch.batch.get("reward_valid_mask")
        if valid_mask is not None and (valid_mask.shape != scores.shape or not valid_mask.all()):
            raise ValueError("OmniNFT requires a fully valid reward_valid_mask matching rm_scores.")

        algorithm_cfg = config.algorithm
        actor_cfg = config.actor_rollout_ref.actor
        reward_cfg = config.reward
        reward_names = batch.meta_info.get("reward_names")
        if reward_names is None:
            raise ValueError("OmniNFT actor batch requires reward_names in meta_info.")
        reward_names = list(reward_names)

        reward_advantages = cls._compute_component_advantages(
            scores=scores,
            uid=batch.non_tensor_batch["uid"],
            norm_by_std=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        routing_matrix = cls._build_reward_routing_matrix(
            reward_names=reward_names,
            reward_functions=reward_cfg.reward_functions,
            device=reward_advantages.device,
            dtype=reward_advantages.dtype,
        )
        if routing_matrix.shape != (reward_advantages.shape[1], 2):
            raise ValueError(
                f"OmniNFT routing matrix must have shape {(reward_advantages.shape[1], 2)}, "
                f"got {tuple(routing_matrix.shape)}."
            )
        modality_advantages = reward_advantages @ routing_matrix
        modality_reward_probs = cls._advantage_to_reward_prob(
            modality_advantages,
            adv_clip_max=actor_cfg.diffusion_loss.adv_clip_max,
            adv_mode=algorithm_cfg.adv_mode,
        )
        train_timesteps = DiffusionNFTLoss._select_train_timesteps(
            batch.batch["train_timesteps"],
            timestep_fraction=algorithm_cfg.timestep_fraction,
            seed=actor_cfg.data_loader_seed,
        )
        num_steps = train_timesteps.shape[1]
        timestep_modality_reward_probs = modality_reward_probs[:, None, :].expand(-1, num_steps, -1)
        summary_advantages = modality_advantages.mean(dim=1, keepdim=True).expand(-1, num_steps)

        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["reward_prob"] = timestep_modality_reward_probs
        batch.batch["advantages"] = summary_advantages
        batch.batch["returns"] = summary_advantages
        batch.batch["sample_level_rewards"] = scores
        return batch


def _old_adapter_config_problems(config: Any, algorithm: str, label: str, kl_hint: str) -> list[str]:
    """Start-up rules shared by the losses that roll out and train against the LoRA ``old`` adapter.

    DGPO, AWM and DiffusionART select their adapters through ``actor_rollout_ref.model.algorithm``, train LoRA
    adapters, roll out with the ``old`` adapter, carry no actor KL term and run the unstaged NFT engine path.
    """
    actor_cfg = config.actor_rollout_ref.actor
    model_cfg = config.actor_rollout_ref.model
    rollout_cfg = config.actor_rollout_ref.rollout
    problems = []
    if model_cfg.get("algorithm", None) != algorithm:
        problems.append(
            f"actor_rollout_ref.model.algorithm must be {algorithm} when diffusion_loss.loss_mode is {algorithm}, got "
            f"{model_cfg.get('algorithm', None)}"
        )
    if not int(model_cfg.get("lora_rank", 0) or 0) > 0:
        problems.append(f"actor_rollout_ref.model.lora_rank must be > 0 ({label} trains LoRA adapters)")
    if "old" not in tuple(model_cfg.get("policy_state_adapters", ("default",))):
        problems.append('actor_rollout_ref.model.policy_state_adapters must include "old"')
    if rollout_cfg.get("rollout_adapter", None) != "old":
        problems.append("actor_rollout_ref.rollout.rollout_adapter must be old")
    if actor_cfg.get("use_kl_loss", False):
        problems.append(f"actor_rollout_ref.actor.use_kl_loss must be False ({kl_hint})")
    if actor_cfg.get("enable_timestep_staging", False):
        problems.append("actor_rollout_ref.actor.enable_timestep_staging must be False")
    return problems


@register_diffusion_loss("dgpo")
class DGPOLoss(DiffusionLossFn):
    """DGPO group-level direct preference objective (Luo et al., arXiv:2510.08425).

    Every rollout group (one prompt, ``n`` images) shares its forward noise and timestep.
    Per sample ``i`` in group ``g`` with advantage ``A_i`` and flow-matching error
    ``dsm_i = ||v - v_theta(x_t)||^2`` (``ref_dsm_i`` under the reference model)::

        s_g  = sum_{i in g} A_i * beta * (dsm_i - ref_dsm_i) / |g|      (detached)
        loss = mean_i( sigmoid(s_g) * A_i * dsm_i )

    ``dsm_i`` is detached where the old-policy ratio ``exp(old_dsm_i - dsm_i)`` leaves
    ``[1 - clip_range, 1 + clip_range]`` in the direction of ``A_i``. The group sum is
    computed locally, so each micro batch must hold whole groups; the loss raises otherwise.
    """

    uses_old_adapter = True
    requires_whole_groups = True
    required_model_output_keys = (
        "forward_prediction",
        "old_prediction",
        "ref_forward_prediction",
        "x0",
        "xt",
        "t_expanded",
    )
    required_data_keys = ("advantages", "group_index", "group_size")

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        ref_forward_prediction: torch.Tensor,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t_expanded: torch.Tensor,
        advantages: torch.Tensor,
        group_index: torch.Tensor,
        group_size: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the DGPO loss for one micro batch of whole groups at one shared timestep."""
        loss_cfg = config.diffusion_loss
        reduce_dims = tuple(range(1, x0.ndim))
        # xt = (1 - t) * x0 + t * noise, so the flow-matching target noise - x0 is (xt - x0) / t.
        target = ((xt.float() - x0.float()) / t_expanded.float()).detach()
        advantages = advantages.to(device=x0.device, dtype=torch.float32)
        if advantages.ndim > 1:
            advantages = advantages.flatten(1).mean(dim=1)
        advantages = advantages.clamp(-loss_cfg.adv_clip_max, loss_cfg.adv_clip_max)

        dsm = ((target - forward_prediction.float()) ** 2).mean(dim=reduce_dims)
        with torch.no_grad():
            ref_dsm = ((target - ref_forward_prediction.detach().float()) ** 2).mean(dim=reduce_dims)
            old_dsm = ((target - old_prediction.detach().float()) ** 2).mean(dim=reduce_dims)

            group_index = group_index.to(device=x0.device).long().flatten()
            group_size = group_size.to(device=x0.device).long().flatten()
            groups, inverse = torch.unique(group_index, return_inverse=True)
            counts = torch.bincount(inverse, minlength=groups.numel())
            expected = torch.zeros_like(counts).scatter_(0, inverse, group_size)
            if not torch.equal(counts, expected):
                raise ValueError(
                    "DGPO needs every rollout group whole inside one micro batch; got group sizes "
                    f"{counts.tolist()} where {expected.tolist()} were expected. Use a micro batch size that is a "
                    "multiple of actor_rollout_ref.rollout.n and keep actor shuffling off."
                )

            per_sample = advantages * loss_cfg.dgpo_beta * (dsm.detach() - ref_dsm) / group_size.float()
            group_sums = torch.zeros(groups.numel(), device=x0.device, dtype=torch.float32)
            group_sums.index_add_(0, inverse, per_sample)
            group_weights = torch.sigmoid(group_sums)
            weights = group_weights[inverse]

            if loss_cfg.dgpo_clip_range > 0:
                ratio = torch.exp(old_dsm - dsm.detach())
                should_clip = torch.where(
                    advantages > 0, ratio > 1.0 + loss_cfg.dgpo_clip_range, ratio < 1.0 - loss_cfg.dgpo_clip_range
                )
            else:
                should_clip = torch.zeros_like(dsm, dtype=torch.bool)

        clipped_dsm = torch.where(should_clip, dsm.detach(), dsm)
        policy_loss = (weights * advantages * clipped_dsm).mean()
        ref_kl_loss = ((forward_prediction.float() - ref_forward_prediction.detach().float()) ** 2).mean()
        loss = policy_loss + loss_cfg.ref_kl_coef * ref_kl_loss

        metrics = {
            "actor/policy_loss": policy_loss.detach().item(),
            "actor/dsm_loss": dsm.detach().mean().item(),
            "actor/ref_dsm_loss": ref_dsm.mean().item(),
            "actor/old_dsm_loss": old_dsm.mean().item(),
            "actor/group_weight_mean": group_weights.mean().item(),
            # Mean distance from the neutral weight 0.5; stays meaningful when metrics are averaged across ranks.
            "actor/group_weight_dev": (group_weights - 0.5).abs().mean().item(),
            "actor/clip_frac": should_clip.float().mean().item(),
            "actor/ref_kl_loss": ref_kl_loss.detach().item(),
            "actor/total_loss": loss.detach().item(),
        }
        return loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        loss, metrics = self.compute_loss(
            forward_prediction=model_output["forward_prediction"],
            old_prediction=model_output["old_prediction"],
            ref_forward_prediction=model_output["ref_forward_prediction"],
            x0=model_output["x0"],
            xt=model_output["xt"],
            t_expanded=model_output["t_expanded"],
            advantages=data["advantages"],
            group_index=data["group_index"],
            group_size=data["group_size"],
            config=config,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def validate_trainer_config(config: Any) -> None:
        """Fail at trainer start on configs DGPO cannot train, instead of after the first rollout.

        ``actor_rollout_ref.model.algorithm`` selects the rollout and training adapters, so it must name ``dgpo``
        when this loss is selected. Each rank receives a contiguous ``batch * n / dp`` slice of the update batch
        and of every mini batch and cuts it into contiguous micro batches, so groups stay whole only when every
        division is exact in units of ``n``. The loss also needs the LoRA ``old`` adapter for rollout and the
        reference forward, complete groups from the v1 sampler, the unstaged NFT engine path, and training
        timesteps that fit the rollout schedule.
        """
        actor_cfg = config.actor_rollout_ref.actor
        rollout_cfg = config.actor_rollout_ref.rollout
        n = int(rollout_cfg.n)
        micro = actor_cfg.get("ppo_micro_batch_size_per_gpu", None)
        sp_size = OmegaConf.select(actor_cfg, "fsdp_config.ulysses_sequence_parallel_size", default=1) or 1
        dp_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes) // int(sp_size)
        use_v1 = bool(OmegaConf.select(config, "trainer.use_v1", default=False))
        update_prompts = int(config.data.train_batch_size)
        if use_v1:
            mode = OmegaConf.select(config, "trainer.v1.trainer_mode", default="sync")
            update_prompts //= int(OmegaConf.select(config, f"trainer.v1.{mode}.parameter_sync_step", default=1) or 1)
        problems = _old_adapter_config_problems(config, "dgpo", "DGPO", "use diffusion_loss.ref_kl_coef")
        if micro is None or int(micro) % n != 0:
            problems.append(f"ppo_micro_batch_size_per_gpu={micro} must be a multiple of rollout.n={n}")
        if int(actor_cfg.ppo_mini_batch_size) % dp_size != 0:
            mini = actor_cfg.ppo_mini_batch_size
            problems.append(f"ppo_mini_batch_size={mini} must be divisible by dp size {dp_size}")
        if update_prompts % dp_size != 0:
            problems.append(f"the {update_prompts} prompts per actor update must be divisible by dp size {dp_size}")
        if actor_cfg.get("use_dynamic_bsz", False):
            problems.append("use_dynamic_bsz must be False")
        if use_v1 and not OmegaConf.select(config, "trainer.v1.sampler.drop_incomplete_groups", default=False):
            problems.append("trainer.v1.sampler.drop_incomplete_groups must be True so groups arrive complete")
        num_steps = OmegaConf.select(rollout_cfg, "pipeline.num_inference_steps", default=None)
        timestep_range = OmegaConf.select(config, "algorithm.train_timestep_range", default=None)
        count = OmegaConf.select(config, "algorithm.train_timestep_count", default=None)
        if num_steps is not None:
            num_steps = int(num_steps)
            if timestep_range is None:
                start, end = 0, num_steps
            elif len(timestep_range) == 2:
                start, end = int(timestep_range[0]), int(timestep_range[1])
            else:
                start, end = 0, 0
            if not 0 <= start < end <= num_steps:
                problems.append(f"train_timestep_range {timestep_range} must satisfy 0 <= start < end <= {num_steps}")
            elif count is not None and not 1 <= int(count) <= end - start:
                problems.append(f"train_timestep_count={count} must be between 1 and {end - start}, the range width")
        if problems:
            raise ValueError("DGPO config is not supported: " + "; ".join(problems) + ".")

    @staticmethod
    def _first_appearance_index(uid: np.ndarray) -> np.ndarray:
        """Number groups 0, 1, ... in the order their uid first appears (shared with DiffusionART)."""
        return group_index_from_uid(uid)[0].numpy()

    @staticmethod
    def _make_groups_contiguous(batch: DataProto, reward_tensor: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
        """Keep prompt groups whole in contiguous micro batches, preserving reward alignment."""
        group_index = DGPOLoss._first_appearance_index(batch.non_tensor_batch["uid"])
        if np.any(np.diff(group_index) < 0):
            order = np.argsort(group_index, kind="stable")
            batch.reorder(torch.from_numpy(order))
            reward_tensor = reward_tensor[torch.from_numpy(order).to(reward_tensor.device)]
            group_index = group_index[order]
        return reward_tensor, group_index

    @staticmethod
    def _select_shared_timesteps(
        schedule: torch.Tensor,
        timestep_range: Optional[list[int]],
        count: Optional[int],
        timestep_fraction: float,
        generator: Optional[torch.Generator] = None,
        *,
        min_timestep: int = 1,
        loss_name: str = "DGPO",
    ) -> torch.Tensor:
        """Draw schedule indices once and apply them to every row, so groups share timesteps."""
        if schedule.ndim != 2:
            raise ValueError(f"{loss_name} rollout timesteps must have shape [B, T], got {tuple(schedule.shape)}.")
        if not torch.equal(schedule, schedule[:1].expand_as(schedule)):
            raise ValueError(
                f"{loss_name} shares timesteps across the batch, so every rollout must use the same schedule."
            )
        num_steps = schedule.shape[1]
        start, end = (0, num_steps) if timestep_range is None else (int(timestep_range[0]), int(timestep_range[1]))
        if not 0 <= start < end <= num_steps:
            raise ValueError(f"train_timestep_range {timestep_range} must satisfy 0 <= start < end <= {num_steps}.")
        width = end - start
        if count is not None and not 1 <= int(count) <= width:
            raise ValueError(f"train_timestep_count={count} must be between 1 and {width}, the range width.")
        count = max(1, int(width * timestep_fraction)) if count is None else int(count)
        index = torch.randperm(width, generator=generator)[:count] + start
        selected = schedule[:, index.to(schedule.device)]
        # DGPO divides by t; CRD constructs the velocity target directly and allows t=0.
        if (selected < min_timestep).any():
            raise ValueError(
                f"{loss_name} training timesteps must be >= {min_timestep}; "
                "narrow train_timestep_range to skip the last step."
            )
        return selected

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
        *,
        actor_batch_generator: torch.Generator | None = None,
    ) -> DataProto:
        """Turn ODE rollouts into DGPO actor tensors: advantages, groups, shared timesteps and noise."""
        algorithm_cfg = config.algorithm
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("DGPO actor batch requires `uid` in non_tensor_batch.")
        if "latents_clean" not in batch.batch.keys():
            raise ValueError("DGPO actor batch requires `latents_clean` from rollout.")
        timestep_key = next((key for key in ("train_timesteps", "all_timesteps") if key in batch.batch.keys()), None)
        if timestep_key is None:
            raise ValueError("DGPO actor batch requires `train_timesteps` or `all_timesteps` from rollout.")

        reward_tensor, group_index = DGPOLoss._make_groups_contiguous(batch, reward_tensor)

        uid = batch.non_tensor_batch["uid"]
        counts = np.bincount(group_index)
        group_size = torch.from_numpy(counts[group_index]).long()
        group_index = torch.from_numpy(group_index).long()

        advantages = DiffusionNFTLoss._compute_group_advantages(
            rewards=reward_tensor,
            uid=uid,
            norm_by_std=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        train_timesteps = DGPOLoss._select_shared_timesteps(
            batch.batch[timestep_key],
            timestep_range=getattr(algorithm_cfg, "train_timestep_range", None),
            count=getattr(algorithm_cfg, "train_timestep_count", None),
            timestep_fraction=algorithm_cfg.timestep_fraction,
            generator=actor_batch_generator,
        ).long()
        latents = batch.batch["latents_clean"]
        num_steps = train_timesteps.shape[1]
        group_noise = torch.randn(
            int(counts.size), num_steps, *latents.shape[1:], dtype=torch.float32, generator=actor_batch_generator
        )
        forward_noise = group_noise[group_index]

        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["forward_noise"] = forward_noise
        batch.batch["group_index"] = group_index
        batch.batch["group_size"] = group_size
        batch.batch["advantages"] = advantages[:, None].expand(-1, num_steps)
        batch.batch["returns"] = batch.batch["advantages"]
        batch.batch["sample_level_rewards"] = reward_tensor[:, None].expand(-1, num_steps)
        return batch


@register_diffusion_loss("awm")
class AWMLoss(DiffusionLossFn):
    """Advantage Weighted Matching (Xue et al., arXiv:2509.25050).

    Each rollout sample's clean latent is re-noised at a forward timestep and its flow-matching
    error ``dsm_i = mean(||(noise - x0^i) - v_theta(x_t^i)||^2)`` stands in for ``-log pi_theta(x^i)``.
    With the rollout (``old``) adapter error ``old_dsm_i`` and the GRPO group advantage ``A_i``::

        ratio_i = exp(old_dsm_i - dsm_i)
        loss = mean_i( max(-A_i * ratio_i, -A_i * clip(ratio_i, 1 - eps, 1 + eps)) )
               + awm_kl_coef * mean(||v_theta - v_old||^2) + ref_kl_coef * mean(||v_theta - v_ref||^2)

    The ``old`` adapter is the EMA of the trained adapter (``algorithm.old_policy_decay`` or
    ``old_policy_decay_schedule``), so the ``awm_kl_coef`` term is the paper's velocity-space KL to an
    EMA copy of the policy. Under the default ``copy`` schedule ``old == default`` when a step starts,
    so the first ``ppo_epochs`` pass is the on-policy advantage-weighted flow-matching update and the
    ratio and KL only act on later passes. Training timesteps are shared across the batch and drawn
    from ``algorithm.train_timestep_range`` / ``train_timestep_count`` / ``timestep_fraction`` exactly
    as for DGPO; the forward noise is drawn per sample by the engine. Timestep weighting ``w(t)`` is
    uniform (``w(t) = 1``).
    """

    uses_old_adapter = True
    required_model_output_keys = (
        "forward_prediction",
        "old_prediction",
        "ref_forward_prediction",
        "x0",
        "xt",
        "t_expanded",
    )
    required_data_keys = ("advantages",)

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        ref_forward_prediction: torch.Tensor,
        x0: torch.Tensor,
        xt: torch.Tensor,
        t_expanded: torch.Tensor,
        advantages: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the AWM clipped surrogate plus the EMA and reference velocity regularizers."""
        loss_cfg = config.diffusion_loss
        reduce_dims = tuple(range(1, x0.ndim))
        # xt = (1 - t) * x0 + t * noise, so the flow-matching target noise - x0 is (xt - x0) / t.
        target = ((xt.float() - x0.float()) / t_expanded.float()).detach()
        advantages = advantages.to(device=x0.device, dtype=torch.float32)
        if advantages.ndim > 1:
            advantages = advantages.flatten(1).mean(dim=1)
        advantages = advantages.clamp(-loss_cfg.adv_clip_max, loss_cfg.adv_clip_max)
        old_prediction = old_prediction.detach().float()
        ref_forward_prediction = ref_forward_prediction.detach().float()

        dsm = ((target - forward_prediction.float()) ** 2).mean(dim=reduce_dims)
        with torch.no_grad():
            old_dsm = ((target - old_prediction) ** 2).mean(dim=reduce_dims)
        ratio = torch.exp(old_dsm - dsm)
        clip_range = loss_cfg.awm_clip_range
        if clip_range > 0:
            clipped_ratio = ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
            policy_loss = torch.maximum(-advantages * ratio, -advantages * clipped_ratio).mean()
        else:
            policy_loss = (-advantages * ratio).mean()
        ema_kl_loss = ((forward_prediction.float() - old_prediction) ** 2).mean()
        ref_kl_loss = ((forward_prediction.float() - ref_forward_prediction) ** 2).mean()
        loss = policy_loss + loss_cfg.awm_kl_coef * ema_kl_loss + loss_cfg.ref_kl_coef * ref_kl_loss

        with torch.no_grad():
            # Samples whose surrogate is the clipped constant, i.e. that receive no policy gradient.
            if clip_range > 0:
                should_clip = torch.where(advantages > 0, ratio > 1.0 + clip_range, ratio < 1.0 - clip_range)
            else:
                should_clip = torch.zeros_like(ratio, dtype=torch.bool)
            metrics = {
                "actor/policy_loss": policy_loss.item(),
                "actor/dsm_loss": dsm.mean().item(),
                "actor/old_dsm_loss": old_dsm.mean().item(),
                "actor/ratio_mean": ratio.mean().item(),
                "actor/clip_frac": should_clip.float().mean().item(),
                "actor/ema_kl_loss": ema_kl_loss.item(),
                "actor/ref_kl_loss": ref_kl_loss.item(),
                "actor/total_loss": loss.item(),
            }
        return loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        """Compute the AWM loss from the engine's model output and the per-step batch tensors."""
        loss, metrics = self.compute_loss(
            forward_prediction=model_output["forward_prediction"],
            old_prediction=model_output["old_prediction"],
            ref_forward_prediction=model_output["ref_forward_prediction"],
            x0=model_output["x0"],
            xt=model_output["xt"],
            t_expanded=model_output["t_expanded"],
            advantages=data["advantages"],
            config=config,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def validate_trainer_config(config: Any) -> None:
        """Fail at trainer start without the LoRA ``old`` adapter, with timestep staging, or a bad timestep window.

        ``actor_rollout_ref.model.algorithm`` selects the rollout and training adapters, so it must name ``awm``
        when this loss is selected. The staged NFT engine path expects a per-step ``reward_prob`` tensor that
        AWM does not produce.
        """
        rollout_cfg = config.actor_rollout_ref.rollout
        problems = _old_adapter_config_problems(config, "awm", "AWM", "use diffusion_loss.ref_kl_coef")
        num_steps = OmegaConf.select(rollout_cfg, "pipeline.num_inference_steps", default=None)
        timestep_range = OmegaConf.select(config, "algorithm.train_timestep_range", default=None)
        count = OmegaConf.select(config, "algorithm.train_timestep_count", default=None)
        if num_steps is not None:
            num_steps = int(num_steps)
            if timestep_range is None:
                start, end = 0, num_steps
            elif len(timestep_range) == 2:
                start, end = int(timestep_range[0]), int(timestep_range[1])
            else:
                start, end = 0, 0
            if not 0 <= start < end <= num_steps:
                problems.append(f"train_timestep_range {timestep_range} must satisfy 0 <= start < end <= {num_steps}")
            elif count is not None and not 1 <= int(count) <= end - start:
                problems.append(f"train_timestep_count={count} must be between 1 and {end - start}, the range width")
        if problems:
            raise ValueError("AWM config is not supported: " + "; ".join(problems) + ".")

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
        *,
        actor_batch_generator: torch.Generator | None = None,
    ) -> DataProto:
        """Turn ODE rollouts into AWM actor tensors: GRPO group advantages and shared training timesteps."""
        algorithm_cfg = config.algorithm
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("AWM actor batch requires `uid` in non_tensor_batch.")
        if "latents_clean" not in batch.batch.keys():
            raise ValueError("AWM actor batch requires `latents_clean` from rollout.")
        timestep_key = next((key for key in ("train_timesteps", "all_timesteps") if key in batch.batch.keys()), None)
        if timestep_key is None:
            raise ValueError("AWM actor batch requires `train_timesteps` or `all_timesteps` from rollout.")
        advantages, _ = compute_flow_grpo_outcome_advantage(
            reward_tensor.float().view(-1, 1),
            index=batch.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        train_timesteps = DGPOLoss._select_shared_timesteps(
            batch.batch[timestep_key],
            timestep_range=getattr(algorithm_cfg, "train_timestep_range", None),
            count=getattr(algorithm_cfg, "train_timestep_count", None),
            timestep_fraction=algorithm_cfg.timestep_fraction,
            generator=actor_batch_generator,
        ).long()
        num_steps = train_timesteps.shape[1]
        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["advantages"] = advantages.expand(-1, num_steps)
        batch.batch["returns"] = batch.batch["advantages"]
        batch.batch["sample_level_rewards"] = reward_tensor[:, None].expand(-1, num_steps)
        return batch


@register_diffusion_loss("crd")
class CRDLoss(DiffusionLossFn):
    """Centered Reward Distillation (Zhu et al., arXiv:2603.14128).

    Centers rewards within prompt groups rather than the reference code's gathered
    batch. The recipe uses CFG=1 sampling and a CFG=4.5 pretrained anchor; the
    reference recipe uses guided sampling and an unguided anchor.
    """

    uses_old_adapter = True
    extra_ema_adapters = (("moving_reference", "reference_policy"),)
    requires_whole_groups = True
    required_model_output_keys = ("forward_prediction", "old_prediction", "ref_forward_prediction", "velocity_target")
    required_data_keys = ("advantages", "raw_rewards", "group_index", "group_size")

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        ref_forward_prediction: torch.Tensor,
        velocity_target: torch.Tensor,
        advantages: torch.Tensor,
        raw_rewards: torch.Tensor,
        group_index: torch.Tensor,
        group_size: torch.Tensor,
        config: DiffusionActorConfig,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Match centered rewards using (B, ...) velocities and (B,) group metadata."""
        cfg = config.diffusion_loss
        prediction = forward_prediction.float()
        target = velocity_target.detach().float()
        old = old_prediction.detach().float()
        anchor = ref_forward_prediction.detach().float()
        dims = tuple(range(1, prediction.ndim))
        # The released estimator divides each MSE by its own detached mean absolute error.
        with torch.no_grad():
            norm = (prediction.double() - target.double()).abs().mean(dims).clamp_min(cfg.adaptive_weight_min)
            old_norm = (old.double() - target.double()).abs().mean(dims).clamp_min(cfg.adaptive_weight_min)
        implicit = (old - target).square().mean(dims) / old_norm - (prediction - target).square().mean(dims) / norm
        rewards = advantages.detach().to(implicit).flatten().clamp(-cfg.adv_clip_max, cfg.adv_clip_max)
        rewards = (rewards / cfg.adv_clip_max + 1) / 2
        raw_rewards = raw_rewards.detach().to(implicit).flatten()
        groups, inverse = torch.unique(group_index.to(prediction.device).long().flatten(), return_inverse=True)
        counts = torch.bincount(inverse, minlength=groups.numel())
        expected = group_size.to(counts).flatten()
        if not torch.equal(counts[inverse], expected) or (counts < 2).any():
            raise ValueError("CRD requires complete prompt groups of at least two samples in each micro batch.")
        means = torch.zeros(groups.numel(), device=prediction.device, dtype=implicit.dtype)
        reward_means = means.clone().index_add_(0, inverse, rewards) / counts
        model_means = means.index_add_(0, inverse, implicit.detach()) / counts
        residual = cfg.crd_beta * (implicit - model_means[inverse]) - (rewards - reward_means[inverse])
        policy_loss = residual.square().mean() * cfg.adv_clip_max / cfg.crd_beta
        kl = (prediction - anchor).square().mean(dims)
        coefficient = cfg.crd_kl_min + raw_rewards * (cfg.ref_kl_coef - cfg.crd_kl_min)
        kl_loss = (coefficient * kl).mean()
        loss = policy_loss + kl_loss
        return loss, {
            "actor/crd_policy_loss": policy_loss.detach().item(),
            "actor/crd_kl_loss": kl_loss.detach().item(),
            "actor/crd_kl_coefficient": coefficient.mean().item(),
            "actor/crd_implicit_reward": implicit.detach().mean().item(),
            "actor/crd_loss": loss.detach().item(),
        }

    def __call__(self, *, config, model_output, data) -> DiffusionLossResult:
        """Dispatch the CRD forward-process objective."""
        self.validate_inputs(loss_name="crd", model_output=model_output, data=data)
        loss, metrics = self.compute_loss(
            **{key: model_output[key] for key in self.required_model_output_keys},
            **{key: data[key] for key in self.required_data_keys},
            config=config,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def validate_trainer_config(config: Any) -> None:
        """Require whole groups, independent adapters and the V1 synchronous LoRA path."""
        actor = config.actor_rollout_ref.actor
        model = config.actor_rollout_ref.model
        rollout = config.actor_rollout_ref.rollout
        n = int(rollout.n)
        if n < 2:
            raise ValueError("CRD requires rollout.n >= 2.")
        micro = actor.get("ppo_micro_batch_size_per_gpu", None)
        sp_size = OmegaConf.select(actor, "fsdp_config.ulysses_sequence_parallel_size", default=1) or 1
        dp_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes) // int(sp_size)
        use_v1 = bool(OmegaConf.select(config, "trainer.use_v1", default=False))
        update_prompts = int(config.data.train_batch_size)
        if use_v1:
            mode = OmegaConf.select(config, "trainer.v1.trainer_mode", default="sync")
            update_prompts //= int(OmegaConf.select(config, f"trainer.v1.{mode}.parameter_sync_step", default=1) or 1)
        problems = []
        if micro is None or int(micro) % n != 0:
            problems.append(f"ppo_micro_batch_size_per_gpu={micro} must be a multiple of rollout.n={n}")
        if int(actor.ppo_mini_batch_size) % dp_size != 0:
            mini = actor.ppo_mini_batch_size
            problems.append(f"ppo_mini_batch_size={mini} must be divisible by dp size {dp_size}")
        if update_prompts % dp_size != 0:
            problems.append(f"the {update_prompts} prompts per actor update must be divisible by dp size {dp_size}")
        if actor.get("use_dynamic_bsz", False):
            problems.append("use_dynamic_bsz must be False")
        if not int(model.get("lora_rank", 0) or 0) > 0:
            problems.append("actor_rollout_ref.model.lora_rank must be > 0 (CRD trains LoRA adapters)")
        if "old" not in tuple(model.get("policy_state_adapters", ("default",))):
            problems.append('actor_rollout_ref.model.policy_state_adapters must include "old"')
        if rollout.get("rollout_adapter", None) != "old":
            problems.append("actor_rollout_ref.rollout.rollout_adapter must be old")
        if actor.get("use_kl_loss", False):
            problems.append("actor_rollout_ref.actor.use_kl_loss must be False (use diffusion_loss.ref_kl_coef)")
        if actor.get("enable_timestep_staging", False):
            problems.append("actor_rollout_ref.actor.enable_timestep_staging must be False")
        if use_v1 and not OmegaConf.select(config, "trainer.v1.sampler.drop_incomplete_groups", default=False):
            problems.append("trainer.v1.sampler.drop_incomplete_groups must be True so groups arrive complete")
        num_steps = OmegaConf.select(rollout, "pipeline.num_inference_steps", default=None)
        timestep_range = OmegaConf.select(config, "algorithm.train_timestep_range", default=None)
        count = OmegaConf.select(config, "algorithm.train_timestep_count", default=None)
        if num_steps is not None:
            num_steps = int(num_steps)
            if timestep_range is None:
                start, end = 0, num_steps
            elif len(timestep_range) == 2:
                start, end = int(timestep_range[0]), int(timestep_range[1])
            else:
                start, end = 0, 0
            if not 0 <= start < end <= num_steps:
                problems.append(f"train_timestep_range {timestep_range} must satisfy 0 <= start < end <= {num_steps}")
            elif count is not None and not 1 <= int(count) <= end - start:
                problems.append(f"train_timestep_count={count} must be between 1 and {end - start}, the range width")
        if (
            not OmegaConf.select(config, "trainer.use_v1", default=False)
            or OmegaConf.select(config, "trainer.v1.trainer_mode", default="sync") != "sync"
        ):
            problems.append("CRD requires V1 sync training")
        if config.algorithm.sample_source != "online" or config.algorithm.trainer_type != "direct_preference":
            problems.append("CRD requires online direct_preference training")
        if model.algorithm != "crd" or model.model_type != "diffusion_nft_model":
            problems.append("set model.algorithm=crd and model.model_type=diffusion_nft_model")
        if "moving_reference" not in model.policy_state_adapters:
            problems.append("policy_state_adapters must include moving_reference")
        if OmegaConf.select(model, "lora.merge", default=False):
            problems.append("named sampling adapters require lora.merge=False")
        if config.algorithm.get("paired_preference", False):
            problems.append("CRD requires paired_preference=False")
        if config.algorithm.adv_mode != "continuous":
            problems.append("CRD supports adv_mode=continuous")
        if actor.strategy not in ("fsdp", "fsdp2"):
            problems.append("CRD requires fsdp or fsdp2")
        scale = float(model.pipeline.reference_guidance_scale)
        if not np.isfinite(scale) or scale < 1:
            problems.append("reference_guidance_scale must be finite and >= 1")
        if problems:
            raise ValueError("CRD config is not supported: " + "; ".join(problems) + ".")

    @staticmethod
    def prepare_actor_batch(
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
        *,
        actor_batch_generator: torch.Generator | None = None,
    ) -> DataProto:
        """Keep complete prompt groups and draw independent forward noise per sample."""
        algorithm_cfg = config.algorithm
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("CRD actor batch requires `uid` in non_tensor_batch.")
        if "latents_clean" not in batch.batch.keys():
            raise ValueError("CRD actor batch requires `latents_clean` from rollout.")
        timestep_key = next((key for key in ("train_timesteps", "all_timesteps") if key in batch.batch.keys()), None)
        if timestep_key is None:
            raise ValueError("CRD actor batch requires `train_timesteps` or `all_timesteps` from rollout.")

        reward_tensor, group_index = DGPOLoss._make_groups_contiguous(batch, reward_tensor)

        uid = batch.non_tensor_batch["uid"]
        counts = np.bincount(group_index)
        group_size = torch.from_numpy(counts[group_index]).long()
        group_index = torch.from_numpy(group_index).long()

        advantages = DiffusionNFTLoss._compute_group_advantages(
            rewards=reward_tensor,
            uid=uid,
            norm_by_std=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        train_timesteps = DGPOLoss._select_shared_timesteps(
            batch.batch[timestep_key],
            timestep_range=getattr(algorithm_cfg, "train_timestep_range", None),
            count=getattr(algorithm_cfg, "train_timestep_count", None),
            timestep_fraction=algorithm_cfg.timestep_fraction,
            generator=actor_batch_generator,
            min_timestep=0,
            loss_name="CRD",
        )
        latents = batch.batch["latents_clean"]
        num_steps = train_timesteps.shape[1]
        forward_noise = torch.randn(
            len(latents), num_steps, *latents.shape[1:], dtype=torch.float32, generator=actor_batch_generator
        )

        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["forward_noise"] = forward_noise
        batch.batch["group_index"] = group_index
        batch.batch["group_size"] = group_size
        batch.batch["advantages"] = advantages[:, None].expand(-1, num_steps)
        batch.batch["returns"] = batch.batch["advantages"]
        batch.batch["sample_level_rewards"] = reward_tensor[:, None].expand(-1, num_steps)
        expected = int(config.actor_rollout_ref.rollout.n)
        if (batch.batch["group_size"] != expected).any():
            raise ValueError("CRD actor batch must contain exactly rollout.n samples per prompt group.")
        rewards = batch.batch["sample_level_rewards"][:, 0].detach()
        if not torch.isfinite(rewards).all() or ((rewards < 0) | (rewards > 1)).any():
            raise ValueError("CRD requires raw rewards in [0, 1]; normalize the reward scorer before training.")
        batch.batch["raw_rewards"] = rewards
        return batch


@register_diffusion_loss("diffusion_art")
class DiffusionARTLoss(DiffusionLossFn):
    """DiffusionART: aggregation-first reward tilting (Wan et al., arXiv:2610.12572).

    Implemented from the paper's Section 4 and Appendix C (authors' code:
    https://github.com/vanzll/DiffusionART, Apache-2.0).
    Per prompt, the rewards and clean endpoints of its ``n`` ODE rollouts are aggregated into one
    unit-RMS guidance direction ``G(c)`` (the reward-endpoint covariance, ``guidance``). Every
    ODE state ``s_t`` the rollouts visited then regresses the current velocity toward the frozen
    target ``v_old(s_t) - G(c)`` (verl-omni's adapters predict ``v = noise - x0``; the paper writes
    ``u_t = x0 - noise`` and ``v_old + G``; the mask's inner products only involve velocity differences)
    with weight ``t``, and a trust-region mask drops items whose drift from ``v_old`` is both large
    and outward (``loss_terms``). Splitting each rollout batch into two optimizer steps
    (``ppo_mini_batch_size = data.train_batch_size / 2``) gives the paper's second, drift-restoring
    update: the second mini batch sees ``v_theta`` after the first step while its target still comes
    from ``v_old``. There are no likelihoods, no differentiable reward, no EMA and no KL term.

    Audio-video adapters keep one unified token sequence ``[video | audio]`` and publish its split position
    as ``video_seq_len``. Guidance, mask and loss are then computed per modality, each from its own routed
    reward (``reward.reward_functions.*.routing_weights``) and with its own unit RMS, and the two modality
    losses are averaged.
    """

    uses_old_adapter = True
    required_model_output_keys = ("forward_prediction", "old_prediction", "t_expanded")
    required_data_keys = ("art_guidance", "sigma_next")
    optional_data_keys = ("art_anchor", "video_seq_len")

    @staticmethod
    def _segments(width: int, video_seq_len: Optional[torch.Tensor]) -> list[tuple[str, slice]]:
        """Token ranges along dim 1: the whole latent, or ``video`` then ``audio`` split at ``video_seq_len``."""
        if video_seq_len is None:
            return [("", slice(None))]
        values = video_seq_len.reshape(-1)
        split = int(values[0].item())
        if not bool((values == split).all()) or not 0 < split < width:
            raise ValueError(f"video_seq_len must be one shared value in (0, {width}), got {values.tolist()}.")
        return [("video", slice(0, split)), ("audio", slice(split, width))]

    @staticmethod
    @torch.no_grad()
    def guidance(
        endpoints: torch.Tensor,
        rewards: torch.Tensor,
        group_index: torch.Tensor,
        num_groups: int,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-group reward-endpoint covariance normalised to unit RMS (paper Eq. 5).

        ``Cov(R, x0 | c) = 1/K sum_i (R_i - mean R)(x0_i - mean x0)`` over the ``K`` endpoints of
        prompt ``c``; the ``mean x0`` term vanishes because the centred rewards sum to zero. The
        covariance, scaled by the group's mean absolute centred reward, is divided by its RMS (floored at
        ``eps``) so every active prompt contributes a direction of unit RMS independent of the reward
        scale, except that near-zero reward-endpoint correlations are damped rather than amplified (the
        reference covariance's ``historical`` direction mode; the reference loss re-normalises the direction to
        unit RMS, so end to end it damps only below ``eps**2``). A group yields zero guidance (and is marked inactive)
        when it has a single sample, constant rewards, or an exactly zero covariance.

        Args:
            endpoints: Clean final latents, ``(B, *latent_shape)``.
            rewards: One scalar reward (or pairwise label) per endpoint, ``(B,)``.
            group_index: Prompt index of every endpoint in ``[0, num_groups)``, ``(B,)`` int64.
            num_groups: Number of prompts in the batch.
            eps: Floor of the RMS normaliser applied to the reward-MAD-scaled covariance (reference default
                ``1e-5``); groups below it receive a damped direction instead of a unit-RMS one.

        Returns:
            ``(guidance, active)``: ``guidance`` has shape ``(num_groups, *latent_shape)`` in
            float32 and is zero for inactive groups; ``active`` is a ``(num_groups,)`` bool mask.
        """
        if endpoints.ndim < 2:
            raise ValueError(f"endpoints must have shape (B, ...), got {tuple(endpoints.shape)}.")
        flat = endpoints.detach().float().flatten(1)
        rewards = rewards.detach().to(device=flat.device, dtype=torch.float32).reshape(-1)
        groups = group_index.to(device=flat.device, dtype=torch.long).reshape(-1)
        if rewards.numel() != flat.shape[0] or groups.numel() != flat.shape[0]:
            raise ValueError("rewards and group_index must have one entry per endpoint.")
        if num_groups < 1 or (groups < 0).any() or (groups >= num_groups).any():
            raise ValueError(f"group_index must lie in [0, {num_groups}).")
        if not torch.isfinite(flat).all() or not torch.isfinite(rewards).all():
            raise ValueError("endpoints and rewards must be finite.")

        counts = torch.bincount(groups, minlength=num_groups).float()
        safe_counts = counts.clamp_min(1.0)
        reward_mean = torch.zeros(num_groups, device=flat.device).index_add_(0, groups, rewards) / safe_counts
        reward_max = torch.full((num_groups,), -torch.inf, device=flat.device).scatter_reduce(
            0, groups, rewards, reduce="amax"
        )
        reward_min = torch.full((num_groups,), torch.inf, device=flat.device).scatter_reduce(
            0, groups, rewards, reduce="amin"
        )
        constant = reward_max == reward_min  # exact check: summing equal fp32 rewards can round the mean
        centered = torch.where(constant[groups], torch.zeros_like(rewards), rewards - reward_mean[groups])

        covariance = torch.zeros(num_groups, flat.shape[1], device=flat.device, dtype=torch.float64)
        covariance.index_add_(0, groups, centered.double()[:, None] * flat.double())
        covariance = covariance / safe_counts.double()[:, None]
        # Reference normalisation (vanzll/DiffusionART ``art_scalar_covariance``, ``direction_mode="historical"``): the
        # covariance is first scaled by the group's mean absolute centred reward (MAD) and then divided by its RMS
        # floored at ``eps``, so a group whose reward-scaled covariance is below ``eps`` RMS gets a *damped* push
        # instead of a unit-RMS push along what is mostly noise. For every other group this equals ``cov / rms(cov)``.
        mad = (
            torch.zeros(num_groups, device=flat.device, dtype=torch.float64).index_add_(
                0, groups, centered.abs().double()
            )
            / safe_counts.double()
        )
        signal = covariance / torch.where(mad > 0, mad, torch.ones_like(mad))[:, None]
        signal_rms = signal.square().mean(dim=1).sqrt()
        active = (counts > 1) & ~constant & (mad > 0) & (signal_rms > 0)
        direction = signal / signal_rms.clamp_min(eps)[:, None]
        direction = torch.where(active[:, None], direction, torch.zeros_like(direction)).float()
        return direction.reshape(num_groups, *endpoints.shape[1:]), active

    @staticmethod
    @torch.no_grad()
    def pairwise_labels(
        scores: torch.Tensor,
        group_index: torch.Tensor,
        num_groups: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Winner/loser labels for DiffusionART-Pairwise (paper Sec. 4.4, App. C.3).

        Every group's ``K`` endpoints are split into ``K / 2`` random disjoint pairs; the winner
        gets ``1``, the loser ``0`` and a tie gives both ``0.5``. The labels replace the scalar
        rewards in ``guidance``, which is unchanged otherwise.

        Args:
            scores: Scalar scores used only to decide each pair's winner, ``(B,)``.
            group_index: Prompt index of every endpoint, ``(B,)`` int64.
            num_groups: Number of prompts in the batch.
            generator: CPU generator for the pairing permutation.

        Returns:
            ``(B,)`` float32 labels in ``{0, 0.5, 1}``.

        Raises:
            ValueError: If a group has an odd number of endpoints.
        """
        scores = scores.detach().float().reshape(-1)
        groups = group_index.to(device=scores.device, dtype=torch.long).reshape(-1)
        labels = torch.full_like(scores, 0.5)
        for group in range(num_groups):
            rows = torch.nonzero(groups == group, as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            if rows.numel() % 2:
                raise ValueError(f"Pairwise guidance needs an even group size; group {group} has {rows.numel()} rows.")
            perm = torch.randperm(rows.numel(), generator=generator).to(rows.device)
            left, right = rows[perm].reshape(-1, 2).unbind(1)
            win = torch.where(scores[left] > scores[right], 1.0, torch.where(scores[left] < scores[right], 0.0, 0.5))
            labels[left] = win
            labels[right] = 1.0 - win
        return labels

    @staticmethod
    def reference_drift(
        movement_energy: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        reference_noise_level: float,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        """Per-coordinate KL proxy between the current and old reference SDE transitions (Eq. 7, App. C.2).

        ODE rollouts have no finite KL, so the paper measures policy change through Flow-GRPO's
        ODE-to-SDE reference transition ``q(. | s_t) = N(mu(s_t, v), sigma_ref^2 I)`` with
        ``mu(s_t, v) = x_t + h [(1 + nu^2 / 2) v - nu^2 / (2 (1 - t)) x_t]`` and
        ``sigma_ref^2 = nu^2 t / (1 - t) h`` for ``0 < t < 1``, where ``h = t - t_next`` and ``nu`` is
        the reference noise level. At ``t = 1`` the paper uses ``mu = x_t + h v`` and
        ``sigma_ref^2 = nu^2``. The proxy is ``||mu_cur - mu_old||^2 / (2 D sigma_ref^2)``.

        Args:
            movement_energy: ``mean((v_theta - v_old)^2)`` over latent coordinates, ``(B,)``.
            sigma: Flow time ``t`` in ``(0, 1]`` of every state, ``(B,)``.
            sigma_next: Flow time of the next ODE state (``0`` for the last step), ``(B,)``.
            reference_noise_level: ``nu`` of the reference SDE (paper default ``0.8``).
            eps: Tolerance of the ``t = 1`` band, floor for ``1 - t``, and square-root floor of the variance
                (reference default ``1e-5``).

        Raises:
            ValueError: if any ``sigma`` is outside ``[0, 1]`` or any ``sigma - sigma_next`` is not a positive finite
                step (a broken schedule would otherwise deflate the score and silently disable the mask).

        Returns:
            ``(B,)`` drift scores ``m(s_t)``.
        """
        nu2 = float(reference_noise_level) ** 2
        sigma = sigma.float()
        step = sigma - sigma_next.float()
        if not torch.isfinite(sigma).all() or bool(((sigma < 0) | (sigma > 1)).any()):
            raise ValueError("DiffusionART needs flow times sigma in [0, 1].")
        if not torch.isfinite(step).all() or bool((step <= 0).any()):
            raise ValueError("DiffusionART needs sigma > sigma_next for every item (a forward ODE step).")
        # Reference edge handling (vanzll ``art_loss``): the ``t = 1`` form applies within ``atol=eps`` of 1, the
        # variance is floored at ``eps**2`` (a std floor of ``eps``), and ``1 - t`` is floored at ``eps``.
        initial = torch.isclose(sigma, torch.ones_like(sigma), atol=eps, rtol=0.0)
        coefficient = torch.where(initial, step, step * (1.0 + 0.5 * nu2))
        variance = torch.where(initial, torch.full_like(sigma, nu2), nu2 * sigma / (1.0 - sigma).clamp_min(eps) * step)
        return coefficient.square() * movement_energy.float() / (2.0 * variance.clamp_min(eps**2))

    @staticmethod
    def loss_terms(
        current_velocity: torch.Tensor,
        old_velocity: torch.Tensor,
        guidance: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        *,
        guidance_gain: float = 1.0,
        mask_threshold: float = 1e-5,
        reference_noise_level: float = 0.8,
        restore_anchor: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Trust-region-masked frozen-target velocity MSE (paper Eq. 6-8, Algorithm 1).

        Every state regresses toward the frozen target ``v_old - gain * G(c)`` (see the class
        docstring for the sign). With ``d = v_theta - v_old`` the descent direction is
        ``target - v_theta``; the second update of a rollout therefore carries both the guidance
        and a restoration ``-d`` proportional to the drift. The mask zeroes items whose drift
        score ``m(s_t)`` reaches ``mask_threshold`` *and* whose displacement points along the
        descent direction (``<d, target - v_theta> > 0``, an outward move). The weight is ``t``
        (the reference's ``velocity_linear_sigma``). Items with zero
        guidance (inactive prompts) or ``t = 0`` contribute zero loss but stay in the batch
        denominator, unless they are *restore anchors*: pairwise tie rows of a batch that holds
        at least one decided pair (paper App. C.3) keep a pure restoration loss toward ``v_old``.

        Args:
            current_velocity: ``v_theta(s_t)``, ``(B, *latent_shape)``; the only input with gradient.
            old_velocity: Rollout-policy prediction ``v_old(s_t)``, same shape.
            guidance: Guidance ``G(c)`` of each item's prompt from ``guidance`` (unit RMS, damped for
                groups below its ``eps``), same shape; zero when inactive.
            sigma: Flow time ``t`` of every state, ``(B,)``.
            sigma_next: Flow time of the next ODE state, ``(B,)``.
            guidance_gain: Scalar multiplier on ``G(c)`` (paper: ``1``).
            mask_threshold: Threshold ``delta`` on the drift score of Eq. 7 (paper: ``1e-5``).
            reference_noise_level: ``nu`` of the reference SDE behind the drift score.
            restore_anchor: Optional ``(B,)`` bool; inactive rows flagged here train toward ``v_old``.

        Returns:
            Dict with ``per_item_loss`` ``(B,)`` (differentiable), ``per_item_mse``, ``target``,
            ``active``, ``anchor``, ``keep_mask``, ``masked``, ``movement_energy``,
            ``movement_score`` and ``outward_alignment`` (all ``(B,)`` except ``target``).
        """
        if current_velocity.shape != old_velocity.shape or current_velocity.shape != guidance.shape:
            raise ValueError("current_velocity, old_velocity and guidance must share one shape.")
        velocity = current_velocity.float()
        old = old_velocity.detach().to(velocity)
        direction = guidance.detach().to(velocity)
        sigma = sigma.detach().to(velocity).reshape(-1)
        sigma_next = sigma_next.detach().to(velocity).reshape(-1)
        if sigma.numel() != velocity.shape[0] or sigma_next.numel() != velocity.shape[0]:
            raise ValueError("sigma and sigma_next need one value per item.")
        if not torch.isfinite(sigma).all() or bool(((sigma < 0) | (sigma > 1)).any()):
            raise ValueError("DiffusionART needs flow times sigma in [0, 1].")

        active = (direction.flatten(1).square().sum(dim=1) > 0) & (sigma > 0)
        if restore_anchor is None:
            anchor = torch.zeros_like(active)
        else:
            anchor = restore_anchor.detach().to(device=active.device).reshape(-1).bool() & ~active & (sigma > 0)
        target = (old - float(guidance_gain) * direction).detach()
        residual = target - velocity
        per_item_mse = residual.square().flatten(1).mean(dim=1)

        with torch.no_grad():
            movement = velocity - old
            movement_energy = movement.square().flatten(1).mean(dim=1)
            outward_alignment = (movement * residual).flatten(1).mean(dim=1)
            movement_score = DiffusionARTLoss.reference_drift(movement_energy, sigma, sigma_next, reference_noise_level)
            masked = active & (movement_score >= float(mask_threshold)) & (outward_alignment > 0)
            keep = anchor | (active & ~masked)

        per_item_loss = torch.where(keep, sigma * per_item_mse, torch.zeros_like(per_item_mse))
        return {
            "per_item_loss": per_item_loss,
            "per_item_mse": per_item_mse,
            "target": target,
            "active": active,
            "anchor": anchor,
            "keep_mask": keep,
            "masked": masked,
            "movement_energy": movement_energy,
            "movement_score": movement_score,
            "outward_alignment": outward_alignment,
        }

    @staticmethod
    def update_window_order(group_index: torch.Tensor, num_updates: int, dp_size: int) -> torch.Tensor:
        """Row order that gives every optimizer update ``K / num_updates`` trajectories of every prompt.

        The reference splits each prompt's ``K`` trajectories evenly between its disjoint update windows
        (vanzll/DiffusionART ``prompt_disjoint_windows``, 2026-10-16) instead of giving each update all ``K``
        trajectories of half the prompts. verl-omni hands rank ``r`` the ``r``-th contiguous ``1 / dp_size`` of
        the batch and cuts it into ``num_updates`` contiguous mini batches, so window ``w`` of rank ``r`` is the
        ``r``-th slice of window ``w``'s rows. Within a prompt, trajectories keep their order (the reference's
        video setting). Guidance must already be computed over the complete groups.

        Args:
            group_index: ``(B,)`` prompt index of every row (``group_index_from_uid``).
            num_updates: optimizer updates per rollout batch (mini batches).
            dp_size: data-parallel ranks the actor batch is split across.

        Returns:
            ``(B,)`` int64 permutation; ``batch[order]`` is the reordered batch.
        """
        group_index = group_index.reshape(-1).cpu()
        batch_size = group_index.numel()
        counts = torch.bincount(group_index)
        group_size = int(counts[0]) if counts.numel() else 0
        if batch_size == 0 or not bool((counts == group_size).all()):
            raise ValueError(f"Every prompt group must have the same size, got sizes {counts.tolist()}.")
        if group_size % num_updates:
            raise ValueError(
                f"Each prompt's {group_size} trajectories must split evenly into {num_updates} updates per rollout."
            )
        if batch_size % (num_updates * dp_size):
            raise ValueError(f"{batch_size} rows do not split into {num_updates} updates x {dp_size} ranks.")
        per_window = group_size // num_updates
        # Rows of each group in their original order; position j within its group puts a row in window j // per_window.
        members = torch.argsort(group_index, stable=True).view(-1, group_size)
        windows = [members[:, w * per_window : (w + 1) * per_window].reshape(-1) for w in range(num_updates)]
        rows_per_rank_window = batch_size // (num_updates * dp_size)
        return torch.cat(
            [
                window[rank * rows_per_rank_window : (rank + 1) * rows_per_rank_window]
                for rank in range(dp_size)
                for window in windows
            ]
        )

    @staticmethod
    def high_noise_positions(seed: int, attempt: int, pool: int = 4, count: int = 2) -> tuple[int, ...]:
        """DiffusionART-Flash: ``count`` distinct ODE positions from the first ``pool``, in chronological order.

        Mirrors the reference's ``timestep_selection: high_noise`` (vanzll/DiffusionART ``art_training_positions``):
        a private RNG keyed by the experiment seed and the rollout attempt picks one pair shared by every rank,
        trajectory and update of that rollout, without consuming any training RNG, so retries and resumes
        reproduce it.
        """
        if pool < count:
            raise ValueError(f"Cannot choose {count} positions from a pool of {pool}.")
        digest = hashlib.sha256(f"diffusionart/high_noise/v1:{seed}:{attempt}".encode()).digest()
        return tuple(sorted(random.Random(int.from_bytes(digest, "big")).sample(range(pool), count)))

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        t_expanded: torch.Tensor,
        art_guidance: torch.Tensor,
        sigma_next: torch.Tensor,
        config: DiffusionActorConfig,
        art_anchor: Optional[torch.Tensor] = None,
        video_seq_len: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Masked frozen-target MSE averaged over the micro batch (paper Algorithm 1, step 5).

        Masked and inactive items contribute zero but stay in the denominator, as in the paper's
        ``1/|B|`` average. With ``video_seq_len`` the loss is the mean of the video and the audio loss, each
        with its own mask, its own ``art_anchor`` column and its metrics under ``actor/video/`` / ``actor/audio/``.
        """
        loss_cfg = config.diffusion_loss
        sigma = t_expanded.reshape(t_expanded.shape[0], -1)[:, 0]
        segments = cls._segments(forward_prediction.shape[1], video_seq_len)
        per_item_loss = torch.zeros_like(sigma, dtype=torch.float32)
        metrics: dict[str, Any] = {}
        for index, (name, tokens) in enumerate(segments):
            terms = cls.loss_terms(
                forward_prediction[:, tokens],
                old_prediction[:, tokens],
                art_guidance[:, tokens],
                sigma,
                sigma_next,
                guidance_gain=loss_cfg.art_guidance_gain,
                mask_threshold=loss_cfg.art_mask_threshold,
                reference_noise_level=loss_cfg.art_reference_noise_level,
                restore_anchor=art_anchor if art_anchor is None or art_anchor.ndim == 1 else art_anchor[:, index],
            )
            per_item_loss = per_item_loss + terms["per_item_loss"] / len(segments)
            prefix = f"actor/{name}/" if name else "actor/"
            metrics.update(cls._drift_metrics(prefix, terms, art_guidance[:, tokens]))
            metrics.update(cls._bucket_metrics(prefix, terms, sigma))
            if name:
                metrics[f"{prefix}policy_loss"] = terms["per_item_loss"].detach().mean().item()
        loss = per_item_loss.mean()
        metrics["actor/policy_loss"] = loss.detach().item()
        metrics["actor/total_loss"] = loss.detach().item()
        return loss, metrics

    @staticmethod
    def _drift_metrics(
        prefix: str,
        terms: dict[str, torch.Tensor],
        guidance: torch.Tensor,
    ) -> dict[str, float]:
        """Loss diagnostics under ``prefix``; fractions are over active items so constant-reward batches stay
        readable."""
        with torch.no_grad():
            active = terms["active"]
            num_active = active.sum().clamp_min(1).float()
            metrics = {
                f"{prefix}unmasked_loss": ((terms["per_item_mse"] * active).sum() / num_active).item(),
                f"{prefix}active_frac": active.float().mean().item(),
                f"{prefix}anchor_frac": terms["anchor"].float().mean().item(),
                f"{prefix}mask_frac": (terms["masked"].float().sum() / num_active).item(),
                f"{prefix}outward_frac": (
                    ((terms["outward_alignment"] > 0) & active).float().sum() / num_active
                ).item(),
                f"{prefix}old_deviate": terms["movement_energy"].mean().item(),
                f"{prefix}movement_score": terms["movement_score"].mean().item(),
                f"{prefix}guidance_rms": guidance.float().flatten(1).square().mean(dim=1).sqrt().mean().item(),
            }
        return metrics

    @staticmethod
    def _bucket_metrics(prefix: str, terms: dict[str, torch.Tensor], sigma: torch.Tensor) -> dict[str, float]:
        """Trust-region drift and mask rate per flow-time bucket (``t_high`` >= 2/3, ``t_mid``, ``t_low`` < 1/3).

        Every key is emitted on every call (``0.0`` for an empty bucket) together with ``n_items_<bucket>``, the
        number of active items it averaged over: the dp aggregation requires an identical key set and value count
        on every micro batch and rank, so no key may be conditional.
        """
        metrics: dict[str, float] = {}
        with torch.no_grad():
            active = terms["active"]
            buckets = (
                ("t_high", sigma >= 2.0 / 3.0),
                ("t_mid", (sigma >= 1.0 / 3.0) & (sigma < 2.0 / 3.0)),
                ("t_low", sigma < 1.0 / 3.0),
            )
            for name, in_bucket in buckets:
                selected = active & in_bucket
                count = int(selected.sum().item())
                metrics[f"{prefix}n_items_{name}"] = float(count)
                if count:
                    metrics[f"{prefix}movement_score_{name}"] = terms["movement_score"][selected].mean().item()
                    metrics[f"{prefix}mask_frac_{name}"] = terms["masked"][selected].float().mean().item()
                else:
                    metrics[f"{prefix}movement_score_{name}"] = 0.0
                    metrics[f"{prefix}mask_frac_{name}"] = 0.0
        return metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        self.validate_inputs(loss_name="diffusion_art", model_output=model_output, data=data)
        optional = {key: data[key] for key in self.optional_data_keys if key in data.keys()}
        loss, metrics = self.compute_loss(
            forward_prediction=model_output["forward_prediction"],
            old_prediction=model_output["old_prediction"],
            t_expanded=model_output["t_expanded"],
            art_guidance=data["art_guidance"],
            sigma_next=data["sigma_next"],
            config=config,
            **optional,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def validate_trainer_config(config: Any) -> None:
        """Fail at trainer start on settings under which the run would no longer be DiffusionART.

        The engine must be the NFT engine (``model.model_type=diffusion_nft_model``), the rollout policy
        must be the exact old policy (hard-copied ``old`` adapter, no EMA), each
        visited state is used once per rollout (``ppo_epochs=1``), the guidance is a per-prompt
        covariance (``rollout.n >= 2``), the rollout is an ODE, ``v_old`` is recomputed by the
        training forward, so the training-side CFG must equal the rollout CFG, and the per-rank mini
        batch (``ppo_mini_batch_size * n / dp`` samples) must be divisible by
        ``ppo_micro_batch_size_per_gpu``, which the engine otherwise asserts only after the first rollout.
        Reward functions that declare ``routing_weights`` must all do so and reach both modalities.
        The paper's two-update restoration follows from ``ppo_mini_batch_size`` splitting the rollout batch
        in two; any other split only logs a warning so ablations stay possible. Splitting every prompt's
        trajectories across those updates (``art_split_groups_across_updates``) needs ``n`` divisible by the
        number of updates and no actor shuffle; pairwise ART needs an even ``n``; Flash
        (``art_timestep_selection=high_noise``) replaces ``timestep_fraction``.
        """
        DiffusionLossFn.validate_trainer_config(config)
        algorithm_cfg = config.algorithm
        actor_cfg = config.actor_rollout_ref.actor
        rollout_cfg = config.actor_rollout_ref.rollout
        problems = _old_adapter_config_problems(config, "diffusion_art", "DiffusionART", "DiffusionART has no KL term")
        model_type = config.actor_rollout_ref.model.get("model_type", None)
        if model_type != "diffusion_nft_model":
            problems.append(
                f"actor_rollout_ref.model.model_type must be diffusion_nft_model (the engine that recomputes v_old "
                f"with the old adapter), got {model_type}"
            )
        problems += DiffusionARTLoss._old_policy_problems(algorithm_cfg, actor_cfg)
        problems += DiffusionARTLoss._rollout_problems(algorithm_cfg, rollout_cfg)
        problems += DiffusionARTLoss._v1_trainer_problems(config)
        if bool(algorithm_cfg.get("paired_preference", False)):
            problems.append(
                "algorithm.paired_preference must be False (the trainers double the mini batch for it, which the "
                "per-rank micro-batching check below does not model; DiffusionART's pairwise variant is "
                "algorithm.art_pairwise_reward)"
            )
        problems += DiffusionARTLoss._guidance_scale_problems(config)
        problems += DiffusionARTLoss._reward_routing_problems(config)
        problems += DiffusionARTLoss._batch_split_problems(config, algorithm_cfg, actor_cfg, rollout_cfg)
        problems += DiffusionARTLoss._timestep_selection_problems(config, algorithm_cfg)
        if problems:
            raise ValueError("DiffusionART config is not supported: " + "; ".join(problems) + ".")

        update_prompts = int(config.data.train_batch_size)
        mini = int(actor_cfg.ppo_mini_batch_size)
        if update_prompts != 2 * mini:
            logger.warning(
                "DiffusionART (paper Sec. 4.2) applies two disjoint updates per rollout batch, i.e. "
                "ppo_mini_batch_size = prompts per update / 2; got ppo_mini_batch_size=%d for %d prompts.",
                mini,
                update_prompts,
            )

    @staticmethod
    def _old_policy_problems(algorithm_cfg: Any, actor_cfg: Any) -> list[str]:
        """Settings under which the rollout policy is not the exact old policy, used once per rollout."""
        problems: list[str] = []
        if algorithm_cfg.get("old_policy_decay_schedule", "copy") != "copy":
            problems.append(
                "algorithm.old_policy_decay_schedule must be copy (the rollout policy is the exact old policy)"
            )
        if algorithm_cfg.get("old_policy_decay", None) not in (None, 0, 0.0):
            problems.append("algorithm.old_policy_decay must be null or 0.0 (no EMA)")
        if int(algorithm_cfg.get("old_policy_update_interval", 1)) != 1:
            problems.append("algorithm.old_policy_update_interval must be 1")
        if int(actor_cfg.get("ppo_epochs", 1)) != 1:
            problems.append(
                "actor_rollout_ref.actor.ppo_epochs must be 1 (each visited state is used once per rollout)"
            )
        return problems

    @staticmethod
    def _rollout_problems(algorithm_cfg: Any, rollout_cfg: Any) -> list[str]:
        """Rollout settings that do not give ``n >= 2`` deterministic ODE trajectories per prompt."""
        problems: list[str] = []
        if int(rollout_cfg.n) < 2:
            problems.append("actor_rollout_ref.rollout.n must be >= 2 (the guidance is a per-prompt covariance)")
        elif bool(algorithm_cfg.get("art_pairwise_reward", False)) and int(rollout_cfg.n) % 2:
            problems.append(
                f"actor_rollout_ref.rollout.n={rollout_cfg.n} must be even with algorithm.art_pairwise_reward "
                "(each group is split into disjoint win/lose pairs)"
            )
        noise_level = OmegaConf.select(rollout_cfg, "algo.noise_level", default=None)
        if noise_level is None or float(noise_level) != 0.0:
            # null is not accepted either: some rollout adapters substitute their own default noise level for it.
            problems.append("actor_rollout_ref.rollout.algo.noise_level must be 0.0 (DiffusionART rolls out an ODE)")
        if rollout_cfg.get("calculate_log_probs", False):
            problems.append(
                "actor_rollout_ref.rollout.calculate_log_probs must be False (DiffusionART uses no likelihoods)"
            )
        for key in ("sde_window_size", "sde_window_range"):
            if OmegaConf.select(rollout_cfg, f"algo.{key}", default=None) is not None:
                problems.append(
                    f"actor_rollout_ref.rollout.algo.{key} must be null (the DiffusionART rollout records every "
                    "ODE transition, so an SDE window would be ignored)"
                )
        return problems

    @staticmethod
    def _v1_trainer_problems(config: Any) -> list[str]:
        """Require the v1 trainer in a mode that keeps groups complete and rollouts on the current old policy."""
        if not OmegaConf.select(config, "trainer.use_v1", default=False):
            return [
                "trainer.use_v1 must be True (DiffusionART runs on the V1 trainer, verl_omni.trainer.main_diffusion_v1)"
            ]
        problems: list[str] = []
        if not OmegaConf.select(config, "trainer.v1.sampler.drop_incomplete_groups", default=False):
            problems.append("trainer.v1.sampler.drop_incomplete_groups must be True so groups arrive complete")
        if OmegaConf.select(config, "trainer.v1.trainer_mode", default="sync") == "separate_async":
            problems.append(
                "trainer.v1.trainer_mode must not be separate_async (its data actor can serve rollouts of an "
                "older policy than the old adapter that recomputes v_old)"
            )
        return problems

    @staticmethod
    def _guidance_scale_problems(config: Any) -> list[str]:
        """Training-side guidance scales that differ from the rollout's (``v_old`` is recomputed in training)."""
        problems: list[str] = []
        for key in ("guidance_scale", "true_cfg_scale"):
            raw, effective = {}, {}
            for side in ("model", "rollout"):
                value = OmegaConf.select(config, f"actor_rollout_ref.{side}.pipeline.{key}", default=None)
                raw[side] = value
                effective[side] = float(value) if value is not None else 1.0
            if effective["model"] != effective["rollout"]:
                problems.append(
                    f"actor_rollout_ref.model.pipeline.{key}={raw['model']} must equal "
                    f"actor_rollout_ref.rollout.pipeline.{key}={raw['rollout']} (applied scales "
                    f"{effective['model']} vs {effective['rollout']}; v_old is recomputed by the training forward)"
                )
        return problems

    @staticmethod
    def _routing_matrix(reward_functions: Mapping[str, Any]) -> torch.Tensor:
        """``routing_weights`` of the reward functions in sorted-name order, ``(K, 2)`` with video/audio columns.

        Raises:
            ValueError: if a reward function lacks a weight, a weight is not finite or a modality receives no
                reward at all.
        """
        matrix = OmniNFTLoss._build_reward_routing_matrix(
            reward_names=sorted(reward_functions),
            reward_functions=reward_functions,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError("reward.reward_functions.*.routing_weights must be finite.")
        for column, modality in enumerate(("video", "audio")):
            if not bool(matrix[:, column].any()):
                raise ValueError(
                    f"No reward is routed to the {modality} latents; set "
                    f"reward.reward_functions.*.routing_weights.{modality}."
                )
        return matrix

    @staticmethod
    def _reward_routing_problems(config: Any) -> list[str]:
        """Audio-video reward routing that would otherwise fail only after the first rollout."""
        reward_functions = OmegaConf.select(config, "reward.reward_functions", default=None) or {}
        if all(entry.get("routing_weights", None) is None for entry in reward_functions.values()):
            return []
        try:
            DiffusionARTLoss._routing_matrix(reward_functions)
        except ValueError as error:
            return [str(error).rstrip(".")]
        return []

    @staticmethod
    def _batch_split_problems(config: Any, algorithm_cfg: Any, actor_cfg: Any, rollout_cfg: Any) -> list[str]:
        """Mini- and micro-batch sizes the engine or the per-prompt update split cannot divide."""
        problems: list[str] = []
        # Micro-batching: each rank receives ppo_mini_batch_size * n / dp samples per mini batch and the engine
        # (verl prepare_micro_batches, force_group_size defaults to 1) asserts that this count is divisible by
        # ppo_micro_batch_size_per_gpu -- after the first rollout, so check it here. ART guidance is per sample, so
        # micro batches need not hold whole rollout groups.
        n = int(rollout_cfg.n)
        micro = actor_cfg.get("ppo_micro_batch_size_per_gpu", None)
        dp_size = DiffusionARTLoss._actor_dp_size(config)
        mini_samples = int(actor_cfg.ppo_mini_batch_size) * n
        if mini_samples % dp_size:
            problems.append(
                f"ppo_mini_batch_size * rollout.n = {mini_samples} samples must be divisible by the dp size {dp_size}"
            )
        elif micro is not None and (mini_samples // dp_size) % int(micro):
            per_gpu = mini_samples // dp_size
            problems.append(
                f"each rank gets {per_gpu} samples per mini batch (ppo_mini_batch_size "
                f"{actor_cfg.ppo_mini_batch_size} x rollout.n {n} / dp {dp_size}), which must be divisible by "
                f"ppo_micro_batch_size_per_gpu={micro}; set it to a divisor of {per_gpu} or raise ppo_mini_batch_size"
            )
        # Only separate_async splits a rollout batch across parameter syncs, and _v1_trainer_problems rejects it.
        update_prompts = int(config.data.train_batch_size)
        mini = int(actor_cfg.ppo_mini_batch_size)
        num_updates = update_prompts // mini if update_prompts % mini == 0 else 1
        if algorithm_cfg.get("art_split_groups_across_updates", True) and num_updates > 1:
            # prepare_actor_batch reorders rows for the trainers' contiguous mini-batch split; shuffling would undo it.
            if n % num_updates:
                problems.append(
                    f"rollout.n={n} must be divisible by the {num_updates} updates per rollout when "
                    "algorithm.art_split_groups_across_updates is true (each update gets n / updates trajectories "
                    "of every prompt)"
                )
            if actor_cfg.get("shuffle", False):
                problems.append(
                    "actor_rollout_ref.actor.shuffle must be False when algorithm.art_split_groups_across_updates is "
                    "true (shuffling would undo the per-prompt update split)"
                )
        return problems

    @staticmethod
    def _timestep_selection_problems(config: Any, algorithm_cfg: Any) -> list[str]:
        """``art_timestep_selection`` values, and Flash settings, that the batch preparation cannot honour."""
        problems: list[str] = []
        selection = algorithm_cfg.get("art_timestep_selection", "configured")
        if selection not in ("configured", "high_noise"):
            problems.append(f"algorithm.art_timestep_selection must be configured or high_noise, got {selection!r}")
        elif selection == "high_noise":
            if float(algorithm_cfg.get("timestep_fraction", 1.0)) != 1.0:
                problems.append(
                    "algorithm.timestep_fraction must be 1.0 with art_timestep_selection=high_noise (Flash fixes the "
                    "trained positions to two of the first four)"
                )
            steps = OmegaConf.select(config, "actor_rollout_ref.rollout.pipeline.num_inference_steps", default=None)
            if steps is not None:
                eligible = int(steps) - (1 if algorithm_cfg.get("art_exclude_final_step", True) else 0)
                if eligible < 4:
                    problems.append(
                        f"art_timestep_selection=high_noise needs 4 eligible ODE positions; rollout.pipeline."
                        f"num_inference_steps={steps} leaves {eligible}"
                    )
        return problems

    @staticmethod
    def _global_step(batch: DataProto) -> Optional[int]:
        """The trainer step of this rollout, if the batch carries it.

        The rollout strategy stamps ``global_steps`` per sample into the batch (non-tensor or tensor
        field); the v1 agent loop forwards only ``min_global_steps`` (the weight version the rollout started
        on). ``meta_info`` is honoured too but must never be *written* by trainers: ``DataProto.to_tensordict``
        folds ``meta_info`` into the worker TensorDict and asserts that no key collides with a batch field.
        """
        value = batch.meta_info.get("global_steps")
        for key in ("global_steps", "min_global_steps"):
            if value is None and key in batch.non_tensor_batch:
                value = next((v for v in np.asarray(batch.non_tensor_batch[key]).reshape(-1) if v is not None), None)
        if value is None and "global_steps" in batch.batch.keys():
            value = batch.batch["global_steps"].reshape(-1)[0].item()
        return None if value is None else int(value)

    @classmethod
    def _rollout_attempt(cls, batch: DataProto) -> int:
        """The rollout's ``global_steps``, or a hash of its ``uid``s when the batch carries no step (uids are fresh
        every rollout)."""
        global_steps = cls._global_step(batch)
        if global_steps is not None:
            return global_steps
        return zlib.crc32("".join(map(str, batch.non_tensor_batch["uid"])).encode())

    @classmethod
    def _step_seed(cls, batch: DataProto, base_seed: int) -> int:
        """Deterministic per-rollout seed: ``data_loader_seed + global_steps`` (see ``_rollout_attempt``)."""
        return base_seed + cls._rollout_attempt(batch)

    @staticmethod
    def _actor_dp_size(config: Any) -> int:
        """Data-parallel ranks of the actor: the trainer's GPUs over the Ulysses sequence-parallel size."""
        actor_cfg = config.actor_rollout_ref.actor
        sp_size = int(OmegaConf.select(actor_cfg, "fsdp_config.ulysses_sequence_parallel_size", default=1) or 1)
        return max(int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes) // sp_size, 1)

    @classmethod
    def _split_groups_across_updates(cls, batch: DataProto, group_index: torch.Tensor, config: Any) -> None:
        """Reorder rows so every optimizer update gets ``K / updates`` trajectories of every prompt.

        The trainers cut the actor batch into ``ppo_mini_batch_size * n`` row mini batches (after the contiguous
        split across data-parallel ranks), which would otherwise give each update all ``K`` trajectories of half
        the prompts (``update_window_order``). A no-op for a single update per call.
        """
        actor_cfg = config.actor_rollout_ref.actor
        rollout_cfg = getattr(config.actor_rollout_ref, "rollout", None)
        mini = getattr(actor_cfg, "ppo_mini_batch_size", None)
        n = getattr(rollout_cfg, "n", None) if rollout_cfg is not None else None
        if mini is None or n is None or getattr(config, "trainer", None) is None:
            return
        mini_rows = int(mini) * int(n)
        batch_size = len(batch)
        if batch_size % mini_rows:
            logger.warning(
                "DiffusionART: %d rows are not a multiple of ppo_mini_batch_size * rollout.n = %d; prompt groups are "
                "not split across updates.",
                batch_size,
                mini_rows,
            )
            return
        num_updates = batch_size // mini_rows
        if num_updates > 1:
            batch.reorder(cls.update_window_order(group_index, num_updates, cls._actor_dp_size(config)))

    @staticmethod
    def _trajectory(batch: DataProto) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(states, next_states, timesteps)`` with ``T`` entries each.

        The rollout emits ``all_latents`` ``(B, T + 1, ...)`` whose last entry is the clean endpoint.
        """
        all_latents = batch.batch["all_latents"]
        all_timesteps = batch.batch["all_timesteps"]
        batch_size, num_steps = all_timesteps.shape
        if all_latents.ndim < 3 or all_latents.shape[:2] != (batch_size, num_steps + 1):
            raise ValueError(
                "DiffusionART needs the full ODE trajectory: `all_latents` must have shape (B, T + 1, ...) for "
                f"`all_timesteps` of shape (B, T); got {tuple(all_latents.shape)} and {tuple(all_timesteps.shape)}."
            )
        return all_latents[:, :-1], all_latents[:, 1:], all_timesteps

    @staticmethod
    def _check_rollout_batch(batch: DataProto, reward_tensor: torch.Tensor) -> None:
        """Require the ``uid``, the full trajectory of a ``diffusion_art`` rollout and a ``(B,)`` reward."""
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("DiffusionART actor batch requires `uid` in non_tensor_batch.")
        for key in ("all_latents", "all_timesteps"):
            if key not in batch.batch.keys():
                raise ValueError(f"DiffusionART actor batch requires `{key}` from the diffusion_art rollout adapter.")
        if reward_tensor.ndim != 1:
            raise ValueError(f"DiffusionART expects a (B,) reward tensor, got {tuple(reward_tensor.shape)}.")

    @classmethod
    def _train_step_index(
        cls, batch: DataProto, algorithm_cfg: Any, actor_cfg: Any, num_steps: int, batch_size: int, step_seed: int
    ) -> torch.Tensor:
        """Indices ``(B, S)`` of the ODE positions to train, drawn from the eligible pool."""
        pool = num_steps - 1 if algorithm_cfg.get("art_exclude_final_step", True) and num_steps > 1 else num_steps
        if algorithm_cfg.get("art_timestep_selection", "configured") == "high_noise":
            # DiffusionART-Flash: two of the first four ODE positions, one pair per rollout for every row and rank.
            if pool < 4:
                raise ValueError(
                    f"art_timestep_selection=high_noise needs 4 eligible ODE positions, the rollout has {pool}."
                )
            positions = cls.high_noise_positions(int(actor_cfg.data_loader_seed), cls._rollout_attempt(batch))
            return torch.tensor(positions, dtype=torch.long).repeat(batch_size, 1)
        # Fresh random subset of ODE positions per rollout batch (paper Algorithm 1); DiffusionNFT reseeds the
        # same helper with the fixed data_loader_seed every step, which would train the same positions each step.
        return DiffusionNFTLoss._select_train_timesteps(
            torch.arange(pool).expand(batch_size, -1),
            timestep_fraction=algorithm_cfg.timestep_fraction,
            seed=step_seed,
        )

    @classmethod
    def _segment_rewards(
        cls, batch: DataProto, reward_tensor: torch.Tensor, config: Any, num_segments: int
    ) -> torch.Tensor:
        """One reward column per token segment, ``(B, num_segments)``.

        A single-segment latent uses the scalar reward. For ``[video | audio]`` latents the reward manager's
        per-function scores (the ``reward/<name>`` extra infos of ``reward.aggregation=weighted_sum``) are
        centred per prompt, scaled as ``algorithm.norm_adv_by_std_in_grpo`` / ``global_std`` ask and combined
        with ``reward.reward_functions.*.routing_weights``, as OmniNFT routes them. The guidance does not change
        under a per-prompt shift or positive scaling of its reward, so only the relative scales of the functions
        routed to one modality matter.
        """
        if num_segments == 1:
            return reward_tensor.detach().float().cpu()[:, None]
        reward_functions = config.reward.reward_functions
        names = sorted(reward_functions)
        # Trainer-side scoring attaches one `reward/<name>` column per function; rewards scored in the agent
        # loop arrive as each row's `reward_extra_info` dict instead.
        columns = dict(batch.non_tensor_batch)
        row_infos = columns.get("reward_extra_info")
        if row_infos is not None and all(isinstance(info, dict) for info in row_infos):
            for name in names:
                if f"reward/{name}" not in columns and all(f"reward/{name}" in info for info in row_infos):
                    columns[f"reward/{name}"] = [info[f"reward/{name}"] for info in row_infos]
        missing = [name for name in names if f"reward/{name}" not in columns]
        if missing:
            raise ValueError(
                f"DiffusionART routes rewards to the video and audio latents and needs the `reward/<name>` scores "
                f"of {missing} in the batch (reward.aggregation=weighted_sum attaches them)."
            )
        scores = torch.as_tensor(
            np.stack([np.asarray(columns[f"reward/{name}"], dtype=np.float32) for name in names], axis=1)
        )
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("DiffusionART needs a finite score from every routed reward function.")
        advantages = OmniNFTLoss._compute_component_advantages(
            scores,
            batch.non_tensor_batch["uid"],
            norm_by_std=config.algorithm.norm_adv_by_std_in_grpo,
            global_std=config.algorithm.global_std,
        )
        return advantages @ cls._routing_matrix(reward_functions)

    @classmethod
    def _segment_guidance(
        cls,
        endpoints: torch.Tensor,
        rewards: torch.Tensor,
        group_index: torch.Tensor,
        num_groups: int,
        *,
        pairwise: bool,
        restore_zero_signal: bool,
        step_seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Per-row guidance ``(B, *latent)`` and restore anchors ``(B,)`` of one token segment, and whether any
        prompt group of it is active."""
        batch_size = endpoints.shape[0]
        labels = rewards
        anchor = torch.zeros(batch_size, dtype=torch.bool)
        decided = torch.ones(batch_size, dtype=torch.bool)
        if pairwise:
            labels = cls.pairwise_labels(labels, group_index, num_groups, torch.Generator().manual_seed(step_seed))
            decided = labels != 0.5
            anchor = ~decided & bool(decided.any())  # paper App. C.3: ties restore toward v_old
        direction, active = cls.guidance(endpoints, labels, group_index, num_groups)
        if restore_zero_signal:
            anchor = ~active[group_index]  # reference restore_zero_signal: constant-reward groups keep v_old
        guidance = direction[group_index] * decided.view(-1, *([1] * (direction.ndim - 1))).float()
        return guidance, anchor, bool(active.any())

    @classmethod
    def prepare_actor_batch(
        cls,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
    ) -> DataProto:
        """Turn ODE rollouts into DiffusionART actor tensors: cached states, schedule and per-prompt guidance.

        Requires the full trajectory from a ``diffusion_art`` rollout adapter (see ``_trajectory``) and the
        ``(B,)`` scalar reward. Writes ``train_latents`` ``(B, S, *latent)``, ``train_timesteps`` /
        ``train_timesteps_next`` ``(B, S)`` (``S`` states per rollout drawn from the first ``T - 1`` ODE
        positions by default, ``algorithm.art_exclude_final_step``, times ``algorithm.timestep_fraction``,
        reseeded per rollout with ``data_loader_seed + global_steps``; or, with
        ``algorithm.art_timestep_selection=high_noise``, one pair of the first four positions per rollout),
        ``art_guidance`` ``(B, *latent)`` shared by all rows of a prompt, the ``art_anchor`` flags (pairwise
        ties, or constant-reward groups with ``algorithm.art_restore_zero_signal``), and ``advantages`` /
        ``returns`` / ``sample_level_rewards`` for logging. With ``video_seq_len`` in the batch, the guidance
        of the video and of the audio tokens comes from their own routed reward (``_segment_rewards``) and
        ``art_anchor`` has one column per modality. The raw trajectory tensors are dropped afterwards
        so the worker batch stays as small as DiffusionNFT's. Finally, with
        ``algorithm.art_split_groups_across_updates`` the rows are reordered so every optimizer update gets
        ``n / updates`` trajectories of every prompt.
        """
        algorithm_cfg = config.algorithm
        actor_cfg = config.actor_rollout_ref.actor
        cls._check_rollout_batch(batch, reward_tensor)
        states, next_states, all_timesteps = cls._trajectory(batch)
        batch_size, num_steps = all_timesteps.shape
        endpoints = next_states[:, -1].float()

        uid = batch.non_tensor_batch["uid"]
        group_index, num_groups = group_index_from_uid(uid)
        pairwise = bool(algorithm_cfg.get("art_pairwise_reward", False))
        restore_zero_signal = not pairwise and bool(algorithm_cfg.get("art_restore_zero_signal", False))
        step_seed = cls._step_seed(batch, int(actor_cfg.data_loader_seed))

        segments = cls._segments(endpoints.shape[1], batch.batch.get("video_seq_len", None))
        rewards = cls._segment_rewards(batch, reward_tensor, config, len(segments))
        guidance = torch.zeros_like(endpoints)
        anchors = []
        any_active = False
        for index, (_, tokens) in enumerate(segments):
            guidance[:, tokens], anchor, active = cls._segment_guidance(
                endpoints[:, tokens],
                rewards[:, index],
                group_index,
                num_groups,
                pairwise=pairwise,
                restore_zero_signal=restore_zero_signal,
                step_seed=step_seed,
            )
            anchors.append(anchor)
            any_active |= active
        if not any_active:
            # The reference skips such rollouts; here the optimizer still steps on zero (or anchor-only) gradients,
            # so AdamW momentum and weight decay still move the adapter.
            logger.warning(
                "DiffusionART: every prompt group in this batch has constant rewards, so no row carries guidance; "
                "the optimizer still steps (momentum / weight decay only, plus any restore anchors)."
            )

        step_index = cls._train_step_index(batch, algorithm_cfg, actor_cfg, num_steps, batch_size, step_seed)
        num_train = step_index.shape[1]
        next_timesteps = torch.cat([all_timesteps[:, 1:], torch.zeros_like(all_timesteps[:, :1])], dim=1)
        latent_index = step_index.view(batch_size, num_train, *([1] * (states.ndim - 2))).expand(
            -1, -1, *states.shape[2:]
        )

        advantages = DiffusionNFTLoss._compute_group_advantages(
            rewards=reward_tensor,
            uid=uid,
            norm_by_std=algorithm_cfg.norm_adv_by_std_in_grpo,
            global_std=algorithm_cfg.global_std,
        )
        batch.batch["train_latents"] = states.gather(1, latent_index)
        batch.batch["train_timesteps"] = all_timesteps.gather(1, step_index)
        batch.batch["train_timesteps_next"] = next_timesteps.gather(1, step_index)
        batch.batch["art_guidance"] = guidance
        if pairwise or restore_zero_signal:
            batch.batch["art_anchor"] = anchors[0] if len(anchors) == 1 else torch.stack(anchors, dim=1)
        batch.batch["latents_clean"] = endpoints
        batch.batch["advantages"] = advantages[:, None].expand(-1, num_train)
        batch.batch["returns"] = batch.batch["advantages"]
        batch.batch["sample_level_rewards"] = reward_tensor[:, None].expand(-1, num_train)
        for key in ("all_latents", "all_log_probs"):
            if key in batch.batch.keys():
                del batch.batch[key]
        if algorithm_cfg.get("art_split_groups_across_updates", True):
            cls._split_groups_across_updates(batch, group_index, config)
        return batch


@register_diffusion_loss("flow_rdm")
class FlowRDMLoss(DiffusionLossFn):
    """FlowRDM: representation distribution matching with trust-region velocity MSE.

    Implemented from arXiv:2612.16508 and https://github.com/vita-epfl/FlowRDM (Apache-2.0).
    Within each prompt group, MAD-normalized zero-mean reward weights define the MMD witness
    between the empirical rollout distribution and its reward-tilted counterpart. Witness
    gradients in feature space are pulled back to clean latents, normalized to unit group RMS,
    and regressed via DiffusionART's trust-region frozen-target velocity objective.
    """

    uses_old_adapter = True
    requires_advantages = False
    requires_old_log_probs = False
    requires_whole_groups = True
    required_model_output_keys = ("forward_prediction", "old_prediction", "t_expanded")
    required_data_keys = ("flowrdm_guidance", "sigma_next")
    optional_data_keys = ("flowrdm_anchor",)

    @staticmethod
    def _require_positive_finite(value: Any, name: str) -> float:
        if (
            value is None
            or isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{name} must be a finite positive float, got {value!r}.")
        return float(value)

    @staticmethod
    def _validate_groups(
        group_index: torch.Tensor,
        group_count: int,
        sample_count: int,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(group_count, bool) or not isinstance(group_count, int) or group_count < 1:
            raise ValueError("group_count must be a positive integer.")
        if group_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("group_index must have integer dtype (int32 or int64).")
        groups = group_index.detach().to(device=device, dtype=torch.long).reshape(-1)
        if groups.numel() != sample_count:
            raise ValueError(f"Expected {sample_count} group indices, got {groups.numel()}.")
        if sample_count > 0 and (bool((groups < 0).any()) or bool((groups >= group_count).any())):
            raise ValueError(f"group_index values must lie in [0, {group_count}).")
        return groups

    @staticmethod
    def _flatten_finite_features(features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 2:
            raise ValueError(f"features must have shape (N, ...), got {tuple(features.shape)}.")
        flat = features.detach().double().flatten(1)
        if not torch.isfinite(flat).all():
            raise ValueError("features must be finite.")
        return flat

    @staticmethod
    @torch.no_grad()
    def centered_weights(
        rewards: torch.Tensor,
        group_index: torch.Tensor,
        group_count: int,
        *,
        scale: str = "mad",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute zero-mean per-group reward weights ``alpha`` and the active-group mask.

        For ``scale="mad"``, ``alpha_k = (r_k - mean_g(r)) / ((K_g - 1) * mad_g)`` where
        ``mad_g = mean_g(|r - mean_g(r)|)``. Groups with fewer than two samples or constant
        rewards receive zero weights and ``active[g] = False``.

        Args:
            rewards: Scalar reward per sample, shape ``(N,)``.
            group_index: Integer prompt group index per sample in ``[0, group_count)``, shape ``(N,)``.
            group_count: Total number of groups ``G``.
            scale: Group scaling mode (``"mad"``, ``"count"``, or ``"none"``).

        Returns:
            Tuple ``(alpha, active)`` with ``alpha`` of shape ``(N,)`` in float64 and ``active``
            of shape ``(group_count,)`` in bool.
        """
        if scale not in ("mad", "count", "none"):
            raise ValueError(f"scale must be one of ('mad', 'count', 'none'), got {scale!r}.")
        r = rewards.detach().double().reshape(-1)
        if not torch.isfinite(r).all():
            raise ValueError("rewards must be finite.")
        groups = FlowRDMLoss._validate_groups(group_index, group_count, r.numel(), r.device)

        counts = torch.bincount(groups, minlength=group_count).double()
        maxima = r.new_full((group_count,), -torch.inf).scatter_reduce_(0, groups, r, reduce="amax")
        minima = r.new_full((group_count,), torch.inf).scatter_reduce_(0, groups, r, reduce="amin")
        active = (counts > 1) & (maxima > minima)

        means = r.new_zeros(group_count).index_add_(0, groups, r) / counts.clamp_min(1.0)
        centered = torch.where(active[groups], r - means[groups], 0.0)
        if scale == "count":
            alpha = centered / counts[groups].clamp_min(1.0)
        elif scale == "mad":
            mad = r.new_zeros(group_count).index_add_(0, groups, centered.abs()) / counts.clamp_min(1.0)
            active = active & (mad > 0.0)
            denom = (counts[groups] - 1.0).clamp_min(1.0) * torch.where(mad[groups] > 0.0, mad[groups], 1.0)
            alpha = centered / denom
        else:
            alpha = centered
        return torch.where(active[groups], alpha, 0.0), active

    @staticmethod
    @torch.no_grad()
    def median_bandwidth(
        features: torch.Tensor,
        group_index: torch.Tensor,
        group_count: int,
        *,
        multiplier: float = 0.5,
        max_pairs: int = 200_000,
    ) -> float:
        """Compute ``multiplier`` times the median within-group pairwise Euclidean distance.

        Upper-triangular pairwise L2 distances are pooled across all groups of size at least 2.

        Args:
            features: Sample representations of shape ``(N, ...)``.
            group_index: Integer prompt group index per sample in ``[0, group_count)``, shape ``(N,)``.
            group_count: Total number of groups ``G``.
            multiplier: Positive finite scale factor applied to the median distance.
            max_pairs: Maximum pooled pairwise distances retained before taking the median.

        Returns:
            Strictly positive finite Gaussian bandwidth ``h``.
        """
        scale = FlowRDMLoss._require_positive_finite(multiplier, "multiplier")
        flat = FlowRDMLoss._flatten_finite_features(features)
        groups = FlowRDMLoss._validate_groups(group_index, group_count, flat.shape[0], flat.device)

        values: list[torch.Tensor] = []
        for group in range(group_count):
            rows = (groups == group).nonzero(as_tuple=True)[0]
            if rows.numel() < 2:
                continue
            x = flat[rows]
            dists = torch.cdist(x, x)
            tri_i, tri_j = torch.triu_indices(rows.numel(), rows.numel(), 1, device=flat.device)
            values.append(dists[tri_i, tri_j])
        if not values:
            raise ValueError("median_bandwidth requires at least one group with two or more samples.")

        pooled = torch.cat(values)
        if pooled.numel() > max_pairs:
            sample_idx = torch.linspace(0, pooled.numel() - 1, max_pairs, device=pooled.device).long()
            pooled = pooled[sample_idx]
        bandwidth = float(pooled.median().item()) * scale
        if not math.isfinite(bandwidth) or bandwidth <= 0.0:
            raise ValueError("degenerate zero or non-positive bandwidth.")
        return bandwidth

    @staticmethod
    @torch.no_grad()
    def witness_gradient(
        features: torch.Tensor,
        weights: torch.Tensor,
        group_index: torch.Tensor,
        group_count: int,
        *,
        kernel: str = "gaussian",
        bandwidth: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-sample MMD witness gradients ``d`` and per-group squared MMD ``mmd2``.

        For ``kernel="linear"``, ``d_i = sum_j alpha_j f_j`` within each group. For
        ``kernel="gaussian"`` with bandwidth ``h``, ``d_i = h^-2 sum_j alpha_j K_ij (f_j - f_i)``
        where ``K_ij = exp(-||f_i - f_j||_2^2 / (2 h^2))``.

        Args:
            features: Sample representations of shape ``(N, ...)``, flattened per sample to ``(N, D)``.
            weights: Centered group weights ``alpha`` of shape ``(N,)``.
            group_index: Integer prompt group index per sample in ``[0, group_count)``, shape ``(N,)``.
            group_count: Total number of groups ``G``.
            kernel: Kernel type, ``"gaussian"`` or ``"linear"``.
            bandwidth: Positive finite bandwidth ``h`` required when ``kernel="gaussian"``.

        Returns:
            Tuple ``(directions, mmd2)`` with ``directions`` of shape ``(N, D)`` in float64 and
            ``mmd2`` of shape ``(group_count,)`` in float64 holding ``alpha_g^T K_g alpha_g``.
        """
        if kernel not in ("gaussian", "linear"):
            raise ValueError(f"kernel must be 'gaussian' or 'linear', got {kernel!r}.")
        h2 = FlowRDMLoss._require_positive_finite(bandwidth, "bandwidth") ** 2 if kernel == "gaussian" else 0.0

        flat = FlowRDMLoss._flatten_finite_features(features)
        alpha = weights.detach().to(device=flat.device, dtype=torch.float64).reshape(-1)
        if alpha.numel() != flat.shape[0]:
            raise ValueError("features and weights must have the same sample count.")
        if not torch.isfinite(alpha).all():
            raise ValueError("weights must be finite.")
        groups = FlowRDMLoss._validate_groups(group_index, group_count, flat.shape[0], flat.device)

        directions = torch.zeros_like(flat)
        mmd2 = flat.new_zeros(group_count)
        for group in range(group_count):
            rows = (groups == group).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            x, w = flat[rows], alpha[rows]
            if not bool((w != 0.0).any()):
                continue
            if kernel == "linear":
                k_mat = x @ x.T
                directions[rows] = (w[:, None] * x).sum(dim=0, keepdim=True).expand_as(x)
            else:
                k_mat = torch.exp(-torch.cdist(x, x).square() / (2.0 * h2))
                slope = (k_mat / h2) * w[None, :]
                directions[rows] = slope @ x - slope.sum(dim=1, keepdim=True) * x
            mmd2[group] = w @ k_mat @ w
        return directions, mmd2

    @staticmethod
    @torch.no_grad()
    def normalize_group_rms(
        directions: torch.Tensor,
        group_index: torch.Tensor,
        group_count: int,
        active: Optional[torch.Tensor] = None,
        *,
        eps: float = 1e-12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale each active group's directions to unit group RMS in float32.

        Groups that are inactive, contain any non-finite entry, or have group RMS ``<= eps``
        are zeroed out and marked ``False`` in ``has_signal``.

        Args:
            directions: Per-sample directions of shape ``(N, ...)``.
            group_index: Integer prompt group index per sample in ``[0, group_count)``, shape ``(N,)``.
            group_count: Total number of groups ``G``.
            active: Optional boolean active-group mask of shape ``(group_count,)``.
            eps: Minimum group RMS required to retain a group's direction.

        Returns:
            Tuple ``(normalized, has_signal)`` with ``normalized`` of shape ``directions.shape``
            in float32 and ``has_signal`` of shape ``(group_count,)`` in bool.
        """
        if directions.ndim < 2:
            raise ValueError(f"directions must have shape (N, ...), got {tuple(directions.shape)}.")
        detached = directions.detach()
        flat = detached.flatten(1).double()
        groups = FlowRDMLoss._validate_groups(group_index, group_count, flat.shape[0], flat.device)

        row_finite = torch.isfinite(flat).all(dim=1)
        nonfinite_per_group = torch.zeros(group_count, dtype=torch.long, device=flat.device).index_add_(
            0, groups, (~row_finite).long()
        )
        group_finite = nonfinite_per_group == 0
        clean_flat = torch.where(row_finite[:, None], flat, 0.0)

        counts = torch.bincount(groups, minlength=group_count).double()
        sample_energy = clean_flat.square().mean(dim=1)
        rms = (clean_flat.new_zeros(group_count).index_add_(0, groups, sample_energy) / counts.clamp_min(1.0)).sqrt()

        has_signal = (counts > 0.0) & group_finite & torch.isfinite(rms) & (rms > float(eps))
        if active is not None:
            active_mask = active.detach().to(device=flat.device, dtype=torch.bool).reshape(-1)
            if active_mask.numel() != group_count:
                raise ValueError(f"active mask must have length {group_count}, got {active_mask.numel()}.")
            has_signal = has_signal & active_mask

        denom = torch.where(has_signal, rms, 1.0)[groups][:, None]
        normalized = torch.where(has_signal[groups][:, None], clean_flat / denom, 0.0)
        return normalized.reshape(detached.shape).float(), has_signal

    @classmethod
    def compute_loss(
        cls,
        *,
        forward_prediction: torch.Tensor,
        old_prediction: torch.Tensor,
        t_expanded: torch.Tensor,
        flowrdm_guidance: torch.Tensor,
        sigma_next: torch.Tensor,
        config: DiffusionActorConfig,
        flowrdm_anchor: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute trust-region-masked frozen-target velocity MSE for FlowRDM.

        Args:
            forward_prediction: Current-policy velocity ``v_theta(x_t, t)``, ``(B, *latent_shape)``.
            old_prediction: Rollout-policy velocity ``v_old(x_t, t)``, ``(B, *latent_shape)``.
            t_expanded: Flow time ``t`` per sample, ``(B, ...)``.
            flowrdm_guidance: Unit-group-RMS pulled-back guidance direction, ``(B, *latent_shape)``.
            sigma_next: Flow time of the next trajectory state, ``(B,)``.
            config: Actor configuration supplying ``diffusion_loss.flowrdm_step_size``,
                ``art_mask_threshold``, and ``art_reference_noise_level``.
            flowrdm_anchor: Optional ``(B,)`` boolean mask of inactive rows restored toward ``v_old``.

        Returns:
            Tuple ``(loss, metrics)`` with scalar differentiable ``loss`` and scalar diagnostic metrics.
        """
        loss_cfg = config.diffusion_loss
        if t_expanded.ndim == 0:
            sigma = t_expanded.expand(forward_prediction.shape[0])
        else:
            sigma = t_expanded.reshape(t_expanded.shape[0], -1)[:, 0]
        terms = DiffusionARTLoss.loss_terms(
            forward_prediction,
            old_prediction,
            flowrdm_guidance,
            sigma,
            sigma_next,
            guidance_gain=loss_cfg.flowrdm_step_size,
            mask_threshold=loss_cfg.art_mask_threshold,
            reference_noise_level=loss_cfg.art_reference_noise_level,
            restore_anchor=flowrdm_anchor,
        )
        loss = terms["per_item_loss"].mean()
        loss_val = loss.detach().item()
        with torch.no_grad():
            metrics: dict[str, Any] = {
                "flowrdm/loss": loss_val,
                "flowrdm/masked_fraction": terms["masked"].float().mean().item(),
                "flowrdm/active_fraction": terms["active"].float().mean().item(),
                "flowrdm/movement_score": terms["movement_score"].mean().item(),
                "actor/policy_loss": loss_val,
                "actor/total_loss": loss_val,
            }
        return loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        """Validate batch inputs and dispatch FlowRDM velocity MSE loss."""
        self.validate_inputs(loss_name="flow_rdm", model_output=model_output, data=data)
        optional = {key: data[key] for key in self.optional_data_keys if key in data.keys()}
        loss, metrics = self.compute_loss(
            forward_prediction=model_output["forward_prediction"],
            old_prediction=model_output["old_prediction"],
            t_expanded=model_output["t_expanded"],
            flowrdm_guidance=data["flowrdm_guidance"],
            sigma_next=data["sigma_next"],
            config=config,
            **optional,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics)

    @staticmethod
    def _cfg_get(cfg: Any, path: str, default: Any = None) -> Any:
        if OmegaConf.is_config(cfg):
            return OmegaConf.select(cfg, path, default=default)
        current = cfg
        for key in path.split("."):
            if current is None:
                return default
            if isinstance(current, Mapping):
                if key not in current:
                    return default
                current = current[key]
            elif hasattr(current, key):
                current = getattr(current, key)
            else:
                return default
        return current

    @classmethod
    def _actor_dp_size(cls, config: Any) -> int:
        n_gpus = int(cls._cfg_get(config, "trainer.n_gpus_per_node", default=1) or 1)
        nnodes = int(cls._cfg_get(config, "trainer.nnodes", default=1) or 1)
        sp_size = int(
            cls._cfg_get(config, "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size", default=1) or 1
        )
        return max((n_gpus * nnodes) // max(sp_size, 1), 1)

    @staticmethod
    def whole_group_window_order(
        group_index: torch.Tensor,
        num_updates: int,
        dp_size: int,
    ) -> torch.Tensor:
        """Return a ``(B,)`` int64 permutation assigning complete prompt groups to each DP-wide update window.

        ``verl-omni`` splits an actor batch into ``dp_size`` contiguous rank chunks and iterates each rank
        through ``num_updates`` contiguous mini-batches. Laying out rows in rank-then-window order ensures
        that, at mini-batch ``w``, concatenating across all ``dp_size`` ranks yields ``P // num_updates``
        complete prompt groups of size ``K`` while preserving within-prompt trajectory order.

        Args:
            group_index: ``(B,)`` integer prompt index per trajectory.
            num_updates: Number of optimizer mini-batch updates per rollout batch.
            dp_size: Number of actor data-parallel ranks.

        Returns:
            ``(B,)`` CPU ``int64`` index permutation tensor.
        """
        if isinstance(num_updates, bool) or not isinstance(num_updates, int) or num_updates < 1:
            raise ValueError(f"num_updates must be an integer >= 1, got {num_updates!r}.")
        if isinstance(dp_size, bool) or not isinstance(dp_size, int) or dp_size < 1:
            raise ValueError(f"dp_size must be an integer >= 1, got {dp_size!r}.")
        if group_index.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"group_index must have integer dtype (int32 or int64), got {group_index.dtype}.")

        groups = group_index.detach().reshape(-1).to(device="cpu", dtype=torch.long)
        if groups.numel() == 0 or bool((groups < 0).any()):
            raise ValueError("Every prompt group must have the same size in a non-empty non-negative group_index.")

        _, inverse, counts = torch.unique(groups, sorted=True, return_inverse=True, return_counts=True)
        num_groups = int(counts.numel())
        group_size = int(counts[0].item())
        if not bool((counts == group_size).all()):
            raise ValueError(f"Every prompt group must have the same size, got sizes {counts.tolist()}.")
        if num_groups % num_updates != 0:
            raise ValueError(f"Prompt group count ({num_groups}) must be divisible by num_updates ({num_updates}).")

        groups_per_window = num_groups // num_updates
        window_rows = groups_per_window * group_size
        if window_rows % dp_size != 0:
            raise ValueError(
                f"Update window size ({groups_per_window} groups x {group_size} trajectories = {window_rows}) "
                f"must be divisible by dp_size ({dp_size})."
            )

        members = torch.argsort(inverse, stable=True).view(num_groups, group_size)
        windows = [members[w * groups_per_window : (w + 1) * groups_per_window].reshape(-1) for w in range(num_updates)]
        rows_per_rank_window = window_rows // dp_size
        return torch.cat(
            [
                window[rank * rows_per_rank_window : (rank + 1) * rows_per_rank_window]
                for rank in range(dp_size)
                for window in windows
            ]
        )

    @staticmethod
    def _extract_flowrdm_trajectory(
        batch: DataProto,
        reward_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if "uid" not in batch.non_tensor_batch:
            raise ValueError("FlowRDM actor batch requires `uid` in non_tensor_batch.")
        for key in ("all_latents", "all_timesteps"):
            if key not in batch.batch.keys():
                raise ValueError(f"FlowRDM actor batch requires `{key}` from the flow_rdm rollout adapter.")

        all_latents = batch.batch["all_latents"]
        all_timesteps = batch.batch["all_timesteps"]
        if all_timesteps.ndim != 2:
            raise ValueError(f"FlowRDM `all_timesteps` must have shape (B, T), got {tuple(all_timesteps.shape)}.")
        batch_size, num_steps = all_timesteps.shape
        if all_latents.ndim < 3 or all_latents.shape[:2] != (batch_size, num_steps + 1):
            raise ValueError(
                "FlowRDM needs the full trajectory: `all_latents` must have shape (B, T + 1, ...) for "
                f"`all_timesteps` of shape (B, T); got {tuple(all_latents.shape)} and {tuple(all_timesteps.shape)}."
            )

        rewards = (
            reward_tensor.squeeze(-1) if reward_tensor.ndim == 2 and reward_tensor.shape[1] == 1 else reward_tensor
        )
        if rewards.ndim != 1 or rewards.shape[0] != batch_size:
            raise ValueError(f"FlowRDM expects a ({batch_size},) reward tensor, got {tuple(reward_tensor.shape)}.")
        rewards_fp32 = rewards.detach().to(device=all_latents.device, dtype=torch.float32)
        if not torch.isfinite(rewards_fp32).all():
            raise ValueError("FlowRDM reward_tensor must be finite.")

        next_timesteps = torch.cat([all_timesteps[:, 1:], torch.zeros_like(all_timesteps[:, :1])], dim=1)
        return all_latents[:, :-1], all_timesteps, next_timesteps, all_latents[:, -1], rewards_fp32

    @classmethod
    def _stamp_flowrdm_meta_info(cls, batch: DataProto, config: Any) -> None:
        prefix = "actor_rollout_ref.actor.diffusion_loss"
        raw_fixed = cls._cfg_get(config, f"{prefix}.flowrdm_fixed_bandwidths", default=None)
        fixed_bandwidths = {str(k): float(v) for k, v in raw_fixed.items()} if raw_fixed is not None else None
        schedule = cls._cfg_get(config, "algorithm.old_policy_decay_schedule", default="copy") or "copy"
        batch.meta_info.update(
            {
                "flowrdm_kernel": str(cls._cfg_get(config, f"{prefix}.flowrdm_kernel", default="gaussian")),
                "flowrdm_bandwidth_multiplier": float(
                    cls._cfg_get(config, f"{prefix}.flowrdm_bandwidth_multiplier", default=0.5)
                ),
                "flowrdm_step_size": float(cls._cfg_get(config, f"{prefix}.flowrdm_step_size", default=1.0)),
                "flowrdm_representation_mode": str(
                    cls._cfg_get(config, f"{prefix}.flowrdm_representation_mode", default="dit_text_latent")
                ),
                "flowrdm_feature_chunk": int(cls._cfg_get(config, f"{prefix}.flowrdm_feature_chunk", default=8)),
                "flowrdm_pull_back_chunk": int(cls._cfg_get(config, f"{prefix}.flowrdm_pull_back_chunk", default=4)),
                "flowrdm_fixed_bandwidths": fixed_bandwidths,
                "old_policy_decay": float(old_policy_decay(0, str(schedule))),
            }
        )

    @classmethod
    def prepare_actor_batch(
        cls,
        batch: DataProto,
        reward_tensor: torch.Tensor,
        config: Any,
    ) -> DataProto:
        """Prepare rollout trajectories, group/reward tensors, DP-aligned ordering, and FlowRDM worker metadata."""
        train_latents, train_timesteps, next_timesteps, latents_clean, rewards = cls._extract_flowrdm_trajectory(
            batch, reward_tensor
        )
        group_index, num_groups = group_index_from_uid(batch.non_tensor_batch["uid"])
        mini_cfg = cls._cfg_get(config, "actor_rollout_ref.actor.ppo_mini_batch_size", default=None)
        mini_prompts = num_groups if mini_cfg is None else int(mini_cfg)
        if mini_prompts <= 0 or num_groups % mini_prompts != 0:
            raise ValueError(
                f"Prompt group count ({num_groups}) must be divisible by actor.ppo_mini_batch_size ({mini_prompts})."
            )
        num_updates = num_groups // mini_prompts
        order = cls.whole_group_window_order(group_index, num_updates, cls._actor_dp_size(config))

        batch.batch["train_latents"] = train_latents
        batch.batch["train_timesteps"] = train_timesteps
        batch.batch["train_timesteps_next"] = next_timesteps
        batch.batch["latents_clean"] = latents_clean
        batch.batch["flowrdm_group_id"] = group_index.to(device=train_latents.device, dtype=torch.long)
        batch.batch["flowrdm_rewards"] = rewards
        for key in ("all_latents", "all_log_probs"):
            if key in batch.batch.keys():
                del batch.batch[key]

        batch.reorder(order)
        cls._stamp_flowrdm_meta_info(batch, config)
        return batch

    @staticmethod
    def _is_unit_int(value: Any) -> bool:
        return not isinstance(value, bool) and isinstance(value, int) and value == 1

    @classmethod
    def _validate_flowrdm_timestep_config(cls, config: Any) -> list[str]:
        problems: list[str] = []
        timestep_fraction = cls._cfg_get(config, "algorithm.timestep_fraction", default=1.0)
        if (
            timestep_fraction is None
            or isinstance(timestep_fraction, bool)
            or not isinstance(timestep_fraction, int | float)
            or not math.isfinite(float(timestep_fraction))
            or float(timestep_fraction) != 1.0
        ):
            problems.append(
                "algorithm.timestep_fraction must be 1.0 (FlowRDM trains every rollout step), "
                f"got {timestep_fraction!r}"
            )
        for key in ("train_timestep_range", "train_timestep_count"):
            if cls._cfg_get(config, f"algorithm.{key}", default=None) is not None:
                problems.append(f"algorithm.{key} must be null (FlowRDM trains every rollout step)")
        return problems

    @classmethod
    def _validate_flowrdm_trainer_and_policy(cls, config: Any) -> list[str]:
        problems: list[str] = []
        use_v1 = bool(cls._cfg_get(config, "trainer.use_v1", default=False))
        if not use_v1:
            problems.append(
                "trainer.use_v1 must be True (FlowRDM runs on the V1 trainer, verl_omni.trainer.main_diffusion_v1)"
            )
        v1_mode = cls._cfg_get(config, "trainer.v1.trainer_mode", default="sync")
        top_mode = cls._cfg_get(config, "trainer.trainer_mode", default=None)
        if v1_mode != "sync" or top_mode not in (None, "sync"):
            bad_mode = v1_mode if v1_mode != "sync" else top_mode
            problems.append(
                f"trainer.v1.trainer_mode must be 'sync' (got {bad_mode!r}; "
                "'colocate_async' and 'separate_async' are not supported)"
            )
        v1_drop = cls._cfg_get(config, "trainer.v1.sampler.drop_incomplete_groups", default=None)
        drop_incomplete = (
            bool(v1_drop)
            if v1_drop is not None
            else bool(cls._cfg_get(config, "trainer.drop_incomplete_groups", default=False))
        )
        if use_v1 and not drop_incomplete:
            problems.append("trainer.v1.sampler.drop_incomplete_groups must be True so groups arrive complete")
        if bool(cls._cfg_get(config, "actor_rollout_ref.actor.shuffle", default=False)):
            problems.append("actor_rollout_ref.actor.shuffle must be False to preserve whole-group window ordering")
        if not cls._is_unit_int(cls._cfg_get(config, "actor_rollout_ref.actor.ppo_epochs", default=1)):
            problems.append("actor_rollout_ref.actor.ppo_epochs must be 1")
        if cls._cfg_get(config, "algorithm.old_policy_decay_schedule", default="copy") != "copy":
            problems.append("algorithm.old_policy_decay_schedule must be copy")
        if cls._cfg_get(config, "algorithm.old_policy_decay", default=None) not in (None, 0, 0.0):
            problems.append("algorithm.old_policy_decay must be null or 0.0")
        if not cls._is_unit_int(cls._cfg_get(config, "algorithm.old_policy_update_interval", default=1)):
            problems.append("algorithm.old_policy_update_interval must be 1")
        if bool(cls._cfg_get(config, "algorithm.paired_preference", default=False)):
            problems.append("algorithm.paired_preference must be False")
        problems += cls._validate_flowrdm_timestep_config(config)
        return problems

    @classmethod
    def _validate_flowrdm_batch_layout(cls, config: Any) -> list[str]:
        problems: list[str] = []
        train_bsz = int(cls._cfg_get(config, "data.train_batch_size", default=0) or 0)
        mini_bsz = int(cls._cfg_get(config, "actor_rollout_ref.actor.ppo_mini_batch_size", default=0) or 0)
        rollout_n = int(cls._cfg_get(config, "actor_rollout_ref.rollout.n", default=1) or 0)
        micro_bsz = cls._cfg_get(config, "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", default=None)
        if train_bsz <= 0 or mini_bsz <= 0 or train_bsz % mini_bsz != 0:
            problems.append(
                f"data.train_batch_size={train_bsz} must be a positive multiple of actor.ppo_mini_batch_size={mini_bsz}"
            )

        n_gpus = int(cls._cfg_get(config, "trainer.n_gpus_per_node", default=1) or 0)
        nnodes = int(cls._cfg_get(config, "trainer.nnodes", default=1) or 0)
        sp_size = int(
            cls._cfg_get(config, "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size", default=1) or 0
        )
        world_size = n_gpus * nnodes
        if world_size <= 0 or sp_size <= 0 or world_size % sp_size != 0:
            problems.append(
                f"world_size ({world_size}) must be positive and divisible by "
                f"ulysses_sequence_parallel_size ({sp_size})"
            )
            return problems

        representation = cls._cfg_get(
            config, "actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode", default="dit_text_latent"
        )
        if representation == "dit_text_latent" and sp_size != 1:
            problems.append(
                "dit_text_latent requires actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1"
            )

        dp_size = world_size // sp_size
        mini_samples = mini_bsz * max(rollout_n, 1)
        if mini_bsz <= 0 or rollout_n <= 0 or mini_samples % dp_size != 0:
            problems.append(f"ppo_mini_batch_size * rollout.n = {mini_samples} must be divisible by dp size {dp_size}")
        elif (
            micro_bsz is None
            or isinstance(micro_bsz, bool)
            or int(micro_bsz) <= 0
            or (mini_samples // dp_size) % int(micro_bsz) != 0
        ):
            per_gpu = mini_samples // dp_size
            problems.append(
                f"per-rank mini-batch size ({per_gpu}) must be divisible by a positive "
                f"actor.ppo_micro_batch_size_per_gpu, got {micro_bsz}"
            )
        if bool(cls._cfg_get(config, "actor_rollout_ref.actor.use_dynamic_bsz", default=False)):
            problems.append("actor_rollout_ref.actor.use_dynamic_bsz must be False")
        return problems

    @classmethod
    def _validate_flowrdm_rollout_config(cls, config: Any) -> list[str]:
        problems: list[str] = []
        rollout_cfg = cls._cfg_get(config, "actor_rollout_ref.rollout", default=None)
        rollout_n = int(cls._cfg_get(rollout_cfg, "n", default=1) or 0)
        if rollout_n < 2:
            problems.append("actor_rollout_ref.rollout.n must be >= 2")
        if bool(cls._cfg_get(rollout_cfg, "calculate_log_probs", default=False)):
            problems.append("actor_rollout_ref.rollout.calculate_log_probs must be False")
        has_algo = cls._cfg_get(rollout_cfg, "algo", default=None) is not None
        for key in ("sde_window_size", "sde_window_range"):
            path = f"algo.{key}" if has_algo else key
            if cls._cfg_get(rollout_cfg, path, default=None) is not None:
                problems.append(
                    f"actor_rollout_ref.rollout.algo.{key} must be null (FlowRDM records every rollout step)"
                )
        noise_path = "algo.noise_level" if has_algo else "noise_level"
        noise_level = cls._cfg_get(rollout_cfg, noise_path, default=None)
        if (
            noise_level is None
            or isinstance(noise_level, bool)
            or not math.isfinite(float(noise_level))
            or float(noise_level) < 0.0
        ):
            problems.append(f"actor_rollout_ref.rollout.algo.noise_level must be >= 0.0, got {noise_level!r}")
        return problems

    @classmethod
    def validate_trainer_config(cls, config: Any) -> None:
        """Fail fast at trainer startup if any FlowRDM runtime, batch-layout, or rollout invariant is violated."""
        DiffusionLossFn.validate_trainer_config(config)
        problems = _old_adapter_config_problems(config, "flow_rdm", "FlowRDM", "FlowRDM has no KL term")
        model_type = cls._cfg_get(config, "actor_rollout_ref.model.model_type", default=None)
        if model_type != "diffusion_nft_model":
            problems.append(
                "actor_rollout_ref.model.model_type must be diffusion_nft_model "
                f"(the engine that recomputes v_old with the old adapter), got {model_type}"
            )
        problems += cls._validate_flowrdm_trainer_and_policy(config)
        problems += cls._validate_flowrdm_batch_layout(config)
        problems += cls._validate_flowrdm_rollout_config(config)
        problems += DiffusionARTLoss._guidance_scale_problems(config)
        if problems:
            raise ValueError("FlowRDM config is not supported: " + "; ".join(problems) + ".")


def _kl_transition_inputs(
    model_output: dict[str, Any], data: TensorDict, target_mean: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    mean, std = model_output["prev_sample_mean"], model_output["std_dev_t"]
    valid = data.get("valid_trajectory", None)
    if valid is None:
        return mean, std

    # A copied trajectory contributes zero KL while keeping the same denominator as the policy loss.
    valid = valid.view(-1, *([1] * (mean.ndim - 1)))
    return torch.where(valid, mean, target_mean), torch.where(valid, std, 1.0)


@register_diffusion_loss("kl")
class KLLoss(DiffusionLossFn):
    """KL divergence between current and reference reverse-SDE means."""

    required_model_output_keys = ("prev_sample_mean", "std_dev_t")
    required_data_keys = ("ref_prev_sample_mean",)

    @classmethod
    def compute_loss(
        cls,
        *,
        prev_sample_mean: torch.Tensor,
        ref_prev_sample_mean: torch.Tensor,
        std_dev_t: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute KL divergence given previous sample mean and reference previous sample mean (for images or videos).

        Args:
            prev_sample_mean: (torch.Tensor) shape is (bs, s, c)
            ref_prev_sample_mean: (torch.Tensor) shape is (bs, s, c)
            std_dev_t: (torch.Tensor) shape is (bs, 1, 1)
        """
        _require_positive_std_dev_t(std_dev_t, "KLLoss")
        kl_loss = ((prev_sample_mean - ref_prev_sample_mean) ** 2).mean(dim=(1, 2), keepdim=True) / (2 * std_dev_t**2)
        metrics = {"actor/kl_loss": kl_loss.mean().detach().item()}
        return kl_loss.mean(), metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        mean, std = _kl_transition_inputs(model_output, data, data["ref_prev_sample_mean"])
        kl_loss, metrics = self.compute_loss(
            prev_sample_mean=mean,
            ref_prev_sample_mean=data["ref_prev_sample_mean"],
            std_dev_t=std,
        )
        return DiffusionLossResult(loss=kl_loss, metrics=metrics)


@register_diffusion_loss("dmd2")
class DMDLoss(DiffusionLossFn):
    """DMD2 student surrogate and batch dispatch for fake-score denoising.

    Inputs share an explicit normalized latent layout ``(B, ...)``. The engine
    supplies detached score predictions and detached fake-stage model inputs;
    this loss also enforces the target/score stop-gradient boundary.
    """

    @classmethod
    def compute_loss(
        cls,
        *,
        generated_x0: torch.Tensor,
        fake_x0: torch.Tensor,
        teacher_x0: torch.Tensor,
        normalization_epsilon: float = 1e-6,
        gradient_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the fp32 distribution-matching surrogate, not paired regression."""
        from verl_omni.trainer.diffusion.distillation.utils import dmd_gradient, dmd_surrogate_loss

        gradient, normalizer, nonfinite = dmd_gradient(fake_x0, teacher_x0, generated_x0, normalization_epsilon)
        loss, active = dmd_surrogate_loss(generated_x0, gradient, gradient_mask)
        return loss, {
            "dmd/loss": loss.detach(),
            "dmd/normalizer": normalizer.mean(),
            "dmd/gradient_norm": gradient.norm(),
            "dmd/nonfinite": nonfinite,
            "dmd/active_elements": active,
        }

    def validate_inputs(self, *, loss_name: str, model_output: dict[str, Any], data: TensorDict) -> None:
        """Validate the stage-specific tensors without requiring PPO inputs."""
        stage = tu.get_non_tensor_data(data, "dmd_stage", default="student")
        if stage == "student":
            required = ("generated_x0", "fake_x0", "teacher_x0")
        elif stage == "fake_score":
            required = ("generated_x0", "noise_pred", "noise")
        else:
            raise ValueError(f"Invalid dmd_stage {stage!r}; expected 'student' or 'fake_score'.")
        missing = [key for key in required if key not in model_output]
        if missing:
            raise KeyError(f"Diffusion loss `{loss_name}` is missing model_output keys: {missing}")

    def __call__(self, *, config: DiffusionActorConfig, model_output: dict[str, Any], data: TensorDict):
        """Dispatch DMD2 loss with an engine-provided mask, falling back to the batch mask."""
        self.validate_inputs(loss_name="dmd2", model_output=model_output, data=data)
        stage = tu.get_non_tensor_data(data, "dmd_stage", default="student")
        gradient_mask = model_output.get("gradient_mask", data.get("gradient_mask"))
        if stage == "student":
            loss, metrics = self.compute_loss(
                generated_x0=model_output["generated_x0"],
                fake_x0=model_output["fake_x0"],
                teacher_x0=model_output["teacher_x0"],
                normalization_epsilon=tu.get_non_tensor_data(data, "dmd_normalization_epsilon", default=1e-6),
                gradient_mask=gradient_mask,
            )
        else:
            from verl_omni.trainer.diffusion.distillation.utils import fake_score_loss

            loss, active = fake_score_loss(
                model_output["noise_pred"],
                model_output["noise"],
                model_output["generated_x0"],
                gradient_mask=gradient_mask,
            )
            metrics = {"fake_score/loss": loss.detach(), "fake_score/active_elements": active}
        return DiffusionLossResult(loss=loss, metrics=metrics, add_loss_metric=True)


@register_diffusion_loss("pdmd")
class PDMDLoss(DiffusionLossFn):
    """Score each modality in its own endpoint space before combining losses."""

    required_model_output_keys = ("prediction", "target", "critic")

    @classmethod
    def compute_loss(
        cls,
        *,
        prediction: tuple[torch.Tensor, torch.Tensor],
        target: tuple[torch.Tensor, torch.Tensor],
        critic: tuple[torch.Tensor, torch.Tensor] | None,
        weights: tuple[float, float],
        eps: float,
        normalizer_floor: float,
        loss_clamp: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the weighted joint loss and separate unweighted modality diagnostics."""
        for field, pair in (("prediction", prediction), ("target", target), ("critic", critic)):
            if field == "critic" and pair is None:
                continue
            if not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(x, torch.Tensor) for x in pair):
                raise ValueError(f"PDMD {field} must be a (video, audio) tuple of two tensors.")
        stage = "fake_score" if critic is None else "student"
        losses = []
        metrics = {}
        for i, name in enumerate(("video", "audio")):
            part, clipped = pdmd_loss(
                prediction[i],
                target[i],
                critic=None if critic is None else critic[i],
                eps=eps,
                normalizer_floor=normalizer_floor,
                loss_clamp=loss_clamp,
            )
            metrics[f"pdmd/{stage}_{name}"] = part.detach()
            metrics[f"pdmd/{stage}_{name}_clipped"] = clipped
            losses.append(weights[i] * part)
        loss = losses[0] + losses[1]
        metrics[f"pdmd/{stage}_loss"] = loss.detach()
        return loss, metrics

    def __call__(
        self, *, config: DiffusionActorConfig, model_output: dict[str, Any], data: TensorDict
    ) -> DiffusionLossResult:
        """A critic endpoint marks a student update. Fake-score regression has no critic target."""
        cfg = config.diffusion_loss
        loss, metrics = self.compute_loss(
            prediction=model_output["prediction"],
            target=model_output["target"],
            critic=model_output["critic"],
            weights=(cfg.video_weight, cfg.audio_weight),
            eps=cfg.pdmd_projection_eps,
            normalizer_floor=cfg.adaptive_weight_min,
            loss_clamp=cfg.pdmd_loss_clamp,
        )
        return DiffusionLossResult(loss=loss, metrics=metrics, add_loss_metric=model_output["critic"] is not None)


@register_diffusion_loss("tdm")
class TDMLoss(DiffusionLossFn):
    """Trajectory Distribution Matching student and fake-score losses."""

    @staticmethod
    def _stage_required_keys(stage: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if stage == "student":
            return ("student_x0", "teacher_x0", "fake_x0"), ("tdm_sigma",)
        if stage == "fake_score":
            return ("fake_x0", "target_x0"), ()
        raise ValueError(f"Invalid tdm_stage {stage!r}; expected 'student' or 'fake_score'.")

    def validate_inputs(self, *, loss_name: str, model_output: dict[str, Any], data: TensorDict) -> None:
        """Validate the stage-specific TDM tensors without requiring PPO inputs."""
        stage = tu.get_non_tensor_data(data, "tdm_stage", default="student")
        model_keys, data_keys = self._stage_required_keys(stage)
        missing_model_output = [key for key in model_keys if key not in model_output]
        missing_data = [key for key in data_keys if tu.get_non_tensor_data(data, key, default=None) is None]
        if not missing_model_output and not missing_data:
            return
        details = [f"Diffusion loss `{loss_name}` is missing required inputs."]
        if missing_model_output:
            details.append(f"Missing model_output keys: {missing_model_output}.")
            details.append(f"Available model_output keys: {_format_available_keys(model_output)}.")
        if missing_data:
            details.append(f"Missing data keys: {missing_data}.")
            details.append(f"Available data keys: {_format_available_keys(data)}.")
        raise KeyError(" ".join(details))

    @classmethod
    def compute_loss(
        cls,
        *,
        stage: str,
        student_x0: Optional[torch.Tensor] = None,
        teacher_x0: Optional[torch.Tensor] = None,
        fake_x0: Optional[torch.Tensor] = None,
        target_x0: Optional[torch.Tensor] = None,
        sigma: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        huber_c: Optional[float] = None,
        score_weight: float | torch.Tensor = 1.0,
        normalization_epsilon: float = 1e-6,
        gradient_mask: Optional[torch.Tensor] = None,
        normalize_weight: bool = True,
        objective_variant: str = "norm_huber",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the stage-specific TDM loss from explicit tensors."""
        if stage == "student":
            if student_x0 is None or teacher_x0 is None or fake_x0 is None or sigma is None:
                raise ValueError("student stage requires student_x0, teacher_x0, fake_x0 and sigma.")
            if objective_variant == "demo":
                weight = score_weight
                if isinstance(weight, torch.Tensor):
                    weight = weight.float()
                    if weight.ndim == 1:
                        weight = weight.reshape(-1, *([1] * (student_x0.ndim - 1)))
                target = ((teacher_x0 - fake_x0) * weight).detach()
                gap = (student_x0.detach() - teacher_x0).abs().flatten(1).mean(dim=1).clamp_min(1e-6)
                delta = student_x0 - (student_x0.detach() + target)
                demo_c = 1e-3 if huber_c is None else float(huber_c)
                elementwise = torch.sqrt(delta.square() + demo_c**2) - demo_c
                loss = (elementwise.flatten(1).mean(dim=1) / gap).mean()
                return loss, {
                    "tdm/loss": loss.detach(),
                    "tdm/displacement": delta.norm(),
                    "tdm/gap": gap.mean(),
                }
            if objective_variant != "norm_huber":
                raise ValueError(f"Unknown TDM objective variant {objective_variant!r}.")
            if huber_c is None:
                huber_c = float(effective_huber_c(student_x0[0].numel()))
            revised_x0 = flow_revised_x0(
                student_x0=student_x0,
                teacher_x0=teacher_x0,
                fake_x0=fake_x0,
                sigma=sigma,
                score_weight=score_weight,
                normalization_epsilon=normalization_epsilon,
            )
            loss, active = tdm_surrogate_loss(
                student_x0=student_x0,
                revised_x0=revised_x0,
                huber_c=huber_c,
                mask=gradient_mask,
            )
            return loss, {
                "tdm/loss": loss.detach(),
                "tdm/active_elements": active,
                "tdm/displacement": (student_x0.detach() - revised_x0).norm(),
            }
        if stage == "fake_score":
            if fake_x0 is None or target_x0 is None:
                raise ValueError("fake_score stage requires fake_x0 and target_x0.")
            loss, active = tdm_fake_score_loss(
                prediction=fake_x0,
                target=target_x0,
                weight=weight,
                mask=gradient_mask,
                normalize_weight=normalize_weight,
            )
            return loss, {
                "tdm/fake_score_loss": loss.detach(),
                "tdm/fake_score_active_elements": active,
            }
        raise ValueError(f"Invalid tdm_stage {stage!r}; expected 'student' or 'fake_score'.")

    def __call__(self, *, config: DiffusionActorConfig, model_output: dict[str, Any], data: TensorDict):
        """Dispatch the stage-specific TDM loss from the worker batch."""
        stage = tu.get_non_tensor_data(data, "tdm_stage", default="student")
        self.validate_inputs(loss_name="tdm", model_output=model_output, data=data)
        mask = model_output.get("gradient_mask", data.get("gradient_mask"))
        if stage == "student":
            loss, metrics = self.compute_loss(
                stage=stage,
                student_x0=model_output["student_x0"],
                teacher_x0=model_output["teacher_x0"],
                fake_x0=model_output["fake_x0"],
                sigma=tu.get_non_tensor_data(data, "tdm_sigma", default=None),
                huber_c=tu.get_non_tensor_data(data, "tdm_huber_c", default=None),
                score_weight=tu.get_non_tensor_data(data, "tdm_score_weight", default=1.0),
                normalization_epsilon=float(tu.get_non_tensor_data(data, "tdm_normalization_epsilon", default=1e-6)),
                gradient_mask=mask,
                objective_variant=tu.get_non_tensor_data(data, "tdm_objective_variant", default="norm_huber"),
            )
        else:
            loss, metrics = self.compute_loss(
                stage=stage,
                fake_x0=model_output["fake_x0"],
                target_x0=model_output["target_x0"],
                weight=tu.get_non_tensor_data(data, "tdm_weight", default=None),
                gradient_mask=mask,
                normalize_weight=bool(tu.get_non_tensor_data(data, "tdm_normalize_weight", default=True)),
            )
        return DiffusionLossResult(loss=loss, metrics=metrics, add_loss_metric=stage == "student")


@register_diffusion_loss("distill_kl")
class DistillKLLoss(DiffusionLossFn):
    """KL divergence between student and teacher reverse-SDE means (online policy distillation)."""

    required_model_output_keys = ("prev_sample_mean", "std_dev_t")
    required_data_keys = ("teacher_prev_sample_mean",)

    @classmethod
    def compute_loss(
        cls,
        *,
        prev_sample_mean: torch.Tensor,
        teacher_prev_sample_mean: torch.Tensor,
        std_dev_t: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute KL divergence given student and teacher previous sample means.

        Deterministic (ODE) steps have ``std_dev_t == 0``; there the loss is the
        unit-variance surrogate ``0.5 * ||mu - mu_teacher||^2``. Elsewhere the
        variance is floored at ``1e-8``.

        Args:
            prev_sample_mean: (torch.Tensor) shape is (bs, s, c)
            teacher_prev_sample_mean: (torch.Tensor) shape is (bs, s, c)
            std_dev_t: (torch.Tensor) shape is (bs, 1, 1)
        """
        variance = torch.where(std_dev_t > 0, std_dev_t**2, torch.ones_like(std_dev_t)).clamp(min=1e-8)
        kl_loss = ((prev_sample_mean - teacher_prev_sample_mean) ** 2).mean(dim=(1, 2), keepdim=True) / (2 * variance)
        metrics = {"actor/distill_kl_loss": kl_loss.mean().detach().item()}
        return kl_loss.mean(), metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        mean, std = _kl_transition_inputs(model_output, data, data["teacher_prev_sample_mean"])
        distill_loss, metrics = self.compute_loss(
            prev_sample_mean=mean,
            teacher_prev_sample_mean=data["teacher_prev_sample_mean"],
            std_dev_t=std,
        )
        return DiffusionLossResult(loss=distill_loss, metrics=metrics)


@register_diffusion_loss("distill_fm_mse")
class DistillFlowMatchingMSELoss(DiffusionLossFn):
    """MSE between student and teacher flow/noise predictions, recovered from the means of noise-free steps."""

    required_model_output_keys = ("prev_sample_mean", "sqrt_dt")
    required_data_keys = ("teacher_prev_sample_mean",)

    @classmethod
    def compute_loss(
        cls,
        *,
        noise_pred: torch.Tensor,
        teacher_noise_pred: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute the elementwise MSE between student and teacher predictions.

        Args:
            noise_pred: (torch.Tensor) shape is (bs, ...), e.g. (bs, s, c) or (bs, c, h, w)
            teacher_noise_pred: (torch.Tensor) same shape as ``noise_pred``
        """
        mse_loss = ((noise_pred - teacher_noise_pred) ** 2).mean()
        metrics = {"actor/distill_fm_mse_loss": mse_loss.detach().item()}
        return mse_loss, metrics

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        mean, teacher_mean = model_output["prev_sample_mean"], data["teacher_prev_sample_mean"].detach()
        row_shape = (-1, *([1] * (mean.ndim - 1)))
        valid = data.get("valid_trajectory", None)
        if valid is not None:
            mean = torch.where(valid.view(row_shape), mean, teacher_mean)
        # A noise-free step has mean ``sample - dt * velocity``, so the gap of the means over dt is the velocity gap.
        dt = model_output["sqrt_dt"].view(row_shape) ** 2
        distill_loss, metrics = self.compute_loss(noise_pred=mean / dt, teacher_noise_pred=teacher_mean / dt)
        return DiffusionLossResult(loss=distill_loss, metrics=metrics)


@register_diffusion_loss("dual_grpo")
class DualGRPOLoss(DiffusionLossFn):
    """Dispatch DualGRPO by forward type: token PPO for AR, FlowGRPO for DiT.

    The AR branch calls verl's registered vanilla policy loss, including its
    dual-clip cap (``clip_ratio_c``). The DiT branch reuses :class:`FlowGRPOLoss`
    and ``diffusion_loss.clip_ratio``.
    """

    required_model_output_keys = ("log_probs",)
    required_data_keys = ("old_log_probs", "advantages")

    @classmethod
    def compute_loss(cls, **kwargs: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        """Not used. DualGRPO selects FlowGRPO or token PPO inside ``__call__``."""
        raise NotImplementedError("DualGRPOLoss dispatches in __call__ from model_output, not compute_loss.")

    def __call__(
        self,
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        # Return whether this forward is the text-encoder AR stage.
        # DiT forwards include ``prev_sample_mean`` and a rank-1 per-step ``log_probs``.
        # AR forwards return token log-probs aligned with ``responses`` of shape
        # ``(batch, response_length)`` and do not include ``prev_sample_mean``.
        if model_output.get("prev_sample_mean", None) is not None:
            is_ar_token = False
        else:
            log_probs = model_output["log_probs"]
            if log_probs.is_nested or log_probs.ndim == 2:
                is_ar_token = True
            else:
                raise ValueError(
                    "dual_grpo could not tell an AR token forward from a DiT step forward. "
                    "DiT outputs include prev_sample_mean; AR outputs are rank-2 token log-probs "
                    f"matching responses of shape (batch, response_length). Got log_probs shape "
                    f"{tuple(log_probs.shape)} and model_output keys {sorted(model_output)}."
                )

        # Call the appropriate loss function based on the forward type.
        if is_ar_token:
            return self._ar_token_ppo(config=config, model_output=model_output, data=data)
        else:
            return get_diffusion_loss_fn("flow_grpo")(config=config, model_output=model_output, data=data)

    @staticmethod
    def _ar_token_ppo(
        *,
        config: DiffusionActorConfig,
        model_output: dict[str, Any],
        data: TensorDict,
    ) -> DiffusionLossResult:
        if "response_mask" not in data:
            raise KeyError(
                "dual_grpo AR token PPO requires data['response_mask'] aligned with token log-probs. "
                f"Available data keys: {_format_available_keys(data)}."
            )

        # Mirror verl.workers.utils.losses.ppo_loss: vanilla agg_loss reads
        # config.global_batch_info. Without this fill, token-mean falls back to the
        # local micro-batch mask sum, so the AR gradient scales with the number of
        # micro-batches / local tokens. The DiT path cannot cover this — only
        # DiffusersFSDPEngine sets gradient_accumulation_steps.
        config.global_batch_info["dp_size"] = tu.get_non_tensor_data(data, "dp_size", default=1)
        config.global_batch_info["batch_num_tokens"] = tu.get_non_tensor_data(data, "batch_num_tokens", default=None)
        config.global_batch_info["global_batch_size"] = tu.get_non_tensor_data(data, "global_batch_size", default=None)
        config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

        policy_loss_fn = get_policy_loss_fn("vanilla")
        pg_loss, pg_metrics = policy_loss_fn(
            old_log_prob=data["old_log_probs"],
            log_prob=model_output["log_probs"],
            advantages=data["advantages"],
            response_mask=data["response_mask"].to(dtype=torch.bool),
            loss_agg_mode=config.loss_agg_mode,
            config=config,
            rollout_is_weights=data.get("rollout_is_weights", None),
        )
        return DiffusionLossResult(loss=pg_loss, metrics=pg_metrics)
