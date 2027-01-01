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
"""Shared helpers for diffusion Ray trainers."""

import math
from typing import Optional

import numpy as np
import torch
from verl import DataProto
from verl.trainer.distillation import is_distillation_enabled

from verl_omni.trainer.config.algorithm import OLD_POLICY_DECAY_SCHEDULES
from verl_omni.utils.reward_score.reward_utils import (
    is_scalar_reward_number,
    reduce_ar_trace_values,
    reward_extra_default_value,
    to_reward_extra_column,
)

# ``rollout_media`` artifact field names, spelled literally to keep this core
# trainer module free of the pipeline package's import graph.
MEDIA_ARTIFACT_FIELD_PREFIX = "media_artifact__"
MEDIA_ARTIFACT_METADATA_FIELDS = frozenset(
    {"media_artifact_specs", "primary_artifact", "preview_artifact", "media_artifact_context"}
)


def skip_old_log_prob(config) -> bool:
    """Whether the policy-gradient update reads none of the recomputed old log-probs, so the stage can be skipped."""
    from verl_omni.trainer.diffusion.diffusion_algos import ESTIMATOR_FIELDS_REGISTRY, get_diffusion_loss_fn
    from verl_omni.trainer.diffusion.rollout_correction import rollout_correction_enabled

    if config.algorithm.get("trainer_type", "policy_gradient") not in {
        "policy_gradient",
        "composite_policy_gradient",
    }:
        return False
    loss_fn = get_diffusion_loss_fn(config.actor_rollout_ref.actor.diffusion_loss.get("loss_mode", "flow_grpo"))
    fields = {*loss_fn.required_data_keys, *ESTIMATOR_FIELDS_REGISTRY.get(config.algorithm.get("adv_estimator"), ())}
    reads_log_probs = "log_probs" in loss_fn.required_model_output_keys or bool(
        {"old_log_probs", "old_prev_sample_mean"} & fields
    )
    return not reads_log_probs and not rollout_correction_enabled(config.algorithm.get("rollout_correction", None))


def group_index_from_uid(uid: np.ndarray) -> tuple[torch.Tensor, int]:
    """Number prompts ``0, 1, ...`` in order of first appearance of their ``uid``.

    Returns:
        ``(group_index, num_groups)`` with ``group_index`` an int64 tensor of shape ``(B,)``.
    """
    _, first, inverse = np.unique(np.asarray(uid), return_index=True, return_inverse=True)
    rank = np.empty_like(first)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    group_index = torch.from_numpy(rank[inverse.reshape(-1)].astype(np.int64))
    return group_index, int(first.size)


def extract_reward(batch: DataProto) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Read the score tensor and the per-example fields declared by the reward worker."""
    keys = batch.meta_info.get("reward_extra_keys", [])
    return batch.batch["rm_scores"], {key: batch.non_tensor_batch[key] for key in keys}


def extend_aligned_reward_extra_infos(
    reward_extra_infos_dict: dict[str, list],
    reward_extra_info: dict,
    *,
    num_rows: int,
) -> None:
    prior_rows = max(0, len(reward_extra_infos_dict.get("reward", [])) - num_rows)
    present: set[str] = set()
    for key, values in reward_extra_info.items():
        column = values.tolist() if isinstance(values, np.ndarray) else values
        if not isinstance(column, list):
            column = [column]
        default_val = reward_extra_default_value(key)
        if default_val is not None:
            column = [default_val if value is None else value for value in column]
        if key not in reward_extra_infos_dict:
            reward_extra_infos_dict[key] = [default_val] * prior_rows
        reward_extra_infos_dict[key].extend(column)
        present.add(key)
    for key in reward_extra_infos_dict:
        if key == "reward" or key in present:
            continue
        default_val = reward_extra_default_value(key)
        reward_extra_infos_dict[key].extend([default_val] * num_rows)


def _resolve_ar_primary_scores(batch_reward: DataProto, *, detach_from_diffusion: bool) -> tuple[str, np.ndarray]:
    reward_key = "reward/ar" if detach_from_diffusion else "reward/combined"
    if not detach_from_diffusion and reward_key not in batch_reward.non_tensor_batch:
        raise AssertionError("AR reward needs reward/ar, or reward/combined when no separate AR term is configured")
    if reward_key not in batch_reward.non_tensor_batch:
        return reward_key, np.full(len(batch_reward), None, dtype=object)
    scores = (
        batch_reward.non_tensor_batch.pop(reward_key)
        if detach_from_diffusion
        else batch_reward.non_tensor_batch[reward_key]
    )
    return reward_key, scores


def _reduce_ar_primary_scores(
    reward_scores: np.ndarray,
    *,
    num_traces: int,
    avg_size: int,
) -> list[float | None]:
    flat = reward_scores.tolist()
    trace_means: list[float | None] = []
    for trace_idx in range(num_traces):
        chunk = flat[trace_idx * avg_size : (trace_idx + 1) * avg_size]
        observed: list[float] = []
        for value in chunk:
            if value is None:
                continue
            if not is_scalar_reward_number(value):
                raise TypeError(f"AR reward value must be numeric or None, got {value!r}.")
            observed.append(float(value))
        trace_means.append(float(sum(observed) / len(observed)) if observed else None)
    return trace_means


def _reduce_ar_extra_column(
    values: np.ndarray,
    *,
    key: str,
    num_traces: int,
    avg_size: int,
) -> np.ndarray:
    expected = num_traces * avg_size
    if values.ndim == 1 and values.shape[0] == expected:
        flat_values = values.tolist()
    elif values.ndim > 1 and values.shape[0] == expected and values.size == expected:
        flat_values = values.reshape(-1).tolist()
    else:
        return values[::avg_size]
    trace_values = [
        reduce_ar_trace_values(flat_values[trace_idx * avg_size : (trace_idx + 1) * avg_size], key=key)
        for trace_idx in range(num_traces)
    ]
    return to_reward_extra_column(trace_values)


def extract_ar_reward_tensor(batch_reward: DataProto, ar_batch: DataProto, avg_size: int) -> None:
    if "rm_scores" in ar_batch.batch.keys():
        return
    detach_from_diffusion = (
        "reward/ar" in batch_reward.non_tensor_batch or "reward/ar/applicable" in batch_reward.non_tensor_batch
    )
    reward_key, reward_scores = _resolve_ar_primary_scores(batch_reward, detach_from_diffusion=detach_from_diffusion)

    num_rewards = ar_batch.batch["responses"].shape[0]
    if reward_scores.ndim != 1 or num_rewards * avg_size != reward_scores.shape[0]:
        raise AssertionError(
            f"reward_scores shape: {reward_scores.shape}, num_rewards: {num_rewards}, avg_size: {avg_size}"
        )

    trace_means = _reduce_ar_primary_scores(reward_scores, num_traces=num_rewards, avg_size=avg_size)
    ar_batch.batch["rm_scores"] = torch.tensor(
        [[0.0 if value is None else value] for value in trace_means], dtype=torch.float32
    )
    ar_batch.non_tensor_batch[reward_key] = to_reward_extra_column(trace_means)

    reward_extra_keys = list(batch_reward.meta_info.get("reward_extra_keys") or [])
    if detach_from_diffusion and reward_key in reward_extra_keys:
        reward_extra_keys.remove(reward_key)
        batch_reward.meta_info["reward_extra_keys"] = reward_extra_keys

    ar_reward_extra_keys = [reward_key]
    sub_prefix = f"{reward_key}/" if detach_from_diffusion else "reward/"
    for key in list(reward_extra_keys):
        if key == reward_key or not key.startswith(sub_prefix):
            continue
        sub_scores = (
            batch_reward.non_tensor_batch.pop(key) if detach_from_diffusion else batch_reward.non_tensor_batch[key]
        )
        if detach_from_diffusion:
            reward_extra_keys.remove(key)
            batch_reward.meta_info["reward_extra_keys"] = reward_extra_keys
        ar_batch.non_tensor_batch[key] = _reduce_ar_extra_column(
            sub_scores,
            key=key,
            num_traces=num_rewards,
            avg_size=avg_size,
        )
        ar_reward_extra_keys.append(key)
    ar_batch.meta_info["reward_extra_keys"] = ar_reward_extra_keys


def _to_diffusion_worker_tensordict(batch: DataProto):
    """Project a driver batch for actor/ref workers without copying tensor storage.

    Named media artifacts and their per-sample declarations are reward/dump-only
    consumers' data; compute workers never read them, so shipping them would slice and
    serialize decoded previews and per-sample non-tensor stacks on every worker hop.
    """
    worker_batch = batch.to_tensordict()
    worker_batch.pop("responses", None)
    for key in [
        key
        for key in worker_batch.keys()
        if key.startswith(MEDIA_ARTIFACT_FIELD_PREFIX) or key in MEDIA_ARTIFACT_METADATA_FIELDS
    ]:
        worker_batch.pop(key)
    return worker_batch


def old_policy_decay(step: int, schedule: str) -> float:
    """Return the LoRA EMA decay for a named forward-process policy schedule.

    The decay is used as ``old <- decay * old + (1 - decay) * current`` when refreshing
    the rollout adapter. The schedules mirror the reference DiffusionNFT ``return_decay``
    helper: ``copy`` hard-copies the current adapter, ``linear_to_0_5`` ramps from 0 to
    0.5 (``linear_to_0_3``, the DGPO reference EMA, stops at 0.3), and
    ``delayed_linear_to_0_999`` waits 75 steps before ramping to 0.999.
    CRD's ``linear_from_0_25_to_0_5`` starts at 0.25 and ramps by 0.001 per step.
    """
    if schedule in OLD_POLICY_DECAY_SCHEDULES:
        warmup_steps, initial_decay, ramp_rate, max_decay = OLD_POLICY_DECAY_SCHEDULES[schedule]
    else:
        raise ValueError(f"Unsupported old_policy_decay_schedule: {schedule}")
    return 0.0 if step < warmup_steps else min(initial_decay + (step - warmup_steps) * ramp_rate, max_decay)


def track_nonfinite_grad_streak(streak: int, grad_norm: Optional[float]) -> int:
    """Update the consecutive-non-finite-gradient streak, for visibility only (see #388 item A3)."""
    if grad_norm is None or math.isfinite(grad_norm):
        return 0
    return streak + 1


def _rollout_correction_requested(config) -> bool:
    from verl_omni.trainer.diffusion.rollout_correction import rollout_correction_enabled

    for owner in (config.algorithm, config.actor_rollout_ref.actor):
        correction = owner.get("rollout_correction")
        if correction and (correction.get("bypass_mode", False) or rollout_correction_enabled(correction)):
            return True
    return False


def reuse_proximal_anchor(config) -> bool:
    """Whether each step's first mini-batch takes its old log-probs from its own training forward (V1 trainers).

    Raises:
        ValueError: If the flag is on and the run misses one of its requirements.
    """
    from verl_omni.trainer.diffusion.diffusion_algos import ESTIMATOR_FIELDS_REGISTRY

    if not config.trainer.get("reuse_proximal_anchor", False):
        return False
    actor = config.actor_rollout_ref.actor
    fields = ESTIMATOR_FIELDS_REGISTRY.get(config.algorithm.adv_estimator, ())
    requirements = {
        "the V1 trainer (verl_omni.trainer.main_diffusion_v1)": config.trainer.get("use_v1", False),
        "algorithm.trainer_type=policy_gradient": config.algorithm.trainer_type == "policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_model": (
            config.actor_rollout_ref.model.model_type == "diffusion_model"
        ),
        "an FSDP actor": actor.strategy in {"fsdp", "fsdp2"},
        "actor.ppo_epochs=1": actor.ppo_epochs == 1,
        "actor.shuffle=false": not actor.shuffle,
        "algorithm and actor rollout_correction without bypass_mode, rollout_is or rollout_rs": (
            not _rollout_correction_requested(config)
        ),
        "a loss that reads the old log-probs": not skip_old_log_prob(config),
        "an algorithm.adv_estimator that reads neither old_log_probs nor old_prev_sample_mean": (
            "old_log_probs" not in fields and "old_prev_sample_mean" not in fields
        ),
    }
    if missing := [name for name, met in requirements.items() if not met]:
        raise ValueError(f"trainer.reuse_proximal_anchor=true requires {', '.join(missing)}.")
    return True


def _validate_trajectory_distillation(config, enabled: bool, method: str) -> None:
    """Check that student replay covers a deterministic trajectory and has a local teacher."""
    if enabled:
        raise ValueError(
            f"{method.upper()} uses the frozen base checkpoint as its teacher; set distillation.enabled=false."
        )
    rollout = config.actor_rollout_ref.rollout
    num_steps = rollout.pipeline.get("num_inference_steps")
    size = rollout.algo.get("sde_window_size")
    window = rollout.algo.get("sde_window_range")
    if num_steps is None or size is None or window is None:
        raise ValueError(
            f"{method.upper()} captures every boundary state only with "
            "actor_rollout_ref.rollout.pipeline.num_inference_steps, "
            "rollout.algo.sde_window_size=num_inference_steps, and "
            "rollout.algo.sde_window_range=[0, num_inference_steps]."
        )
    if int(size) != int(num_steps) or tuple(int(step) for step in window) != (0, int(num_steps)):
        raise ValueError(
            f"{method.upper()} requires actor_rollout_ref.rollout.algo.sde_window_size={num_steps} and "
            f"sde_window_range=[0, {num_steps}]; got size={size} and range={window}."
        )
    noise_level = rollout.algo.get("noise_level")
    guidance = rollout.pipeline.get("guidance_scale")
    model_steps = config.actor_rollout_ref.model.pipeline.get("num_inference_steps")
    if model_steps is None or int(model_steps) != int(num_steps):
        raise ValueError(
            f"{method.upper()} matches the actor scheduler to the rollout trajectory; set "
            f"actor_rollout_ref.model.pipeline.num_inference_steps={num_steps} to match the rollout, "
            f"got {model_steps}."
        )
    model_resolution = (
        config.actor_rollout_ref.model.pipeline.get("height"),
        config.actor_rollout_ref.model.pipeline.get("width"),
    )
    rollout_resolution = (rollout.pipeline.get("height"), rollout.pipeline.get("width"))
    if None in model_resolution or None in rollout_resolution or model_resolution != rollout_resolution:
        raise ValueError(
            f"{method.upper()} needs matching schedules. With dynamic shifting the sigma grid "
            "depends on resolution, so set actor_rollout_ref.model.pipeline.height/width equal to the rollout, "
            f"got model={tuple(model_resolution)} and rollout={tuple(rollout_resolution)}."
        )
    actor = config.actor_rollout_ref.actor
    if int(actor.ppo_epochs) != 1:
        raise ValueError(
            f"{method.upper()} requires actor_rollout_ref.actor.ppo_epochs=1 so each step performs one actor update."
        )
    train_batch_size = int(config.data.train_batch_size)
    mini_batch_size = int(actor.ppo_mini_batch_size)
    if train_batch_size != mini_batch_size:
        raise ValueError(
            f"{method.upper()} performs one optimizer update per step; set data.train_batch_size equal to "
            f"actor_rollout_ref.actor.ppo_mini_batch_size ({mini_batch_size}), got {train_batch_size}."
        )
    model = config.actor_rollout_ref.model
    if model.get("algorithm") != method:
        raise ValueError(f"{method.upper()} requires actor_rollout_ref.model.algorithm={method}.")
    adapters = set(model.get("policy_state_adapters", ()))
    required_adapters = {"fake"}
    if method == "tdm" and config.tdm.get("ema_decay") is not None:
        required_adapters.add("ema")
    if not required_adapters <= adapters:
        raise ValueError(
            f"{method.upper()} requires actor_rollout_ref.model.policy_state_adapters to include "
            f"{sorted(required_adapters)}, got {sorted(adapters)}."
        )
    if bool(config.trainer.v1.get("worker_side_trajectory", False)):
        raise ValueError(f"{method.upper()} requires trainer.v1.worker_side_trajectory=false.")
    if noise_level is None or float(noise_level) != 0.0:
        raise ValueError(
            f"{method.upper()} requires a deterministic student rollout: set rollout.algo.noise_level=0.0."
        )
    if guidance is not None and float(guidance) > 1.0:
        raise ValueError(
            f"{method.upper()} requires an unguided student rollout: set rollout.pipeline.guidance_scale<=1.0."
        )


def _validate_local_distillation(config, enabled: bool, trainer_type: str, loss_mode: str) -> None:
    if trainer_type != "distillation":
        raise ValueError(f"loss_mode={loss_mode} requires algorithm.trainer_type=distillation.")
    actor = config.actor_rollout_ref.actor
    method = config.algorithm.get("distillation_method", "tdm")
    if method not in {"tdm", "pdmd"} or loss_mode != method:
        raise ValueError(f"algorithm.trainer_type=distillation requires loss_mode={method}, got {loss_mode!r}.")
    _validate_trajectory_distillation(config, enabled, method)
    if method == "pdmd":
        if _rollout_correction_requested(config):
            raise ValueError(
                "PDMD does not consume rollout_correction weights. Set bypass_mode=false, rollout_is=null and "
                "rollout_rs=null under algorithm.rollout_correction and actor_rollout_ref.actor.rollout_correction."
            )
        if actor.use_kl_loss or actor.use_distill_loss:
            raise ValueError("PDMD requires use_kl_loss=false and use_distill_loss=false.")
        if actor.strategy != "fsdp2" or config.actor_rollout_ref.model.lora_rank <= 0:
            raise ValueError("PDMD requires LoRA with strategy=fsdp2.")
        if actor.ppo_micro_batch_size_per_gpu != 1:
            raise ValueError("PDMD requires ppo_micro_batch_size_per_gpu=1.")
        rollout = config.actor_rollout_ref.rollout
        if (rollout.pipeline.get("true_cfg_scale") or 1) > 1:
            raise ValueError("PDMD requires true_cfg_scale<=1.0.")


def validate_distillation_config(config) -> None:
    """Cross-check the distillation switch against the losses that consume teacher outputs."""
    actor = config.actor_rollout_ref.actor
    trainer_type = config.algorithm.get("trainer_type", "policy_gradient")
    loss_mode = actor.diffusion_loss.get("loss_mode", "flow_grpo")
    enabled = is_distillation_enabled(config.get("distillation"))
    if trainer_type == "distillation" or loss_mode in {"tdm", "pdmd"}:
        _validate_local_distillation(config, enabled, trainer_type, loss_mode)
        return
    distill_active = loss_mode in ("distill_kl", "distill_fm_mse") or actor.use_distill_loss
    if enabled and not distill_active:
        raise ValueError(
            "distillation.enabled=true but no distillation loss is active; set "
            "actor.diffusion_loss.loss_mode=distill_kl or distill_fm_mse, or actor.use_distill_loss=true."
        )
    if distill_active and not enabled:
        raise ValueError(
            "A distillation loss is active but no teacher is configured; set distillation.enabled=true "
            "and distillation.teacher_models.teacher_model.model_path."
        )
    if enabled:
        student_guidance_scale = config.actor_rollout_ref.rollout.pipeline.get("guidance_scale") or 0.0
        inherited_guidance_scale = config.actor_rollout_ref.model.pipeline.get("guidance_scale") or 0.0
        for name, teacher in config.distillation.teacher_models.items():
            teacher_guidance_scale = teacher.get("guidance_scale")
            if teacher_guidance_scale is None:
                teacher_guidance_scale = inherited_guidance_scale
            if teacher_guidance_scale > 1.0 and student_guidance_scale <= 1.0:
                raise ValueError(
                    f"distillation.teacher_models.{name} runs with guidance_scale={teacher_guidance_scale} (its own "
                    "value or the inherited actor_rollout_ref.model.pipeline.guidance_scale), which needs negative "
                    "prompt embeds that the rollout only produces with "
                    "actor_rollout_ref.rollout.pipeline.guidance_scale > 1."
                )
    if enabled and actor.use_distill_loss and actor.distill_loss_mode != "distill_kl":
        raise NotImplementedError(
            f"distill_loss_mode={actor.distill_loss_mode!r} is not supported: distill_fm_mse needs noise-free steps, "
            "which leave the main loss no usable log-probs. Use it as diffusion_loss.loss_mode."
        )
    if loss_mode == "distill_fm_mse" and (config.actor_rollout_ref.model.algo.noise_level != 0 or actor.use_kl_loss):
        raise ValueError(
            "loss_mode=distill_fm_mse needs noise-free steps and the reference KL noisy ones: set "
            "model.algo.noise_level=0.0 (defaults to rollout.algo.noise_level) and actor.use_kl_loss=false."
        )
    if enabled and trainer_type != "policy_gradient":
        raise NotImplementedError("Distillation losses require algorithm.trainer_type=policy_gradient.")
    if enabled and config.distillation.get("scheduler", "inline") == "one_step_off":
        v1 = config.trainer.get("use_v1", False) and config.trainer.v1.trainer_mode == "separate_async"
        if not v1 or config.distillation.nnodes <= 0:
            raise ValueError(
                "distillation.scheduler=one_step_off requires the v1 separate_async trainer and standalone "
                "teachers (distillation.nnodes > 0); colocated teachers share the actor GPUs and have "
                "nothing to overlap with."
            )
        if config.trainer.v1.separate_async.get("sync_compatible", False):
            raise ValueError(
                "distillation.scheduler=one_step_off contradicts "
                "trainer.v1.separate_async.sync_compatible=true, which emulates synchronous training."
            )
        if config.trainer.v1.separate_async.get("num_warmup_batches", 1) < 2:
            raise ValueError(
                "distillation.scheduler=one_step_off requires trainer.v1.separate_async.num_warmup_batches >= 2: "
                "the teacher pipeline consumes one batch of generation lead at start-up, and with less lead every "
                "sample waits on its own batch's generation."
            )
