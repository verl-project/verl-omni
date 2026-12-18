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
from typing import Any, Optional

import numpy as np
import torch
from verl import DataProto

# ``rollout_media`` artifact field names, spelled literally to keep this core
# trainer module free of the pipeline package's import graph.
MEDIA_ARTIFACT_FIELD_PREFIX = "media_artifact__"
MEDIA_ARTIFACT_METADATA_FIELDS = frozenset(
    {"media_artifact_specs", "primary_artifact", "preview_artifact", "media_artifact_context"}
)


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


OLD_POLICY_DECAY_SCHEDULES = {
    "copy": (0, 0.0, 0.0, 0.0),
    "linear_to_0_3": (0, 0.0, 0.001, 0.3),
    "linear_to_0_5": (0, 0.0, 0.001, 0.5),
    "linear_from_0_25_to_0_5": (0, 0.25, 0.001, 0.5),
    "delayed_linear_to_0_999": (75, 0.0, 0.0075, 0.999),
}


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


def skip_old_log_prob(config) -> bool:
    """Whether the policy-gradient update reads none of the recomputed old log-probs, so the stage can be skipped."""
    from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
    from verl_omni.trainer.diffusion.rollout_correction import rollout_correction_enabled

    if config.algorithm.get("trainer_type", "policy_gradient") not in {
        "policy_gradient",
        "composite_policy_gradient",
    }:
        return False
    loss_fn = get_diffusion_loss_fn(config.actor_rollout_ref.actor.diffusion_loss.get("loss_mode", "flow_grpo"))
    reads_log_probs = "log_probs" in loss_fn.required_model_output_keys or bool(
        {"old_log_probs", "old_prev_sample_mean"} & set(loss_fn.required_data_keys)
    )
    return not reads_log_probs and not rollout_correction_enabled(config.algorithm.get("rollout_correction", None))


class NoOpCheckpointManager:
    """Checkpoint-engine facade used when training does not start rollout replicas."""

    def update_weights(self, *args: Any, **kwargs: Any) -> None:
        pass

    def sleep_replicas(self) -> None:
        return None
