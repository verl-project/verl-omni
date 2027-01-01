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
"""
Metrics for diffusion (image generation) training.
"""

from typing import Any, Literal

import numpy as np
import torch
from verl import DataProto

from verl_omni.utils.reward_score.reward_utils import is_reward_applicable_key, is_reward_errors_key


def compute_data_metrics_diffusion(batch: DataProto) -> dict[str, Any]:
    """
    Computes various metrics from a diffusion training batch.

    For diffusion (image generation) models, rewards and advantages are
    indexed over denoising timesteps rather than output tokens.

    Args:
        batch: A DataProto object containing diffusion batch data. GRPO-style
            batches include sample_level_rewards [B, T], advantages [B, T], and
            returns [B, T]. DPO-style batches may only include sample_level_rewards [B].

    Returns:
        A dictionary of metrics including:
            - critic/rewards/mean, max, min: Per-image reward statistics
            - critic/rewards/zero_std_ratio: Fraction of prompt groups whose reward std is zero
            - critic/rewards/std_mean: Mean per-prompt reward standard deviation
            - critic/rewards/group_size: Average number of images sampled per unique prompt
            - critic/advantages/mean, max, min: Element-wise advantage statistics over B*T, when available
            - critic/returns/mean, max, min: Element-wise return statistics over B*T, when available
    """
    sample_level_rewards = batch.batch["sample_level_rewards"]
    reward_valid_mask = batch.batch.get("reward_valid_mask")
    active_rows = None
    if (
        sample_level_rewards.ndim > 1
        and reward_valid_mask is not None
        and reward_valid_mask.shape == sample_level_rewards.shape
    ):
        mask_bool = reward_valid_mask.to(device=sample_level_rewards.device, dtype=torch.bool)
        valid_counts = mask_bool.to(dtype=sample_level_rewards.dtype).sum(dim=1)
        safe_rewards = torch.where(mask_bool, sample_level_rewards, torch.zeros_like(sample_level_rewards))
        sequence_reward = safe_rewards.sum(dim=1) / valid_counts.clamp_min(1.0)
        active_rows = valid_counts > 0
    elif sample_level_rewards.ndim > 1:
        sequence_reward = sample_level_rewards.mean(dim=1)  # [B]
    else:
        sequence_reward = sample_level_rewards  # [B]

    if active_rows is not None:
        if bool(active_rows.any()):
            observed_rewards = sequence_reward[active_rows]
            reward_mean = torch.mean(observed_rewards).detach().item()
            reward_max = torch.max(observed_rewards).detach().item()
            reward_min = torch.min(observed_rewards).detach().item()
        else:
            reward_mean = 0.0
            reward_max = 0.0
            reward_min = 0.0
    else:
        reward_mean = torch.mean(sequence_reward).detach().item()
        reward_max = torch.max(sequence_reward).detach().item()
        reward_min = torch.min(sequence_reward).detach().item()

    metrics = {
        # reward
        "critic/rewards/mean": reward_mean,
        "critic/rewards/max": reward_max,
        "critic/rewards/min": reward_min,
    }

    if "advantages" in batch.batch:
        # Flatten [B, T] tensors for aggregate statistics across timesteps.
        advantages = batch.batch["advantages"].flatten()  # [B*T]
        metrics.update(
            {
                "critic/advantages/mean": torch.mean(advantages).detach().item(),
                "critic/advantages/max": torch.max(advantages).detach().item(),
                "critic/advantages/min": torch.min(advantages).detach().item(),
            }
        )

    if "returns" in batch.batch:
        returns = batch.batch["returns"].flatten()  # [B*T]
        metrics.update(
            {
                "critic/returns/mean": torch.mean(returns).detach().item(),
                "critic/returns/max": torch.max(returns).detach().item(),
                "critic/returns/min": torch.min(returns).detach().item(),
            }
        )

    if "uid" in batch.non_tensor_batch:
        rewards_np = sequence_reward.cpu().float().numpy()
        uid_array = np.array(batch.non_tensor_batch["uid"])
        if active_rows is not None:
            active_np = active_rows.cpu().numpy()
            rewards_np = rewards_np[active_np]
            uid_array = uid_array[active_np]
        unique_uids = np.unique(uid_array)
        if len(unique_uids) > 0:
            per_prompt_stds = np.array([np.std(rewards_np[uid_array == uid]) for uid in unique_uids])
            metrics["critic/rewards/zero_std_ratio"] = float(np.mean(per_prompt_stds == 0))
            metrics["critic/rewards/std_mean"] = float(np.mean(per_prompt_stds))
            metrics["critic/rewards/group_size"] = float(len(rewards_np) / len(unique_uids))

    reward_extra_info = {
        key: batch.non_tensor_batch[key]
        for key in batch.meta_info.get("reward_extra_keys", [])
        if key in batch.non_tensor_batch
    }
    metrics.update(compute_reward_extra_metrics_diffusion(reward_extra_info))
    return metrics


def compute_old_policy_metrics(
    update_result: tuple[bool, float, Literal["none", "copy", "ema"]],
    *,
    prefix: str = "old_policy",
) -> dict[str, Any]:
    """Build adapter-refresh metrics under the given policy prefix."""
    update_applied, decay, update_type = update_result
    return {
        f"{prefix}/update_applied": float(update_applied),
        f"{prefix}/copy_update": float(update_type == "copy"),
        f"{prefix}/ema_update": float(update_type == "ema"),
        f"{prefix}/decay": float(decay),
    }


def compute_timing_metrics_diffusion(timing_raw: dict[str, float], num_images: int) -> dict[str, Any]:
    """
    Computes timing metrics for diffusion training.

    Args:
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
        num_images: Total number of images processed in the batch, used to compute per-image timing.

    Returns:
        A dictionary containing:
            - timing_s/{name}: Raw timing in seconds for each stage
            - timing_per_image_ms/{name}: Per-image timing in milliseconds for core compute stages
              (gen, ref, old_log_prob, adv, update_actor). Non-compute stages such as
              save_checkpoint, update_weights, and testing are excluded.
    """
    num_images_of_section = {name: num_images for name in ["gen", "ref", "old_log_prob", "adv", "update_actor"]}

    return {
        **{f"timing_s/{name}": value for name, value in timing_raw.items()},
        **{
            f"timing_per_image_ms/{name}": timing_raw[name] * 1000 / num_images_of_section[name]
            for name in set(num_images_of_section.keys()) & set(timing_raw.keys())
        },
    }


def compute_throughput_metrics_diffusion(batch: DataProto, timing_raw: dict[str, float], n_gpus: int) -> dict[str, Any]:
    """
    Computes throughput metrics for diffusion (image/video generation) training.

    Unlike language model training where throughput is measured in tokens/sec,
    diffusion training generates images, so throughput is reported as images
    per second.

    Args:
        batch: A DataProto object containing diffusion batch data.
        timing_raw: A dictionary mapping stage names to their execution times in seconds.
                   Must contain a "step" key with the total step time.
        n_gpus: Number of GPUs used for training.

    Returns:
        A dictionary containing:
            - perf/total_num_images: Number of images processed in the batch
            - perf/time_per_step: Time taken for the step in seconds
            - perf/throughput: Images generated per second per GPU
    """
    if "advantages" in batch.batch:
        batch_size = batch.batch["advantages"].shape[0]
    else:
        batch_size = batch.batch["sample_level_rewards"].shape[0]
    time = timing_raw["step"]
    return {
        "perf/total_num_images": batch_size,
        "perf/time_per_step": time,
        "perf/throughput": batch_size / (time * n_gpus),
    }


def compute_reward_extra_metrics_diffusion(reward_extra_infos_dict: dict) -> dict[str, Any]:
    """Average observed diagnostics and report optional-term failure counts and rates over the whole batch."""
    metrics = {}
    for key, values in reward_extra_infos_dict.items():
        error_flag = is_reward_errors_key(key)
        applicable_flag = is_reward_applicable_key(key)
        if isinstance(values, np.ndarray) and values.dtype == object:
            values = values.tolist()
        if isinstance(values, list):
            if error_flag:
                values = [0 if value is None else value for value in values]
            elif applicable_flag:
                values = [True if value is None else value for value in values]
            else:
                values = [value for value in values if value is not None]
            if not values or not all(
                isinstance(value, bool | int | float) or (isinstance(value, np.generic) and value.dtype.kind in "biuf")
                for value in values
            ):
                continue
        elif (
            not isinstance(values, np.ndarray)
            or not values.size
            or not (np.issubdtype(values.dtype, np.number) or np.issubdtype(values.dtype, np.bool_))
        ):
            continue

        if error_flag:
            metrics[f"critic/{key}/count"] = int(np.count_nonzero(np.asarray(values, dtype=np.float64) > 0))
        metrics[f"critic/{key}/mean"] = float(np.mean(values))
    return metrics
