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

"""Algorithm config additions for verl_omni."""

from dataclasses import dataclass, field
from typing import Optional

from verl.base_config import BaseConfig
from verl.trainer.config.algorithm import AlgoConfig, RolloutCorrectionConfig

__all__ = [
    "OLD_POLICY_DECAY_SCHEDULES",
    "DeterminismConfig",
    "DiffusionAlgoConfig",
    "OmniAlgoConfig",
    "RolloutCorrectionConfig",
    "skip_old_log_prob",
]


OLD_POLICY_DECAY_SCHEDULES = {
    "copy": (0, 0.0, 0.0, 0.0),
    "linear_to_0_3": (0, 0.0, 0.001, 0.3),
    "linear_to_0_5": (0, 0.0, 0.001, 0.5),
    "linear_from_0_25_to_0_5": (0, 0.25, 0.001, 0.5),
    "delayed_linear_to_0_999": (75, 0.0, 0.0075, 0.999),
}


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


@dataclass
class DiffusionAlgoConfig(BaseConfig):
    """Diffusion-specific algorithm config."""

    trainer_type: str = "policy_gradient"
    # Distillation method when trainer_type="distillation".
    distillation_method: str = "tdm"
    sample_source: str = "online"
    adv_estimator: str = "flow_grpo"
    norm_adv_by_std_in_grpo: bool = True
    global_std: bool = True
    old_policy_decay_schedule: str = "copy"
    old_policy_decay: Optional[float] = None
    old_policy_update_interval: int = 1
    reference_policy_decay_schedule: str = "linear_from_0_25_to_0_5"
    reference_policy_decay: Optional[float] = None
    reference_policy_update_interval: int = 1
    timestep_fraction: float = 1.0
    train_timestep_range: Optional[list[int]] = None
    train_timestep_count: Optional[int] = None
    adv_mode: str = "continuous"
    art_pairwise_reward: bool = False
    art_exclude_final_step: bool = True
    art_split_groups_across_updates: bool = True
    art_restore_zero_signal: bool = False
    art_timestep_selection: str = "configured"
    paired_preference: bool = False  # True for pair-based algorithms (e.g. DPO)
    rollout_correction: RolloutCorrectionConfig = field(default_factory=RolloutCorrectionConfig)

    def __post_init__(self):
        valid_trainer_types = {"policy_gradient", "composite_policy_gradient", "direct_preference", "distillation"}
        if self.trainer_type not in valid_trainer_types:
            raise ValueError(f"Invalid trainer_type: {self.trainer_type}. Must be one of {sorted(valid_trainer_types)}")
        valid_distillation_methods = {"tdm", "pdmd"}
        if self.distillation_method not in valid_distillation_methods:
            raise ValueError(
                f"Invalid distillation_method: {self.distillation_method}. "
                f"Must be one of {sorted(valid_distillation_methods)}"
            )
        valid_adv_modes = {"continuous", "positive_only", "negative_only", "one_only", "binary"}
        if self.adv_mode not in valid_adv_modes:
            raise ValueError(f"Invalid adv_mode: {self.adv_mode}. Must be one of {sorted(valid_adv_modes)}")
        if self.old_policy_decay_schedule not in OLD_POLICY_DECAY_SCHEDULES:
            raise ValueError(
                f"Invalid old_policy_decay_schedule: {self.old_policy_decay_schedule}. "
                f"Must be one of {sorted(OLD_POLICY_DECAY_SCHEDULES)}"
            )
        if self.old_policy_decay is not None and not 0 <= self.old_policy_decay <= 1:
            raise ValueError(f"old_policy_decay must be in [0, 1], got {self.old_policy_decay}.")
        if self.old_policy_update_interval <= 0:
            raise ValueError(f"old_policy_update_interval must be positive, got {self.old_policy_update_interval}.")
        if self.reference_policy_decay_schedule not in OLD_POLICY_DECAY_SCHEDULES:
            raise ValueError(f"Invalid reference_policy_decay_schedule: {self.reference_policy_decay_schedule}.")
        if self.reference_policy_decay is not None and not 0 <= self.reference_policy_decay <= 1:
            raise ValueError("reference_policy_decay must be in [0, 1].")
        if self.reference_policy_update_interval <= 0:
            raise ValueError("reference_policy_update_interval must be positive.")
        if self.art_timestep_selection not in ("configured", "high_noise"):
            raise ValueError(
                f"art_timestep_selection must be configured or high_noise, got {self.art_timestep_selection!r}."
            )
        if not 0 < self.timestep_fraction <= 1:
            raise ValueError(f"timestep_fraction must be in (0, 1], got {self.timestep_fraction}.")
        if self.train_timestep_range is not None:
            if (
                len(self.train_timestep_range) != 2
                or not 0 <= self.train_timestep_range[0] < self.train_timestep_range[1]
            ):
                raise ValueError(
                    f"train_timestep_range must be [start, end) with 0 <= start < end, got {self.train_timestep_range}."
                )
        if self.train_timestep_count is not None and self.train_timestep_count <= 0:
            raise ValueError(f"train_timestep_count must be positive, got {self.train_timestep_count}.")


@dataclass
class DeterminismConfig(BaseConfig):
    """Unified determinism switch and master seed."""

    # Enable the unified policy; derives component flags and seeds before Ray starts.
    enable: bool = False

    # Master seed shared by deterministic components; required when enable=true.
    seed: Optional[int] = None

    def __post_init__(self):
        if not self.enable:
            return
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError(
                "trainer.determinism.seed must be an integer in [0, 4294967296) when "
                f"trainer.determinism.enable=true, got {self.seed!r}."
            )


@dataclass
class OmniAlgoConfig(AlgoConfig):
    """Omni-specific algorithm config."""

    trainer_type: str = "direct_preference"
    sample_source: str = "offline"
    paired_preference: bool = True
    adv_estimator: str = "dpo"
    norm_adv_by_std_in_grpo: bool = True
    global_std: bool = True

    def __post_init__(self):
        valid_trainer_types = {"policy_gradient", "direct_preference"}
        if self.trainer_type not in valid_trainer_types:
            raise ValueError(f"Invalid trainer_type: {self.trainer_type}. Must be one of {sorted(valid_trainer_types)}")
        valid_sample_sources = {"online", "offline"}
        if self.sample_source not in valid_sample_sources:
            raise ValueError(
                f"Invalid sample_source: {self.sample_source}. Must be one of {sorted(valid_sample_sources)}"
            )
