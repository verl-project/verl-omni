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

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

from verl.base_config import BaseConfig
from verl.workers.config.optimizer import FSDPOptimizerConfig

__all__ = ["DiffusionDMDConfig"]


@dataclass
class DiffusionDMDConfig(BaseConfig):
    """DMD2 distribution-only settings, independent of on-policy distillation."""

    # Fake-score update attempts per student attempt.
    fake_update_ratio: int = 2
    # Student physical microbatch size per data-parallel rank.
    student_micro_batch_size_per_gpu: int = 1
    # Fake-score physical microbatch size per data-parallel rank.
    fake_score_micro_batch_size_per_gpu: int = 1
    # Fake score uses the existing optimizer type, independently of the actor.
    fake_score_optim: FSDPOptimizerConfig = field(
        default_factory=partial(FSDPOptimizerConfig, lr=2e-5, weight_decay=0.001)
    )
    # Qwen teacher CFG; student and fake score remain conditional-only.
    teacher_guidance_scale: float = 4.0
    # Teacher velocity normalization in packed denoiser space.
    cfg_norm: str = "layer_norm"
    # Explicit negative teacher condition; an empty string is also valid.
    negative_prompt: str = " "
    # Per-sample score-difference normalization floor.
    normalization_epsilon: float = 1e-6
    # Fixed rational shift applied once to the inference sigma grid.
    rollout_timestep_shift: float = 3.0
    # Optional video-stream sigma shift override for dual-modality models; null uses rollout_timestep_shift.
    video_timestep_shift: Optional[float] = None
    # Optional audio-stream sigma shift override for dual-modality models; null uses rollout_timestep_shift.
    audio_timestep_shift: Optional[float] = None
    # Score timestep sampling mode: "discrete", "teacher_grid", or "shifted_continuous".
    score_timestep_mode: str = "discrete"
    # Teacher step count used when score_timestep_mode="teacher_grid".
    teacher_num_inference_steps: int = 16
    # Discrete score grid size; zero selects continuous uniform sampling.
    score_discrete_steps: int = 1000
    # Lower score sigma bound.
    score_sigma_min: float = 0.02
    # Upper score sigma bound.
    score_sigma_max: float = 0.98
    # Rational shift for discrete score sampling only.
    score_timestep_shift: float = 3.0
    # Backward-simulation denoising steps in actor-only DMD2/PDMD distillation.
    backward_sim_steps: int = 4
    # Backward-simulation step selection: "fixed_last" or "uniform".
    backward_sim_step_sampling: str = "fixed_last"
    # Optional student learning rate override propagated to actor.optim.lr; null keeps actor.optim.lr.
    student_lr: Optional[float] = None
    # Maximum gradient norm for student and fake-score updates.
    max_grad_norm: float = 1.0
    # EMA decay, applied only after successful student updates.
    ema_decay: float = 0.999
    # Successful student update count at which EMA starts.
    ema_start_step: int = 0
    # Default inference artifact; EMA is an explicit alternative.
    export_role: str = "student"

    def _validate_integer_fields(self) -> None:
        for name in (
            "fake_update_ratio",
            "student_micro_batch_size_per_gpu",
            "fake_score_micro_batch_size_per_gpu",
            "backward_sim_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if (
            isinstance(self.teacher_num_inference_steps, bool)
            or not isinstance(self.teacher_num_inference_steps, int)
            or self.teacher_num_inference_steps < 2
        ):
            raise ValueError(
                f"teacher_num_inference_steps must be an integer >= 2, got {self.teacher_num_inference_steps!r}"
            )
        for name in ("score_discrete_steps", "ema_start_step"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")

    def _validate_float_fields(self) -> None:
        for name in (
            "teacher_guidance_scale",
            "normalization_epsilon",
            "rollout_timestep_shift",
            "score_sigma_min",
            "score_sigma_max",
            "score_timestep_shift",
            "max_grad_norm",
            "ema_decay",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        for name in ("video_timestep_shift", "audio_timestep_shift"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value!r}")
        if self.student_lr is not None and (
            isinstance(self.student_lr, bool)
            or not isinstance(self.student_lr, int | float)
            or not math.isfinite(self.student_lr)
            or self.student_lr <= 0
        ):
            raise ValueError(f"student_lr must be finite and positive, got {self.student_lr!r}")

    def _validate_modes(self) -> None:
        mode_choices = {
            "score_timestep_mode": {"discrete", "teacher_grid", "shifted_continuous"},
            "backward_sim_step_sampling": {"fixed_last", "uniform"},
            "cfg_norm": {"none", "layer_norm", "scalar"},
            "export_role": {"student", "student_ema"},
        }
        for name, valid in mode_choices.items():
            value = getattr(self, name)
            if value not in valid:
                raise ValueError(f"Invalid {name}: {value}. Must be one of {sorted(valid)}")

    def __post_init__(self):
        self._validate_integer_fields()
        self._validate_float_fields()
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.teacher_guidance_scale <= 0:
            raise ValueError("teacher_guidance_scale must be positive")
        if not isinstance(self.negative_prompt, str):
            raise ValueError("negative_prompt must be an explicit string for teacher conditioning")
        if self.normalization_epsilon <= 0:
            raise ValueError("normalization_epsilon must be positive")
        if self.rollout_timestep_shift < 1 or self.score_timestep_shift < 1:
            raise ValueError("rollout_timestep_shift and score_timestep_shift must be at least 1")
        if not 0 < self.score_sigma_min < self.score_sigma_max <= 1:
            raise ValueError("score sigma bounds must satisfy 0 < score_sigma_min < score_sigma_max <= 1")
        if not 0 <= self.ema_decay <= 1:
            raise ValueError("ema_decay must be between 0 and 1")
        self._validate_modes()
