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
from dataclasses import dataclass
from typing import Optional

from verl.base_config import BaseConfig

__all__ = ["DiffusionTDMConfig"]


@dataclass
class DiffusionTDMConfig(BaseConfig):
    """Paper-faithful Trajectory Distribution Matching settings."""

    # "paper" uses the score-conversion objective (default). "demo" is the
    # official PixArt demo's unscaled clean target with elementwise Huber and a
    # student-teacher gap normalizer, kept as an ablation.
    objective_variant: str = "paper"

    # Independent student and fake-score optimizer settings.
    student_lr: float = 1e-6
    fake_score_lr: float = 5e-6
    fake_score_betas: tuple[float, float] = (0.0, 0.999)
    max_grad_norm: float = 1.0

    # Norm-form Pseudo-Huber constant. None uses 0.00054 * sqrt(latent_dim) for
    # the paper variant and 1e-3 for the demo variant.
    huber_c: Optional[float] = None

    # Student and fake score are conditional-only; the teacher uses CFG.
    teacher_guidance_scale: float = 8.0

    # Optional student EMA decay; None disables it. Requires the "ema" adapter
    # in actor_rollout_ref.model.policy_state_adapters.
    ema_decay: Optional[float] = None

    # Multiplier on the score difference (paper) or clean-target difference (demo).
    score_weight: float = 1.0

    # Numerical floor for score conversion.
    normalization_epsilon: float = 1e-6

    def __post_init__(self):
        valid_variants = {"paper", "demo"}
        if self.objective_variant not in valid_variants:
            raise ValueError(
                f"objective_variant must be one of {sorted(valid_variants)}, got {self.objective_variant!r}"
            )
        for name in ("student_lr", "fake_score_lr", "max_grad_norm", "teacher_guidance_scale"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}")
        betas = self.fake_score_betas
        if len(betas) != 2 or any(not 0 <= beta < 1 for beta in betas):
            raise ValueError(f"fake_score_betas must contain two values in [0, 1), got {betas!r}")
        if self.huber_c is not None:
            if (
                isinstance(self.huber_c, bool)
                or not isinstance(self.huber_c, int | float)
                or not math.isfinite(self.huber_c)
                or self.huber_c <= 0
            ):
                raise ValueError(f"huber_c must be finite and positive, got {self.huber_c!r}")
        if self.ema_decay is not None and not 0 <= self.ema_decay <= 1:
            raise ValueError(f"ema_decay must be between 0 and 1, got {self.ema_decay!r}")
        if (
            isinstance(self.score_weight, bool)
            or not isinstance(self.score_weight, int | float)
            or not math.isfinite(self.score_weight)
            or self.score_weight < 0
        ):
            raise ValueError(f"score_weight must be finite and non-negative, got {self.score_weight!r}")
        if (
            isinstance(self.normalization_epsilon, bool)
            or not isinstance(self.normalization_epsilon, int | float)
            or not math.isfinite(self.normalization_epsilon)
            or self.normalization_epsilon <= 0
        ):
            raise ValueError(f"normalization_epsilon must be finite and positive, got {self.normalization_epsilon!r}")
