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
"""Use diffusion batch operations for the BAGEL generation lane."""

from __future__ import annotations

import copy
from typing import Any

from omegaconf import DictConfig, open_dict

from .batch import mask_gen_transitions

__all__ = ["DiffusionV1GenLane", "gen_norm_adv_by_std"]


def _lane_config_with_gen_estimator(config: DictConfig, gen_adv_estimator: str | None) -> DictConfig:
    """Copy ``config`` with ``algorithm.adv_estimator`` set to the GEN estimator."""
    view = copy.deepcopy(config)
    with open_dict(view):
        if view.get("algorithm") is None:
            view.algorithm = {}
        if gen_adv_estimator is not None:
            view.algorithm.adv_estimator = gen_adv_estimator
        override = gen_norm_adv_by_std(view.algorithm)
        if override is not None:
            view.algorithm.norm_adv_by_std_in_grpo = override
    return view


def gen_norm_adv_by_std(algorithm: Any) -> bool | None:
    """The GEN-lane ``gen_norm_adv_by_std_in_grpo`` override, or ``None`` to inherit."""
    getter = getattr(algorithm, "get", None)
    value = getter("gen_norm_adv_by_std_in_grpo", None) if callable(getter) else None
    if value is None:
        value = getattr(algorithm, "gen_norm_adv_by_std_in_grpo", None)
    return None if value is None else bool(value)


class DiffusionV1GenLane:
    """GEN-only view of ``PolicyGradientDiffusionTrainerV1`` (no second trainer process)."""

    def __init__(self, owner: Any, *, gen_adv_estimator: str | None = None):
        self.gen_adv_estimator = None if gen_adv_estimator is None else str(gen_adv_estimator)
        self.config = _lane_config_with_gen_estimator(owner.config, self.gen_adv_estimator)
        self.actor_rollout_wg = owner.actor_rollout_wg
        self.ref_in_actor = bool(getattr(owner, "ref_in_actor", True))
        self.ref_policy_wg = getattr(owner, "ref_policy_wg", None)

    def _compute_old_log_prob(self, data):
        from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

        return PolicyGradientDiffusionTrainerV1._compute_old_log_prob(self, data)

    def _compute_ref_log_prob(self, data):
        from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

        return PolicyGradientDiffusionTrainerV1._compute_ref_log_prob(self, data)

    def _compute_advantage(self, data):
        from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

        result = PolicyGradientDiffusionTrainerV1._compute_advantage(self, data)
        mask_gen_transitions(result.batch)
        return result
