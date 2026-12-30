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
"""SkipManager initialization for verl-omni trainers.

verl's ``SkipManager.init`` instantiates only the roles it knows from the
``skip:`` config block. This module wraps it: the verl-omni stage roles are
instantiated from the separate ``omni_skip:`` block (kept out of ``skip:``
because verl parses that block against its fixed ``SkipManagerConfig`` schema).
Conflict checks here fail the run early for skip configurations that would be
silently inert or unsafe.
"""

from collections.abc import Callable
from functools import wraps

from omegaconf import DictConfig, OmegaConf, open_dict
from verl.trainer.ppo.utils import need_reference_policy
from verl.trainer.utils.skip import SkipManager
from verl.trainer.utils.skip.base_skip import SKIP_REGISTRY
from verl.trainer.utils.skip.config import RolloutTqSkipConfig
from verl.utils.misc.config import omega_conf_to_dataclass

from verl_omni.trainer.utils.skip.config import OmniSkipConfig
from verl_omni.trainer.utils.skip.stage_skip import STAGE_SKIP_ROLES
from verl_omni.workers.config.reward import streaming_reward_enabled

__all__ = ["annotate_stage", "init_skip_manager", "upstream_skip_config"]


def annotate_stage(role: str) -> Callable:
    """Record or replay a driver-side diffusion stage on configured training steps."""

    def decorate(func: Callable) -> Callable:
        @wraps(func)
        def wrapped(self, *args, **kwargs):
            instance = SkipManager.skip_instances.get(role)
            step = SkipManager.step
            if instance is None or not instance.is_enabled() or step not in instance.steps:
                return func(self, *args, **kwargs)
            batch = args[0] if args else next(iter(kwargs.values()))
            if batch.meta_info.get("validate", False):
                return func(self, *args, **kwargs)
            if instance.meet_precondition(step, func, self, *args, **kwargs):
                return instance.warp_function(step, func, self, *args, **kwargs)
            result = func(self, *args, **kwargs)
            instance.prepare_data(step, result, self, *args, **kwargs)
            return result

        return wrapped

    return decorate


def init_skip_manager(config: DictConfig) -> None:
    """Initialize SkipManager with verl's rollout roles plus verl-omni's stage roles.

    Args:
        config: The whole trainer config; a missing ``omni_skip`` block enables no stage role.

    Raises:
        ValueError: If an enabled role is invalid, conflicting, or could never fire with this config.
    """
    # verl's manager owns rollout_tq. The diffusion driver also accepts the old
    # rollout blocks, which no longer belong to the upstream structured schema.
    if OmegaConf.select(config, "skip.async_rollout.enable", default=False):
        raise ValueError(
            "skip.async_rollout belongs to the removed verl fully-async trainer. Use skip.rollout_tq for V1."
        )
    use_v1 = OmegaConf.select(config, "trainer.use_v1", default=False)
    if not use_v1 and OmegaConf.select(config, "skip.rollout_tq.enable", default=False):
        raise ValueError("skip.rollout_tq requires trainer.use_v1=true. Use skip.rollout on V0.")

    upstream_config = upstream_skip_config(config)
    rollout_config = OmegaConf.select(config, "skip.rollout")
    rollout = None
    if rollout_config is not None:
        rollout = omega_conf_to_dataclass(rollout_config, dataclass_type=RolloutTqSkipConfig)
    if rollout is not None and rollout.enable:
        if use_v1:
            raise ValueError("skip.rollout requires trainer.use_v1=false. Use skip.rollout_tq on V1.")
        if not rollout.steps:
            raise ValueError("skip.rollout.steps must be non-empty when skip.rollout is enabled.")
    SkipManager.init(upstream_config)
    if rollout is not None and rollout.enable:
        SkipManager.skip_instances["rollout"] = SKIP_REGISTRY["rollout"](rollout, config)
    if OmegaConf.select(config, "omni_skip") is None:
        return
    stage_configs = omega_conf_to_dataclass(config.omni_skip, dataclass_type=OmniSkipConfig)
    for role in STAGE_SKIP_ROLES:
        stage_config = getattr(stage_configs, role)
        if stage_config.enable:
            SkipManager.skip_instances[role] = SKIP_REGISTRY[role](stage_config, config)
    _check_skip_conflicts(config)


def upstream_skip_config(config: DictConfig) -> DictConfig:
    """Copy ``config`` without the verl-omni-only ``skip`` keys that verl's schema rejects.

    Args:
        config: The whole trainer config; a missing ``skip`` block is copied as is.

    Returns:
        A copy of ``config`` with ``skip.rollout`` and ``skip.async_rollout`` dropped; ``config``
        itself is left untouched.
    """
    upstream_config = OmegaConf.create(config)
    skip = OmegaConf.select(upstream_config, "skip")
    if skip is not None:
        for role in ("rollout", "async_rollout"):
            if role in skip:
                with open_dict(skip):
                    del skip[role]
    return upstream_config


def _check_skip_conflicts(config: DictConfig) -> None:
    enabled = {role for role in STAGE_SKIP_ROLES if role in SkipManager.skip_instances}
    if not enabled:
        return

    if "reward" in enabled and streaming_reward_enabled(config):
        raise ValueError(
            "omni_skip.reward is inert without a colocated reward model: streaming rewards are scored inside "
            "rollout, so freeze them with skip.rollout_tq / skip.rollout instead."
        )
    if "ref_log_prob" in enabled:
        loss_mode = OmegaConf.select(config, "actor_rollout_ref.actor.diffusion_loss.loss_mode")
        if not need_reference_policy(config) and loss_mode != "dpo":
            raise ValueError("omni_skip.ref_log_prob is inert: this configuration runs no reference policy.")

    trainer_type = OmegaConf.select(config, "algorithm.trainer_type", default="policy_gradient")
    if trainer_type not in {"policy_gradient", "composite_policy_gradient"} and enabled & {
        "old_log_prob",
        "advantage",
    }:
        raise ValueError(
            f"omni_skip.old_log_prob / omni_skip.advantage are inert with algorithm.trainer_type={trainer_type}: "
            "direct-preference trainers never recompute old log probs or advantages."
        )
    if "advantage" in enabled and not bool(OmegaConf.select(config, "trainer.use_v1", default=False)):
        raise ValueError(
            "omni_skip.advantage is inert on the V0 policy-gradient trainer: it computes advantages inline "
            "with no annotated stage hook. Enable it only with trainer.use_v1=true."
        )

    if "old_log_prob" in enabled:
        if bool(OmegaConf.select(config, "algorithm.rollout_correction.bypass_mode", default=False)):
            raise ValueError(
                "omni_skip.old_log_prob conflicts with algorithm.rollout_correction.bypass_mode: both "
                "substitute old log probs, so the values actually used would be ambiguous. Disable one."
            )
        if bool(OmegaConf.select(config, "trainer.reuse_proximal_anchor", default=False)):
            raise ValueError(
                "omni_skip.old_log_prob conflicts with trainer.reuse_proximal_anchor: the rows anchored by the "
                "training forward never reach the stage. Disable one."
            )
        from verl_omni.trainer.diffusion.diffusion_trainer_utils import skip_old_log_prob

        if skip_old_log_prob(config):
            raise ValueError(
                "omni_skip.old_log_prob is inert: the configured diffusion loss reads no recomputed old "
                "log probs, so the stage call never fires."
            )
