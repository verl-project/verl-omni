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
"""CPU tests: freezing the DiT requires a non-dummy rollout load format."""

import os

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl_omni.trainer import main_diffusion
from verl_omni.utils.misc.config import validate_config
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

_DUMMY_ROLLOUT_MATCH = "non-dummy format"


def _compose_config(*overrides):
    config_dir = os.path.abspath("verl_omni/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        return compose(config_name="diffusion_trainer", overrides=list(overrides))


def _frozen_diffusion_config(*overrides):
    """Shipped diffusion config with AR-only training and no load_format override."""
    return _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.train_ar=true",
        "actor_rollout_ref.model.freeze_diffusion=true",
        *overrides,
    )


def test_default_config_dummy_load_format_is_what_the_guard_rejects():
    config = _frozen_diffusion_config()
    # Regression anchor: the shipped default is dummy, and the guard must see that
    # value rather than a load_format the test invented.
    assert config.actor_rollout_ref.rollout.load_format == "dummy"
    with pytest.raises(ValueError, match="got 'dummy'"):
        validate_config(config)


def test_frozen_diffusion_rejects_default_dummy_before_ray(monkeypatch):
    config = _frozen_diffusion_config()
    assert config.actor_rollout_ref.rollout.load_format == "dummy"
    monkeypatch.setattr(
        main_diffusion.ray,
        "is_initialized",
        lambda: pytest.fail("Ray must not be inspected before frozen-DiT rollout validation"),
    )

    with pytest.raises(ValueError, match=_DUMMY_ROLLOUT_MATCH):
        main_diffusion.run_diffusion(config)


def _stop_before_ray_starts():
    raise RuntimeError("stop before Ray starts")


def test_composite_trainer_type_selects_composite_trainer():
    config = _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.train_ar=true",
    )
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.CompositePolicyGradientRayTrainer


def test_deprecated_trainer_train_ar_maps_to_composite_and_selects_trainer():
    """Old DualGRPO override trainer.train_ar=true must not keep the DiT trainer."""
    config = _compose_config(
        "trainer.train_ar=true",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
    )
    assert config.algorithm.trainer_type == "policy_gradient"
    assert config.actor_rollout_ref.model.train_ar is False
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.PolicyGradientRayTrainer

    with pytest.warns(DeprecationWarning, match="trainer.train_ar is deprecated.*v0.5.0"):
        validate_config(config)

    assert config.algorithm.trainer_type == "composite_policy_gradient"
    assert config.actor_rollout_ref.model.train_ar is True
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.CompositePolicyGradientRayTrainer


def test_deprecated_trainer_train_ar_compatible_with_explicit_composite_keys():
    config = _compose_config(
        "trainer.train_ar=true",
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.train_ar=true",
    )
    with pytest.warns(DeprecationWarning, match="trainer.train_ar is deprecated"):
        validate_config(config)
    assert config.algorithm.trainer_type == "composite_policy_gradient"
    assert config.actor_rollout_ref.model.train_ar is True


@pytest.mark.parametrize("trainer_type", ["direct_preference", "distillation"])
def test_deprecated_trainer_train_ar_rejects_incompatible_trainer_type(trainer_type):
    config = _compose_config(
        "trainer.train_ar=true",
        f"algorithm.trainer_type={trainer_type}",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
    )
    with pytest.raises(ValueError, match="trainer.train_ar=true conflicts with algorithm.trainer_type"):
        validate_config(config)


def test_composite_trainer_type_requires_train_ar():
    config = _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
    )
    with pytest.raises(ValueError, match="algorithm.trainer_type='composite_policy_gradient' requires"):
        validate_config(config)


def test_composite_trainer_type_requires_diffusion_composite_model():
    """Default model_type=diffusion_model selects the DiT engine, which cannot handle AR tokens."""
    config = _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.train_ar=true",
        "actor_rollout_ref.model.freeze_diffusion=true",
        "actor_rollout_ref.rollout.load_format=safetensors",
    )
    assert config.actor_rollout_ref.model.model_type == "diffusion_model"
    with pytest.raises(ValueError, match="model_type='diffusion_composite_model'"):
        validate_config(config)


def test_train_ar_without_composite_trainer_type_is_rejected():
    config = _compose_config("actor_rollout_ref.model.train_ar=true")
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.PolicyGradientRayTrainer
    with pytest.raises(ValueError, match="train_ar=true requires algorithm.trainer_type='composite_policy_gradient'"):
        validate_config(config)


def test_diffusion_composite_model_without_composite_trainer_type_is_rejected():
    config = _compose_config("actor_rollout_ref.model.model_type=diffusion_composite_model")
    with pytest.raises(ValueError, match="model_type='diffusion_composite_model' requires"):
        validate_config(config)


def test_freeze_diffusion_without_composite_trainer_type_rejects_before_ray(monkeypatch):
    """V0 defaults + train_ar + freeze_diffusion must not reach the ordinary DiT trainer."""
    config = _compose_config(
        "actor_rollout_ref.model.train_ar=true",
        "actor_rollout_ref.model.freeze_diffusion=true",
    )
    # Leave algorithm.trainer_type at its shipped default (policy_gradient).
    assert OmegaConf.select(config, "algorithm.trainer_type", default="policy_gradient") == "policy_gradient"
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.PolicyGradientRayTrainer
    monkeypatch.setattr(
        main_diffusion.ray,
        "is_initialized",
        lambda: pytest.fail("Ray must not be inspected before freeze_diffusion trainer_type validation"),
    )
    with pytest.raises(ValueError, match="freeze_diffusion=true requires.*composite_policy_gradient"):
        main_diffusion.run_diffusion(config)


def test_frozen_diffusion_accepts_safetensors_and_reaches_ray(monkeypatch):
    config = _frozen_diffusion_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.rollout.load_format=safetensors",
    )
    assert config.actor_rollout_ref.model.model_type == "diffusion_composite_model"
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.CompositePolicyGradientRayTrainer
    validate_config(config)

    monkeypatch.setattr(main_diffusion.ray, "is_initialized", _stop_before_ray_starts)
    with pytest.raises(RuntimeError, match="stop before Ray starts"):
        main_diffusion.run_diffusion(config)


def test_joint_training_keeps_default_dummy_load_format():
    config = _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.train_ar=true",
    )
    assert config.actor_rollout_ref.model.freeze_diffusion is False
    assert config.actor_rollout_ref.rollout.load_format == "dummy"
    validate_config(config)
    assert main_diffusion._get_trainer_cls(config) is main_diffusion.CompositePolicyGradientRayTrainer


@pytest.mark.parametrize("load_format", ["dummy", "dummy_dtensor", "dummy_model_dt", None])
def test_frozen_diffusion_rejects_dummy_load_formats(load_format):
    config = _frozen_diffusion_config()
    OmegaConf.update(config, "actor_rollout_ref.rollout.load_format", load_format)
    with pytest.raises(ValueError, match=_DUMMY_ROLLOUT_MATCH):
        validate_config(config)


def _joint_reward_overrides(ar_weight: str | None) -> list[str]:
    """Joint DiT config: quality and ar both present, ar weight optional."""
    overrides = [
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.train_ar=true",
        "+reward.reward_functions.quality.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility",
        "+reward.reward_functions.quality.name=compute_score",
        "+reward.reward_functions.quality.weight=0.5",
        "+reward.reward_functions.ar.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility",
        "+reward.reward_functions.ar.name=compute_score",
    ]
    if ar_weight is not None:
        overrides.append(f"+reward.reward_functions.ar.weight={ar_weight}")
    return overrides


@pytest.mark.parametrize("ar_weight", ["0.5", "1.0", None])
def test_joint_training_rejects_nonzero_ar_weight_without_streaming_workers(ar_weight):
    """A non-zero ar weight is rejected on the composed config, before any reward workers."""
    config = _compose_config(*_joint_reward_overrides(ar_weight))
    assert config.actor_rollout_ref.model.freeze_diffusion is False
    with pytest.raises(ValueError, match="reward.reward_functions.ar.weight must be 0"):
        validate_config(config)


def test_joint_training_accepts_zero_ar_weight():
    config = _compose_config(*_joint_reward_overrides("0"))
    validate_config(config)


def test_frozen_diffusion_accepts_nonzero_ar_weight():
    config = _frozen_diffusion_config(
        "actor_rollout_ref.rollout.load_format=safetensors",
        "+reward.reward_functions.ar.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility",
        "+reward.reward_functions.ar.name=compute_score",
        "+reward.reward_functions.ar.weight=1.0",
    )
    validate_config(config)


def test_freeze_diffusion_still_requires_train_ar():
    config = _compose_config(
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.model.freeze_diffusion=true",
        "actor_rollout_ref.rollout.load_format=safetensors",
    )
    with pytest.raises(ValueError, match="requires actor_rollout_ref.model.train_ar=true"):
        validate_config(config)


def test_model_config_freeze_diffusion_requires_train_ar_before_checkpoint_load():
    with pytest.raises(ValueError, match="freeze_diffusion requires actor_rollout_ref.model.train_ar=true"):
        DiffusionModelConfig(path="not-a-checkpoint", algorithm="flow_grpo", freeze_diffusion=True, train_ar=False)
