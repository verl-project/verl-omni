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

"""Verify opt-in composite worker dispatch."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl_omni.workers.engine_workers import ActorRolloutRefWorker
from verl_omni.workers.utils import composite_hooks


@pytest.mark.asyncio
async def test_weight_publication_requires_registered_capability(monkeypatch):
    monkeypatch.setattr(composite_hooks, "_COMPOSITE_MODE_HOOKS", {})
    model = {}
    worker = SimpleNamespace(config=SimpleNamespace(model=model, actor=SimpleNamespace()))
    publish = ActorRolloutRefWorker.publish_composite_weights
    assert composite_hooks.get_composite_mode_hooks(model) is None
    with pytest.raises(RuntimeError, match="does not support"):
        await publish(worker, global_steps=1)

    model["composite_mode"] = "test"
    composite_hooks.register_composite_mode_hooks("test", composite_hooks.CompositeModeHooks())
    with pytest.raises(RuntimeError, match="does not support"):
        await publish(worker, global_steps=2)

    callback = AsyncMock(return_value={"num_tensors": 4})
    composite_hooks.register_composite_mode_hooks("test", composite_hooks.CompositeModeHooks(publish_weights=callback))
    assert await publish(worker, global_steps=3) == {"num_tensors": 4}
    callback.assert_awaited_once_with(worker, global_steps=3)


def test_composite_loss_preserves_default_and_binds_actor_config(monkeypatch):
    monkeypatch.setattr(composite_hooks, "_COMPOSITE_MODE_HOOKS", {})
    config = SimpleNamespace(model_config={})
    resolve = ActorRolloutRefWorker._composite_loss_or_default
    default = object()
    assert resolve(config, default) is default
    config.model_config["composite_mode"] = "test"
    composite_hooks.register_composite_mode_hooks(
        "test", composite_hooks.CompositeModeHooks(loss_fn=lambda config: config)
    )
    assert resolve(config, default)() is config


def test_unregistered_mode_is_not_an_opt_out():
    assert composite_hooks.get_composite_mode_hooks({}) is None
    with pytest.raises(ValueError, match="bagel_cor"):
        composite_hooks.get_composite_mode_hooks({"composite_mode": "bagel_cor"})


@pytest.mark.parametrize("strategy", ["fsdp", "veomni"])
def test_actor_diffusion_config_is_normalized_at_construction(strategy):
    from verl_omni.workers.config.omni.actor import DiffusionLossConfig, OmniActorConfig, OmniVeOmniActorConfig

    cls = OmniActorConfig if strategy == "fsdp" else OmniVeOmniActorConfig
    args = dict(strategy=strategy, rollout_n=2, ppo_micro_batch_size_per_gpu=1)
    assert cls(**args).diffusion_loss is None
    actor = cls(**args, diffusion_loss={"clip_ratio": 0.02})
    assert isinstance(actor.diffusion_loss, DiffusionLossConfig)
    assert actor.diffusion_loss.clip_ratio == 0.02


def test_diffusion_config_defaults_and_frozen_policy():
    from verl_omni.workers.config.diffusion.model import DiffusionModelConfig
    from verl_omni.workers.config.diffusion.rollout import DiffusionPipelineConfig

    with pytest.raises(ValueError, match="requires composite_mode"):
        DiffusionModelConfig(corl_no_optimizer_step=True)
    assert DiffusionPipelineConfig().cfg_interval == [0.0, 1.0]


def test_pipeline_config_rejects_explicit_null_cfg_interval():
    from hydra.errors import InstantiationException
    from omegaconf import OmegaConf
    from verl.utils.config import omega_conf_to_dataclass

    config = OmegaConf.create(
        "_target_: verl_omni.workers.config.diffusion.DiffusionPipelineConfig\ncfg_interval: null"
    )
    with pytest.raises(InstantiationException, match="cfg_interval cannot be null"):
        omega_conf_to_dataclass(config)
