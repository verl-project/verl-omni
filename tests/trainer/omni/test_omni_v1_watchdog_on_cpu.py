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
"""Watchdog behavior at the Omni V1 metric reduction boundary."""

from unittest.mock import Mock, patch

import pytest
from hydra import compose, initialize_config_module
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync

from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync
from verl_omni.trainer.omni.ray_omni_trainer_colocate_async import OmniPPOTrainerColocateAsync
from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync


def _config(*options, config_name="omni_trainer"):
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        return compose(config_name=config_name, overrides=[f"trainer.v1.watchdog.{opt}" for opt in options])


@pytest.fixture
def parent():
    def init(trainer, config):
        trainer.config = config

    with (
        patch.object(PPOTrainer, "__init__", autospec=True, side_effect=init),
        patch.object(PPOTrainer, "_compute_metrics"),
    ):
        yield PPOTrainer


@pytest.fixture(params=["omni_trainer", "omni_megatron_trainer"])
def config_name(request):
    return request.param


@patch("verl_omni.trainer.utils.training_watchdog.TrainingWatchdog")
def test_defaults_disabled_and_invalid_enabled(constructor, parent, config_name):
    config = _config(config_name=config_name)
    cfg = config.trainer.v1.watchdog
    assert cfg.enabled is False and cfg.enable_nonfinite_grad is True and cfg.max_staleness is None
    assert "enable_reward_zero_grad" not in cfg and "enable_ratio_out_of_bounds" not in cfg
    metric_data, metrics = {}, {"actor/grad_norm": 1.0}
    trainer = OmniPPOTrainerSync(config)
    parent.__init__.assert_called_once_with(trainer, config)
    trainer._compute_metrics(None, metric_data, metrics, {}, 7, 1)
    parent._compute_metrics.assert_called_once_with(None, metric_data, metrics, {}, 7, 1)
    assert trainer._training_watchdog is None and metrics == {"actor/grad_norm": 1.0}
    with pytest.raises(ValueError, match="trainer.v1.watchdog.enabled must be a boolean"):
        OmniPPOTrainerSync(_config('enabled="yes"', config_name=config_name))
    assert parent.__init__.call_count == 2 and not constructor.called


def test_nonfinite_grad_fires_after_super_compute_metrics(parent, caplog, config_name):
    def reduce_metrics(batch, metric_data, metrics, timing, step, epoch):
        assert metrics == {}
        metrics.update({"actor/grad_norm": float("nan"), "actor/ratio_mean": 10.0})
        rewards = {"zero_std_ratio": 1.0, "std_mean": 0.0, "group_size": 2.0}
        metrics.update({f"critic/rewards/{key}": value for key, value in rewards.items()})

    parent._compute_metrics.side_effect = reduce_metrics
    metric_data, metrics = {}, {}
    trainer = OmniPPOTrainerSync(_config("enabled=true", config_name=config_name))
    watchdog = trainer._training_watchdog
    assert watchdog.enable_reward_zero_grad is False and watchdog.enable_ratio_out_of_bounds is False
    trainer._compute_metrics(None, metric_data, metrics, {}, 42, 1)
    parent._compute_metrics.assert_called_once_with(None, metric_data, metrics, {}, 42, 1)
    warning = "Training watchdog rule=nonfinite_grad step=42"
    assert any(record.levelname == "WARNING" and warning in record.getMessage() for record in caplog.records)
    assert metrics["watchdog/alerts"] == metrics["watchdog/coverage/nonfinite_grad"] == 1.0
    assert metrics["watchdog/coverage/reward_zero_grad"] == metrics["watchdog/coverage/ratio_out_of_bounds"] == 0.0
    assert metrics["watchdog/processing_time_s"] >= 0


@pytest.mark.parametrize(
    "trainer_cls,base",
    [
        (OmniPPOTrainerSync, PPOTrainer),
        (OmniPPOTrainerColocateAsync, PPOTrainerColocateAsync),
        (OmniPPOTrainerSeparateAsync, PPOTrainerSeparateAsync),
    ],
)
def test_staleness_and_fit_reset(parent, caplog, monkeypatch, trainer_cls, base):
    monkeypatch.setattr(PPOTrainerSeparateAsync, "__init__", parent.__init__)
    monkeypatch.setattr(base, "on_train_begin", Mock())
    trainer = trainer_cls(_config("enabled=true", "max_staleness=2", "warmup_steps=1", "window_size=1"))
    for start in (1, 100):
        trainer.on_train_begin()
        for step in (start, start + 1):
            data = {"training/off_policy/trajectory_staleness_worst/max": 3.0}
            trainer._compute_metrics(None, {}, data, {}, step, 1)
            assert data["watchdog/warmup_remaining"] == 0.0 and data["watchdog/coverage/trajectory_staleness"] == 1.0
            assert data["watchdog/alerts"] == float(step > start)
    assert base.on_train_begin.call_count == 2 and caplog.text.count("rule=trajectory_staleness") == 2
