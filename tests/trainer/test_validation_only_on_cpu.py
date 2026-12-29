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
"""Validation-only runs must not consume a training batch."""

from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
    CompositePolicyGradientRayTrainer,
    DirectPreferenceRayTrainer,
    PolicyGradientRayTrainer,
)
from verl_omni.trainer.omni.ray_omni_trainer import OmniDirectPreferenceRayTrainer


@pytest.mark.parametrize(
    "trainer_cls",
    [
        PolicyGradientRayTrainer,
        DirectPreferenceRayTrainer,
        CompositePolicyGradientRayTrainer,
        OmniDirectPreferenceRayTrainer,
    ],
)
def test_val_only_without_pre_training_validation(trainer_cls, monkeypatch):
    monkeypatch.setattr("verl.utils.logger.tracking.Tracking", MagicMock())
    monkeypatch.setattr("verl_omni.trainer.omni.ray_omni_trainer.Tracking", MagicMock())
    trainer = MagicMock()
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
                "val_before_train": False,
                "val_only": True,
                "total_epochs": 1,
            },
            "global_profiler": {"steps": None},
        }
    )
    trainer.total_training_steps = 1
    trainer.train_dataloader.__len__.return_value = 1
    trainer.train_dataloader.__iter__.side_effect = AssertionError("unexpected training batch")
    trainer._has_old_adapter = False
    trainer._validate.return_value = {"validation": 1}

    trainer_cls.fit(trainer)

    trainer._validate.assert_called_once_with()
    trainer.train_dataloader.__iter__.assert_not_called()
    assert trainer.global_steps == 0
