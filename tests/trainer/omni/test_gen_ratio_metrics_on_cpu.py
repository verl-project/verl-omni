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
"""Generation ratio moments for ordinary actor updates."""

import pytest


def test_ordinary_actor_update_finalizes_ratio_moments(monkeypatch):
    from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer, PPOTrainer

    def update(self, batch, metrics):
        metrics.update({"actor/gen/ratio_mean": 1.0, "actor/gen/ratio_square_mean": 1.0001})
        return batch

    monkeypatch.setattr(PPOTrainer, "_update_actor", update)

    class Trainer(OmniPPOTrainer):
        def on_sample_end(self, *args, **kwargs):
            pass

        def on_step_end(self, *args, **kwargs):
            pass

    trainer = object.__new__(Trainer)
    trainer.config = {}
    batch, metrics = object(), {}
    assert trainer._update_actor(batch, metrics) is batch
    assert metrics["actor/gen/ratio_std"] == pytest.approx(0.01)
