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
"""Verify the diffusion actor's PyTorch policy during a worker update."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict

from verl_omni.utils.distributed.determinism import prepare_determinism
from verl_omni.workers import engine_workers


@pytest.mark.parametrize(
    "strategy, strict, initial, fail",
    [
        ("fsdp2", False, "default", False),
        ("fsdp2", False, "warn", False),
        ("fsdp", True, "warn", False),
        ("fsdp2", True, "warn", False),
        ("fsdp2", True, "warn", True),
        ("fsdp2", True, "default", True),
        ("fsdp2", True, "error", False),
    ],
)
def test_actor_update_scopes_determinism(monkeypatch, strategy, strict, initial, fail):
    config_dir = Path(__file__).resolve().parents[2] / "verl_omni/trainer/config"
    overrides = [f"actor_rollout_ref.actor.strategy={strategy}"]
    if initial != "default" or strict:
        overrides += ["trainer.determinism.enable=true", "trainer.determinism.seed=42"]
    if strict:
        overrides.append("trainer.determinism.strict_actor=true")
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(config_name="diffusion_trainer", overrides=overrides)
    prepare_determinism(config)
    roles = config.actor_rollout_ref
    assert "strict_deterministic_algorithms" not in roles.ref
    assert "strict_deterministic_algorithms" not in roles.rollout

    monkeypatch.setattr(engine_workers.Worker, "__init__", lambda self: setattr(self, "_rank", 0))
    monkeypatch.setattr(engine_workers, "DistProfiler", lambda **kwargs: None)
    worker = engine_workers.ActorRolloutRefWorker(roles, role="actor_rollout_ref")
    worker.actor = Mock()

    def train_mini_batch(data):
        assert torch.are_deterministic_algorithms_enabled() == (strict or initial != "default")
        assert torch.is_deterministic_algorithms_warn_only_enabled() == (not strict and initial == "warn")
        if fail:
            raise RuntimeError("unsupported operation")
        return data

    worker.actor.train_mini_batch.side_effect = train_mini_batch
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.set_deterministic_debug_mode(initial)
        before = torch.get_deterministic_debug_mode()
        data = TensorDict({}, batch_size=[])
        if fail:
            with pytest.raises(RuntimeError, match="unsupported operation"):
                worker.update_actor(data)
        else:
            worker.update_actor(data)
        worker.actor.train_mini_batch.assert_called_once()
        assert torch.get_deterministic_debug_mode() == before
    finally:
        torch.set_deterministic_debug_mode(previous)
