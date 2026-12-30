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
"""Exercise the shared worker's routing flags without starting distributed workers."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.workers import engine_workers

CONFIG_DIR = Path(__file__).resolve().parents[2] / "verl_omni/trainer/config"


@pytest.mark.parametrize(
    "trainer, overrides, enabled",
    [
        ("omni_trainer", ["model_engine=veomni", "actor_rollout_ref.actor.veomni.router_replay.mode=R2"], True),
        ("omni_trainer", ["model_engine=veomni", "actor_rollout_ref.actor.veomni.router_replay.mode=R3"], True),
        ("omni_trainer", ["model_engine=veomni"], False),
        ("omni_trainer", ["model_engine=veomni", "actor_rollout_ref.actor.veomni.router_replay.mode=null"], False),
        ("omni_megatron_trainer", ["actor_rollout_ref.actor.megatron.router_replay.mode=R2"], True),
        ("omni_megatron_trainer", ["actor_rollout_ref.actor.megatron.router_replay.mode=R3"], True),
        ("omni_megatron_trainer", [], False),
        ("diffusion_trainer", ["diffusion/model_engine=veomni_diffusion"], False),
        ("diffusion_trainer", [], False),
    ],
)
def test_worker_routes_replay_only_for_the_actor(monkeypatch, trainer, overrides, enabled):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name=trainer, overrides=overrides).actor_rollout_ref
    monkeypatch.setattr(engine_workers.Worker, "__init__", lambda self: setattr(self, "_rank", 0))
    monkeypatch.setattr(engine_workers, "DistProfiler", lambda **kwargs: None)
    worker = engine_workers.ActorRolloutRefWorker(config, role="actor_rollout_ref")
    worker.actor = Mock()
    worker.ref = Mock()

    data = TensorDict({}, batch_size=[])
    for rpc, expected in (
        (worker.compute_log_prob, True),
        (worker.compute_ref_log_prob, False),
        (worker.update_actor, True),
    ):
        rpc(data)
        assert tu.get_non_tensor_data(data, "enable_routing_replay", default=None) is (expected if enabled else None)
