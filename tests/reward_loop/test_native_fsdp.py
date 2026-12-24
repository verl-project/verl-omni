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
"""Ray integration tests for sharded reward models."""

import dataclasses
import os

import pytest
import ray

from tests.reward_loop.test_native_fsdp_integration_on_cpu import config
from verl_omni.reward_loop import native_fsdp, reward_loop
from verl_omni.reward_loop.reward_model import MultiRewardModelManager
from verl_omni.workers.config.reward import parse_reward_model_config


def test_cpu_rank_startup_rollback_and_replica_budget(monkeypatch):
    class Worker:
        def __init__(self, *args):
            if args[0] == "broken" and os.environ.get("RANK") == "1":
                raise RuntimeError("rank initialization failed")

        def status(self):
            return ray.get_runtime_context().get_assigned_resources()["CPU"]

        def ready(self):
            return self.status()

    monkeypatch.setattr(native_fsdp, "PickScoreFSDPRank", Worker)
    monkeypatch.setattr(reward_loop, "OmniFSDPRewardLoopWorker", Worker)
    cfg = config()
    cfg.reward.reward_model.enable_resource_pool = False
    cfg.reward.models.pickscore.placement = {
        "resource": "cpu",
        "replica_groups": [[3, 1], [0, 2]],
        "cpus_per_worker": 2,
    }

    def make_manager():
        manager = object.__new__(reward_loop.OmniRewardLoopManager)
        manager.multi_reward_model_manager = MultiRewardModelManager(cfg)
        return manager

    manager = make_manager()
    model = parse_reward_model_config("pickscore", cfg.reward.models.pickscore)
    spec = manager.multi_reward_model_manager.reward_model_specs["pickscore"]

    @ray.remote(num_cpus=1)
    class Controller:
        def check_capacity(self):
            with pytest.raises(ValueError, match="requires 10 CPUs.*only 9 remain after reserving 1"):
                make_manager()._create_fsdp_workers(cfg, spec, model)

    assert not ray.is_initialized()
    ray.init(address="local", num_cpus=10, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        broken = make_manager()
        with pytest.raises(ExceptionGroup) as failure:
            broken._create_fsdp_workers(cfg, spec, dataclasses.replace(model, model_path="broken"))
        assert isinstance(failure.value.exceptions[0], ray.exceptions.RayActorError)
        assert "rank initialization failed" in str(failure.value.exceptions[0])
        failed_ranks = broken.multi_reward_model_manager.models["pickscore"].rank_workers
        assert len(failed_ranks) == 2
        for rank in failed_ranks:
            with pytest.raises(ray.exceptions.ActorDiedError):
                ray.get(rank.__ray_ready__.remote(), timeout=10)
        controller = Controller.remote()
        ray.get(controller.check_capacity.remote(), timeout=model.fsdp.timeout)
        ray.kill(controller)
        facades = manager._create_fsdp_workers(cfg, spec, model)
        ranks = manager.multi_reward_model_manager.models["pickscore"].rank_workers
        assert ray.get([actor.status.remote() for actor in ranks], timeout=10) == [2, 2, 2, 2]
        assert ray.get([actor.ready.remote() for actor in facades], timeout=10) == [1, 1]
    finally:
        ray.shutdown()
