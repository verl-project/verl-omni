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
"""CPU tests for the pool routing RPCs the diffusion rollout manager adds to verl's."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from verl.workers.rollout.llm_server import RolloutPool

from verl_omni.workers.rollout.replica import DiffusionLLMServerManager


class _Balancer:
    def __init__(self, server_ids):
        self.server_ids = list(server_ids)

    def remove_servers(self, server_ids):
        for server_id in server_ids:
            self.server_ids.remove(server_id)


def _manager():
    manager = DiffusionLLMServerManager.__new__(DiffusionLLMServerManager)
    standalone = RolloutPool(
        name=DiffusionLLMServerManager.STANDALONE_POOL,
        replicas=[SimpleNamespace(abort_all_requests=AsyncMock(), sleep=AsyncMock())],
        rollout_config=None,
        server_addresses=["s0", "s1"],
        server_handles=[object(), object()],
    )
    hybrid = RolloutPool(
        name=DiffusionLLMServerManager.HYBRID_POOL,
        replicas=[SimpleNamespace()],
        rollout_config=None,
        server_addresses=["h0"],
        server_handles=[object()],
    )
    manager._pools = {hybrid.name: hybrid, standalone.name: standalone}
    manager._pool_lock = asyncio.Lock()
    manager.global_load_balancer = _Balancer(["h0", "s0", "s1"])
    return manager


def test_unrout_pool_removes_only_the_pools_servers_and_leaves_its_engines_alone():
    manager = _manager()

    asyncio.run(manager.unrout_pool(DiffusionLLMServerManager.STANDALONE_POOL))

    assert manager.global_load_balancer.server_ids == ["h0"]
    for replica in manager._pools[DiffusionLLMServerManager.STANDALONE_POOL].replicas:
        replica.abort_all_requests.assert_not_called()
        replica.sleep.assert_not_called()


def test_unrout_pool_rejects_an_unknown_pool_without_touching_routing():
    manager = _manager()

    with pytest.raises(ValueError, match="Unknown rollout pool"):
        asyncio.run(manager.unrout_pool("missing"))

    assert manager.global_load_balancer.server_ids == ["h0", "s0", "s1"]
