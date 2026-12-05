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

from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from verl.workers.config.rollout import CheckpointEngineConfig

from verl_omni.workers.checkpoint_engine import OmniCheckpointEngineManager


@pytest.mark.parametrize(
    ("pause_options", "reject_request"),
    [
        pytest.param({}, False, id="default"),
        pytest.param({"pause_mode": "abort"}, False, id="explicit-abort"),
        pytest.param({"pause_mode": "keep"}, True, id="reject-request"),
    ],
)
def test_abort_replicas_aborts_requests(pause_options: dict[str, str], reject_request: bool) -> None:
    replica = SimpleNamespace(abort_all_requests=AsyncMock(), pause_generation=AsyncMock())
    manager = OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), [replica], **pause_options)
    with closing(manager):
        manager.abort_replicas(reject_request=reject_request)

    replica.abort_all_requests.assert_awaited_once_with(reject_request=reject_request)
    replica.pause_generation.assert_not_called()


@pytest.mark.asyncio
async def test_abort_replicas_keeps_requests() -> None:
    replicas = [SimpleNamespace(abort_all_requests=AsyncMock(), pause_generation=AsyncMock()) for _ in range(2)]
    manager = OmniCheckpointEngineManager(
        config=CheckpointEngineConfig(), actor_wg=object(), replicas=replicas, pause_mode="keep"
    )
    with closing(manager):
        await manager.abort_replicas()

    for replica in replicas:
        replica.pause_generation.assert_awaited_once_with(mode="keep")
        replica.abort_all_requests.assert_not_called()


def test_checkpoint_engine_manager_rejects_invalid_pause_mode() -> None:
    with pytest.raises(ValueError, match="pause_mode must be 'abort' or 'keep'"):
        OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), [], pause_mode="invalid").close()


def _manager_with_actor(actor_wg):
    manager = object.__new__(OmniCheckpointEngineManager)
    manager.actor_wg = actor_wg
    return manager


def test_lora_probe_allows_backend_without_capability():
    manager = _manager_with_actor(object())

    assert manager._fetch_actor_lora_peft_config() is None


def test_lora_probe_returns_first_configured_actor_result():
    expected = {"r": 8, "lora_alpha": 16}

    class ActorWorkerGroup:
        def get_lora_peft_config(self):
            return [None, expected]

    manager = _manager_with_actor(ActorWorkerGroup())

    assert manager._fetch_actor_lora_peft_config() is expected


def test_lora_probe_propagates_genuine_actor_failure():
    class ActorWorkerGroup:
        def get_lora_peft_config(self):
            raise RuntimeError("actor RPC failed")

    manager = _manager_with_actor(ActorWorkerGroup())

    with pytest.raises(RuntimeError, match="actor RPC failed"):
        manager._fetch_actor_lora_peft_config()
