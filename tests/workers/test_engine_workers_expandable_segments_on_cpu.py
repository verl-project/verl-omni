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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, sentinel

import pytest

import verl_omni.workers.engine_workers as ew
from verl_omni.utils.misc.config import LoRASettings


@pytest.fixture
def worker_and_allocator(monkeypatch):
    set_segments = Mock()
    monkeypatch.setattr(ew, "set_expandable_segments", set_segments)
    monkeypatch.setattr(ew, "log_gpu_memory_usage", Mock())
    monkeypatch.setattr(ew, "get_torch_device", Mock())

    worker = object.__new__(ew.ActorRolloutRefWorker)
    worker.actor = SimpleNamespace(
        engine=SimpleNamespace(
            get_lora_peft_config=Mock(return_value=None),
            get_per_tensor_param=Mock(return_value=(sentinel.weights, None)),
            is_param_offload_enabled=False,
        )
    )
    worker.rollout = SimpleNamespace(resume=AsyncMock(), update_weights=AsyncMock())
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(free_cache_engine=True, checkpoint_engine=SimpleNamespace(backend="naive"))
    )
    worker.checkpoint_engine = SimpleNamespace(send_weights=AsyncMock())
    worker.lora_settings = LoRASettings(
        rank=0, alpha=16, adapter_path=None, merge=False, adapters=("default",), enabled=False
    )
    worker.base_sync_done = False
    worker.layered_summon = False
    worker.rollout_adapter = "default"
    worker._rank = 0
    return worker, set_segments


def test_naive_update_restores_expandable_segments(worker_and_allocator):
    worker, set_segments = worker_and_allocator
    states_during_sync = []
    worker.rollout.update_weights.side_effect = lambda *a, **kw: states_during_sync.append(
        list(set_segments.call_args_list)
    )

    asyncio.run(worker.update_weights(global_steps=7))

    assert states_during_sync == [[call(False)]]
    assert set_segments.call_args_list == [call(False), call(True)]
    assert worker.base_sync_done is True
    worker.rollout.update_weights.assert_awaited_once_with(
        sentinel.weights, peft_config=None, base_sync_done=True, global_steps=7
    )
    assert worker.rollout.resume.await_args_list == [call(tags=["weights"]), call(tags=["kv_cache"])]


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_naive_update_error_restores_expandable_segments(worker_and_allocator, error_type):
    worker, set_segments = worker_and_allocator
    error = error_type("weight sync interrupted")

    async def fail_during_sync(weights, *, peft_config, base_sync_done, global_steps):
        assert weights is sentinel.weights
        assert peft_config is None and base_sync_done is True and global_steps is None
        assert set_segments.call_args_list == [call(False)]
        raise error

    worker.rollout.update_weights.side_effect = fail_during_sync

    with pytest.raises(error_type) as raised:
        asyncio.run(worker.update_weights(mode="naive"))

    assert raised.value is error
    assert set_segments.call_args_list == [call(False), call(True)]
    assert worker.base_sync_done is False


def test_non_naive_update_leaves_expandable_segments_untouched(worker_and_allocator):
    worker, set_segments = worker_and_allocator

    asyncio.run(worker.update_weights(global_steps=7, mode="nccl"))

    worker.checkpoint_engine.send_weights.assert_awaited_once_with(sentinel.weights, global_steps=7)
    worker.rollout.resume.assert_not_awaited()
    set_segments.assert_not_called()
