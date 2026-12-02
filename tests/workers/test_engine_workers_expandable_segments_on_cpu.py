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
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch

import verl_omni.workers.engine_workers as ew
from verl_omni.utils.config import LoRASettings


def _make_worker(*, lora=False):
    worker = object.__new__(ew.ActorRolloutRefWorker)
    peft_config = {"r": 8} if lora else None
    weights = [("weight", torch.zeros(1))]
    worker.actor = SimpleNamespace(
        engine=SimpleNamespace(
            get_lora_peft_config=Mock(return_value=peft_config),
            get_per_tensor_param=Mock(return_value=(weights, peft_config)),
            is_param_offload_enabled=lora,
            to=Mock(),
        )
    )
    worker.rollout = SimpleNamespace(
        resume=AsyncMock(),
        release=AsyncMock(),
        update_weights=AsyncMock(),
        _execute_method=AsyncMock(return_value=None),
        zmq_handle="ipc:///tmp/test-expandable-segments.sock",
        use_shm=False,
    )
    worker.config = SimpleNamespace(
        rollout=SimpleNamespace(
            free_cache_engine=True,
            checkpoint_engine=SimpleNamespace(backend="naive", update_weights_bucket_megabytes=16),
        )
    )
    worker.checkpoint_engine = SimpleNamespace(send_weights=AsyncMock())
    worker.lora_settings = LoRASettings(
        rank=8 if lora else 0, alpha=16, adapter_path=None, merge=False, adapters=("default",), enabled=lora
    )
    worker.base_sync_done = lora
    worker.layered_summon = False
    worker.rollout_adapter = "default"
    worker._rank = 0
    worker._zmq_update_seq = 0
    return worker


@pytest.fixture
def set_segments(monkeypatch):
    setter = Mock()
    monkeypatch.setattr(ew, "set_expandable_segments", setter)
    monkeypatch.setattr(ew, "log_gpu_memory_usage", Mock())
    monkeypatch.setattr(ew, "get_torch_device", Mock(return_value=Mock(is_available=Mock(return_value=False))))
    return setter


def test_naive_update_restores_expandable_segments(set_segments):
    worker = _make_worker()

    asyncio.run(worker.update_weights(mode="naive", global_steps=7))

    assert set_segments.call_args_list == [call(False), call(True)]
    assert worker.base_sync_done is True
    worker.rollout.update_weights.assert_awaited_once()
    assert worker.rollout.resume.await_args_list == [call(tags=["weights"]), call(tags=["kv_cache"])]
    worker.rollout.release.assert_not_awaited()


def test_naive_update_failure_restores_expandable_segments(set_segments):
    worker = _make_worker()
    worker.rollout.update_weights.side_effect = RuntimeError("weight sync failed")

    with pytest.raises(RuntimeError, match="weight sync failed"):
        asyncio.run(worker.update_weights(mode="naive", global_steps=7))

    assert set_segments.call_args_list == [call(False), call(True)]
    assert worker.base_sync_done is False
    worker.rollout.update_weights.assert_awaited_once()
    worker.rollout.resume.assert_awaited_once_with(tags=["weights"])


def test_naive_resume_failure_restores_expandable_segments(set_segments):
    worker = _make_worker()
    worker.rollout.resume.side_effect = RuntimeError("weight resume failed")

    with pytest.raises(RuntimeError, match="weight resume failed"):
        asyncio.run(worker.update_weights(mode="naive", global_steps=7))

    assert set_segments.call_args_list == [call(False), call(True)]
    assert worker.base_sync_done is False
    worker.rollout.update_weights.assert_not_called()
    worker.rollout.resume.assert_awaited_once_with(tags=["weights"])


def test_lora_ipc_failure_drains_overlapping_offload_before_restoring_expandable_segments(monkeypatch, set_segments):
    worker = _make_worker(lora=True)
    worker.actor.engine.is_param_offload_enabled = False

    async def fail_during_offload():
        loop = asyncio.get_running_loop()
        offload_started = asyncio.Event()
        ipc_failed = asyncio.Event()
        release_offload = threading.Event()
        offload_finished = threading.Event()

        def offload(_timings):
            loop.call_soon_threadsafe(offload_started.set)
            assert release_offload.wait(5), "offload was not released"
            offload_finished.set()

        async def execute(_method, *, non_block, kwargs):
            await offload_started.wait()
            ipc_failed.set()
            raise RuntimeError("IPC update failed")

        def check_allocator_restore(enabled):
            if enabled:
                assert offload_finished.is_set(), "allocator restored before actor offload finished"

        monkeypatch.setattr(worker, "_offload_actor_and_empty_cache", offload)
        worker.rollout._execute_method.side_effect = execute
        set_segments.side_effect = check_allocator_restore
        worker_task = asyncio.create_task(worker.update_weights(mode="naive", global_steps=7))
        try:
            await asyncio.wait_for(ipc_failed.wait(), timeout=5)
            assert not worker_task.done()
            set_segments.assert_called_once_with(False)
        finally:
            release_offload.set()
        with pytest.raises(RuntimeError, match="IPC update failed"):
            await worker_task

    asyncio.run(fail_during_offload())

    assert set_segments.call_args_list == [call(False), call(True)]
    worker.rollout.resume.assert_awaited_once_with(tags=["weights"])


def test_lora_update_cancellation_releases_rollout_and_restores_expandable_segments(monkeypatch, set_segments):
    worker = _make_worker(lora=True)

    async def cancel_during_send():
        send_started = asyncio.Event()

        async def send(weights):
            send_started.set()
            await asyncio.Future()

        sender = SimpleNamespace(async_send_weights=AsyncMock(side_effect=send))
        monkeypatch.setattr(ew, "BucketedWeightSender", Mock(return_value=sender))
        worker.rollout.release.side_effect = lambda: set_segments.assert_called_once_with(False)
        worker_task = asyncio.create_task(worker.update_weights(mode="naive", global_steps=7))
        send_started_task = asyncio.create_task(send_started.wait())
        try:
            done, _ = await asyncio.wait(
                {send_started_task, worker_task}, timeout=5, return_when=asyncio.FIRST_COMPLETED
            )
            if worker_task in done:
                await worker_task
                pytest.fail("worker exited before cancellation")
            assert send_started_task in done, "LoRA weight send did not start"
        finally:
            send_started_task.cancel()
            await asyncio.gather(send_started_task, return_exceptions=True)
        worker_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker_task

    asyncio.run(cancel_during_send())

    worker.rollout.resume.assert_awaited_once_with(tags=["weights", "kv_cache"])
    worker.rollout.release.assert_awaited_once_with()
    assert set_segments.call_args_list == [call(False), call(True)]


def test_non_naive_update_leaves_expandable_segments_untouched(set_segments):
    worker = _make_worker()

    asyncio.run(worker.update_weights(mode="nccl", global_steps=7))

    weights, _ = worker.actor.engine.get_per_tensor_param.return_value
    worker.checkpoint_engine.send_weights.assert_awaited_once_with(weights, global_steps=7)
    worker.rollout.resume.assert_not_awaited()
    set_segments.assert_not_called()
