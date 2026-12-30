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
import logging
from collections.abc import Coroutine
from contextlib import closing
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from verl.checkpoint_engine import base as checkpoint_engine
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fail_resume", "cancel_during_resume"),
    [
        pytest.param(False, False, id="rollback-succeeds"),
        pytest.param(True, False, id="rollback-fails"),
        pytest.param(False, True, id="caller-cancelled-during-rollback"),
    ],
)
async def test_abort_replicas_keep_rolls_back_after_all_pause_attempts_settle(
    fail_resume: bool, cancel_during_resume: bool, caplog: pytest.LogCaptureFixture
) -> None:
    second_pause_failed = asyncio.Event()
    allow_first_pause_to_settle = asyncio.Event()
    first_pause_settled = asyncio.Event()
    resume_started = asyncio.Event()
    allow_resumes_to_finish = asyncio.Event()
    pause_error = TimeoutError("pause barrier timed out")
    resume_error = RuntimeError("dead replica") if fail_resume else None
    resume_after_pause: list[bool] = []

    async def pause_first(*, mode: str) -> None:
        assert mode == "keep"
        await allow_first_pause_to_settle.wait()
        first_pause_settled.set()

    def mark_second_pause_done(_: asyncio.Task[None]) -> None:
        second_pause_failed.set()

    async def pause_second(*, mode: str) -> None:
        assert mode == "keep"
        task = asyncio.current_task()
        assert task is not None
        task.add_done_callback(mark_second_pause_done)
        raise pause_error

    async def resume_replica(error: RuntimeError | None = None) -> None:
        pause_settled = first_pause_settled.is_set()
        resume_started.set()
        await allow_resumes_to_finish.wait()
        resume_after_pause.append(pause_settled)
        if error is not None:
            raise error

    replicas = [
        SimpleNamespace(
            pause_generation=AsyncMock(side_effect=pause_first), resume_generation=AsyncMock(side_effect=resume_replica)
        ),
        SimpleNamespace(
            pause_generation=AsyncMock(side_effect=pause_second),
            resume_generation=AsyncMock(side_effect=partial(resume_replica, resume_error)),
        ),
    ]
    manager = OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), replicas, pause_mode="keep")
    with closing(manager):
        pause_task = asyncio.create_task(manager.abort_replicas())
        try:
            await asyncio.wait_for(second_pause_failed.wait(), timeout=5)
            allow_first_pause_to_settle.set()
            if cancel_during_resume:
                await asyncio.wait_for(resume_started.wait(), timeout=5)
                for _ in range(2):
                    assert pause_task.cancel()
                    await asyncio.sleep(0)
                    assert not pause_task.done()
        finally:
            allow_first_pause_to_settle.set()
            allow_resumes_to_finish.set()
        with pytest.raises(TimeoutError, match="pause barrier timed out") as error:
            await asyncio.wait_for(pause_task, timeout=5)

    assert error.value is pause_error
    assert resume_after_pause == [True, True]
    for replica in replicas:
        replica.pause_generation.assert_awaited_once_with(mode="keep")
        replica.resume_generation.assert_awaited_once_with()
    rollback_warnings = [
        record.args
        for record in caplog.records
        if record.name == OmniCheckpointEngineManager.__module__ and record.levelno == logging.WARNING
    ]
    assert rollback_warnings == ([(1, resume_error)] if fail_resume else [])


@pytest.mark.asyncio
async def test_abort_replicas_keep_rolls_back_after_sync_resume_failure(caplog: pytest.LogCaptureFixture) -> None:
    pause_error = TimeoutError("pause barrier timed out")
    resume_error = RuntimeError("sync submit boom")
    first_resume = Mock(side_effect=resume_error)
    second_resume = AsyncMock()
    replicas = [
        SimpleNamespace(pause_generation=AsyncMock(), resume_generation=first_resume),
        SimpleNamespace(pause_generation=AsyncMock(side_effect=pause_error), resume_generation=second_resume),
    ]
    manager = OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), replicas, pause_mode="keep")
    with closing(manager), pytest.raises(TimeoutError, match="pause barrier timed out") as error:
        await manager.abort_replicas()

    assert error.value is pause_error
    first_resume.assert_called_once_with()
    second_resume.assert_awaited_once_with()
    assert (
        OmniCheckpointEngineManager.__module__,
        logging.WARNING,
        f"Failed to resume replica 0 after keep-pause failure: {resume_error!r}",
    ) in caplog.record_tuples


@pytest.mark.asyncio
async def test_abort_replicas_keep_resumes_original_replicas_on_caller_cancellation() -> None:
    first_pause_settled = asyncio.Event()
    second_pause_started = asyncio.Event()
    second_pause_cancelled = asyncio.Event()
    allow_second_pause_to_settle = asyncio.Event()
    second_pause_settled = asyncio.Event()
    resume_started = asyncio.Event()
    allow_resumes_to_finish = asyncio.Event()
    resumed_after_pauses_settled: list[bool] = []

    async def pause_first(*, mode: str) -> None:
        first_pause_settled.set()

    async def pause_second(*, mode: str) -> None:
        second_pause_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            second_pause_cancelled.set()
            await allow_second_pause_to_settle.wait()
            second_pause_settled.set()
            raise

    async def resume_replica() -> None:
        pauses_settled = first_pause_settled.is_set() and second_pause_settled.is_set()
        resume_started.set()
        await allow_resumes_to_finish.wait()
        resumed_after_pauses_settled.append(pauses_settled)

    replicas = tuple(
        SimpleNamespace(
            pause_generation=AsyncMock(side_effect=pause), resume_generation=AsyncMock(side_effect=resume_replica)
        )
        for pause in (pause_first, pause_second)
    )
    replacement = SimpleNamespace(pause_generation=AsyncMock(), resume_generation=AsyncMock())
    manager = OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), list(replicas), pause_mode="keep")
    with closing(manager):
        pause_task = asyncio.create_task(manager.abort_replicas())
        try:
            await asyncio.wait_for(asyncio.gather(first_pause_settled.wait(), second_pause_started.wait()), timeout=5)
            manager.replicas[:] = [replacement]
            assert pause_task.cancel("original cancellation")
            await asyncio.wait_for(second_pause_cancelled.wait(), timeout=5)
            for _ in range(2):
                assert pause_task.cancel("cancellation while settling")
                await asyncio.sleep(0)
                assert not resume_started.is_set()
            allow_second_pause_to_settle.set()
            await asyncio.wait_for(resume_started.wait(), timeout=5)
            for _ in range(2):
                assert pause_task.cancel("cancellation while resuming")
                await asyncio.sleep(0)
                assert not pause_task.done()
        finally:
            allow_second_pause_to_settle.set()
            allow_resumes_to_finish.set()
        with pytest.raises(asyncio.CancelledError, match="^original cancellation$"):
            await asyncio.wait_for(pause_task, timeout=5)

    assert resumed_after_pauses_settled == [True, True]
    for replica in replicas:
        replica.pause_generation.assert_awaited_once_with(mode="keep")
        replica.resume_generation.assert_awaited_once_with()
    replacement.pause_generation.assert_not_called()
    replacement.resume_generation.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cancel_pause", "rollback_error"),
    [
        pytest.param(False, None, id="rollback-succeeds"),
        pytest.param(False, RuntimeError("manager actor died"), id="rollback-fails"),
        pytest.param(True, None, id="pause-cancelled-while-rollback-pending"),
    ],
)
async def test_abort_replicas_keep_rolls_back_the_pool_after_a_failed_pause(
    cancel_pause: bool, rollback_error: RuntimeError | None, caplog: pytest.LogCaptureFixture
) -> None:
    pause_error: BaseException = (
        asyncio.CancelledError("pause cancelled") if cancel_pause else TimeoutError("pause timed out")
    )
    resume_started = asyncio.Event()
    allow_resume_to_finish = asyncio.Event()
    resumes_finished: list[bool] = []

    async def pause(*, mode: str) -> None:
        assert mode == "keep"
        raise pause_error

    async def resume() -> None:
        resume_started.set()
        await allow_resume_to_finish.wait()
        resumes_finished.append(True)
        if rollback_error is not None:
            raise rollback_error

    pool = SimpleNamespace(
        name="standalone",
        pause_generation=AsyncMock(side_effect=pause),
        resume_generation=AsyncMock(side_effect=resume),
    )
    manager = OmniCheckpointEngineManager(CheckpointEngineConfig(), object(), rollout=pool, pause_mode="keep")
    with closing(manager):
        abort_task = asyncio.create_task(manager.abort_replicas())
        try:
            await asyncio.wait_for(resume_started.wait(), timeout=5)
            if cancel_pause:
                for _ in range(2):
                    assert abort_task.cancel("cancellation while rolling back")
                    await asyncio.sleep(0)
                    assert not abort_task.done()
        finally:
            allow_resume_to_finish.set()
        with pytest.raises(type(pause_error)):
            await asyncio.wait_for(abort_task, timeout=5)

    assert resumes_finished == [True]
    pool.resume_generation.assert_awaited_once_with()
    rollback_warnings = [
        record.args
        for record in caplog.records
        if record.name == OmniCheckpointEngineManager.__module__ and record.levelno == logging.WARNING
    ]
    assert rollback_warnings == ([("standalone", rollback_error)] if rollback_error else [])


@pytest.mark.asyncio
async def test_update_weights_keeps_requests_paused_through_coupled_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    replica_names = ["replica-0", "replica-1"]
    actor_names = ["actor"]

    async def record(operation: str, worker: str) -> None:
        calls.append((operation, worker))

    async def record_pause(worker: str, *, mode: str) -> None:
        await record(f"pause_generation({mode})", worker)

    class WorkerGroup:
        def __init__(self, workers: list[str]) -> None:
            self.workers = workers
            self.world_size = len(workers)

        def fetch_rollout_layout(self) -> None:
            calls.extend(("fetch_rollout_layout", worker) for worker in self.workers)

        def update_weights(self, *, global_steps: int, mode: str | None = None) -> list[Coroutine[Any, Any, None]]:
            assert global_steps == 7
            assert mode == ("test_coupled" if self.workers == actor_names else None)
            return [record("weight_sync", worker) for worker in self.workers]

        def execute_checkpoint_engine(self, methods: list[str]) -> list[Coroutine[Any, Any, None]]:
            return [record(method, worker) for method, worker in zip(methods, self.workers, strict=True)]

    replicas = [
        SimpleNamespace(
            workers=[name],
            server_handle=None,
            abort_all_requests=AsyncMock(),
            pause_generation=AsyncMock(side_effect=partial(record_pause, name)),
            release_kv_cache=AsyncMock(side_effect=partial(record, "release_kv_cache", name)),
            resume_kv_cache=AsyncMock(side_effect=partial(record, "resume_kv_cache", name)),
            resume_generation=AsyncMock(side_effect=partial(record, "resume_generation", name)),
        )
        for name in replica_names
    ]
    rollout = WorkerGroup(replica_names)
    rollout_worker_group = Mock(return_value=rollout)
    build_process_group = Mock()
    monkeypatch.setattr(checkpoint_engine, "RayWorkerGroup", rollout_worker_group)
    monkeypatch.setattr(OmniCheckpointEngineManager, "build_process_group", build_process_group)
    monkeypatch.setattr(
        checkpoint_engine.CheckpointEngineRegistry,
        "get",
        Mock(return_value=SimpleNamespace(support_publish_weights=False)),
    )
    manager = OmniCheckpointEngineManager(
        CheckpointEngineConfig(backend="test_coupled"), WorkerGroup(actor_names), replicas, pause_mode="keep"
    )
    with closing(manager):
        await manager.update_weights(global_steps=7)

    assert rollout_worker_group.call_args.kwargs["worker_handles"] == replica_names
    build_process_group.assert_called_once_with(rollout)
    assert calls == [
        (operation, worker)
        for operation, workers in [
            ("pause_generation(keep)", replica_names),
            ("release_kv_cache", replica_names),
            ("fetch_rollout_layout", replica_names),
            ("weight_sync", actor_names + replica_names),
            ("finalize", actor_names + replica_names),
            ("resume_kv_cache", replica_names),
            ("resume_generation", replica_names),
        ]
        for worker in workers
    ]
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
