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
"""Async rollout server lifecycle contract.

Driven by a mocked ``AsyncOmni`` matching the pinned engine API: ``abort``
takes EXTERNAL ids in one batched acked call; ``pause_generation`` never
delivers tokens; diffusion sleep/wake ACKs are not engine-checked.
"""

from __future__ import annotations

import asyncio
import logging
import queue
from argparse import Namespace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest

server_module = pytest.importorskip("verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server")

from verl.workers.rollout.replica import RolloutMode  # noqa: E402

from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer  # noqa: E402
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy  # noqa: E402
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_strategy_base import OmniStrategyBase  # noqa: E402

if TYPE_CHECKING:
    from vllm_omni.entrypoints.async_omni import AsyncOmni

_SUCCESS_ACK = SimpleNamespace(status="SUCCESS")

pytestmark = pytest.mark.asyncio


class _FakeRequestState:
    def __init__(self, request_id: str, external_request_id: str):
        self.request_id = request_id
        self.external_request_id = external_request_id
        self.queue: asyncio.Queue = asyncio.Queue()


def _terminal(request_id: str, token_ids: list[int]):
    """Engine-side abort terminal: real cumulative partial tokens."""
    output = SimpleNamespace(finish_reason="abort", token_ids=list(token_ids))
    return SimpleNamespace(request_id=request_id, engine_outputs=SimpleNamespace(outputs=[output]), finished=True)


class _FakeAsyncOmni:
    def __init__(self, *, states=None, fail_abort=False, sleep_acks=None, wake_acks=None):
        self.request_states: dict[str, _FakeRequestState] = dict(states or {})
        self.fail_abort = fail_abort
        self.sleep_acks = sleep_acks if sleep_acks is not None else [_SUCCESS_ACK]
        self.wake_acks = wake_acks if wake_acks is not None else [_SUCCESS_ACK]
        self.calls: list[str] = []
        self.abort_calls: list = []
        self.pause_calls: list[dict] = []
        self.sleep_calls: list[dict] = []
        self.wake_calls: list[dict] = []
        self.resumed = 0
        self.sleeping_tags = set()
        # Real-shaped handle: the frontend multimodal cache lives on the
        # renderer, so the fake must expose clear_mm_cache_async there.
        self.mm_clears = 0

        async def _clear_mm_cache_async():
            self.mm_clears += 1

        self.renderer = SimpleNamespace(clear_mm_cache_async=_clear_mm_cache_async)
        self.abort_block: asyncio.Event | None = None
        self.late_states: dict[str, _FakeRequestState] | None = None
        self.fail_straggler_abort = False

    async def abort(self, request_ids):
        self.calls.append("abort")
        self.abort_calls.append(list(request_ids) if isinstance(request_ids, list) else [request_ids])
        if self.late_states is not None:
            self.request_states.update(self.late_states)
            self.late_states = None
        if self.abort_block is not None:
            await self.abort_block.wait()
        if self.fail_abort or (self.fail_straggler_abort and len(self.abort_calls) >= 2):
            raise RuntimeError("abort rpc failed")
        ids = request_ids if isinstance(request_ids, list) else [request_ids]
        for state in self.request_states.values():
            if state.external_request_id in ids:
                state.queue.put_nowait(_terminal(state.request_id, token_ids=[7, 8, 9]))

    async def pause_generation(self, **kwargs):
        self.calls.append("pause")
        self.pause_calls.append(kwargs)

    async def sleep(self, stage_ids=None, level=2, mode="abort"):
        self.sleeping_tags = {"weights", "kv_cache"}
        self.calls.append("sleep")
        self.sleep_calls.append({"stage_ids": stage_ids, "level": level, "mode": mode})
        return self.sleep_acks

    async def wake_up(self, stage_ids=None, tags=None):
        self.sleeping_tags.difference_update(tags or {"weights", "kv_cache"})
        self.calls.append("wake_up")
        self.wake_calls.append({"stage_ids": stage_ids, "tags": tags})
        return self.wake_acks

    async def resume_generation(self, stage_ids=None):
        self.resumed += 1

    async def is_sleeping(self):
        return bool(self.sleeping_tags)


def _make_server(engine, rollout_mode=RolloutMode.HYBRID, node_rank=0, free_cache_engine=True):
    # HYBRID default: release/resume_kv_cache are skipped in COLOCATED mode
    # (parent semantics), so their delegation is exercised via HYBRID.
    server = object.__new__(vLLMOmniHttpServer)
    server.engine = engine
    server.node_rank = node_rank
    server.replica_rank = 0
    server.global_steps = 0
    server.rollout_mode = rollout_mode
    server.config = SimpleNamespace(free_cache_engine=free_cache_engine, step_execution=False)
    server._lora_request_cache = None  # a valid cached value
    server._submission_paused = server._rejecting = False
    server._resume_event = asyncio.Event()
    server._resume_event.set()
    server._active_generations = 0
    return server


@pytest.mark.parametrize("reset_prefix_cache", [True, False])
async def test_keep_pause_preserves_in_flight_requests(reset_prefix_cache: bool) -> None:
    state = _FakeRequestState("ext-1-abc", "ext-1")
    engine = _FakeAsyncOmni(states={state.request_id: state})
    server = _make_server(engine)
    server._rejecting = True
    generate = AsyncMock(return_value=_terminal("late", token_ids=[1]))
    server._generate_strategy = SimpleNamespace(generate=generate)

    result = await server.pause_generation(reset_prefix_cache=reset_prefix_cache)

    assert engine.calls == ["pause"]
    assert engine.pause_calls == [
        {"mode": "keep", "wait_for_inflight_requests": False, "clear_cache": reset_prefix_cache}
    ]
    assert engine.request_states == {state.request_id: state}
    assert state.queue.empty()
    assert result == {"paused_mode": "keep", "aborted_count": 0, "request_ids": []}
    assert server._submission_paused is True
    assert server._rejecting is False
    assert not server._resume_event.is_set()

    late = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="late"))
    try:
        await server.wake_up()
        await asyncio.sleep(0)
        assert engine.calls == ["pause", "wake_up"]
        assert engine.resumed == 0
        assert not late.done()
        generate.assert_not_awaited()

        await server.resume_generation()

        assert engine.resumed == 1
        assert server._submission_paused is False
        assert server._resume_event.is_set()
        assert await asyncio.wait_for(late, timeout=1) is generate.return_value
    finally:
        late.cancel()
        await asyncio.gather(late, return_exceptions=True)


@pytest.mark.parametrize(("mode", "step_execution"), [("abort", False), ("keep", True)])
async def test_pause_aborts_for_abort_mode_or_step_execution(mode: str, step_execution: bool) -> None:
    state = _FakeRequestState("ext-1-abc", "ext-1")
    engine = _FakeAsyncOmni(states={state.request_id: state})
    server = _make_server(engine)
    server.config.step_execution = step_execution

    result = await server.pause_generation(mode=mode, reset_prefix_cache=False)

    assert engine.abort_calls == [["ext-1"]]
    assert engine.calls == ["abort", "pause"]
    assert engine.pause_calls == [{"mode": "abort", "wait_for_inflight_requests": False, "clear_cache": False}]
    assert result == {"aborted_count": 1, "request_ids": ["ext-1"]}


@pytest.fixture
def request_level_server() -> vLLMOmniHttpServer:
    state = _FakeRequestState("ext-1-abc", "ext-1")
    server = _make_server(_FakeAsyncOmni(states={state.request_id: state}))
    server.config.step_execution = False
    return server


async def _assert_keep_pause_aborts(server: vLLMOmniHttpServer) -> None:
    result = await server.pause_generation(mode="keep", reset_prefix_cache=False)

    assert server.engine.abort_calls == [["ext-1"]]
    assert server.engine.calls == ["abort", "pause"]
    assert server.engine.pause_calls == [{"mode": "abort", "wait_for_inflight_requests": False, "clear_cache": False}]
    assert result == {"aborted_count": 1, "request_ids": ["ext-1"]}


async def _assert_keep_pause_preserves_requests(server: vLLMOmniHttpServer) -> None:
    result = await server.pause_generation(mode="keep", reset_prefix_cache=False)

    assert server.engine.calls == ["pause"]
    assert server.engine.pause_calls == [{"mode": "keep", "wait_for_inflight_requests": False, "clear_cache": False}]
    assert result == {"paused_mode": "keep", "aborted_count": 0, "request_ids": []}


def _set_typed_diffusion_stage_config(
    server: vLLMOmniHttpServer, *, step_execution: bool = False, streaming_output: bool = False
) -> SimpleNamespace:
    stage = SimpleNamespace(
        stage_type="diffusion",
        diffusion_config=SimpleNamespace(step_execution=step_execution, streaming_output=streaming_output),
    )
    server.engine.engine = SimpleNamespace(stage_configs=[stage])
    return stage


@pytest.mark.parametrize(
    "engine_kwargs",
    [
        pytest.param({"step_execution": True}, id="step_execution"),
        pytest.param({"step-execution": True}, id="step-execution"),
        pytest.param({"streaming_output": True}, id="streaming_output"),
        pytest.param({"diffusion_streaming_output": True}, id="diffusion_streaming_output"),
        pytest.param({"stage_overrides": {"0": {"step_execution": True}}}, id="stage_overrides"),
        pytest.param({"stage-0-step-execution": True}, id="stage-prefix"),
    ],
)
async def test_keep_pause_aborts_for_engine_kwargs(
    request_level_server: vLLMOmniHttpServer, engine_kwargs: dict[str, Any]
) -> None:
    request_level_server.config.engine_kwargs = {"vllm_omni": engine_kwargs}

    await _assert_keep_pause_aborts(request_level_server)


@pytest.mark.parametrize(("step_execution", "streaming_output"), [(True, False), (False, True)])
async def test_keep_pause_aborts_for_resolved_diffusion_config(
    request_level_server: vLLMOmniHttpServer, step_execution: bool, streaming_output: bool
) -> None:
    _set_typed_diffusion_stage_config(request_level_server)
    request_level_server.engine.get_diffusion_od_config = MagicMock(
        return_value=SimpleNamespace(step_execution=step_execution, streaming_output=streaming_output)
    )

    await _assert_keep_pause_aborts(request_level_server)


@pytest.mark.parametrize(
    ("args_field", "args"),
    [
        ("yaml_engine_args", {"step-execution": True}),
        ("engine_args", {"streaming_output": True}),
        ("engine_extras", {"diffusion-streaming-output": True}),
        ("yaml_engine_args", {"engine_extras": {"step_execution": True}}),
        ("engine_args", {"engine_extras": {"streaming-output": True}}),
    ],
)
async def test_keep_pause_aborts_for_runtime_diffusion_stage_args(
    request_level_server: vLLMOmniHttpServer, args_field: str, args: dict[str, Any]
) -> None:
    stage = _set_typed_diffusion_stage_config(request_level_server)
    setattr(stage, args_field, args)
    request_level_server.engine.get_diffusion_od_config = MagicMock(
        return_value=SimpleNamespace(model_class_name="QwenImagePipeline")
    )

    await _assert_keep_pause_aborts(request_level_server)


@pytest.mark.parametrize(("step_execution", "streaming_output"), [(True, False), (False, True)])
async def test_keep_pause_aborts_for_typed_diffusion_stage_config(
    request_level_server: vLLMOmniHttpServer, step_execution: bool, streaming_output: bool
) -> None:
    _set_typed_diffusion_stage_config(
        request_level_server, step_execution=step_execution, streaming_output=streaming_output
    )

    await _assert_keep_pause_aborts(request_level_server)


async def test_keep_pause_prefers_od_config_to_stage_args(request_level_server: vLLMOmniHttpServer) -> None:
    stage = _set_typed_diffusion_stage_config(request_level_server)
    stage.yaml_engine_args = {"step-execution": True}
    request_level_server.engine.get_diffusion_od_config = MagicMock(
        return_value=SimpleNamespace(step_execution=False, streaming_output=False)
    )

    await _assert_keep_pause_preserves_requests(request_level_server)


async def test_keep_pause_prefers_runtime_flags_to_rollout_config(request_level_server: vLLMOmniHttpServer) -> None:
    request_level_server.config.step_execution = True
    _set_typed_diffusion_stage_config(request_level_server)
    request_level_server.engine.get_diffusion_od_config = MagicMock(
        return_value=SimpleNamespace(step_execution=False, streaming_output=False)
    )

    await _assert_keep_pause_preserves_requests(request_level_server)


async def test_keep_pause_uses_rollout_config_with_out_of_process_view(
    request_level_server: vLLMOmniHttpServer,
) -> None:
    request_level_server.config.step_execution = True
    _set_typed_diffusion_stage_config(request_level_server)
    request_level_server.engine.get_diffusion_od_config = MagicMock(
        return_value=SimpleNamespace(model_class_name="QwenImagePipeline")
    )

    await _assert_keep_pause_aborts(request_level_server)


async def test_keep_pause_ignores_non_diffusion_stage_args(request_level_server: vLLMOmniHttpServer) -> None:
    stage = SimpleNamespace(stage_type="llm", engine_args={"step_execution": True})
    request_level_server.engine.engine = SimpleNamespace(stage_configs=[stage])

    result = await request_level_server.pause_generation()

    assert request_level_server.engine.calls == ["pause"]
    assert result == {"paused_mode": "keep", "aborted_count": 0, "request_ids": []}


async def test_keep_pause_requires_an_explicit_runtime_mode_flag(request_level_server: vLLMOmniHttpServer) -> None:
    request_level_server.engine.get_diffusion_od_config = MagicMock(return_value=MagicMock())

    result = await request_level_server.pause_generation()

    assert request_level_server.engine.calls == ["pause"]
    assert result == {"paused_mode": "keep", "aborted_count": 0, "request_ids": []}


async def test_keep_pause_aborts_for_recorded_step_execution(request_level_server: vLLMOmniHttpServer) -> None:
    request_level_server._step_execution_enabled = True

    await _assert_keep_pause_aborts(request_level_server)


@pytest.mark.parametrize(
    ("resolved_step_execution", "expected_step_execution"),
    [pytest.param(None, True, id="cli-fallback"), pytest.param(False, False, id="resolved-request-mode")],
)
async def test_run_server_records_effective_step_execution(
    monkeypatch: pytest.MonkeyPatch,
    request_level_server: vLLMOmniHttpServer,
    resolved_step_execution: bool | None,
    expected_step_execution: bool,
) -> None:
    server = request_level_server
    server.config.disable_log_stats = True
    server._generate_strategy = MagicMock()
    server._server_address = ("127.0.0.1", 0)
    if resolved_step_execution is not None:
        _set_typed_diffusion_stage_config(server)
        server.engine.get_diffusion_od_config = MagicMock(
            return_value=SimpleNamespace(step_execution=resolved_step_execution, streaming_output=False)
        )
    engine_args = server_module.OmniEngineArgs(model=".", step_execution=True)
    from_cli_args = MagicMock(return_value=engine_args)
    engine_factory = MagicMock(return_value=server.engine)
    monkeypatch.setattr(server_module.OmniEngineArgs, "from_cli_args", from_cli_args)
    monkeypatch.setattr(server_module, "get_non_ephemeral_free_port", MagicMock(return_value=12345))
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setattr(server_module, "_RolloutAsyncOmni", engine_factory)
    monkeypatch.setattr(server_module, "build_app", MagicMock())
    monkeypatch.setattr(server_module, "omni_init_app_state", AsyncMock())
    monkeypatch.setattr(server_module, "run_uvicorn", AsyncMock(return_value=(0, None)))

    await server.run_server(Namespace())

    assert engine_factory.call_args.kwargs["step_execution"] is True
    assert server._step_execution_enabled is expected_step_execution
    if expected_step_execution:
        await _assert_keep_pause_aborts(server)
    else:
        await _assert_keep_pause_preserves_requests(server)


async def test_keep_pause_uses_abort_with_an_output_processor() -> None:
    engine = SimpleNamespace(output_processor=object(), pause_generation=AsyncMock())
    server = _make_server(engine)
    abort_result = {"aborted_count": 1, "request_ids": ["ext-1"]}
    abort_all_requests = AsyncMock(return_value=abort_result)
    server.abort_all_requests = abort_all_requests

    result = await server.pause_generation(reset_prefix_cache=False)

    abort_all_requests.assert_awaited_once_with(reset_prefix_cache=False)
    engine.pause_generation.assert_not_called()
    assert result == abort_result


@pytest.mark.parametrize("mode", ["abort", "keep"])
async def test_pause_generation_on_non_driver_does_not_need_an_engine(mode: str) -> None:
    server = object.__new__(vLLMOmniHttpServer)
    server.node_rank = 1

    result = await server.pause_generation(mode=mode)

    assert result == {"paused_mode": mode, "aborted_count": 0, "request_ids": []}


@pytest.mark.parametrize("node_rank", [0, 1])
async def test_pause_generation_rejects_unsupported_modes(node_rank: int) -> None:
    server = _make_server(_FakeAsyncOmni(), node_rank=node_rank)

    with pytest.raises(ValueError, match="Unsupported pause mode 'wait'"):
        await server.pause_generation(mode="wait")


async def test_replica_pauses_all_server_actors() -> None:
    pauses = [AsyncMock(), AsyncMock()]
    replica = object.__new__(server_module.vLLMOmniReplica)
    replica.servers = [SimpleNamespace(pause_generation=SimpleNamespace(remote=pause)) for pause in pauses]

    await replica.pause_generation(mode="keep", reset_prefix_cache=False)

    for pause in pauses:
        pause.assert_awaited_once_with(mode="keep", reset_prefix_cache=False)


async def test_replica_pause_generation_rejects_abort_mode() -> None:
    pause = AsyncMock()
    replica = object.__new__(server_module.vLLMOmniReplica)
    replica.servers = [SimpleNamespace(pause_generation=SimpleNamespace(remote=pause))]

    with pytest.raises(ValueError, match="use abort_all_requests"):
        await replica.pause_generation(mode="abort")

    pause.assert_not_called()


@pytest.mark.parametrize("cancel_during_resume", [False, True])
async def test_replica_keep_pause_rolls_back_after_all_server_pauses_settle(cancel_during_resume: bool) -> None:
    second_pause_failed = asyncio.Event()
    allow_first_pause_to_finish = asyncio.Event()
    resume_started = asyncio.Event()
    allow_resume_to_finish = asyncio.Event()
    pause_error = TimeoutError("second pause timed out")
    transitions: list[str] = []

    async def _pause_first(*, mode: str, reset_prefix_cache: bool) -> None:
        await allow_first_pause_to_finish.wait()
        transitions.append("first paused")

    def _mark_second_pause_done(task: asyncio.Task[None]) -> None:
        second_pause_failed.set()

    async def _pause_second(*, mode: str, reset_prefix_cache: bool) -> None:
        task = asyncio.current_task()
        assert task is not None
        task.add_done_callback(_mark_second_pause_done)
        transitions.append("second pause timed out")
        raise pause_error

    async def _resume() -> None:
        resume_started.set()
        await allow_resume_to_finish.wait()
        transitions.append("resume")

    resumes = [AsyncMock(side_effect=_resume), AsyncMock(side_effect=_resume)]
    replica = object.__new__(server_module.vLLMOmniReplica)
    replica.servers = [
        SimpleNamespace(
            pause_generation=SimpleNamespace(remote=pause),
            resume_generation=SimpleNamespace(remote=resume),
        )
        for pause, resume in zip((_pause_first, _pause_second), resumes, strict=True)
    ]

    pause_task = asyncio.create_task(replica.pause_generation(mode="keep", reset_prefix_cache=False))
    try:
        await asyncio.wait_for(second_pause_failed.wait(), timeout=1)
        allow_first_pause_to_finish.set()
        await asyncio.wait_for(resume_started.wait(), timeout=1)
        if cancel_during_resume:
            for _ in range(2):
                assert pause_task.cancel()
                await asyncio.sleep(0)
                assert not pause_task.done()
    finally:
        allow_first_pause_to_finish.set()
        allow_resume_to_finish.set()
    with pytest.raises(TimeoutError, match="second pause timed out") as error:
        await asyncio.wait_for(pause_task, timeout=1)

    assert error.value is pause_error
    assert transitions == ["second pause timed out", "first paused", "resume", "resume"]
    for resume in resumes:
        resume.assert_awaited_once_with()


async def test_replica_keep_pause_rolls_back_after_sync_resume_failure(caplog: pytest.LogCaptureFixture) -> None:
    pause_error = TimeoutError("second pause timed out")
    resume_error = RuntimeError("sync submit boom")
    first_resume = MagicMock(side_effect=resume_error)
    engine = _FakeAsyncOmni()
    engine.pause_generation = AsyncMock(side_effect=pause_error)
    server = _make_server(engine)
    second_resume = AsyncMock(wraps=server.resume_generation)
    replica = object.__new__(server_module.vLLMOmniReplica)
    replica.servers = [
        SimpleNamespace(
            pause_generation=SimpleNamespace(remote=pause),
            resume_generation=SimpleNamespace(remote=resume),
        )
        for pause, resume in ((AsyncMock(), first_resume), (server.pause_generation, second_resume))
    ]

    with pytest.raises(TimeoutError, match="second pause timed out") as error:
        await replica.pause_generation()

    assert error.value is pause_error
    first_resume.assert_called_once_with()
    second_resume.assert_awaited_once_with()
    assert engine.resumed == 1
    assert server._submission_paused is False
    assert server._resume_event.is_set()
    assert (
        server_module.logger.name,
        logging.WARNING,
        f"Failed to resume server 0 after keep-pause failure: {resume_error!r}",
    ) in caplog.record_tuples


async def test_replica_keep_pause_cancellation_rolls_back_snapshotted_servers() -> None:
    first_paused = asyncio.Event()
    second_pause_started = asyncio.Event()
    second_pause_settling = asyncio.Event()
    second_pause_settled = asyncio.Event()
    allow_second_pause_to_settle = asyncio.Event()
    pending_pause: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    resumed_after_pauses_settled: list[bool] = []

    async def _pause_first(*, mode: str, reset_prefix_cache: bool) -> None:
        first_paused.set()

    async def _pause_second(*, mode: str, reset_prefix_cache: bool) -> None:
        second_pause_started.set()
        try:
            await pending_pause
        finally:
            second_pause_settling.set()
            await allow_second_pause_to_settle.wait()
            second_pause_settled.set()

    async def _resume() -> None:
        resumed_after_pauses_settled.append(
            first_paused.is_set() and pending_pause.cancelled() and second_pause_settled.is_set()
        )

    first_pause = AsyncMock(side_effect=_pause_first)
    second_pause = MagicMock(side_effect=_pause_second)
    resumes = [AsyncMock(side_effect=_resume), AsyncMock(side_effect=_resume)]
    replica = object.__new__(server_module.vLLMOmniReplica)
    replica.servers = [
        SimpleNamespace(
            pause_generation=SimpleNamespace(remote=pause),
            resume_generation=SimpleNamespace(remote=resume),
        )
        for pause, resume in zip((first_pause, second_pause), resumes, strict=True)
    ]

    pause_task = asyncio.create_task(replica.pause_generation(mode="keep"))
    try:
        await asyncio.wait_for(asyncio.gather(first_paused.wait(), second_pause_started.wait()), timeout=1)
        replica.servers.pop()
        assert pause_task.cancel("initial pause cancellation")
        await asyncio.wait_for(second_pause_settling.wait(), timeout=1)
        assert pause_task.cancel("re-delivered pause cancellation")
    finally:
        allow_second_pause_to_settle.set()

    with pytest.raises(asyncio.CancelledError, match="initial pause cancellation"):
        await asyncio.wait_for(pause_task, timeout=1)

    assert resumed_after_pauses_settled == [True, True]
    first_pause.assert_awaited_once_with(mode="keep", reset_prefix_cache=True)
    second_pause.assert_called_once_with(mode="keep", reset_prefix_cache=True)
    for resume in resumes:
        resume.assert_awaited_once_with()


# ---------------------------------------------------------------------------
# abort-then-pause ordering; single batched abort; no empty-list abort
# ---------------------------------------------------------------------------


async def test_abort_runs_before_pause_with_one_batched_call():
    states = {
        "ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1"),
        "ext-1-def": _FakeRequestState("ext-1-def", "ext-1"),  # same external id
        "ext-2-xyz": _FakeRequestState("ext-2-xyz", "ext-2"),
        "ext-none": _FakeRequestState("ext-none", None),  # None external id must be skipped
    }
    engine = _FakeAsyncOmni(states=states)
    server = _make_server(engine)

    result = await server.abort_all_requests()

    # Deduped EXTERNAL ids (request_states keys are internal ids).
    assert engine.abort_calls == [["ext-1", "ext-2"]]
    assert engine.calls == ["abort", "pause"], "abort must run while generate is live, pause after"
    assert engine.pause_calls == [{"mode": "abort", "wait_for_inflight_requests": False, "clear_cache": True}]
    assert result == {"aborted_count": 2, "request_ids": ["ext-1", "ext-2"]}


async def test_abort_with_no_in_flight_requests_still_pauses():
    engine = _FakeAsyncOmni(states={})
    server = _make_server(engine)

    result = await server.abort_all_requests()

    # The engine returns immediately on an empty id list.
    assert engine.abort_calls == [[]]
    assert engine.calls == ["abort", "pause"]
    assert result == {"aborted_count": 0, "request_ids": []}


@pytest.mark.parametrize("fail_abort", [False, True])
async def test_stragglers_are_aborted_after_pause_and_failures_hold_admission(fail_abort):
    late = _FakeRequestState("late-internal", "late-external")

    class Engine(_FakeAsyncOmni):
        async def pause_generation(self, **kwargs):
            await super().pause_generation(**kwargs)
            self.request_states[late.request_id] = late

        async def abort(self, request_ids):
            if request_ids and fail_abort:
                raise RuntimeError("straggler failed")
            return await super().abort(request_ids)

    engine = Engine()
    server = _make_server(engine)
    if fail_abort:
        with pytest.raises(RuntimeError, match="straggler failed"):
            await server.abort_all_requests()
    else:
        result = await server.abort_all_requests()
        assert result["request_ids"] == ["late-external"]
    assert not server._resume_event.is_set()
    assert late.queue.get_nowait().finished


async def test_resident_rollout_pauses_until_explicit_resume_without_sleeping():
    """Quiescence includes late admissions before enumerating resident rollout aborts."""

    class LateAdmissionEngine(_FakeAsyncOmni):
        async def pause_generation(self, **kwargs):
            await super().pause_generation(**kwargs)
            if kwargs["mode"] == "keep":
                self.request_states["late"] = _FakeRequestState("late", "late-external")

    engine = LateAdmissionEngine()
    server = _make_server(engine, free_cache_engine=False)

    await server.abort_all_requests()
    await server.sleep()
    assert engine.calls == ["pause", "abort", "pause"]
    assert engine.pause_calls[0]["mode"] == "keep"
    assert engine.abort_calls == [["late-external"]]
    assert engine.sleep_calls == []
    assert engine.resumed == 0

    await server.resume_generation()
    assert engine.resumed == 1


@pytest.mark.parametrize(
    ("step_execution", "nested_step_execution", "use_keep_pause"),
    [
        pytest.param(False, False, False, id="request-batch"),
        pytest.param(True, False, False, id="step-batch"),
        pytest.param(False, True, False, id="nested-step-abort"),
        pytest.param(False, True, True, id="nested-step-keep-fallback"),
    ],
)
async def test_resident_standalone_pause_uses_supported_engine_mode(
    step_execution, nested_step_execution, use_keep_pause
):
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
    from vllm_omni.entrypoints import AsyncOmni

    step_batch = step_execution or nested_step_execution
    execution_mode = DiffusionExecutionMode.STEP_BATCH if step_batch else DiffusionExecutionMode.REQUEST_BATCH

    async def engine_rpc(method, *, stage_ids, kwargs):
        DiffusionEngine._check_pause_request(SimpleNamespace(execution_mode=execution_mode), kwargs)

    frontend = SimpleNamespace(
        _pause_cond=asyncio.Condition(),
        _paused_stage_ids=set(),
        _name="lifecycle-test",
        _split_stage_ids_by_type=lambda stage_ids: ([], [0]),
        _cancel_pending_submits=lambda: None,
        _engine_core_rpc=engine_rpc,
        _check_idle_lifecycle=lambda: None,
    )
    engine = _FakeAsyncOmni()

    async def pause(**kwargs):
        await AsyncOmni.pause_generation(frontend, **kwargs)
        engine.pause_calls.append(kwargs)

    engine.pause_generation = pause
    server = _make_server(engine, rollout_mode=RolloutMode.STANDALONE, free_cache_engine=False)
    server.config.step_execution = step_execution
    if nested_step_execution:
        server.config.engine_kwargs = {"vllm_omni": {"step_execution": True}}
    if use_keep_pause:
        await server.pause_generation(mode="keep")
    else:
        await server.abort_all_requests()
    assert [call["mode"] for call in engine.pause_calls] == (["abort"] if step_batch else ["keep", "abort"])
    assert frontend._paused and server._submission_paused


@pytest.mark.parametrize("outcome", ["success", "timeout", "cancel", "full"])
async def test_scheduler_deadline_settles_real_rpc_waiter(monkeypatch, outcome):
    from vllm_omni.engine.messages import CollectiveRPCResultMessage
    from vllm_omni.engine.omni_engine_base import OmniEngineBase
    from vllm_omni.engine.rpc_result_router import CorrelatedRpcClient

    monkeypatch.setenv("VERL_OMNI_ABORT_ACK_TIMEOUT_S", "0.05")
    requests, results = queue.Queue(maxsize=1), queue.Queue()
    if outcome == "full":
        requests.put(object())
    transport = CorrelatedRpcClient(requests, results)
    engine = object.__new__(OmniEngineBase)
    engine._correlated_rpc_client = transport
    frontend = object.__new__(server_module._RolloutAsyncOmni)
    frontend.engine = engine
    frontend._pause_cond = asyncio.Condition()
    frontend._paused_stage_ids = set()
    frontend._split_stage_ids_by_type = lambda stage_ids: ([], [0])
    frontend._cancel_pending_submits = lambda: None
    state = _FakeRequestState("internal", "external")
    frontend.request_states = {state.request_id: state}

    async def abort(request_ids):
        pass

    frontend.abort = abort
    server = _make_server(frontend, free_cache_engine=False)
    server._submission_paused = True
    server._resume_event.clear()
    task = asyncio.create_task(server.abort_all_requests())
    try:
        if outcome != "full":
            message = await asyncio.to_thread(requests.get, True, 2)
            assert message.timeout == 0.05
            if outcome == "success":
                results.put(
                    CollectiveRPCResultMessage(
                        rpc_id=message.rpc_id, method=message.method, stage_ids=message.stage_ids, results=[None]
                    )
                )
            elif outcome == "cancel":
                task.cancel()
        if outcome == "success":
            await asyncio.wait_for(asyncio.shield(task), 2)
            assert frontend._paused
        else:
            error = {"full": queue.Full, "cancel": asyncio.CancelledError, "timeout": TimeoutError}[outcome]
            with pytest.raises(error):
                await asyncio.wait_for(asyncio.shield(task), 2)
            assert state.queue.get_nowait().finished
        assert not transport._router._pending
        assert server._submission_paused and not server._resume_event.is_set()
    finally:
        if outcome == "full":
            requests.get_nowait()
        transport.close()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("free_cache", [False, True])
async def test_abort_only_aborts_without_pausing(free_cache):
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states)
    server = _make_server(engine)

    server.config.free_cache_engine = free_cache
    result = await server.abort_all_requests(abort_only=True)

    # abort_only cancels current engine requests and keeps admission open: no pause.
    assert engine.calls == ["abort"]
    assert engine.pause_calls == []
    assert result == {"aborted_count": 1, "request_ids": ["ext-1"]}


async def test_abort_only_failure_unblocks_generators_without_pausing():
    states = {
        "ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1"),
        "ext-2-xyz": _FakeRequestState("ext-2-xyz", "ext-2"),
    }
    engine = _FakeAsyncOmni(states=states, fail_abort=True)
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_all_requests(abort_only=True)

    assert engine.pause_calls == []
    for state in states.values():
        terminal = state.queue.get_nowait()
        assert terminal.finished is True
        assert terminal.engine_outputs.outputs[0].finish_reason == "abort"


async def test_reject_request_aborts_late_calls_without_entering_the_engine():
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states)
    server = _make_server(engine)

    await server.abort_all_requests(reject_request=True)
    assert engine.calls == ["abort", "pause"]
    output = await server.generate(prompt_ids=[1], sampling_params={}, request_id="late")
    assert output.stop_reason == "aborted"
    assert not server._resume_event.is_set()


@pytest.mark.parametrize("cancel", [False, True])
async def test_parked_admission_is_bounded_and_cancellable(monkeypatch, cancel):
    monkeypatch.setenv("VERL_OMNI_ADMISSION_TIMEOUT_S", "0.02")
    server = _make_server(_FakeAsyncOmni())
    await server.abort_all_requests()
    request = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="late"))
    if cancel:
        await asyncio.sleep(0)
        request.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await request
    assert not server._resume_event.is_set()


@pytest.mark.parametrize("finish", [True, False])
async def test_validation_quiesce_drains_admitted_requests_without_abort(finish):
    engine = _FakeAsyncOmni()
    server = _make_server(engine)
    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    async def generate(*, request_id, **kwargs):
        requests.append(request_id)
        if request_id == "old":
            entered.set()
            await release.wait()
        return request_id

    server._generate_strategy = SimpleNamespace(generate=generate)
    old = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="old"))
    await asyncio.wait_for(entered.wait(), timeout=1)
    quiesce = asyncio.create_task(server.quiesce_generation(1 if finish else 0.02))
    await asyncio.sleep(0)
    late = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="late"))
    try:
        await asyncio.sleep(0)
        assert requests == ["old"]
        assert not quiesce.done()
        assert not engine.calls
        if finish:
            release.set()
            assert await asyncio.wait_for(old, timeout=1) == "old"
            await quiesce
            assert engine.pause_calls == [{"mode": "wait", "clear_cache": False}]
            assert not late.done()
            await server.resume_generation()
            assert await asyncio.wait_for(late, timeout=1) == "late"
        else:
            with pytest.raises(TimeoutError):
                await quiesce
            assert not engine.calls
            assert not late.done()
            assert server._submission_paused and not server._resume_event.is_set()
    finally:
        for task in (old, quiesce, late):
            if not task.done():
                task.cancel()
        await asyncio.gather(old, quiesce, late, return_exceptions=True)
    assert not engine.abort_calls
    assert server._active_generations == 0


async def test_generate_accepts_session_id_without_forwarding():
    engine = _FakeAsyncOmni()
    server = _make_server(engine)
    forwarded: dict = {}

    async def _record_generate(**kwargs):
        forwarded.update(kwargs)
        return SimpleNamespace()

    server._generate_strategy = SimpleNamespace(generate=_record_generate)

    await server.generate(prompt_ids=[1], sampling_params={"top_p": 1.0}, request_id="req-1", session_id="sess-1")

    # Cross-request server affinity has no AsyncOmni counterpart; routing
    # stickiness stays owned by the load balancer.
    assert forwarded["request_id"] == "req-1"
    assert "session_id" not in forwarded


# ---------------------------------------------------------------------------
# abort outputs arrive via the request queues; mapper untouched
# ---------------------------------------------------------------------------


async def test_abort_outputs_come_from_engine_queues_with_non_empty_tokens():
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states)
    server = _make_server(engine)

    await server.abort_all_requests()

    terminal = states["ext-1-abc"].queue.get_nowait()
    output = terminal.engine_outputs.outputs[0]
    assert output.token_ids == [7, 8, 9], "cumulative partial tokens must survive the abort"
    assert output.finish_reason == "abort"
    assert OmniStrategyBase._map_stop_reason(output.finish_reason) == "aborted"
    # The engine owns success-path terminals; the server synthesizes only on failure.
    assert states["ext-1-abc"].queue.qsize() == 0


# ---------------------------------------------------------------------------
# all four lifecycle methods delegate, validate ACKs, level=1, keyword tags
# ---------------------------------------------------------------------------


async def test_sleep_and_wake_delegate_with_level_one_and_keyword_tags():
    for mode in (RolloutMode.HYBRID, RolloutMode.COLOCATED):
        engine = _FakeAsyncOmni()
        server = _make_server(engine, rollout_mode=mode)
        server._lora_request_cache = None

        await server.sleep()
        await server.wake_up()

        # Uniform delegation in BOTH modes (the old code split hybrid vs
        # colocated between raw RPC and engine.sleep).
        assert [c for c in engine.calls if c in ("sleep", "wake_up")] == ["sleep", "wake_up"]
        assert engine.sleep_calls == [{"stage_ids": None, "level": 1, "mode": "abort"}]
        # Keyword tags only: a positional call would have bound to stage_ids.
        # Full wake must include kv_cache; weights-only leaves generate() rejected.
        assert engine.wake_calls == [{"stage_ids": None, "tags": ["kv_cache", "weights"]}]
        assert server._lora_request_cache is server_module._LORA_REQUEST_CACHE_MISS


async def test_release_and_resume_kv_cache_route_both_halves_through_delegation():
    engine = _FakeAsyncOmni()
    server = _make_server(engine)

    await server.release_kv_cache()
    await server.resume_kv_cache()

    assert [c for c in engine.calls if c in ("sleep", "wake_up")] == ["sleep", "wake_up", "wake_up"]
    assert engine.sleep_calls[0]["level"] == 1
    assert engine.wake_calls == [
        {"stage_ids": None, "tags": ["weights"]},  # release: keep weights awake
        {"stage_ids": None, "tags": ["kv_cache"]},  # resume: restore the cache
    ]


async def test_lifecycle_guards_skip_standalone_and_non_driver_ranks():
    engine = _FakeAsyncOmni()
    server = _make_server(engine, rollout_mode=RolloutMode.STANDALONE)
    await server.sleep()
    await server.wake_up()
    assert engine.calls == []

    engine = _FakeAsyncOmni()
    server = _make_server(engine, node_rank=1)
    await server.sleep()
    await server.wake_up()
    await server.release_kv_cache()
    await server.resume_kv_cache()
    assert await server.abort_all_requests() == {"aborted_count": 0, "request_ids": []}
    assert engine.calls == []


# ---------------------------------------------------------------------------
# fail-closed ack validation
# ---------------------------------------------------------------------------


async def test_ack_validation_fails_closed():
    bad_acks = [
        # diffusion worker error dict (collective_rpc error shape)
        [{"supported": False, "error": "diffusion stage failed"}, _SUCCESS_ACK],
        # dict without an error key is still a failure
        [{"supported": False}],
        # diffusion OmniACK failure
        [SimpleNamespace(status="ERROR", error_msg="camem pool corrupted")],
        # mixed-stage: AR raise happens engine-side; the dict/ACK mix must still raise here
        [_SUCCESS_ACK, {"error": "late diffusion failure"}],
    ]
    for acks in bad_acks:
        engine = _FakeAsyncOmni(sleep_acks=acks)
        server = _make_server(engine)
        with pytest.raises(RuntimeError, match="failed on a stage"):
            await server.sleep()

    # Empty ACK list is success ("already warm").
    engine = _FakeAsyncOmni(wake_acks=[])
    server = _make_server(engine)
    await server.wake_up()
    assert engine.wake_calls == [{"stage_ids": None, "tags": ["kv_cache", "weights"]}]


async def test_engine_side_rpc_failure_propagates_from_all_four_methods():
    class _RaisingEngine(_FakeAsyncOmni):
        async def sleep(self, **kwargs):
            raise RuntimeError("AR EngineCore control methods re-raise")

        async def wake_up(self, **kwargs):
            raise RuntimeError("AR EngineCore control methods re-raise")

    engine = _RaisingEngine()
    server = _make_server(engine)
    for method in (server.sleep, server.wake_up, server.release_kv_cache, server.resume_kv_cache):
        with pytest.raises(RuntimeError, match="re-raise"):
            await method()


# ---------------------------------------------------------------------------
# fail-closed abort: abort failure propagates; timeout raises
# ---------------------------------------------------------------------------


async def test_abort_failure_propagates_without_pausing():
    states = {
        "ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1"),
        "ext-2-xyz": _FakeRequestState("ext-2-xyz", "ext-2"),
    }
    engine = _FakeAsyncOmni(states=states, fail_abort=True)
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_all_requests()

    assert engine.pause_calls == []
    for state in states.values():
        terminal = state.queue.get_nowait()
        assert terminal.finished is True
        assert terminal.engine_outputs.outputs[0].finish_reason == "abort"


async def test_abort_failure_unblocks_every_stage_of_one_external_request():
    states = {
        "ext-1-stage0": _FakeRequestState("ext-1-stage0", "ext-1"),
        "ext-1-stage1": _FakeRequestState("ext-1-stage1", "ext-1"),
    }
    engine = _FakeAsyncOmni(states=states, fail_abort=True)
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_all_requests()

    assert engine.abort_calls == [["ext-1"]]
    for state in states.values():
        terminal = state.queue.get_nowait()
        assert terminal.request_id == state.request_id
        assert terminal.finished is True


async def test_abort_request_cancellation_unblocks_every_stage_of_that_request():
    states = {
        "ext-1-stage0": _FakeRequestState("ext-1-stage0", "ext-1"),
        "ext-1-stage1": _FakeRequestState("ext-1-stage1", "ext-1"),
    }
    engine = _FakeAsyncOmni(states=states)
    started = asyncio.Event()

    async def hang(request_ids):
        started.set()
        await asyncio.Event().wait()

    engine.abort = hang
    server = _make_server(engine)
    task = asyncio.create_task(server.abort_request("ext-1"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    for state in states.values():
        terminal = state.queue.get_nowait()
        assert terminal.finished is True
        assert terminal.engine_outputs.outputs[0].finish_reason == "abort"


async def test_abort_request_failure_unblocks_every_stage_of_that_request():
    states = {
        "ext-1-stage0": _FakeRequestState("ext-1-stage0", "ext-1"),
        "ext-1-stage1": _FakeRequestState("ext-1-stage1", "ext-1"),
        "ext-2-stage0": _FakeRequestState("ext-2-stage0", "ext-2"),
    }
    engine = _FakeAsyncOmni(states=states, fail_abort=True)
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_request("ext-1")

    for state in (states["ext-1-stage0"], states["ext-1-stage1"]):
        terminal = state.queue.get_nowait()
        assert terminal.request_id == state.request_id
    assert states["ext-2-stage0"].queue.empty()


async def test_pause_failure_after_successful_abort_does_not_double_enqueue():
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states)

    async def failing_pause(**kwargs):
        raise RuntimeError("pause rpc failed")

    engine.pause_generation = failing_pause
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="pause rpc failed"):
        await server.abort_all_requests()

    # Exactly the engine's real terminal — no synthetic appended after it.
    assert states["ext-1-abc"].queue.qsize() == 1
    assert states["ext-1-abc"].queue.get_nowait().engine_outputs.outputs[0].token_ids == [7, 8, 9]


async def test_abort_ack_timeout_raises(monkeypatch):
    monkeypatch.setenv("VERL_OMNI_ABORT_ACK_TIMEOUT_S", "0.05")

    class _HangingEngine(_FakeAsyncOmni):
        async def abort(self, request_ids):
            await asyncio.sleep(999)

    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    server = _make_server(_HangingEngine(states=states))

    with pytest.raises(asyncio.TimeoutError):
        await server.abort_all_requests()

    for state in states.values():
        terminal = state.queue.get_nowait()
        assert terminal.finished is True
        assert terminal.engine_outputs.outputs[0].finish_reason == "abort"


# ---------------------------------------------------------------------------
# single-request abort shares the contract
# ---------------------------------------------------------------------------


async def test_abort_request_aborts_single_id_without_pausing():
    """Per-request abort must not pause the whole engine (pause_scheduler
    finishes ALL in-flight requests); pausing belongs to abort_all_requests."""
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states)
    server = _make_server(engine)

    result = await server.abort_request("ext-1")

    assert engine.abort_calls == [["ext-1"]]  # external id, not internal
    assert engine.calls == ["abort"], "single-request abort must not pause the engine"
    assert states["ext-1-abc"].queue.qsize() == 1  # engine terminal only
    assert result == {"aborted": True, "request_id": "ext-1"}


async def test_abort_request_failure_enqueues_terminal():
    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    engine = _FakeAsyncOmni(states=states, fail_abort=True)
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_request("ext-1")

    terminal = states["ext-1-abc"].queue.get_nowait()
    assert terminal.finished is True
    assert terminal.engine_outputs.outputs[0].finish_reason == "abort"


async def test_abort_request_unknown_id_is_a_noop():
    engine = _FakeAsyncOmni(states={})
    server = _make_server(engine)

    result = await server.abort_request("missing")

    assert engine.abort_calls == [["missing"]]
    assert engine.calls == ["abort"]
    assert result == {"aborted": True, "request_id": "missing"}


# ---------------------------------------------------------------------------
# the manager-level gather observes the server's raise
# ---------------------------------------------------------------------------


async def test_checkpoint_manager_gather_propagates_server_abort_raise():
    class _Replica:
        def __init__(self, server):
            self._server = server

        async def abort_all_requests(self):
            # Same seam CheckpointEngineManager.abort_replicas drives:
            # await asyncio.gather(*[r.abort_all_requests() for r in replicas])
            return await self._server.abort_all_requests()

    states = {"ext-1-abc": _FakeRequestState("ext-1-abc", "ext-1")}
    server = _make_server(_FakeAsyncOmni(states=states, fail_abort=True))

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await asyncio.gather(_Replica(server).abort_all_requests())


# ---------------------------------------------------------------------------
# diffusion-only sleep/wake contract — why diffusion v1 sync needs no
# resume bridge (drives the REAL AsyncOmni state machine, not a mock)
# ---------------------------------------------------------------------------


def _build_async_omni(stage_type: str) -> AsyncOmni:
    """Drive the real AsyncOmni state machine; only RPC plumbing is stubbed.

    ``stage_type`` selects a pure-diffusion ("diffusion") or pure-AR ("llm")
    single-stage engine.
    """
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_clients=[SimpleNamespace(stage_type=stage_type, od_config=SimpleNamespace())],
        stage_configs=[SimpleNamespace(stage_type=stage_type)],
    )
    omni.input_processor = None
    omni._paused_stage_ids = set()
    omni._pause_cond = asyncio.Condition()
    omni._admitting = 0
    omni._pending_submits = {}
    omni._paused = False
    omni._hold_admission_until_resume = False
    omni._level2_sleeping = False
    omni._sleeping_tags = set()
    omni._stage_sleeping_tags = {}
    # RPC plumbing stubs — not the contract under test.
    omni._final_output_handler = lambda: None
    omni._sleep_diffusion = AsyncMock(return_value=[_SUCCESS_ACK])
    omni._wake_diffusion = AsyncMock(return_value=[_SUCCESS_ACK])
    omni._engine_core_rpc = AsyncMock(return_value=[])
    return omni


@pytest.mark.parametrize("free_cache_engine", [True, False])
async def test_standalone_keep_pause_through_weight_sync(free_cache_engine: bool) -> None:
    omni = _build_async_omni("diffusion")
    server = _make_server(omni, rollout_mode=RolloutMode.STANDALONE, free_cache_engine=free_cache_engine)

    result = await server.pause_generation(mode="keep")

    assert result == {"paused_mode": "keep", "aborted_count": 0, "request_ids": []}
    pause_rpc = call("pause_scheduler", stage_ids=[0], kwargs={"mode": "keep"})
    assert omni._engine_core_rpc.await_args_list == [pause_rpc]
    assert await omni.is_paused()
    assert omni._hold_admission_until_resume is True
    assert omni._paused_stage_ids == {0}

    async def _sync_weights() -> None:
        await asyncio.sleep(0)
        assert await omni.is_paused()
        assert omni._hold_admission_until_resume is True
        assert omni._paused_stage_ids == {0}
        assert omni._engine_core_rpc.await_args_list == [pause_rpc]

    await server.release_kv_cache()

    if free_cache_engine:
        omni._sleep_diffusion.assert_awaited_once_with([0], 1)
        omni._wake_diffusion.assert_awaited_once_with([0], ["weights"])
        assert omni._sleeping_tags == {"kv_cache"}
    else:
        omni._sleep_diffusion.assert_not_awaited()
        omni._wake_diffusion.assert_not_awaited()
        assert not omni._sleeping_tags

    await _sync_weights()
    await server.resume_kv_cache()

    resumed_rpcs = [pause_rpc, call("resume_scheduler", stage_ids=[0])]
    if free_cache_engine:
        assert omni._wake_diffusion.await_args_list == [call([0], ["weights"]), call([0], ["kv_cache"])]
        assert omni._engine_core_rpc.await_args_list == resumed_rpcs
        assert not await omni.is_paused()
        assert omni._hold_admission_until_resume is False
        assert not omni._paused_stage_ids
        assert not omni._sleeping_tags
    else:
        omni._wake_diffusion.assert_not_awaited()
        assert await omni.is_paused()
        assert omni._hold_admission_until_resume is True
        assert omni._paused_stage_ids == {0}
        assert omni._engine_core_rpc.await_args_list == [pause_rpc]

    await server.resume_generation()

    assert omni._engine_core_rpc.await_args_list == resumed_rpcs
    assert not await omni.is_paused()
    assert omni._hold_admission_until_resume is False
    assert not omni._paused_stage_ids
    assert not omni._stage_sleeping_tags
    assert not omni._sleeping_tags


async def test_diffusion_only_sleep_wake_needs_no_resume_generation() -> None:
    """Pure-diffusion sleep must not set the admission hold.

    Diffusion v1 sync has no resume bridge; if the engine ever holds
    admission on diffusion sleep, that trainer hangs silently — this
    fails first.
    """
    omni = _build_async_omni("diffusion")

    await omni.sleep(level=1)

    assert omni._paused is True, "race guard set during sleep"
    assert omni._hold_admission_until_resume is False, "no AR stages — the hold must NOT be set"
    omni._engine_core_rpc.assert_not_awaited()

    await omni.wake_up()

    assert omni._paused is False, "diffusion-only wake must restore admission by itself"


async def test_ar_sleep_wake_requires_resume_generation_contrast() -> None:
    """The AR-side contrast that makes the omni_sync bridge load-bearing."""
    omni = _build_async_omni("llm")

    await omni.sleep(level=1)
    assert omni._hold_admission_until_resume is True

    await omni.wake_up()
    assert omni._paused is True, "wake must keep the hold for AR stages"
    assert [rpc.args[0] for rpc in omni._engine_core_rpc.await_args_list] == ["sleep", "wake_up"]

    await omni.resume_generation()
    assert omni._paused is False
    assert omni._hold_admission_until_resume is False


# ---------------------------------------------------------------------------
# admission resume rides a *full* wake (wake_up / resume_kv_cache). A
# weights-only wake inside release_kv_cache must keep the hold: kv_cache
# is still asleep and generate() would be rejected.
# ---------------------------------------------------------------------------


async def test_wake_up_resumes_engine_admission():
    engine = _FakeAsyncOmni()
    server = _make_server(engine)

    await server.wake_up()

    assert engine.wake_calls == [{"stage_ids": None, "tags": ["kv_cache", "weights"]}]
    assert engine.resumed == 1


async def test_actor_weight_sync_keeps_admission_closed_until_full_wake_and_explicit_resume():
    engine = _FakeAsyncOmni()
    server = _make_server(engine)
    await server.sleep()
    await server.wake_up(tags=["weights"])
    assert engine.resumed == 0 and engine.sleeping_tags == {"kv_cache"}
    await server.wake_up(tags=["kv_cache"])
    assert engine.resumed == 1

    # Explicit pause from abort_all_requests stays held across full wake until resume_generation.
    await server.abort_all_requests()
    await server.sleep()
    await server.wake_up()
    assert engine.resumed == 1 and server._submission_paused
    await server.resume_generation()
    assert engine.resumed == 2 and not server._submission_paused


async def test_release_kv_cache_holds_admission_until_resume():
    """Weights-only wake must not admit generate: kv_cache is still asleep.

    CheckpointEngineManager.update_weights aborts, then release_kv_cache,
    then NCCL, then resume_kv_cache. If release resumes, FullyAsyncLLMServerClient
    reissues into AsyncOmni.generate() while kv_cache is still asleep and
    generation fails ("Currently sleeping tags: ['kv_cache']").
    """
    engine = _FakeAsyncOmni()
    server = _make_server(engine)

    await server.release_kv_cache()
    assert engine.wake_calls == [{"stage_ids": None, "tags": ["weights"]}]
    assert engine.resumed == 0

    await server.resume_kv_cache()
    assert engine.wake_calls[-1] == {"stage_ids": None, "tags": ["kv_cache"]}
    assert engine.resumed == 1


async def test_failed_wake_skips_admission_resume():
    engine = _FakeAsyncOmni(wake_acks=[SimpleNamespace(status="FAILED", error_msg="boom")])
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="wake_up failed"):
        await server.wake_up()

    assert engine.resumed == 0


class _RecordingStrategy:
    """Strategy stand-in recording admitted request ids."""

    def __init__(self):
        self.calls: list[str] = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs["request_id"])
        return SimpleNamespace(request_id=kwargs["request_id"])


async def _wait_until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "condition never became true"
        await asyncio.sleep(0.01)


async def test_generate_held_while_abort_window_open():
    """Resubmissions arriving during the abort ACK wait must not be admitted.

    Submission closes before the abort RPC and stays closed until resume.
    """
    engine = _FakeAsyncOmni(states={"i0": _FakeRequestState("i0", "a")})
    engine.abort_block = asyncio.Event()
    server = _make_server(engine)
    strategy = _RecordingStrategy()
    server._generate_strategy = strategy

    abort_task = asyncio.create_task(server.abort_all_requests())
    await _wait_until(lambda: "abort" in engine.calls)
    gen_task = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="r"))
    await asyncio.sleep(0.05)
    assert strategy.calls == []

    engine.abort_block.set()
    await asyncio.wait_for(abort_task, timeout=5)
    await asyncio.sleep(0.05)
    assert strategy.calls == []
    assert not server._resume_event.is_set()

    await server.resume_generation()
    await asyncio.wait_for(gen_task, timeout=5)
    assert strategy.calls == ["r"]
    assert engine.calls == ["abort", "pause"]


async def test_failed_abort_keeps_admission_closed():
    engine = _FakeAsyncOmni(states={"i0": _FakeRequestState("i0", "a")}, fail_abort=True)
    server = _make_server(engine)
    strategy = _RecordingStrategy()
    server._generate_strategy = strategy

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_all_requests()

    gen_task = asyncio.create_task(server.generate(prompt_ids=[1], sampling_params={}, request_id="r"))
    await asyncio.sleep(0.05)
    assert strategy.calls == []
    assert not server._resume_event.is_set()

    await server.resume_generation()
    await asyncio.wait_for(gen_task, timeout=5)
    assert strategy.calls == ["r"]


async def test_late_registered_requests_aborted_by_drain_pass():
    """Requests registered after the first scan still get aborted."""
    engine = _FakeAsyncOmni(states={"i0": _FakeRequestState("i0", "a")})
    engine.late_states = {"i1": _FakeRequestState("i1", "b")}
    server = _make_server(engine)

    result = await server.abort_all_requests()

    assert engine.abort_calls == [["a"], ["b"]]
    assert result["aborted_count"] == 2
    assert result["request_ids"] == ["a", "b"]


async def test_no_second_abort_without_stragglers():
    engine = _FakeAsyncOmni(states={"i0": _FakeRequestState("i0", "a")})
    server = _make_server(engine)

    result = await server.abort_all_requests()

    assert engine.abort_calls == [["a"]]
    assert result["aborted_count"] == 1


async def test_straggler_abort_failure_enqueues_terminals_then_raises():
    """Straggler abort failure mirrors batch 1: synthesize terminals, then raise."""
    engine = _FakeAsyncOmni(states={"i0": _FakeRequestState("i0", "a")})
    engine.late_states = {"i1": _FakeRequestState("i1", "b")}
    engine.fail_straggler_abort = True
    server = _make_server(engine)

    with pytest.raises(RuntimeError, match="abort rpc failed"):
        await server.abort_all_requests()

    assert engine.abort_calls == [["a"], ["b"]]
    # Batch 1 got its terminal from the engine; the straggler got a synthetic one.
    assert engine.request_states["i0"].queue.qsize() == 1
    assert engine.request_states["i1"].queue.qsize() == 1


class _RpcRecordingEngine:
    """Records ``collective_rpc`` methods and returns a scripted stage result."""

    def __init__(self, results=None):
        self.rpc_calls: list[str] = []
        self._results = list(results if results is not None else [{"supported": True}])

    async def collective_rpc(self, method, *args, **kwargs):
        self.rpc_calls.append(method)
        return list(self._results)


def _make_diffusion_cache_server(engine, *, prompt_embed_cache: bool):
    """A diffusion-strategy server whose conditioning cache is on or off."""
    server = _make_server(engine)
    server._generate_strategy = object.__new__(DiffusionStrategy)
    server.config = SimpleNamespace(free_cache_engine=True, enable_prompt_embed_cache=prompt_embed_cache)
    return server


async def test_disabled_prompt_embed_cache_never_issues_the_flush_rpc():
    engine = _RpcRecordingEngine()
    server = _make_diffusion_cache_server(engine, prompt_embed_cache=False)

    await server._invalidate_policy_caches()

    assert engine.rpc_calls == []


async def test_enabled_prompt_embed_cache_still_issues_the_flush_rpc():
    engine = _RpcRecordingEngine()
    server = _make_diffusion_cache_server(engine, prompt_embed_cache=True)

    await server._invalidate_policy_caches()

    assert engine.rpc_calls == ["clear_prompt_embed_cache"]


@pytest.mark.asyncio
async def test_failed_publication_blocks_admission_until_retry(request_level_server):
    from unittest.mock import AsyncMock

    server = request_level_server
    server._active_generations = 0
    server.collective_rpc = AsyncMock(side_effect=[RuntimeError("partial"), None])
    server.clear_kv_cache = AsyncMock()
    server.set_global_steps = AsyncMock()
    args = dict(use_shm=True, zmq_update_id="first", timeout_s=1)
    with pytest.raises(RuntimeError, match="partial"):
        await server.publish_ipc_weights(**args)
    server.set_global_steps.assert_not_awaited()
    with pytest.raises(RuntimeError, match="Weights unavailable"):
        await server.generate(prompt_ids=[1], sampling_params={}, request_id="probe")
    await server.publish_ipc_weights(**dict(args, zmq_update_id="retry"))
    assert server._weights_unavailable
    with pytest.raises(RuntimeError, match="No matching"):
        await server.commit_ipc_weights("first", 7)
    await server.commit_ipc_weights("retry", 7)
    server.clear_kv_cache.assert_awaited_once()
    server.set_global_steps.assert_awaited_once_with(7)
    assert not server._weights_unavailable


@pytest.mark.parametrize("method", ["sleep", "release_kv_cache"])
async def test_keep_paused_requests_survive_memory_release(request_level_server, method):
    server = request_level_server
    await server.pause_generation(mode="keep")
    server.wait_for_requests_to_drain = AsyncMock()
    await getattr(server, method)()
    server.wait_for_requests_to_drain.assert_not_awaited()
    assert server.engine.sleep_calls[-1]["mode"] == "keep"
    assert server.engine.request_states
    await server.resume_generation()
    assert not server._keep_paused


async def test_decode_across_keep_pause_is_unverified(request_level_server):
    server = request_level_server

    async def decode(**kwargs):
        await server.pause_generation(mode="keep")
        server.global_steps = 2
        await server.resume_generation()
        return SimpleNamespace(extra_fields={"rollout_policy_version": 2, "serving_provenance_verified": True})

    server._generate_strategy = SimpleNamespace(generate=decode)
    result = await server.generate(prompt_ids=[1], sampling_params={}, request_id="late")
    assert result.extra_fields == {"serving_provenance_verified": False}


async def test_http_drains_and_stays_closed_after_reset_refusal(request_level_server):
    server = request_level_server
    server.config.external_kv_cache_invalidation = "reset"
    server.engine.reset_prefix_cache = AsyncMock(return_value=False)
    server.collective_rpc = AsyncMock()
    entered, release = asyncio.Event(), asyncio.Event()

    async def stream(scope, receive, send):
        entered.set()
        await release.wait()

    gate = server._publication_gate(stream)
    send = AsyncMock()
    request = asyncio.create_task(gate({"type": "http"}, None, send))
    await asyncio.wait_for(entered.wait(), 1)
    publication = asyncio.create_task(server.publish_ipc_weights(use_shm=True, zmq_update_id="abc", timeout_s=2))
    await asyncio.sleep(0)
    server.collective_rpc.assert_not_awaited()
    assert server._weights_unavailable
    release.set()
    await asyncio.gather(request, publication)
    with pytest.raises(ValueError, match="global_steps"):
        await server.commit_ipc_weights("abc", None)
    server.clear_kv_cache = server._reset_prefix_cache
    with pytest.raises(RuntimeError, match="refused"):
        await server.commit_ipc_weights("abc", 8)
    server.engine.reset_prefix_cache.assert_awaited_once_with(reset_connector=True)
    assert server.global_steps == 0
    await gate({"type": "http"}, None, send)
    assert send.await_args_list[0].args[0]["status"] == 503
    await gate({"type": "websocket"}, None, send)
    assert send.await_args.args[0]["type"] == "websocket.close"


async def test_quiesce_blocks_direct_traffic(request_level_server):
    server = request_level_server
    server._submission_paused = True
    app, send = AsyncMock(), AsyncMock()
    gate = server._publication_gate(app)
    await gate({"type": "http"}, None, send)
    assert send.await_args_list[0].args[0]["status"] == 503
    await gate({"type": "websocket"}, None, send)
    send.assert_awaited_with({"type": "websocket.close", "code": 1013})
    app.assert_not_awaited()
