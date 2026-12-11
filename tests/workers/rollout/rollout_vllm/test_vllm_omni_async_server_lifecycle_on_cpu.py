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

import asyncio
import queue
from types import SimpleNamespace

import pytest

server_module = pytest.importorskip("verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server")

from verl.workers.rollout.replica import RolloutMode  # noqa: E402

from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer  # noqa: E402
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_strategy_base import OmniStrategyBase  # noqa: E402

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

    async def abort(self, request_ids):
        self.calls.append("abort")
        self.abort_calls.append(request_ids if isinstance(request_ids, list) else [request_ids])
        if self.fail_abort:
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
    return server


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


@pytest.mark.parametrize("step_execution", [False, True])
async def test_resident_standalone_pause_uses_supported_engine_mode(step_execution):
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
    from vllm_omni.entrypoints import AsyncOmni

    execution_mode = DiffusionExecutionMode.STEP_BATCH if step_execution else DiffusionExecutionMode.REQUEST_BATCH

    async def engine_rpc(method, *, stage_ids, kwargs):
        DiffusionEngine._check_pause_request(SimpleNamespace(execution_mode=execution_mode), kwargs)

    frontend = SimpleNamespace(
        _pause_cond=asyncio.Condition(),
        _paused_stage_ids=set(),
        _name="lifecycle-test",
        _split_stage_ids_by_type=lambda stage_ids: ([], [0]),
        _cancel_pending_submits=lambda: None,
        _engine_core_rpc=engine_rpc,
    )
    engine = _FakeAsyncOmni()

    async def pause(**kwargs):
        await AsyncOmni.pause_generation(frontend, **kwargs)
        engine.pause_calls.append(kwargs)

    engine.pause_generation = pause
    server = _make_server(engine, rollout_mode=RolloutMode.STANDALONE, free_cache_engine=False)
    server.config.step_execution = step_execution
    await server.abort_all_requests()
    assert [call["mode"] for call in engine.pause_calls] == (["abort"] if step_execution else ["keep", "abort"])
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


def _build_async_omni(stage_type: str):
    """Drive the real AsyncOmni state machine; only RPC plumbing is stubbed.

    ``stage_type`` selects a pure-diffusion ("diffusion") or pure-AR ("llm")
    single-stage engine.
    """
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    ack = SimpleNamespace(status="SUCCESS")
    engine_rpc: list[str] = []

    async def _engine_core_rpc(method, stage_ids=None, args=(), kwargs=None):
        engine_rpc.append(method)
        return []

    async def _acks(*args, **kwargs):
        return [ack]

    omni = object.__new__(AsyncOmni)
    omni.engine = SimpleNamespace(
        stage_clients=[SimpleNamespace(stage_type=stage_type)],
        stage_configs=[SimpleNamespace(stage_type=stage_type)],
    )
    omni.input_processor = None
    omni._paused_stage_ids = set()
    omni._pause_cond = asyncio.Condition()
    omni._admitting = 0
    omni._paused = False
    omni._hold_admission_until_resume = False
    omni._level2_sleeping = False
    omni._sleeping_tags = {"weights"}
    omni._stage_sleeping_tags = {}
    # RPC plumbing stubs — not the contract under test.
    omni.reset_mm_cache = _acks
    omni._final_output_handler = lambda: None
    omni._sleep_diffusion = _acks
    omni._wake_diffusion = _acks
    omni._record_stage_sleep = lambda stage_ids, tags: None
    omni._sleeping_tags_for_stages = lambda stage_ids: {"weights"}
    omni._clear_stage_sleep = lambda stage_ids, tags: None
    omni._engine_core_rpc = _engine_core_rpc
    omni._engine_rpc_log = engine_rpc
    return omni


async def test_diffusion_only_sleep_wake_needs_no_resume_generation():
    """Pure-diffusion sleep must not set the admission hold.

    Diffusion v1 sync has no resume bridge; if the engine ever holds
    admission on diffusion sleep, that trainer hangs silently — this
    fails first.
    """
    omni = _build_async_omni("diffusion")

    await omni.sleep(level=1)

    assert omni._paused is True, "race guard set during sleep"
    assert omni._hold_admission_until_resume is False, "no AR stages — the hold must NOT be set"
    assert omni._engine_rpc_log == [], "diffusion sleep must not touch EngineCore RPCs"

    await omni.wake_up()

    assert omni._paused is False, "diffusion-only wake must restore admission by itself"


async def test_ar_sleep_wake_requires_resume_generation_contrast():
    """The AR-side contrast that makes the omni_sync bridge load-bearing."""
    omni = _build_async_omni("llm")

    await omni.sleep(level=1)
    assert omni._hold_admission_until_resume is True

    await omni.wake_up()
    assert omni._paused is True, "wake must keep the hold for AR stages"
    assert "sleep" in omni._engine_rpc_log and "wake_up" in omni._engine_rpc_log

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
