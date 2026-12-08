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
"""NativeRewardExecutor hosting of class-based scorers (protocol + microbatcher)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from verl_omni.reward_loop import reward_model_executor as executor_module
from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor, build_native_reward_executors
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import register_scorer
from verl_omni.workers.config.reward import NativeRewardModelExecutorConfig, RewardModelSpec

_TEST_MODULE = "tests.reward_loop.test_native_scorer_executor_on_cpu"


@register_scorer("cpu-fake-scorer")
class FakeScorer(RewardScorer):
    """Records lifecycle calls; scores request kwarg ``i`` back as ``score``."""

    max_batch_size = 4
    supports_cpu_offload = True

    instances = 0

    def __init__(self, fail_load: bool = False):
        self.fail_load = fail_load
        self.calls: list[str] = []
        self.batches: list[list[int]] = []
        FakeScorer.instances += 1

    def load(self, device):
        self.calls.append(f"load:{device}")
        if self.fail_load:
            raise OSError("weights unavailable")

    def score_batch(self, batch):
        self.batches.append([request["i"] for request in batch])
        return [{"score": request["i"]} for request in batch]

    def wake_up(self):
        self.calls.append("wake_up")

    def sleep(self):
        self.calls.append("sleep")

    def close(self):
        self.calls.append("close")


class NonOffloadScorer(FakeScorer):
    supports_cpu_offload = False


class ModelPathScorer(FakeScorer):
    """Accepts the top-level ``model_path`` injection like a weights-backed scorer."""

    def __init__(self, model_path: str | None = None):
        super().__init__()
        self.model_path = model_path


class GatedScorer(FakeScorer):
    def __init__(self):
        super().__init__()
        self._loop = asyncio.get_running_loop()
        self.entered = asyncio.Event()
        self.release = threading.Event()

    def score_batch(self, batch):
        self.batches.append([request["i"] for request in batch])
        self._loop.call_soon_threadsafe(self.entered.set)
        # Sync score_batch runs in an executor thread; block it, not the loop.
        if not self.release.wait(timeout=30):
            raise TimeoutError("gated forward was never released")
        return [{"score": request["i"]} for request in batch]


class AsyncGatedScorer(FakeScorer):
    """Async gated forward — cancellation propagates into the coroutine itself."""

    def __init__(self):
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def score_batch(self, batch):
        self.batches.append([request["i"] for request in batch])
        self.entered.set()
        await self.release.wait()
        return [{"score": request["i"]} for request in batch]


class LegacyModel:
    """Legacy native model shape: infer() + opt-in CPU offload pair."""

    supports_cpu_offload = True

    def __init__(self, device=None):
        self.device = device

    async def infer(self, prompts, images):
        return [{"score": len(prompts)}]

    async def sleep(self):
        pass

    async def wake_up(self):
        pass

    async def close(self):
        pass


class LoadFailingScorer(RewardScorer):
    """Fails load() after construction; close() must still dispose the half-built scorer."""

    max_batch_size = 4
    instances: list["LoadFailingScorer"] = []

    def __init__(self):
        self.closed = False
        LoadFailingScorer.instances.append(self)

    def load(self, device):
        raise OSError("weights unavailable")

    def score_batch(self, batch):
        return [{"score": request["i"]} for request in batch]

    def close(self):
        self.closed = True


def _executor(
    monkeypatch,
    model_ref: str,
    kwargs: dict | None = None,
    model_path: str | None = None,
    *,
    forward_lock: asyncio.Lock | None = None,
) -> NativeRewardExecutor:
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)
    return NativeRewardExecutor(
        RewardModelSpec(
            name="fake",
            backend="native",
            model_path=model_path,
            executor_config={"model": model_ref, "kwargs": kwargs or {}},
        ),
        forward_lock=forward_lock,
    )


@pytest.mark.parametrize("method", ["wake_up", "score", "infer", "sleep", "close"])
def test_executor_rejects_another_event_loop_before_mutation(monkeypatch, method):
    loop = asyncio.new_event_loop()
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:FakeScorer")
    try:
        loop.run_until_complete(executor.wake_up())
        loop.run_until_complete(executor.sleep())
        model = executor._model
        calls = list(model.calls)
        call = getattr(executor, method)
        with pytest.raises(RuntimeError, match="across event loops"):
            asyncio.run(call({"i": 1}) if method in ("score", "infer") else call())
        assert executor._model is model
        assert model.calls == calls
        assert not executor._awake and not executor._closed
    finally:
        loop.run_until_complete(executor.close())
        loop.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_ref", [f"{_TEST_MODULE}:FakeScorer", f"pkg://{_TEST_MODULE}:FakeScorer"])
async def test_wake_loads_scorer_and_scores_through_the_microbatcher(monkeypatch, model_ref):
    FakeScorer.instances = 0
    executor = _executor(monkeypatch, model_ref)
    await executor.wake_up()
    try:
        assert FakeScorer.instances == 1
        scorer = executor._model
        assert scorer.calls[0].startswith("load:cpu")
        assert executor.reward_kwargs() == {"reward_model": executor}

        results = await asyncio.gather(*(executor.score({"i": i}) for i in range(3)))
        assert results == [{"score": i} for i in range(3)]
        assert scorer.batches == [[0, 1, 2]]
    finally:
        await executor.close()
    assert scorer.calls[-1] == "close"


@pytest.mark.asyncio
async def test_spec_model_path_forwarding_precedence_and_loud_rejection(monkeypatch):
    forwarded = _executor(monkeypatch, f"{_TEST_MODULE}:ModelPathScorer", model_path="/weights/from-spec")
    await forwarded.wake_up()
    assert forwarded._model.model_path == "/weights/from-spec"
    await forwarded.close()

    overridden = _executor(
        monkeypatch,
        f"{_TEST_MODULE}:ModelPathScorer",
        kwargs={"model_path": "/weights/from-kwargs"},
        model_path="/weights/from-spec",
    )
    await overridden.wake_up()
    assert overridden._model.model_path == "/weights/from-kwargs"
    await overridden.close()

    # FakeScorer takes no model_path; the injection must fail loudly.
    rejected = _executor(monkeypatch, f"{_TEST_MODULE}:FakeScorer", model_path="/weights/from-spec")
    with pytest.raises(TypeError, match="model_path"):
        await rejected.wake_up()


@pytest.mark.asyncio
async def test_scoring_requires_awake_scorer_and_infer_is_rejected(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:FakeScorer")
    with pytest.raises(RuntimeError, match="not awake"):
        await executor.score({"i": 0})
    await executor.wake_up()
    try:
        with pytest.raises(TypeError, match="score"):
            await executor.infer(prompts=[], images=[])
        assert await executor.score({"i": 1}) == {"score": 1}
    finally:
        await executor.close()
    with pytest.raises(RuntimeError, match="not awake"):
        await executor.score({"i": 0})


@pytest.mark.asyncio
async def test_offload_sleep_pauses_consumer_and_reuses_instance_on_wake(monkeypatch):
    FakeScorer.instances = 0
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:FakeScorer")
    await executor.wake_up()
    scorer = executor._model
    assert await executor.score({"i": 0}) == {"score": 0}

    await executor.sleep()
    assert scorer.calls == [scorer.calls[0], "sleep"]
    assert executor._microbatcher._state == "paused"
    with pytest.raises(RuntimeError, match="not awake"):
        await executor.score({"i": 1})

    await executor.wake_up()
    assert scorer.calls == [scorer.calls[0], "sleep", "wake_up"]
    assert FakeScorer.instances == 1
    assert await executor.score({"i": 1}) == {"score": 1}
    await executor.close()


@pytest.mark.asyncio
async def test_non_offload_sleep_disposes_scorer_and_wake_rebuilds(monkeypatch):
    FakeScorer.instances = 0
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:NonOffloadScorer")
    await executor.wake_up()
    first = executor._model
    assert await executor.score({"i": 0}) == {"score": 0}

    await executor.sleep()
    assert first.calls[-1] == "close"
    assert executor._model is None

    await executor.wake_up()
    assert FakeScorer.instances == 2
    assert await executor.score({"i": 1}) == {"score": 1}
    await executor.close()


@pytest.mark.asyncio
async def test_failed_load_fails_closed(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:FakeScorer", kwargs={"fail_load": True})
    with pytest.raises(OSError, match="weights unavailable"):
        await executor.wake_up()
    assert executor._closed
    with pytest.raises(RuntimeError, match="closed"):
        await executor.wake_up()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_device", (False, True))
async def test_failed_load_disposes_the_half_built_scorer(monkeypatch, shared_device):
    LoadFailingScorer.instances = []
    executor = _executor(
        monkeypatch, f"{_TEST_MODULE}:LoadFailingScorer", forward_lock=asyncio.Lock() if shared_device else None
    )
    with pytest.raises(OSError, match="weights unavailable"):
        await executor.wake_up()
    assert executor._closed
    assert LoadFailingScorer.instances[0].closed


@pytest.mark.asyncio
async def test_sleep_waits_for_the_in_flight_forward_before_offload(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:GatedScorer")
    await executor.wake_up()
    scorer = executor._model
    scoring = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    sleeping = asyncio.create_task(executor.sleep())
    for _ in range(10):
        await asyncio.sleep(0)
    assert not sleeping.done(), "sleep must wait for the in-flight forward, not abandon it"

    scorer.release.set()
    assert await scoring == {"score": 0}
    await sleeping
    assert scorer.calls[-1] == "sleep"
    await executor.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_device", (False, True))
async def test_sleep_fails_queued_requests_retryably_and_offloads_after_the_accepted_forward(
    monkeypatch, shared_device
):
    executor = _executor(
        monkeypatch, f"{_TEST_MODULE}:GatedScorer", forward_lock=asyncio.Lock() if shared_device else None
    )
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    queued = [asyncio.create_task(executor.score({"i": i})) for i in (1, 2)]

    sleeping = asyncio.create_task(executor.sleep())
    outcomes = await asyncio.gather(*queued, return_exceptions=True)
    assert all(isinstance(outcome, RuntimeError) and "retry after wake_up" in str(outcome) for outcome in outcomes)
    for _ in range(10):
        await asyncio.sleep(0)
    assert not sleeping.done(), "weights must not offload while the accepted forward runs"
    assert "sleep" not in scorer.calls

    scorer.release.set()
    assert await accepted == {"score": 0}
    await sleeping
    assert scorer.batches == [[0]], "queued requests must fail, not score"
    assert scorer.calls[-1] == "sleep"
    await executor.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_device", (False, True))
async def test_close_fails_queued_requests_and_closes_after_the_accepted_forward(monkeypatch, shared_device):
    executor = _executor(
        monkeypatch, f"{_TEST_MODULE}:GatedScorer", forward_lock=asyncio.Lock() if shared_device else None
    )
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    queued = [asyncio.create_task(executor.score({"i": i})) for i in (1, 2)]

    closing = asyncio.create_task(executor.close())
    outcomes = await asyncio.gather(*queued, return_exceptions=True)
    assert all(
        isinstance(outcome, RuntimeError) and "closed before this request was accepted" in str(outcome)
        for outcome in outcomes
    )
    for _ in range(10):
        await asyncio.sleep(0)
    assert not closing.done(), "teardown must join the accepted forward before disposing weights"

    scorer.release.set()
    assert await accepted == {"score": 0}
    await closing
    assert scorer.batches == [[0]], "queued requests must fail, not score"
    assert scorer.calls[-1] == "close"


@pytest.mark.asyncio
async def test_caller_cancellation_withdraws_a_queued_request_before_dequeue(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:GatedScorer")
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    requests = [{"data_source": "same", "solution_image": torch.full((3, 2, 2), index), "i": index} for index in (1, 2)]
    first, cancelled = [asyncio.create_task(executor.score(request)) for request in requests]
    try:
        async with executor._microbatcher._cond:
            await asyncio.wait_for(
                executor._microbatcher._cond.wait_for(lambda: len(executor._microbatcher._queue) == 2), 5
            )
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cancelled, 5)
        assert len(executor._microbatcher._queue) == 1

        scorer.release.set()
        assert await asyncio.wait_for(accepted, 5) == {"score": 0}
        assert await asyncio.wait_for(first, 5) == {"score": 1}
        assert await executor.score({"i": 3}) == {"score": 3}
        assert scorer.batches == [[0], [1], [3]], "only the cancelled request is withdrawn"
    finally:
        scorer.release.set()
        await asyncio.wait_for(asyncio.gather(accepted, first, cancelled, return_exceptions=True), 5)
        await asyncio.wait_for(executor.close(), 5)


@pytest.mark.asyncio
async def test_caller_cancellation_while_capacity_blocked_never_queues_the_request(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:GatedScorer")
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)

    queued = [asyncio.create_task(executor.score({"i": i})) for i in range(1, 65)]
    for _ in range(10):
        await asyncio.sleep(0)
    assert len(executor._microbatcher._queue) == 64, "default max_inflight"
    blocked = asyncio.create_task(executor.score({"i": 100}))
    for _ in range(10):
        await asyncio.sleep(0)
    assert not blocked.done(), "the submitter must park on the full queue"

    blocked.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked
    assert len(executor._microbatcher._queue) == 64, "the cancelled submit must not occupy a slot"

    scorer.release.set()
    assert await accepted == {"score": 0}
    outcomes = await asyncio.gather(*queued, return_exceptions=True)
    assert outcomes == [{"score": i} for i in range(1, 65)]
    assert scorer.batches == [[0]] + [[4 * k + j for j in range(1, 5)] for k in range(16)], (
        "max_batch_size packs the drained queue; the capacity-blocked request is never scored"
    )
    await executor.close()


@pytest.mark.asyncio
async def test_caller_cancellation_after_acceptance_settles_the_forward_first(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:GatedScorer")
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)

    accepted.cancel()
    for _ in range(10):
        await asyncio.sleep(0)
    assert not accepted.done(), "cancellation must wait for the accepted forward to settle"
    assert not executor._idle.is_set(), "in-flight accounting must hold sleep/close back"

    scorer.release.set()
    with pytest.raises(asyncio.CancelledError):
        await accepted
    assert scorer.batches == [[0]], "the accepted forward still ran to settlement"
    assert await executor.score({"i": 1}) == {"score": 1}
    await executor.close()


@pytest.mark.asyncio
async def test_consumer_cancellation_keeps_the_sync_forward_owned_until_the_thread_settles(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:GatedScorer")
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    consumer = executor._microbatcher._consumer
    sleeping = asyncio.create_task(executor.sleep())

    consumer.cancel()
    for _ in range(10):
        await asyncio.sleep(0)
    assert not accepted.done(), "the forward thread must stay owned, not failed early"
    assert not sleeping.done(), "weights must not offload while the forward thread still runs"
    assert "sleep" not in scorer.calls

    scorer.release.set()
    with pytest.raises(RuntimeError, match="consumer was cancelled"):
        await accepted
    await sleeping
    assert scorer.calls[-1] == "sleep"
    await executor.close()


@pytest.mark.asyncio
async def test_close_still_disposes_when_its_consumer_join_is_cancelled(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:AsyncGatedScorer")
    await executor.wake_up()
    scorer = executor._model
    accepted = asyncio.create_task(executor.score({"i": 0}))
    await asyncio.wait_for(scorer.entered.wait(), 5)
    consumer = executor._microbatcher._consumer

    closing = asyncio.create_task(executor.close())
    for _ in range(10):
        await asyncio.sleep(0)
    assert not closing.done(), "close must not finish while the accepted forward runs"

    consumer.cancel()
    with pytest.raises(RuntimeError, match="consumer was cancelled"):
        await accepted
    await closing
    assert scorer.calls[-1] == "close", "the scorer must be disposed despite the cancelled join"
    await executor.close(), "repeat close after successful cleanup returns cleanly"


@pytest.mark.asyncio
async def test_legacy_native_model_still_serves_infer(monkeypatch):
    executor = _executor(monkeypatch, f"{_TEST_MODULE}:LegacyModel")
    await executor.wake_up()
    try:
        with pytest.raises(TypeError, match="infer"):
            await executor.score({"i": 0})
        assert await executor.infer(prompts=["p"], images=["i"]) == [{"score": 1}]
    finally:
        await executor.close()


def test_empty_accelerator_cache_only_runs_on_an_available_accelerator(monkeypatch):
    calls = []

    def backend(*, has_cache: bool, available: bool):
        namespace = SimpleNamespace(is_available=lambda: available)
        if has_cache:
            namespace.empty_cache = lambda: calls.append("flushed")
        return namespace

    monkeypatch.setattr(
        executor_module,
        "torch",
        SimpleNamespace(
            cuda=backend(has_cache=True, available=True),
            cpu=backend(has_cache=False, available=False),
            mps=backend(has_cache=True, available=False),
        ),
    )
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cuda")
    executor_module._empty_accelerator_cache()
    assert calls == ["flushed"]

    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    executor_module._empty_accelerator_cache()
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "mps")
    executor_module._empty_accelerator_cache()
    assert calls == ["flushed"], "backends without a cache or unavailable must be skipped"


@pytest.mark.parametrize("model", ["cpu-fake-scorer", "unknown-scorer"])
def test_executor_config_rejects_bare_registered_names(model):
    """The public config accepts import specs rather than registry-name shorthand."""
    with pytest.raises(ValueError, match="requires executor.model"):
        NativeRewardModelExecutorConfig(model=model)


@pytest.mark.parametrize(
    "model", [f"{_TEST_MODULE}:FakeScorer", f"pkg://{_TEST_MODULE}:FakeScorer", "reward.py:Scorer"]
)
def test_executor_config_accepts_import_specs(model):
    assert NativeRewardModelExecutorConfig(model=model).model == model


@pytest.mark.asyncio
async def test_colocated_scorer_forward_waits_for_cancelled_peer_to_settle(monkeypatch):
    monkeypatch.setattr(NativeRewardExecutor, "_placement_device", lambda self: torch.device("cpu"))
    workers = build_native_reward_executors(
        {
            name: RewardModelSpec(name=name, backend="native", executor_config={"model": f"{_TEST_MODULE}:{model}"})
            for name, model in (("first", "GatedScorer"), ("second", "AsyncGatedScorer"))
        }
    )
    first, second = workers.values()
    await asyncio.gather(first.wake_up(), second.wake_up())
    first_call = asyncio.create_task(first.score({"i": 1}))
    second_call = None
    try:
        await asyncio.wait_for(first._model.entered.wait(), timeout=5)
        second_call = asyncio.create_task(second.score({"i": 2}))
        async with asyncio.timeout(5):
            while second.get_runtime_stats()["accepted_requests"] < 1:
                await asyncio.sleep(0)
        first_call.cancel()
        await asyncio.sleep(0)
        assert not first_call.done()
        assert not second._model.entered.is_set()

        first._model.release.set()
        with pytest.raises(asyncio.CancelledError):
            await first_call
        await asyncio.wait_for(second._model.entered.wait(), timeout=5)
        second._model.release.set()
        assert await second_call == {"score": 2}
    finally:
        first._model.release.set()
        second._model.release.set()
        await asyncio.gather(*(task for task in (first_call, second_call) if task is not None), return_exceptions=True)
        await asyncio.gather(first.close(), second.close())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "scorer_method"),
    [("wake_up", "load"), ("wake_up", "wake_up"), ("sleep", "sleep"), ("close", "close")],
)
async def test_colocated_lifecycle_waits_for_peer_forward(monkeypatch, method, scorer_method):
    events = asyncio.Queue()
    monkeypatch.setattr(NativeRewardExecutor, "_placement_device", lambda self: torch.device("cpu"))
    specs = {
        name: RewardModelSpec(name=name, backend="native", executor_config={"model": f"{_TEST_MODULE}:{model}"})
        for name, model in (("first", "AsyncGatedScorer"), ("second", "FakeScorer"))
    }
    first, second = build_native_reward_executors(specs).values()
    independent = build_native_reward_executors(specs)["second"]
    lock = first._forward_lock
    assert lock is not None and lock is second._forward_lock
    assert independent._forward_lock is not lock
    acquire = lock.acquire

    async def observe_acquire():
        if lock.locked():
            events.put_nowait("waiting for device")
        return await acquire()

    monkeypatch.setattr(lock, "acquire", observe_acquire)
    await first.wake_up()
    await independent.wake_up()
    if scorer_method != "load":
        await second.wake_up()
        if scorer_method == "wake_up":
            await second.sleep()

    original = getattr(FakeScorer, scorer_method)

    async def observe(scorer, *args):
        events.put_nowait(scorer_method)
        original(scorer, *args)

    monkeypatch.setattr(FakeScorer, scorer_method, observe)
    monkeypatch.setattr(executor_module, "_empty_accelerator_cache", lambda: events.put_nowait("cache cleanup"))
    scoring = asyncio.create_task(first.score({"i": 1}))
    other_score = lifecycle = None
    try:
        await asyncio.wait_for(first._model.entered.wait(), timeout=5)
        other_score = asyncio.create_task(independent.score({"i": 2}))
        done, _ = await asyncio.wait((other_score,), timeout=5)
        assert other_score in done and other_score.result() == {"score": 2}
        lifecycle = asyncio.create_task(getattr(second, method)())
        assert await asyncio.wait_for(events.get(), timeout=5) == "waiting for device"

        first._model.release.set()
        assert await scoring == {"score": 1}
        await asyncio.wait_for(lifecycle, timeout=5)
        assert events.get_nowait() == scorer_method
        if method in ("sleep", "close"):
            assert events.get_nowait() == "cache cleanup"
    finally:
        first._model.release.set()
        await asyncio.gather(
            *(task for task in (scoring, other_score, lifecycle) if task is not None), return_exceptions=True
        )
        await asyncio.gather(first.close(), second.close(), independent.close())


@pytest.mark.asyncio
async def test_colocated_executor_rejects_a_legacy_infer_adapter():
    executors = build_native_reward_executors(
        {
            name: RewardModelSpec(name=name, backend="native", executor_config={"model": f"{_TEST_MODULE}:{model}"})
            for name, model in (("scorer", "FakeScorer"), ("legacy", "LegacyModel"))
        }
    )
    with pytest.raises(TypeError, match="Co-located native model 'legacy' must implement RewardScorer"):
        await executors["legacy"].wake_up()
