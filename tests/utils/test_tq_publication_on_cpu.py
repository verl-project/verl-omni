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
"""CPU unit and fault-injection tests for TransferQueue sealed publication and group readiness."""

from __future__ import annotations

import asyncio
import gc
import weakref
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

from tests.utils.fake_transfer_queue import FakeTQClient
from verl_omni.agent_loop.diffusion_agent_loop import _InternalDiffusionAgentLoopOutput
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ, _StreamingRewardError
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.trainer.diffusion.diffusion_algos import compute_flow_grpo_outcome_advantage
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.utils.tq_publication import (
    PUBLICATION_SCHEMA_VERSION,
    PUBLICATION_STATE_COMMITTED,
    PUBLICATION_STATE_FAILED,
    PUBLICATION_STATE_PARTIAL,
    TAG_PUBLICATION_ATTEMPT_ID,
    TAG_PUBLICATION_EXPECTED_COUNT,
    TAG_PUBLICATION_SESSION_ID,
    TAG_PUBLICATION_SESSIONS,
    TAG_PUBLICATION_STATE,
    TAG_PUBLICATION_VERSION,
    PromptPublication,
    SealedReplayBuffer,
    SealedReplayBufferAsync,
    SupersededPublicationError,
    validate_committed_group,
)

_WAIT_S = 30


async def _wait(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), _WAIT_S)


async def _bounded(awaitable: Any) -> Any:
    return await asyncio.wait_for(awaitable, _WAIT_S)


async def _unreachable(*args: Any, **kwargs: Any) -> Any:
    raise ConnectionError("controller unreachable")


def _output(step: int | None = 2, *, reward: float | None = 1.0, val: int = 7) -> _InternalDiffusionAgentLoopOutput:
    extra = {} if step is None else {"global_steps": step, "min_global_steps": step, "max_global_steps": step}
    return _InternalDiffusionAgentLoopOutput(
        prompt_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
        response_diffusion_output=torch.full((1, 2, 2), val, dtype=torch.float32),
        reward_score=reward,
        num_turns=1,
        metrics=AgentLoopMetrics(),
        extra_fields=extra,
    )


async def _step_one_output(self: Any, *args: Any, **kwargs: Any) -> _InternalDiffusionAgentLoopOutput:
    return _output(step=1)


def _make_worker(
    run_fn: Any,
    *,
    n: int = 2,
    trainer_mode: str = "colocate_async",
    drop_incomplete: bool = False,
    named: bool = False,
) -> Any:
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.background_tasks = set()
    worker._closing = False
    worker._fatal_reward_error = None
    worker._unresolved_publications = {}
    worker._orphaned_rows = set()
    worker.rollout_config = SimpleNamespace(n=n, val_kwargs=SimpleNamespace(n=n, seed=0))
    worker.async_reward_client = SimpleNamespace(requires_drain=named) if named else None
    worker.config = OmegaConf.create(
        {"trainer": {"v1": {"trainer_mode": trainer_mode, "sampler": {"drop_incomplete_groups": drop_incomplete}}}}
    )
    worker._run_agent_loop = MethodType(run_fn, worker)
    return worker


async def _run(worker: Any, uid: str = "p1", *, step: int | None = 1, validate: bool = False) -> None:
    await worker._run_prompt(
        prompt={"uid": uid, "agent_name": "a", "index": 0, "gen_batch_seq": 0},
        sampling_params={},
        trajectory={"step": step, "validate": validate},
        prompt_index=0,
    )


def _make_buffer(async_mode: bool = True, **kwargs: Any) -> Any:
    cls = SealedReplayBufferAsync if async_mode else SealedReplayBuffer
    mode = "colocate_async" if async_mode else "sync"
    return cls(
        trainer_mode=mode,
        trainer_config={},
        max_off_policy_threshold=8,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0,
        **kwargs,
    )


def _rows(fake_tq: FakeTQClient, uid: str, partition_id: str = "train") -> list[str]:
    return sorted(key for key in fake_tq.tags(partition_id) if key.startswith(f"{uid}_"))


def _seed_committed_group(fake_tq: FakeTQClient, uid: str, scores: list[float], *, step: int = 1) -> None:
    publication = PromptPublication(uid, len(scores), attempt_id=f"{uid}att")
    for sid, score in enumerate(scores):
        publication.seal(sid)
        fake_tq.seed_row(f"{uid}_{sid}_0", publication.row_tag(sid), fields={"rm_scores": torch.tensor([score])})
    fake_tq.seed_row(uid, {"is_prompt": True, **publication.commit_tag(step)})


class _Payload:
    pass


def test_prompt_publication_invariants_early_seal_and_immediate_payload_release():
    for bad_uid in ("", "bad_uid"):
        with pytest.raises(ValueError, match="uid"):
            PromptPublication(bad_uid, 2)
    with pytest.raises(ValueError, match="attempt_id"):
        PromptPublication("u1", 2, attempt_id="bad_attempt")
    for bad_count in (0, -1, True):
        with pytest.raises(ValueError, match="expected_count"):
            PromptPublication("u1", bad_count)  # type: ignore[arg-type]

    early = PromptPublication("u1", 2, attempt_id="att1")
    assert early.seal(0) is True and early.seal(1, "buffered") is True and early.is_complete is True
    assert early.pop_buffered_outputs() == [(1, "buffered")]
    with pytest.raises(ValueError, match="group_version"):
        early.commit_tag(None)
    assert early.commit_tag(4) == {
        "status": "finished",
        "global_steps": 5,
        TAG_PUBLICATION_VERSION: PUBLICATION_SCHEMA_VERSION,
        TAG_PUBLICATION_ATTEMPT_ID: "att1",
        TAG_PUBLICATION_STATE: PUBLICATION_STATE_COMMITTED,
        TAG_PUBLICATION_EXPECTED_COUNT: 2,
        TAG_PUBLICATION_SESSIONS: [0, 1],
    }

    strict = PromptPublication("u2", 3, allow_partial=False)
    p0 = _Payload()
    ref0 = weakref.ref(p0)
    assert strict.seal(0, p0) is True
    del p0
    assert ref0() is not None
    with pytest.raises(ValueError, match="already settled"):
        strict.seal(0, _Payload())
    with pytest.raises(ValueError, match="already sealed"):
        strict.fail(0)

    strict.fail(1)
    strict.fail(1)
    gc.collect()
    assert ref0() is None and strict.sealed_sessions == [0] and strict.failed_sessions == [1]

    p2 = _Payload()
    ref2 = weakref.ref(p2)
    assert strict.seal(2, p2) is False
    del p2
    gc.collect()
    assert ref2() is None and strict.pop_buffered_outputs() == [] and strict.commit_tag(1) == {"status": "failure"}


@pytest.mark.asyncio
async def test_candidate_sealing_waits_for_straggler_before_atomic_group_readiness(monkeypatch, caplog):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    fake_tq.seed_prompt("v1", partition_id="val", step=1)
    fast_done, release_slow = asyncio.Event(), asyncio.Event()

    async def run_loop(self, sampling_params, *, session_id, **kwargs):
        if session_id == 0:
            fast_done.set()
            return _output(step=1, reward=0.5)
        await release_slow.wait()
        return _output(step=2, reward=1.5)

    worker = _make_worker(run_loop, n=2)
    replay = _make_buffer(async_mode=True)
    sync_default = _make_buffer(async_mode=False, require_complete_groups=False)
    task = asyncio.create_task(_run(worker, "p1", step=1))
    await _wait(fast_done)
    await asyncio.sleep(0)
    fake_tq.seed_row("p1_99_0", PromptPublication("p1", 2, attempt_id="early").row_tag(0))
    caplog.clear()
    assert replay.get_sampleable_count(global_steps=2, partition_id="train") == 0
    assert replay.get_sampleable_count(global_steps=2, partition_id="val") == 0
    sync_default._sync_metadata_from_transfer_queue()
    assert "Rejecting incomplete or mismatched group" not in caplog.text
    assert replay.partitions["train"] == {}
    assert _rows(fake_tq, "p1") == ["p1_99_0"] and fake_tq.tags()["p1"]["status"] == "running"

    release_slow.set()
    await asyncio.wait_for(task, _WAIT_S)
    assert replay.get_sampleable_count(global_steps=2, partition_id="train") == 1
    batch, _ = replay.sample(global_steps=2, partition_id="train", batch_size=1)
    assert sorted(batch.keys) == ["p1_0_0", "p1_1_0"] and "p1_99_0" not in fake_tq.tags()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trainer_mode", "drop_incomplete", "validate", "expect_partial_put"),
    [
        ("sync", False, False, True),
        ("colocate_async", False, True, True),
        ("sync", True, False, False),
        ("colocate_async", False, False, False),
        ("separate_async", False, False, False),
    ],
)
async def test_sibling_failure_respects_mode_and_manifest_hole(
    monkeypatch, trainer_mode, drop_incomplete, validate, expect_partial_put
):
    fake_tq = FakeTQClient().install(monkeypatch)
    partition = "val" if validate else "train"
    fake_tq.seed_prompt("p1", partition_id=partition, step=1)

    async def run_loop(self, sampling_params, *, session_id, **kwargs):
        if session_id == 1:
            raise RuntimeError("middle session failed")
        return _output(step=1, val=session_id + 1)

    await _run(
        _make_worker(run_loop, n=3, trainer_mode=trainer_mode, drop_incomplete=drop_incomplete), validate=validate
    )
    prompt_tag = fake_tq.tags(partition)["p1"]
    if expect_partial_put:
        assert _rows(fake_tq, "p1", partition) == ["p1_0_0", "p1_2_0"]
        assert prompt_tag[TAG_PUBLICATION_STATE] == PUBLICATION_STATE_PARTIAL
        assert prompt_tag[TAG_PUBLICATION_SESSIONS] == [0, 2]
        batch, _ = _make_buffer(async_mode=False, require_complete_groups=False).sample(
            global_steps=1, partition_id=partition, batch_size=1
        )
        assert sorted(batch.keys) == ["p1_0_0", "p1_2_0"]
    else:
        assert _rows(fake_tq, "p1", partition) == []
        assert prompt_tag["status"] == "failure" and prompt_tag["global_steps"] == 1
        assert TAG_PUBLICATION_STATE not in prompt_tag


@pytest.mark.asyncio
async def test_sync_drop_incomplete_groups_refills_zero_row_failed_batch(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("bad", step=1)

    async def fail_first(self, sampling_params, *, session_id, **kwargs):
        if session_id == 0:
            raise RuntimeError("boom")
        return _output(step=1)

    await _run(_make_worker(fail_first, n=2, trainer_mode="sync", drop_incomplete=True), "bad")

    def refill(count: int) -> int:
        assert count == 1
        pub = PromptPublication("good", 2, attempt_id="ok")
        for sid in range(2):
            pub.seal(sid)
            fake_tq.seed_row(f"good_{sid}_0", {"gen_batch_seq": 1, "prompt_index": 0, **pub.row_tag(sid)})
        fake_tq.seed_row("good", {"is_prompt": True, **pub.commit_tag(1)})
        return 1

    cfg = OmegaConf.create(
        {
            "reward": {},
            "trainer": {
                "v1": {
                    "trainer_mode": "sync",
                    "sync": {},
                    "sampler": {
                        "max_off_policy_threshold": 8,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                        "drop_incomplete_groups": True,
                        "max_incomplete_group_refill_rounds": 2,
                    },
                }
            },
        }
    )
    trainer = SimpleNamespace(
        config=cfg,
        trainer_mode="sync",
        global_steps=1,
        _add_prompts_to_generate=refill,
        _trajectory_uid=PolicyGradientDiffusionTrainerV1._trajectory_uid,
    )
    trainer.replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)
    trainer._sample_rollout_batch = MethodType(PolicyGradientDiffusionTrainerV1._sample_rollout_batch, trainer)

    batch, metrics = PolicyGradientDiffusionTrainerV1._sample_training_batch(trainer, batch_size=1)
    assert list(batch.keys) == ["good_0_0", "good_1_0"]
    assert metrics["training/rollout_failure/evicted_groups"] == 1 and "bad" not in fake_tq.tags()


@pytest.mark.asyncio
async def test_multi_put_failure_preput_step_check_and_cancellation_rollback(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    put = fake_tq.async_put
    put_calls = 0

    async def fail_second_put(data, metadata, **kwargs):
        nonlocal put_calls
        put_calls += 1
        if put_calls == 2:
            raise RuntimeError("injected storage put failure")
        return await put(data, metadata, **kwargs)

    async def mixed_sig(self, sampling_params, *, session_id, **kwargs):
        return _output(step=1, reward=1.0 if session_id == 0 else None)

    fake_tq.async_put = fail_second_put
    await _run(_make_worker(mixed_sig, n=2), "p1")
    assert put_calls == 2 and _rows(fake_tq, "p1") == []
    assert fake_tq.tags()["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED

    async def missing_step(self, *args, **kwargs):
        return _output(step=None)

    fake_tq.seed_prompt("p2", step=1)
    await _run(_make_worker(missing_step, n=2), "p2", step=None)
    assert put_calls == 2 and _rows(fake_tq, "p2") == []
    assert fake_tq.tags()["p2"]["status"] == "failure"

    fake_tq.seed_prompt("p3", step=1)
    entered_put = asyncio.Event()

    async def blocking_put(data, metadata, **kwargs):
        entered_put.set()
        await asyncio.Future()

    fake_tq.async_put = blocking_put
    task = asyncio.create_task(_run(_make_worker(mixed_sig, n=2), "p3"))
    await _wait(entered_put)
    # The batch put registers its keys before it writes fields.
    assert _rows(fake_tq, "p3") == ["p3_0_0"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(task)
    assert _rows(fake_tq, "p3") == [] and fake_tq.tags()["p3"]["status"] == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["unapplied", "applied_pending_sample", "applied_and_consumed", "unreachable"])
async def test_commit_write_uncertainty_matrix(monkeypatch, outcome):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    set_custom_meta = fake_tq.async_set_custom_meta

    async def uncertain_commit(metadata):
        if metadata.custom_meta[0]["status"] != "finished":
            return await set_custom_meta(metadata)
        if outcome.startswith("applied"):
            await set_custom_meta(metadata)
        if outcome == "applied_and_consumed":
            await tq.async_kv_clear(keys="p1", partition_id="train")
        elif outcome == "unreachable":
            fake_tq.async_kv_retrieve_meta = _unreachable
        raise TimeoutError("commit RPC timed out")

    fake_tq.async_set_custom_meta = uncertain_commit
    worker = _make_worker(_step_one_output, n=2)
    try:
        await _run(worker, "p1")
        tags = fake_tq.tags()
        assert (_rows(fake_tq, "p1") == ["p1_0_0", "p1_1_0"]) is (outcome != "unapplied")
        if outcome == "unapplied":
            assert tags["p1"]["status"] == "failure"
        elif outcome == "applied_pending_sample":
            assert tags["p1"]["status"] == "finished"
        elif outcome == "applied_and_consumed":
            assert "p1" not in tags
        else:
            assert tags["p1"]["status"] == "running"
        assert bool(worker._unresolved_publications) is (outcome == "unreachable")
    finally:
        for bg_task in tuple(worker.background_tasks):
            bg_task.cancel()
        await _bounded(asyncio.gather(*tuple(worker.background_tasks), return_exceptions=True))


@pytest.mark.asyncio
async def test_publication_refuses_settled_prompts_and_rows_from_another_attempt(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    with pytest.raises(SupersededPublicationError):
        await PromptPublication("gone", 1).begin()
    assert "gone" not in fake_tq.tags()

    fake_tq.seed_prompt("done", status="finished")
    with pytest.raises(SupersededPublicationError):
        await PromptPublication("done", 1).begin()
    assert fake_tq.tags()["done"]["status"] == "finished"

    fake_tq.seed_prompt("p1")
    pub = PromptPublication("p1", 2, attempt_id="a1")
    await pub.begin()
    pub.seal(0)
    pub.seal(1)
    fake_tq.seed_row("p1_0_0", pub.row_tag(0))
    with pytest.raises(RuntimeError, match="missing or overwritten"):
        await pub.commit(1, written_keys=pub.session_keys)
    fake_tq.seed_row("p1_1_0", PromptPublication("p1", 2, attempt_id="other").row_tag(1))
    with pytest.raises(RuntimeError, match="missing or overwritten"):
        await pub.commit(1, written_keys=pub.session_keys)
    assert fake_tq.tags()["p1"]["status"] == "running"
    fake_tq.seed_row("p1_1_0", pub.row_tag(1))
    await pub.commit(1, written_keys=pub.session_keys)
    assert fake_tq.tags()["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_COMMITTED

    fake_tq.seed_prompt("p2")
    pub2 = PromptPublication("p2", 1)
    await pub2.begin()
    pub2.seal(0)
    fake_tq.seed_row("p2_0_0", pub2.row_tag(0))
    await tq.async_kv_clear(keys="p2", partition_id="train")
    with pytest.raises(SupersededPublicationError):
        await pub2.commit(1, written_keys=["p2_0_0"])
    assert "p2" not in fake_tq.tags()


@pytest.mark.asyncio
async def test_rows_are_cleared_when_prompt_leaves_before_commit(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)

    async def prompt_removed_mid_rollout(self, sampling_params, *, session_id, **kwargs):
        if session_id == 0:
            await tq.async_kv_clear(keys="p1", partition_id="train")
        return _output(step=1)

    await _run(_make_worker(prompt_removed_mid_rollout, n=2), "p1", step=1)
    assert fake_tq.tags() == {}


@pytest.mark.asyncio
async def test_failed_orphan_row_clear_is_retried_and_flushed_at_teardown(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    clear_samples = fake_tq.async_clear_samples
    failures_left = 2.0

    async def flaky_clear(metadata):
        nonlocal failures_left
        if failures_left:
            failures_left -= 1
            raise ConnectionError("clear failed")
        await clear_samples(metadata)

    async def prompt_removed_mid_rollout(self, sampling_params, *, session_id, uid, **kwargs):
        if session_id == 0:
            fake_tq.async_clear_samples = clear_samples
            await tq.async_kv_clear(keys=uid, partition_id="train")
            fake_tq.async_clear_samples = flaky_clear
        return _output(step=1)

    worker = _make_worker(prompt_removed_mid_rollout, n=2)
    stuck_worker = _make_worker(prompt_removed_mid_rollout, n=2)
    try:
        fake_tq.seed_prompt("p1", step=1)
        await _run(worker, "p1", step=1)
        assert _rows(fake_tq, "p1") == ["p1_0_0", "p1_1_0"] and len(worker.background_tasks) == 1
        await _bounded(asyncio.gather(*worker.background_tasks))
        assert _rows(fake_tq, "p1") == [] and failures_left == 0 and not worker._orphaned_rows

        fake_tq.seed_prompt("p2", step=1)
        failures_left = float("inf")
        await _run(worker, "p2", step=1)
        assert len(worker.background_tasks) == 1
        failures_left = 0
        await _bounded(worker.close_reward_streaming())
        assert not worker.background_tasks and _rows(fake_tq, "p2") == [] and not worker._orphaned_rows

        fake_tq.seed_prompt("p3", step=1)
        failures_left = float("inf")
        await _run(stuck_worker, "p3", step=1)
        with pytest.raises(RuntimeError, match=r"orphaned rows: \[\('train', \('p3_0_0', 'p3_1_0'\)\)\]"):
            await _bounded(stuck_worker.close_reward_streaming())
        assert not stuck_worker.background_tasks and _rows(fake_tq, "p3") == ["p3_0_0", "p3_1_0"]
    finally:
        for w in (worker, stuck_worker):
            for bg_task in tuple(w.background_tasks):
                bg_task.cancel()
            await _bounded(asyncio.gather(*tuple(w.background_tasks), return_exceptions=True))


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["write_error", "cancel"])
async def test_abort_clears_rows_of_a_prompt_that_left_the_queue(monkeypatch, trigger):
    fake_tq = FakeTQClient().install(monkeypatch)
    put = fake_tq.async_put
    clear_samples = fake_tq.async_clear_samples
    clear_fails = False
    uid = ""
    second_put = asyncio.Event()

    async def remove_prompt_then_break_second_put(data, metadata, **kwargs):
        if "rm_scores" in data.keys():
            return await put(data, metadata, **kwargs)
        fake_tq.async_clear_samples = clear_samples
        await tq.async_kv_clear(keys=uid, partition_id="train")
        fake_tq.async_clear_samples = flaky_clear
        if trigger == "write_error":
            raise RuntimeError("injected storage put failure")
        second_put.set()
        await asyncio.Future()

    async def flaky_clear(metadata):
        if clear_fails:
            raise ConnectionError("clear failed")
        await clear_samples(metadata)

    async def mixed_sig(self, sampling_params, *, session_id, **kwargs):
        return _output(step=1, reward=1.0 if session_id == 0 else None)

    async def run_until_abort(prompt_uid):
        nonlocal uid
        uid = prompt_uid
        fake_tq.seed_prompt(uid, step=1)
        if trigger == "write_error":
            await _run(worker, uid)
            return
        second_put.clear()
        task = asyncio.create_task(_run(worker, uid))
        await _wait(second_put)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await _bounded(task)

    fake_tq.async_put = remove_prompt_then_break_second_put
    fake_tq.async_clear_samples = flaky_clear
    worker = _make_worker(mixed_sig, n=2)
    try:
        await run_until_abort("p1")
        assert fake_tq.tags() == {} and not worker._unresolved_publications

        clear_fails = True
        await run_until_abort("p2")
        assert _rows(fake_tq, "p2") == ["p2_0_0", "p2_1_0"] and ("train", "p2") in worker._unresolved_publications
        clear_fails = False
        await _bounded(asyncio.gather(*worker.background_tasks))
        assert fake_tq.tags() == {} and not worker._unresolved_publications
        await _bounded(worker.close_reward_streaming())
    finally:
        for bg_task in tuple(worker.background_tasks):
            bg_task.cancel()
        await _bounded(asyncio.gather(*tuple(worker.background_tasks), return_exceptions=True))


@pytest.mark.asyncio
async def test_abort_marks_failure_when_row_clear_fails_and_replay_clears_leftovers(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    pub = PromptPublication("p1", 2, attempt_id="a1")
    await pub.begin()
    for sid in range(2):
        pub.seal(sid)
        fake_tq.seed_row(f"p1_{sid}_0", pub.row_tag(sid), fields={"rm_scores": torch.tensor([1.0])})
    clear_samples = fake_tq.async_clear_samples

    async def broken_clear(metadata):
        raise ConnectionError("clear failed")

    fake_tq.async_clear_samples = broken_clear
    assert await pub.abort(pending_keys=pub.session_keys, mark_failure=False) is False
    assert fake_tq.tags()["p1"]["status"] == "running"
    assert await pub.abort(pending_keys=pub.session_keys, mark_failure=True) is True
    prompt_tag = fake_tq.tags()["p1"]
    assert prompt_tag["status"] == "failure" and prompt_tag[TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED
    assert _rows(fake_tq, "p1") == ["p1_0_0", "p1_1_0"]

    fake_tq.async_clear_samples = clear_samples
    _seed_committed_group(fake_tq, "good", [0.0, 1.0])
    batch, metrics = _make_buffer(async_mode=True).sample(global_steps=2, partition_id="train", batch_size=1)
    assert sorted(batch.keys) == ["good_0_0", "good_1_0"]
    assert metrics["training/rollout_failure/evicted_samples"] == 1
    assert "p1" not in fake_tq.tags() and _rows(fake_tq, "p1") == []

    fake_tq.seed_prompt("p2")
    pub2 = PromptPublication("p2", 1)
    await pub2.begin()
    retrieve_meta = fake_tq.async_kv_retrieve_meta
    fake_tq.async_kv_retrieve_meta = _unreachable
    assert await pub2.abort(mark_failure=True) is False
    fake_tq.async_kv_retrieve_meta = retrieve_meta
    assert fake_tq.tags()["p2"]["status"] == "running"
    await asyncio.wait_for(pub2.reconcile_abort(retry_delay_s=0), _WAIT_S)
    assert fake_tq.tags()["p2"]["status"] == "failure"

    _seed_committed_group(fake_tq, "done", [0.0, 1.0])
    assert await PromptPublication("done", 2).abort(pending_keys=["done_0_0", "done_1_0"], mark_failure=True) is True
    assert _rows(fake_tq, "done") == ["done_0_0", "done_1_0"] and fake_tq.tags()["done"]["status"] == "finished"

    async def failing_set(metadata):
        raise RuntimeError("failure write boom")

    fake_tq.seed_prompt("p3")
    fake_tq.async_set_custom_meta = failing_set
    with pytest.raises(RuntimeError, match="failure write boom"):
        await PromptPublication.abort_unclaimed("p3", "train")
    assert fake_tq.tags()["p3"]["status"] == "pending"


def test_manifest_validation_dapo_safety_and_empty_dataproto(monkeypatch):
    pub = PromptPublication("u1", 2, attempt_id="a1")
    pub.seal(0)
    pub.seal(1)
    r0, r1 = pub.row_tag(0), pub.row_tag(1)
    committed = {"is_prompt": True, **pub.commit_tag(1)}
    pub1 = PromptPublication("u1", 1, attempt_id="a2")
    pub1.seal(0)
    committed1, r0_single = {"is_prompt": True, **pub1.commit_tag(1)}, pub1.row_tag(0)

    assert validate_committed_group("u1", committed, {"u1_0_0": r0, "u1_1_0": r1}) == (
        True,
        {"u1_0_0", "u1_1_0"},
        set(),
    )
    for bad_prompt, bad_rows in [
        (committed, {"u1_0_0": r0}),
        (committed, {"u1_0_0": r0, "u1_1_0": {**r1, TAG_PUBLICATION_ATTEMPT_ID: "other"}}),
        (committed, {"u1_0_0": r0, "u1_1_0": {}}),
        (committed, {"u1_0_0": r0, "u1_0_1": r0, "u1_1_0": r1}),
        (committed, {"u1_0_1": r0, "u1_1_0": r1}),
        (committed1, {"u1_0_1": r0_single}),
        (committed, {"u2_0_0": r0, "u1_1_0": r1}),
        (committed, {"u1_99_0": r0, "u1_1_0": r1}),
        ({"is_prompt": True, "status": "running", "global_steps": 1}, {"u1_0_0": {"status": "success"}}),
        ({"is_prompt": True, "status": "finished", "global_steps": 1}, {"u1_0_0": {TAG_PUBLICATION_SESSION_ID: 0}}),
    ]:
        ok, keep, discard = validate_committed_group("u1", bad_prompt, bad_rows, allow_partial=True)
        assert not ok and not keep and discard == set(bad_rows)

    ok, keep, discard = validate_committed_group(
        "u1",
        {"is_prompt": True, "status": "failure", "global_steps": 1},
        {"u1_0_0": {"status": "success"}, "u1_1_0": {}},
        allow_partial=True,
    )
    assert ok and keep == {"u1_0_0"} and discard == {"u1_1_0"}

    with pytest.raises(ValueError, match="schema version"):
        validate_committed_group("u1", {**committed, TAG_PUBLICATION_VERSION: 99}, {})

    fake_tq = FakeTQClient().install(monkeypatch)
    bad_pub = PromptPublication("bad", 2, attempt_id="b")
    bad_pub.seal(0)
    bad_pub.seal(1)
    fake_tq.seed_row("bad", {"is_prompt": True, **bad_pub.commit_tag(1)})
    fake_tq.seed_row("bad_0_0", bad_pub.row_tag(0))
    _seed_committed_group(fake_tq, "good", [0.0, 1.0])

    refilled: list[int] = []
    replay = _make_buffer(async_mode=True, filter_groups_metric="reward", refill_fn=lambda k: refilled.append(k) or k)
    batch, metrics = replay.sample(global_steps=2, partition_id="train", batch_size=1)
    assert sorted(batch.keys) == ["good_0_0", "good_1_0"]
    assert metrics["training/rollout_failure/evicted_samples"] == 1 and refilled == [1]

    empty_batch, _ = _make_buffer(async_mode=False).sample(global_steps=1, partition_id="val", batch_size=0)
    assert empty_batch.keys == [] and len(tq_utils.diffusion_tq_batch_to_dataproto(empty_batch)) == 0


@pytest.mark.asyncio
async def test_setup_errors_sync_spawn_error_and_cancelled_contract_error(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    statuses: list[str] = []
    set_custom_meta = fake_tq.async_set_custom_meta

    async def spy_set(metadata):
        statuses.extend(tag["status"] for tag in metadata.custom_meta)
        await set_custom_meta(metadata)

    fake_tq.async_set_custom_meta = spy_set
    fake_tq.seed_prompt("bad_uid", step=1)
    await _run(_make_worker(lambda *a, **kw: None, n=0), "bad_uid")
    assert statuses == ["failure"] and fake_tq.tags()["bad_uid"]["status"] == "failure"

    fake_tq.seed_prompt("p1", step=1)

    def sync_boom(self, *args, **kwargs):
        raise ValueError("sync spawn error")

    await _run(_make_worker(sync_boom, n=2), "p1")
    assert fake_tq.tags()["p1"]["status"] == "failure"

    fake_tq.seed_prompt("p2", step=1)
    started = asyncio.Event()

    async def contract_on_cancel(self, sampling_params, *, session_id, **kwargs):
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError as exc:
            raise ArtifactContractError("reward drain contract violated") from exc

    worker_named = _make_worker(contract_on_cancel, n=1, named=True)
    task = asyncio.create_task(_run(worker_named, "p2"))
    await _wait(started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(task)
    with pytest.raises(ArtifactContractError, match="reward drain contract violated"):
        worker_named.raise_if_reward_failed()

    spawns = 0

    async def count_spawn(self, *args, **kwargs):
        nonlocal spawns
        spawns += 1
        return _output(step=1)

    fake_tq.seed_prompt("p3", step=1)
    in_read, release_read = asyncio.Event(), asyncio.Event()
    retrieve_meta = fake_tq.async_kv_retrieve_meta
    gate_on_rows = False
    gated = True

    async def gated_retrieve(*args, **kwargs):
        nonlocal gated
        if gated and (not gate_on_rows or fake_tq.fields().get("p3_0_0")):
            gated = False
            in_read.set()
            await release_read.wait()
        return await retrieve_meta(*args, **kwargs)

    fake_tq.async_kv_retrieve_meta = gated_retrieve
    t_begin = asyncio.create_task(_run(_make_worker(count_spawn, n=2), "p3"))
    await _wait(in_read)
    t_begin.cancel()
    release_read.set()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(t_begin)
    assert spawns == 0 and fake_tq.tags()["p3"]["status"] == "pending"

    in_read.clear()
    release_read.clear()
    gate_on_rows, gated = True, True
    t_commit = asyncio.create_task(_run(_make_worker(count_spawn, n=1), "p3"))
    await _wait(in_read)
    t_commit.cancel()
    release_read.set()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(t_commit)
    assert fake_tq.tags()["p3"]["status"] == "running" and _rows(fake_tq, "p3") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failures", [("streaming",), ("streaming", "contract")])
async def test_cancelled_named_prompt_records_reward_failure_by_precedence(monkeypatch, failures):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    started = asyncio.Event()
    running = 0

    async def fail_on_cancel(self, sampling_params, *, session_id, **kwargs):
        nonlocal running
        running += 1
        if running == len(failures):
            started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError as exc:
            if failures[session_id] == "contract":
                raise ArtifactContractError("preview artifact is absent") from exc
            raise _StreamingRewardError("Streaming reward failed: ocr") from exc

    worker = _make_worker(fail_on_cancel, n=len(failures), named=True)
    task = asyncio.create_task(_run(worker, "p1"))
    await _wait(started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _bounded(task)
    error, message = (ArtifactContractError, "preview") if "contract" in failures else (RuntimeError, "ocr")
    with pytest.raises(error, match=message) as raised:
        worker.raise_if_reward_failed()
    assert type(raised.value) is error


@pytest.mark.asyncio
async def test_reconcile_abort_resolves_outage_and_teardown_flushes_unresolved(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    set_custom_meta, retrieve_meta = fake_tq.async_set_custom_meta, fake_tq.async_kv_retrieve_meta

    async def _check_reconcile(applied: bool, *, read_failures: int | None = None, fail_after_clear: bool = False):
        uid = f"rec{int(applied)}{'n' if read_failures is None else read_failures}{int(fail_after_clear)}"
        fake_tq.seed_prompt(uid, step=1)
        outage = False
        remaining = read_failures
        post_clear_failed = False

        async def flaky_set(metadata):
            nonlocal outage
            if metadata.custom_meta[0]["status"] == "finished":
                if applied:
                    await set_custom_meta(metadata)
                outage = True
                raise TimeoutError("commit timed out")
            return await set_custom_meta(metadata)

        async def flaky_retrieve(*args, **kwargs):
            nonlocal remaining, post_clear_failed
            if outage:
                if fail_after_clear:
                    if f"{uid}_0_0" not in fake_tq.tags() and not post_clear_failed:
                        post_clear_failed = True
                        raise ConnectionError("lookup failed after row clear")
                elif remaining is None:
                    raise ConnectionError("controller unreachable")
                elif remaining > 0:
                    remaining -= 1
                    raise ConnectionError("transient read error")
            return await retrieve_meta(*args, **kwargs)

        fake_tq.async_set_custom_meta, fake_tq.async_kv_retrieve_meta = flaky_set, flaky_retrieve
        worker = _make_worker(_step_one_output, n=1)
        await _run(worker, uid, step=1)
        assert len(worker.background_tasks) == 1
        if fail_after_clear:
            assert fake_tq.tags()[uid]["status"] == "running" and _rows(fake_tq, uid) == []
        else:
            assert _rows(fake_tq, uid) == [f"{uid}_0_0"]
        if read_failures is None:
            outage = False
        await asyncio.wait_for(asyncio.gather(*tuple(worker.background_tasks)), _WAIT_S)
        assert not worker.background_tasks and not worker._unresolved_publications
        if applied:
            assert fake_tq.tags()[uid]["status"] == "finished" and _rows(fake_tq, uid) == [f"{uid}_0_0"]
        else:
            assert fake_tq.tags()[uid]["status"] == "failure" and _rows(fake_tq, uid) == []
        fake_tq.async_set_custom_meta, fake_tq.async_kv_retrieve_meta = set_custom_meta, retrieve_meta

    await _check_reconcile(False)
    await _check_reconcile(True)
    await _check_reconcile(False, read_failures=2)
    await _check_reconcile(False, fail_after_clear=True)

    fake_tq.seed_prompt("shutsleep", step=1)
    sleep_outage = False

    async def commit_times_out(metadata):
        nonlocal sleep_outage
        if metadata.custom_meta[0]["status"] == "finished":
            sleep_outage = True
            raise TimeoutError("commit timed out before close")
        return await set_custom_meta(metadata)

    async def outage_reads(*args, **kwargs):
        if sleep_outage:
            raise ConnectionError("outage during initial abort")
        return await retrieve_meta(*args, **kwargs)

    fake_tq.async_set_custom_meta, fake_tq.async_kv_retrieve_meta = commit_times_out, outage_reads
    sleep_worker = _make_worker(_step_one_output, n=1)
    await _run(sleep_worker, "shutsleep", step=1)
    assert len(sleep_worker.background_tasks) == 1 and fake_tq.tags()["shutsleep"]["status"] == "running"
    sleep_outage = False
    await _bounded(sleep_worker.close())
    assert not sleep_worker.background_tasks and not sleep_worker._unresolved_publications
    assert fake_tq.tags()["shutsleep"]["status"] == "failure" and _rows(fake_tq, "shutsleep") == []
    fake_tq.async_set_custom_meta, fake_tq.async_kv_retrieve_meta = set_custom_meta, retrieve_meta

    dup_spawns = 0

    async def dup_on_begin_err(self, *args, **kwargs):
        nonlocal dup_spawns
        dup_spawns += 1
        return _output(step=2)

    failed_reads = 0

    async def fail_two_reads(*args, **kwargs):
        nonlocal failed_reads
        if failed_reads < 2:
            failed_reads += 1
            raise ConnectionError("begin read failed")
        return await retrieve_meta(*args, **kwargs)

    fake_tq.async_kv_retrieve_meta = fail_two_reads
    begin_err_worker = _make_worker(dup_on_begin_err, n=1)
    await _run(begin_err_worker, "vanished", step=1)
    assert dup_spawns == 0 and "vanished" not in fake_tq.tags()
    await _bounded(begin_err_worker.close())
    assert "vanished" not in fake_tq.tags() and not begin_err_worker._unresolved_publications
    fake_tq.async_kv_retrieve_meta = retrieve_meta

    fake_tq.seed_prompt("shut", step=1)
    in_failure_write, release_failure_write = asyncio.Event(), asyncio.Event()

    async def slow_failing_failure_write(metadata):
        if metadata.custom_meta[0]["status"] == "failure":
            if not in_failure_write.is_set():
                in_failure_write.set()
                await release_failure_write.wait()
            raise ConnectionError("failure write failed during shutdown")
        return await set_custom_meta(metadata)

    async def boom_session(self, *args, **kwargs):
        raise RuntimeError("session boom")

    fake_tq.async_set_custom_meta = slow_failing_failure_write
    shut_worker = _make_worker(boom_session, n=1)
    prompt_task = asyncio.create_task(_run(shut_worker, "shut", step=1))
    shut_worker.background_tasks.add(prompt_task)
    prompt_task.add_done_callback(shut_worker.background_tasks.discard)
    await _wait(in_failure_write)
    close_task = asyncio.create_task(shut_worker.close_reward_streaming())
    await asyncio.sleep(0)
    late_task = asyncio.create_task(asyncio.sleep(60))
    shut_worker.background_tasks.add(late_task)
    late_task.add_done_callback(shut_worker.background_tasks.discard)
    release_failure_write.set()
    with pytest.raises(RuntimeError, match="Unresolved TransferQueue prompt publications at worker teardown"):
        await asyncio.wait_for(close_task, _WAIT_S)
    assert not shut_worker.background_tasks and late_task.cancelled()
    assert list(shut_worker._unresolved_publications) == [("train", "shut")]
    fake_tq.async_set_custom_meta = set_custom_meta
    await shut_worker.close_reward_streaming()
    assert not shut_worker._unresolved_publications and fake_tq.tags()["shut"]["status"] == "failure"

    fake_tq.seed_prompt("shutcancel", step=1)
    entered_cancel_put = asyncio.Event()
    put, clear_samples = fake_tq.async_put, fake_tq.async_clear_samples

    async def blocking_put(data, metadata, **kwargs):
        entered_cancel_put.set()
        await asyncio.Future()

    async def broken_clear(metadata):
        raise ConnectionError("clear failed during shutdown")

    fake_tq.async_put, fake_tq.async_clear_samples = blocking_put, broken_clear
    cancel_worker = _make_worker(_step_one_output, n=1)
    cancel_prompt = asyncio.create_task(_run(cancel_worker, "shutcancel", step=1))
    cancel_worker.background_tasks.add(cancel_prompt)
    cancel_prompt.add_done_callback(cancel_worker.background_tasks.discard)
    await _wait(entered_cancel_put)
    with pytest.raises(RuntimeError, match="Unresolved TransferQueue prompt publications at worker teardown"):
        await _bounded(cancel_worker.close())
    assert _rows(fake_tq, "shutcancel") == ["shutcancel_0_0"]
    fake_tq.async_put, fake_tq.async_clear_samples = put, clear_samples
    await _bounded(cancel_worker.close())
    assert _rows(fake_tq, "shutcancel") == [] and fake_tq.tags()["shutcancel"]["status"] == "running"


@pytest.mark.asyncio
async def test_default_sync_single_survivor_readiness_and_zero_group_advantage(monkeypatch):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)

    async def one_survivor(self, sampling_params, *, session_id, **kwargs):
        if session_id < 2:
            raise RuntimeError(f"session {session_id} failed")
        return _output(step=1, reward=4.5, val=9)

    await _run(_make_worker(one_survivor, n=3, trainer_mode="sync", drop_incomplete=False), "p1", step=1)
    prompt_tag = fake_tq.tags()["p1"]
    assert prompt_tag["status"] == "failure"
    assert prompt_tag[TAG_PUBLICATION_STATE] == PUBLICATION_STATE_PARTIAL
    assert prompt_tag[TAG_PUBLICATION_EXPECTED_COUNT] == 3
    assert prompt_tag[TAG_PUBLICATION_SESSIONS] == [2]

    replay = _make_buffer(
        async_mode=False,
        require_complete_groups=False,
        filter_groups_metric="reward",
        train_batch_size=1,
        gen_batch_size=1,
        refill_fn=lambda k: k,
    )
    batch, _ = replay.sample(global_steps=1, partition_id="train", batch_size=1)
    assert list(batch.keys) == ["p1_2_0"]

    adv, ret = compute_flow_grpo_outcome_advantage(
        sample_level_rewards=torch.tensor([[4.5, 4.5]]),
        index=np.array(["p1"], dtype=object),
    )
    torch.testing.assert_close(adv, torch.zeros_like(adv), rtol=0, atol=0)
    torch.testing.assert_close(ret, torch.zeros_like(ret), rtol=0, atol=0)
