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
from copy import deepcopy
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

from verl_omni.agent_loop import diffusion_agent_loop_tq
from verl_omni.agent_loop.diffusion_agent_loop import _InternalDiffusionAgentLoopOutput
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.utils import tq_publication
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
    TAG_PUBLICATION_WRITER_ID,
    PromptPublication,
    SealedReplayBuffer,
    SealedReplayBufferAsync,
    validate_committed_group,
)


class _InMemoryTQ:
    """TransferQueue double matching 0.1.12 tag/field merging and 3-step batch puts."""

    def __init__(self) -> None:
        self.tags: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "val": {}}
        self.fields: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "val": {}}
        self.batch_put_calls = 0
        self.fail_on_batch_put: int | None = None

    def seed_prompt(self, uid: str, *, partition_id: str = "train", status: str = "pending", step: int = 0) -> None:
        self.tags.setdefault(partition_id, {})[uid] = {"is_prompt": True, "status": status, "global_steps": step}

    def kv_list(self, partition_id: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
        return {partition_id: deepcopy(self.tags.get(partition_id, {}))} if partition_id else deepcopy(self.tags)

    async def async_kv_list(self, partition_id: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
        return self.kv_list(partition_id)

    def kv_clear(self, *, keys: list[str] | str, partition_id: str) -> None:
        if isinstance(keys, list) and not keys:
            raise ValueError("Received an empty list as keys.")
        for key in [keys] if isinstance(keys, str) else list(keys):
            self.tags.get(partition_id, {}).pop(key, None)
            self.fields.get(partition_id, {}).pop(key, None)

    async def async_kv_clear(self, *, keys: list[str] | str, partition_id: str) -> None:
        self.kv_clear(keys=keys, partition_id=partition_id)

    async def async_kv_put(
        self, *, key: str, partition_id: str, tag: dict[str, Any] | None = None, fields: dict[str, Any] | None = None
    ) -> KVBatchMeta:
        existing = self.tags.setdefault(partition_id, {}).setdefault(key, {})
        if tag is not None:
            existing.update(deepcopy(tag))
        row_fields = self.fields.setdefault(partition_id, {}).setdefault(key, {})
        if fields is not None:
            row_fields.update(fields)
        return KVBatchMeta(keys=[key], tags=[deepcopy(existing)], partition_id=partition_id, fields=list(row_fields))

    async def async_kv_batch_put(
        self, *, keys: list[str], partition_id: str, fields: Any = None, tags: list[dict[str, Any]] | None = None
    ) -> KVBatchMeta:
        self.batch_put_calls += 1
        part_tags = self.tags.setdefault(partition_id, {})
        part_fields = self.fields.setdefault(partition_id, {})
        # Match TransferQueue's non-atomic write order: create=True registers empty {} keys before put_data.
        for key in keys:
            part_tags.setdefault(key, {})
            part_fields.setdefault(key, {})
        if self.fail_on_batch_put == self.batch_put_calls:
            raise RuntimeError("injected storage put failure")
        if fields is not None:
            for idx, key in enumerate(keys):
                for name in fields.keys():
                    val = fields[name][idx]
                    part_fields[key][name] = val.clone() if isinstance(val, torch.Tensor) else val
        if tags is not None:
            for key, tag in zip(keys, tags, strict=True):
                part_tags[key].update(deepcopy(tag))
        return KVBatchMeta(
            keys=list(keys),
            tags=[deepcopy(part_tags[k]) for k in keys],
            partition_id=partition_id,
            fields=sorted({f for k in keys for f in part_fields[k]}),
        )

    def kv_batch_get(
        self, *, keys: list[str], partition_id: str, select_fields: list[str] | None = None
    ) -> dict[str, list[Any]]:
        if not keys:
            raise ValueError("keys or partition were not found!")
        part_fields = self.fields.get(partition_id, {})
        if any(k not in part_fields or not part_fields[k] for k in keys):
            raise ValueError("Some fields are not ready in all the requested keys!")
        names = select_fields if select_fields is not None else list(part_fields[keys[0]].keys())
        if any(name not in part_fields[k] for k in keys for name in names):
            raise ValueError("Some fields are not ready in all the requested keys!")
        return {name: [part_fields[key][name] for key in keys] for name in names}

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> _InMemoryTQ:
        for mod in (diffusion_agent_loop_tq.tq, tq_utils.tq):
            for name in (
                "kv_list",
                "async_kv_list",
                "kv_clear",
                "async_kv_clear",
                "async_kv_put",
                "async_kv_batch_put",
                "kv_batch_get",
            ):
                monkeypatch.setattr(mod, name, getattr(self, name))
        return self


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
    worker._fatal_reward_error = None
    worker._attempted_prompts = None
    worker.rollout_config = SimpleNamespace(n=n, val_kwargs=SimpleNamespace(n=n, seed=0))
    worker.async_reward_client = SimpleNamespace(requires_drain=named) if named else None
    worker.config = OmegaConf.create(
        {"trainer": {"v1": {"trainer_mode": trainer_mode, "sampler": {"drop_incomplete_groups": drop_incomplete}}}}
    )
    worker._run_agent_loop = MethodType(run_fn, worker) if callable(run_fn) else run_fn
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
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    fake_tq.seed_prompt("v1", partition_id="val", status="pending", step=1)
    fast_done, release_slow = asyncio.Event(), asyncio.Event()

    async def run_loop(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 0:
            fast_done.set()
            return _output(step=1, reward=0.5)
        await release_slow.wait()
        return _output(step=2, reward=1.5)

    worker = _make_worker(run_loop, n=2)
    replay = _make_buffer(async_mode=True)
    sync_default = _make_buffer(async_mode=False, require_complete_groups=False)
    task = asyncio.create_task(_run(worker, "p1", step=1))
    await fast_done.wait()
    await asyncio.sleep(0)
    fake_tq.tags["train"]["p1_99_0"] = PromptPublication("p1", 2, attempt_id="early").row_tag(0)
    caplog.clear()
    assert replay.get_sampleable_count(global_steps=2, partition_id="train") == 0
    assert replay.get_sampleable_count(global_steps=2, partition_id="val") == 0
    sync_default._sync_metadata_from_transfer_queue()
    assert "Rejecting incomplete or mismatched group" not in caplog.text
    assert replay.partitions["train"] == {}

    release_slow.set()
    await task
    assert replay.get_sampleable_count(global_steps=2, partition_id="train") == 1
    batch, _ = replay.sample(global_steps=2, partition_id="train", batch_size=1)
    assert sorted(batch.keys) == ["p1_0_0", "p1_1_0"] and "p1_99_0" not in fake_tq.tags["train"]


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
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    partition = "val" if validate else "train"
    fake_tq.seed_prompt("p1", partition_id=partition, step=1)

    async def run_loop(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 1:
            raise RuntimeError("middle session failed")
        return _output(step=1, val=session_id + 1)

    await _run(
        _make_worker(run_loop, n=3, trainer_mode=trainer_mode, drop_incomplete=drop_incomplete), validate=validate
    )
    if expect_partial_put:
        assert fake_tq.batch_put_calls == 1
        assert fake_tq.tags[partition]["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_PARTIAL
        assert fake_tq.tags[partition]["p1"][TAG_PUBLICATION_SESSIONS] == [0, 2]
        batch, _ = _make_buffer(async_mode=False, require_complete_groups=False).sample(
            global_steps=1, partition_id=partition, batch_size=1
        )
        assert sorted(batch.keys) == ["p1_0_0", "p1_2_0"]
    else:
        assert fake_tq.batch_put_calls == 0
        prompt_tag = fake_tq.tags[partition]["p1"]
        assert prompt_tag["status"] == "failure" and prompt_tag["global_steps"] == 1
        assert isinstance(prompt_tag[TAG_PUBLICATION_WRITER_ID], str) and prompt_tag[TAG_PUBLICATION_WRITER_ID]
        assert TAG_PUBLICATION_STATE not in prompt_tag


@pytest.mark.asyncio
async def test_sync_drop_incomplete_groups_refills_zero_row_failed_batch(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("bad", step=1)

    async def fail_first(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 0:
            raise RuntimeError("boom")
        return _output(step=1)

    await _run(_make_worker(fail_first, n=2, trainer_mode="sync", drop_incomplete=True), "bad")

    def refill(count: int) -> int:
        assert count == 1
        pub = PromptPublication("good", 2, attempt_id="ok")
        for sid in range(2):
            pub.seal(sid)
            fake_tq.tags["train"][f"good_{sid}_0"] = {"gen_batch_seq": 1, "prompt_index": 0, **pub.row_tag(sid)}
        fake_tq.tags["train"]["good"] = {"is_prompt": True, **pub.commit_tag(1)}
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
    assert metrics["training/rollout_failure/evicted_groups"] == 1 and "bad" not in fake_tq.tags["train"]


@pytest.mark.asyncio
async def test_multi_put_failure_preput_step_check_and_shielded_cancellation_rollback(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    fake_tq.fail_on_batch_put = 2

    async def mixed_sig(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        return _output(step=1, reward=1.0 if session_id == 0 else None)

    await _run(_make_worker(mixed_sig, n=2), "p1")
    assert "p1_0_0" not in fake_tq.tags["train"] and "p1_1_0" not in fake_tq.tags["train"]
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED
    fake_tq.fail_on_batch_put = None

    async def missing_step(self, *args, **kwargs):
        del self, args, kwargs
        return _output(step=None)

    fake_tq.batch_put_calls = 0
    fake_tq.seed_prompt("p2", step=1)
    await _run(_make_worker(missing_step, n=2), "p2", step=None)
    assert fake_tq.batch_put_calls == 0
    assert fake_tq.tags["train"]["p2"]["status"] == "failure"
    assert fake_tq.tags["train"]["p2"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED

    fake_tq.seed_prompt("p3", step=1)
    entered_put = asyncio.Event()

    async def blocking_put(**kwargs):
        for key in kwargs["keys"]:
            fake_tq.tags["train"][key] = {"partial": True}
        entered_put.set()
        await asyncio.Future()

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", blocking_put)
    task = asyncio.create_task(_run(_make_worker(mixed_sig, n=2), "p3"))
    await entered_put.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "p3_0_0" not in fake_tq.tags["train"] and "p3_1_0" not in fake_tq.tags["train"]
    assert fake_tq.tags["train"]["p3"]["status"] == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expect_rows_kept", "expect_failure_overwrite"),
    [
        ("unapplied", False, True),
        ("applied_pending_sample", True, False),
        ("applied_and_consumed", True, False),
        ("committed_by_newer_attempt", True, False),
        ("controller_unreachable", True, False),
    ],
)
async def test_commit_put_uncertainty_matrix(monkeypatch, outcome, expect_rows_kept, expect_failure_overwrite):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)
    orig_put = fake_tq.async_kv_put

    async def run_ok(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        return _output(step=1)

    async def broken_list(partition_id=None):
        del partition_id
        raise ConnectionError("controller unreachable")

    async def uncertain_put(*, key, partition_id, tag=None, fields=None):
        if key == "p1" and tag is not None and tag.get("status") == "finished":
            if outcome == "applied_pending_sample":
                await orig_put(key=key, partition_id=partition_id, tag=tag)
            elif outcome == "applied_and_consumed":
                fake_tq.tags[partition_id].pop(key, None)
            elif outcome == "committed_by_newer_attempt":
                await orig_put(key=key, partition_id=partition_id, tag={**tag, TAG_PUBLICATION_ATTEMPT_ID: "newer"})
            elif outcome == "controller_unreachable":
                monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", broken_list)
            raise TimeoutError("commit RPC timed out")
        return await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", uncertain_put)
    worker = _make_worker(run_ok, n=2)
    await _run(worker, "p1")

    try:
        assert ("p1_0_0" in fake_tq.tags["train"] and "p1_1_0" in fake_tq.tags["train"]) is expect_rows_kept
        if expect_failure_overwrite:
            assert fake_tq.tags["train"]["p1"]["status"] == "failure"
        elif outcome == "applied_and_consumed":
            assert "p1" not in fake_tq.tags["train"]
    finally:
        for bg_task in tuple(worker.background_tasks):
            bg_task.cancel()
        if worker.background_tasks:
            await asyncio.gather(*tuple(worker.background_tasks), return_exceptions=True)


@pytest.mark.asyncio
async def test_cross_worker_retry_clears_merged_fields_and_cancellation_stops_before_spawn(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)

    async def attempt1(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 1:
            raise RuntimeError("s1 failed")
        return _output(step=1, reward=9.0)

    async def attempt2(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        return _output(step=2, reward=None)

    await _run(_make_worker(attempt1, n=2, trainer_mode="sync", drop_incomplete=False), "p1", step=1)
    assert "rm_scores" in fake_tq.fields["train"]["p1_0_0"]
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_PARTIAL

    orig_clear = fake_tq.async_kv_clear
    failed_clear_spawns = 0

    async def failing_clear(*, keys, partition_id):
        del keys, partition_id
        raise RuntimeError("clear rpc failed")

    async def should_not_spawn(self, *args, **kwargs):
        nonlocal failed_clear_spawns
        del self, args, kwargs
        failed_clear_spawns += 1
        return _output(step=2, reward=None)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", failing_clear)
    await _run(_make_worker(should_not_spawn, n=2, trainer_mode="sync", drop_incomplete=False), "p1", step=2)
    assert failed_clear_spawns == 0 and "rm_scores" in fake_tq.fields["train"]["p1_0_0"]
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_SESSIONS] == []
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", orig_clear)

    await _run(_make_worker(attempt2, n=2, trainer_mode="sync", drop_incomplete=False), "p1", step=2)
    assert "rm_scores" not in fake_tq.fields["train"]["p1_0_0"]
    assert sorted(k for k in fake_tq.fields["train"] if k != "p1") == ["p1_0_0", "p1_1_0"]

    entered_clear, finish_clear = asyncio.Event(), asyncio.Event()
    spawned = 0

    async def gated_clear(*, keys, partition_id):
        entered_clear.set()
        await finish_clear.wait()
        await orig_clear(keys=keys, partition_id=partition_id)

    async def counting_loop(self, sampling_params, *, session_id, **kwargs):
        nonlocal spawned
        del self, sampling_params, session_id, kwargs
        spawned += 1
        return _output(step=3)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", gated_clear)
    retry_task = asyncio.create_task(
        _run(_make_worker(counting_loop, n=2, trainer_mode="sync", drop_incomplete=False), "p1", step=3)
    )
    await entered_clear.wait()
    retry_task.cancel()
    finish_clear.set()
    with pytest.raises(asyncio.CancelledError):
        await retry_task
    assert spawned == 0 and "p1_0_0" not in fake_tq.tags["train"] and "p1_1_0" not in fake_tq.tags["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", orig_clear)

    async def attempt3(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        raise RuntimeError("all failed")

    await _run(_make_worker(attempt3, n=2, trainer_mode="sync", drop_incomplete=False), "p1", step=3)
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED
    assert fake_tq.tags["train"]["p1"][TAG_PUBLICATION_SESSIONS] == []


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
        (committed, {"u1_0_0": {**r0, f"{TAG_PUBLICATION_WRITER_ID}:stale": True}, "u1_1_0": r1}),
        (committed, {"u1_0_0": r0, "u1_1_0": {}}),
        (committed, {"u1_0_0": r0, "u1_0_1": r0, "u1_1_0": r1}),
        (committed, {"u1_0_1": r0, "u1_1_0": r1}),
        (committed1, {"u1_0_1": r0_single}),
        (committed, {"u2_0_0": r0, "u1_1_0": r1}),
        (committed, {"u1_99_0": r0, "u1_1_0": r1}),
        ({**committed, TAG_PUBLICATION_WRITER_ID: "otherwriter"}, {"u1_0_0": r0, "u1_1_0": r1}),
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

    fake_tq = _InMemoryTQ().patch(monkeypatch)
    bad_pub = PromptPublication("bad", 2, attempt_id="b")
    bad_pub.seal(0)
    bad_pub.seal(1)
    fake_tq.tags["train"]["bad"] = {"is_prompt": True, **bad_pub.commit_tag(1)}
    fake_tq.tags["train"]["bad_0_0"] = bad_pub.row_tag(0)
    good_pub = PromptPublication("good", 2, attempt_id="g")
    for sid, score in ((0, 0.0), (1, 1.0)):
        good_pub.seal(sid)
        fake_tq.tags["train"][f"good_{sid}_0"] = good_pub.row_tag(sid)
        fake_tq.fields["train"][f"good_{sid}_0"] = {"rm_scores": torch.tensor([score])}
    fake_tq.tags["train"]["good"] = {"is_prompt": True, **good_pub.commit_tag(1)}

    refilled: list[int] = []
    replay = _make_buffer(async_mode=True, filter_groups_metric="reward", refill_fn=lambda k: refilled.append(k) or k)
    batch, metrics = replay.sample(global_steps=2, partition_id="train", batch_size=1)
    assert sorted(batch.keys) == ["good_0_0", "good_1_0"]
    assert metrics["training/rollout_failure/evicted_samples"] == 1 and refilled == [1]

    empty_batch, _ = _make_buffer(async_mode=False).sample(global_steps=1, partition_id="val", batch_size=0)
    assert empty_batch.keys == [] and len(tq_utils.diffusion_tq_batch_to_dataproto(empty_batch)) == 0


@pytest.mark.asyncio
async def test_setup_errors_sync_spawn_error_and_cancelled_contract_error(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    statuses: list[str] = []
    orig_put = fake_tq.async_kv_put

    async def spy_put(*, key, partition_id, tag=None, fields=None):
        if tag is not None and "status" in tag:
            statuses.append(tag["status"])
        return await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", spy_put)
    fake_tq.seed_prompt("bad_uid", step=1)
    await _run(_make_worker(lambda *a, **kw: None, n=0), "bad_uid")
    assert statuses == ["failure"] and fake_tq.tags["train"]["bad_uid"]["status"] == "failure"

    fake_tq.seed_prompt("p1", step=1)

    def sync_boom(self, *args, **kwargs):
        del self, args, kwargs
        raise ValueError("sync spawn error")

    await _run(_make_worker(sync_boom, n=2), "p1")
    assert fake_tq.tags["train"]["p1"]["status"] == "failure"

    fake_tq.seed_prompt("p2", step=1)
    started = asyncio.Event()

    async def contract_on_cancel(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError as exc:
            raise ArtifactContractError("reward drain contract violated") from exc

    worker_named = _make_worker(contract_on_cancel, n=1, named=True)
    task = asyncio.create_task(_run(worker_named, "p2"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ArtifactContractError, match="reward drain contract violated"):
        worker_named.raise_if_reward_failed()

    spawns = 0

    async def count_spawn(self, *args, **kwargs):
        nonlocal spawns
        del self, args, kwargs
        spawns += 1
        return _output(step=1)

    fake_tq.seed_prompt("p3", step=1)
    in_read, release_read = asyncio.Event(), asyncio.Event()
    orig_list = fake_tq.async_kv_list
    gate_stage: str | None = "begin"

    async def gated_list(partition_id=None):
        nonlocal gate_stage
        if gate_stage == "begin" or (gate_stage == "commit" and "p3_0_0" in fake_tq.fields["train"]):
            gate_stage = None
            in_read.set()
            await release_read.wait()
        return await orig_list(partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", gated_list)
    t_begin = asyncio.create_task(_run(_make_worker(count_spawn, n=2), "p3"))
    await in_read.wait()
    t_begin.cancel()
    release_read.set()
    with pytest.raises(asyncio.CancelledError):
        await t_begin
    assert spawns == 0 and fake_tq.tags["train"]["p3"]["status"] == "pending"

    in_read.clear()
    release_read.clear()
    gate_stage = "commit"
    t_commit = asyncio.create_task(_run(_make_worker(count_spawn, n=1), "p3"))
    await in_read.wait()
    t_commit.cancel()
    release_read.set()
    with pytest.raises(asyncio.CancelledError):
        await t_commit
    assert fake_tq.tags["train"]["p3"]["status"] == "running" and "p3_0_0" not in fake_tq.fields["train"]

    live_in_read, release_live_read = asyncio.Event(), asyncio.Event()
    in_clear, release_clear = asyncio.Event(), asyncio.Event()
    gate_live_read = True
    gate_live_clear = False
    fail_next_retrieve = False
    malformed_next_retrieve = False
    set_calls, cleared_indexes = 0, []

    class _FakeMeta:
        def __init__(self, global_indexes: list[int], custom_meta: list[dict[str, Any]]) -> None:
            self.global_indexes = list(global_indexes)
            self.custom_meta = [dict(item) for item in custom_meta]
            self.size = len(self.global_indexes)

        def select_samples(self, sample_indices: list[int]) -> _FakeMeta:
            return _FakeMeta(
                [self.global_indexes[i] for i in sample_indices],
                [self.custom_meta[i] for i in sample_indices],
            )

        def update_custom_meta(self, custom_meta: list[dict[str, Any]]) -> None:
            for idx, item in enumerate(custom_meta):
                self.custom_meta[idx].update(item)

    records: dict[str, tuple[int, dict[str, Any]]] = {
        "p4": (10, {"is_prompt": True, "status": "pending"}),
        "p4_0_0": (11, {"status": "success"}),
        "pmiss": (20, {"is_prompt": True, "status": "running", TAG_PUBLICATION_WRITER_ID: "m1"}),
        "pmiss_0_0": (21, {"status": "success"}),
        "p_pending": (30, {"is_prompt": True, "status": "pending"}),
    }
    index_to_key = {idx: key for key, (idx, _meta) in records.items()}

    class _FakeLiveClient:
        async def async_kv_retrieve_meta(self, *, keys, partition_id, create=False):
            nonlocal gate_live_read, fail_next_retrieve, malformed_next_retrieve
            del partition_id, create
            if gate_live_read:
                gate_live_read = False
                live_in_read.set()
                await release_live_read.wait()
            if fail_next_retrieve:
                fail_next_retrieve = False
                raise ConnectionError("transient ownership lookup failure")
            if malformed_next_retrieve:
                malformed_next_retrieve = False
                bad = _FakeMeta([10], [{"status": "pending"}])
                bad.custom_meta = []
                return bad
            idxs, metas = [], []
            for k in keys:
                if k in records:
                    idx, meta = records[k]
                    idxs.append(idx)
                    metas.append(dict(meta))
            return _FakeMeta(idxs, metas)

        async def async_kv_retrieve_keys(self, global_indexes, partition_id):
            del partition_id
            return [index_to_key[idx] for idx in global_indexes]

        async def async_set_custom_meta(self, meta):
            nonlocal set_calls
            set_calls += 1
            for idx, item in zip(meta.global_indexes, meta.custom_meta, strict=True):
                key = index_to_key[idx]
                records[key] = (idx, dict(item))

        async def async_clear_samples(self, meta):
            nonlocal gate_live_clear
            if gate_live_clear:
                gate_live_clear = False
                in_clear.set()
                await release_clear.wait()
            cleared_indexes.append(list(meta.global_indexes))
            for idx in meta.global_indexes:
                if (key := index_to_key.pop(idx, None)) is not None:
                    records.pop(key, None)

    live_client = _FakeLiveClient()
    monkeypatch.setattr(tq_publication.tq.interface, "_TQ_CLIENT", live_client)
    live_mod = SimpleNamespace(
        async_kv_put=tq_publication._DEFAULT_ASYNC_KV_PUT,
        async_kv_list=tq_publication._DEFAULT_ASYNC_KV_LIST,
        async_kv_clear=tq_publication._DEFAULT_ASYNC_KV_CLEAR,
        interface=tq_publication.tq.interface,
        get_client=lambda: live_client,
    )
    from verl_omni.utils.tq_publication import SupersededPublicationError

    live_pub = PromptPublication("p4", 1, attempt_id="a1")
    t_live = asyncio.create_task(live_pub.begin(live_mod))
    await live_in_read.wait()
    t_live.cancel()
    release_live_read.set()
    with pytest.raises(asyncio.CancelledError):
        await t_live
    assert set_calls == 0 and not live_pub.writer_claimed

    await live_pub.begin(live_mod)
    assert live_pub.writer_claimed and records["p4"][1][TAG_PUBLICATION_WRITER_ID] == "a1"
    gate_live_clear = True
    clear_task = asyncio.create_task(live_pub.clear_retry_keys(live_mod))
    await in_clear.wait()
    newer_pub = PromptPublication("p4", 1, attempt_id="a2")
    newer_begin = asyncio.create_task(newer_pub.begin(live_mod))
    await asyncio.sleep(0)
    assert not newer_pub.writer_claimed
    release_clear.set()
    await asyncio.gather(clear_task, newer_begin)
    assert newer_pub.writer_claimed and records["p4"][1][TAG_PUBLICATION_WRITER_ID] == "a2"
    assert cleared_indexes == [[11]]
    records["p4_0_0"] = (15, newer_pub.row_tag(0))
    index_to_key[15] = "p4_0_0"
    with pytest.raises(SupersededPublicationError):
        await live_pub.clear_retry_keys(live_mod)
    assert await live_pub.abort(live_mod, pending_keys=["p4_0_0"], mark_failure=True, stamp_attempt=True) is True
    assert cleared_indexes == [[11]] and "p4_0_0" in records

    newer_pub.seal(0)
    assert await newer_pub.commit(1, live_mod, written_keys=("p4_0_0",)) is True
    assert records["p4"][1]["status"] == "finished"
    index_to_key.pop(10, None)
    records.pop("p4", None)
    calls_before_dup = set_calls
    with pytest.raises(SupersededPublicationError):
        await PromptPublication("p4", 1, attempt_id="dup").begin(live_mod)
    assert set_calls == calls_before_dup and "p4_0_0" in records

    malformed_next_retrieve = True
    with pytest.raises(RuntimeError, match="Failed to verify prompt ownership"):
        await newer_pub.owns_prompt(live_mod)

    miss_pub = PromptPublication("pmiss", 2, attempt_id="m1")
    miss_pub.writer_claimed = True
    miss_pub.seal(0)
    miss_pub.seal(1)
    orig_retrieve = live_client.async_kv_retrieve_meta
    miss_calls = 0

    async def fail_followup_owner(*, keys, partition_id, create=False):
        nonlocal miss_calls
        miss_calls += 1
        if miss_calls == 2:
            raise ConnectionError("followup owner lookup failed")
        return await orig_retrieve(keys=keys, partition_id=partition_id, create=create)

    live_client.async_kv_retrieve_meta = fail_followup_owner
    with pytest.raises(RuntimeError, match="Failed to verify prompt ownership"):
        await miss_pub.commit(1, live_mod, written_keys=("pmiss_0_0", "pmiss_1_0"))
    live_client.async_kv_retrieve_meta = orig_retrieve
    with pytest.raises(RuntimeError, match="Trajectory rows missing before commit"):
        await miss_pub.commit(1, live_mod, written_keys=("pmiss_0_0", "pmiss_1_0"))
    records["pmiss"] = (20, {"is_prompt": True, "status": "running", TAG_PUBLICATION_WRITER_ID: "m2"})
    with pytest.raises(SupersededPublicationError):
        await miss_pub.commit(1, live_mod, written_keys=("pmiss_0_0", "pmiss_1_0"))

    abort_pub = PromptPublication("pmiss", 1, attempt_id="m2")
    abort_pub.writer_claimed = True
    abort_pub._commit_dispatched = True
    abort_reads = 0

    async def fail_put_lookup(*, keys, partition_id, create=False):
        nonlocal abort_reads
        abort_reads += 1
        if abort_reads == 2:
            raise ConnectionError("lookup failed before failure tag write")
        return await orig_retrieve(keys=keys, partition_id=partition_id, create=create)

    live_client.async_kv_retrieve_meta = fail_put_lookup
    assert await abort_pub.abort(live_mod, pending_keys=(), mark_failure=True, stamp_attempt=True) is False
    assert await abort_pub.abort(live_mod, pending_keys=(), mark_failure=True, stamp_attempt=True) is True
    live_client.async_kv_retrieve_meta = orig_retrieve

    async def fail_set_meta(meta):
        del meta
        raise RuntimeError("failure write boom")

    live_client.async_set_custom_meta = fail_set_meta
    with pytest.raises(RuntimeError, match="failure write boom"):
        await PromptPublication.abort_unclaimed("p_pending", "train", tq_mod=live_mod)
    monkeypatch.setattr(tq_publication.tq.interface, "_TQ_CLIENT", None)


@pytest.mark.asyncio
async def test_capture_probe_preserves_field_check_and_reconcile_abort_resolves_outage(monkeypatch, tmp_path):
    from verl_omni.tools.tq_rollout_probe import CAPTURE_DIR_ENV

    fake_tq = _InMemoryTQ().patch(monkeypatch)
    monkeypatch.setenv(CAPTURE_DIR_ENV, str(tmp_path))
    fake_tq.seed_prompt("p1", step=1)
    fake_tq.fields["train"]["p1_0_0"] = {"stale_field": torch.tensor([1.0])}

    async def probe_session(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        out = _output(step=1, reward=None)
        out.response_logprobs = torch.tensor([[0.1]], dtype=torch.float32)
        out.extra_fields = {
            "all_latents": torch.tensor([[[0.2, 0.5]]], dtype=torch.bfloat16),
            "all_timesteps": torch.tensor([[10, 9]], dtype=torch.int64),
        }
        return out

    await _run(_make_worker(probe_session, n=1), "p1", step=1)
    assert fake_tq.tags["train"]["p1"]["status"] == "failure"
    assert "p1_0_0" not in fake_tq.fields["train"]
    monkeypatch.delenv(CAPTURE_DIR_ENV, raising=False)

    async def _check_reconcile(applied: bool, *, fail_list_budget: int | None = None, fail_after_clear: bool = False):
        tag_budget = "n" if fail_list_budget is None else str(fail_list_budget)
        uid = f"rec{int(applied)}{tag_budget}{int(fail_after_clear)}"
        fake_tq.seed_prompt(uid, step=1)
        outage = False
        remaining_failures = fail_list_budget
        post_clear_failed = False
        orig_put = fake_tq.async_kv_put
        orig_list = fake_tq.async_kv_list

        async def flaky_put(*, key, partition_id, tag=None, fields=None):
            nonlocal outage
            if key == uid and tag is not None and tag.get("status") == "finished":
                if applied:
                    await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)
                outage = True
                raise TimeoutError("commit timed out")
            return await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)

        async def flaky_list(partition_id=None):
            nonlocal remaining_failures, post_clear_failed
            if outage:
                if fail_after_clear:
                    if f"{uid}_0_0" not in fake_tq.fields["train"] and not post_clear_failed:
                        post_clear_failed = True
                        raise ConnectionError("lookup failed after row clear")
                    return await orig_list(partition_id)
                if remaining_failures is None:
                    raise ConnectionError("controller unreachable")
                if remaining_failures > 0:
                    remaining_failures -= 1
                    raise ConnectionError("transient read error")
            return await orig_list(partition_id)

        monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", flaky_put)
        monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", flaky_list)
        worker = _make_worker(lambda s, *a, **kw: asyncio.sleep(0, result=_output(step=1)), n=1)
        await _run(worker, uid, step=1)
        assert len(worker.background_tasks) == 1
        if fail_after_clear:
            assert fake_tq.tags["train"][uid]["status"] == "running" and f"{uid}_0_0" not in fake_tq.fields["train"]
        else:
            assert f"{uid}_0_0" in fake_tq.fields["train"]
        if fail_list_budget is None:
            outage = False
        await asyncio.gather(*tuple(worker.background_tasks))
        assert not worker.background_tasks
        if applied:
            assert fake_tq.tags["train"][uid]["status"] == "finished" and f"{uid}_0_0" in fake_tq.fields["train"]
        else:
            assert fake_tq.tags["train"][uid]["status"] == "failure" and f"{uid}_0_0" not in fake_tq.fields["train"]
        monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", orig_put)
        monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", orig_list)

    await _check_reconcile(False)
    await _check_reconcile(True)
    await _check_reconcile(False, fail_list_budget=2)
    await _check_reconcile(False, fail_after_clear=True)

    fake_tq.seed_prompt("shutsleep", step=1)
    orig_put_sleep, orig_list_sleep = fake_tq.async_kv_put, fake_tq.async_kv_list
    sleep_outage = False

    async def sleep_flaky_put(*, key, partition_id, tag=None, fields=None):
        nonlocal sleep_outage
        if key == "shutsleep" and tag is not None and tag.get("status") == "finished":
            sleep_outage = True
            raise TimeoutError("commit timed out before close")
        return await orig_put_sleep(key=key, partition_id=partition_id, tag=tag, fields=fields)

    async def sleep_flaky_list(partition_id=None):
        if sleep_outage:
            raise ConnectionError("outage during initial abort")
        return await orig_list_sleep(partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", sleep_flaky_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", sleep_flaky_list)
    sleep_worker = _make_worker(lambda s, *a, **kw: asyncio.sleep(0, result=_output(step=1)), n=1)
    await _run(sleep_worker, "shutsleep", step=1)
    assert len(sleep_worker.background_tasks) == 1 and fake_tq.tags["train"]["shutsleep"]["status"] == "running"
    sleep_outage = False
    await sleep_worker.close()
    assert not sleep_worker.background_tasks and not sleep_worker._unresolved_publications
    assert fake_tq.tags["train"]["shutsleep"]["status"] == "failure"
    assert "shutsleep_0_0" not in fake_tq.fields["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", orig_put_sleep)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", orig_list_sleep)

    dup_spawns = 0

    async def dup_on_begin_err(self, *args, **kwargs):
        nonlocal dup_spawns
        del self, args, kwargs
        dup_spawns += 1
        return _output(step=2)

    orig_list_begin = fake_tq.async_kv_list
    fail_begin_reads = 2

    async def fail_begin_list(partition_id=None):
        nonlocal fail_begin_reads
        if fail_begin_reads > 0:
            fail_begin_reads -= 1
            raise ConnectionError("begin list failed")
        return await orig_list_begin(partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", fail_begin_list)
    begin_err_worker = _make_worker(dup_on_begin_err, n=1)
    await _run(begin_err_worker, "vanished", step=1)
    assert dup_spawns == 0 and "vanished" not in fake_tq.tags["train"]
    await begin_err_worker.close()
    assert "vanished" not in fake_tq.tags["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_list", orig_list_begin)

    fake_tq.seed_prompt("shut", step=1)
    in_failure_put, release_failure_put = asyncio.Event(), asyncio.Event()
    orig_put2 = fake_tq.async_kv_put

    async def slow_failing_put(*, key, partition_id, tag=None, fields=None):
        if key == "shut" and tag is not None and tag.get("status") == "failure":
            if not in_failure_put.is_set():
                in_failure_put.set()
                await release_failure_put.wait()
            raise ConnectionError("put failed during shutdown")
        return await orig_put2(key=key, partition_id=partition_id, tag=tag, fields=fields)

    async def boom_session(self, *args, **kwargs):
        del self, args, kwargs
        raise RuntimeError("session boom")

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", slow_failing_put)
    shut_worker = _make_worker(boom_session, n=1)
    prompt_task = asyncio.create_task(_run(shut_worker, "shut", step=1))
    shut_worker.background_tasks.add(prompt_task)
    prompt_task.add_done_callback(shut_worker.background_tasks.discard)
    await in_failure_put.wait()
    close_task = asyncio.create_task(shut_worker.close_reward_streaming())
    await asyncio.sleep(0)
    late_task = asyncio.create_task(asyncio.sleep(60))
    shut_worker.background_tasks.add(late_task)
    late_task.add_done_callback(shut_worker.background_tasks.discard)
    release_failure_put.set()
    with pytest.raises(RuntimeError, match="Unresolved TransferQueue prompt publications at worker teardown"):
        await close_task
    assert not shut_worker.background_tasks and late_task.cancelled()
    with pytest.raises(RuntimeError, match="Unresolved TransferQueue prompt publications after worker close"):
        shut_worker.raise_if_reward_failed()
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", orig_put2)
    await shut_worker.close_reward_streaming()
    shut_worker.raise_if_reward_failed()
    assert fake_tq.tags["train"]["shut"]["status"] == "failure"

    fake_tq.seed_prompt("shutcancel", step=1)
    entered_cancel_put = asyncio.Event()
    orig_batch_cancel, orig_clear_cancel = fake_tq.async_kv_batch_put, fake_tq.async_kv_clear

    async def blocking_row_put(**kwargs):
        for key in kwargs["keys"]:
            fake_tq.tags["train"][key] = {"partial": True}
        entered_cancel_put.set()
        await asyncio.Future()

    async def broken_clear(*, keys, partition_id):
        del keys, partition_id
        raise ConnectionError("clear failed during shutdown")

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", blocking_row_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", broken_clear)
    cancel_worker = _make_worker(lambda s, *a, **kw: asyncio.sleep(0, result=_output(step=1)), n=1)
    cancel_prompt = asyncio.create_task(_run(cancel_worker, "shutcancel", step=1))
    cancel_worker.background_tasks.add(cancel_prompt)
    cancel_prompt.add_done_callback(cancel_worker.background_tasks.discard)
    await entered_cancel_put.wait()
    with pytest.raises(RuntimeError, match="Unresolved TransferQueue prompt publications at worker teardown"):
        await cancel_worker.close()
    assert "shutcancel_0_0" in fake_tq.tags["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", orig_clear_cancel)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", orig_batch_cancel)
    await cancel_worker.close()
    cancel_worker.raise_if_reward_failed()
    assert "shutcancel_0_0" not in fake_tq.tags["train"] and fake_tq.tags["train"]["shutcancel"]["status"] == "running"


@pytest.mark.asyncio
async def test_overlapping_retries_fence_superseded_abort_late_puts_and_consumed_prompts(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    replay = _make_buffer(async_mode=True)
    fake_tq.seed_prompt("p1", step=1)
    fake_tq.fail_on_batch_put = 2
    orig_put = fake_tq.async_kv_put
    orig_batch_put = fake_tq.async_kv_batch_put
    abort_waiting, release_abort = asyncio.Event(), asyncio.Event()
    attempt2_rows_ready, release_attempt2_commit = asyncio.Event(), asyncio.Event()

    async def attempt1_mixed(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        return _output(step=1, reward=9.0 if session_id == 0 else None, val=11)

    async def attempt2_clean(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        return _output(step=2, reward=None, val=22)

    async def gated_batch_put(**kwargs):
        try:
            return await orig_batch_put(**kwargs)
        except RuntimeError:
            fake_tq.fail_on_batch_put = None
            abort_waiting.set()
            await release_abort.wait()
            raise

    async def gated_commit_put(*, key, partition_id, tag=None, fields=None):
        if key == "p1" and tag is not None and tag.get("status") == "finished":
            attempt2_rows_ready.set()
            await release_attempt2_commit.wait()
        return await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", gated_batch_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", gated_commit_put)

    task1 = asyncio.create_task(_run(_make_worker(attempt1_mixed, n=2), "p1", step=1))
    await abort_waiting.wait()
    assert "rm_scores" in fake_tq.fields["train"]["p1_0_0"]

    task2 = asyncio.create_task(_run(_make_worker(attempt2_clean, n=2), "p1", step=2))
    await attempt2_rows_ready.wait()
    assert fake_tq.tags["train"]["p1"]["status"] == "running"
    assert "rm_scores" not in fake_tq.fields["train"]["p1_0_0"]

    release_abort.set()
    await task1
    assert fake_tq.tags["train"]["p1"]["status"] == "running"
    assert sorted(k for k in fake_tq.fields["train"] if k != "p1") == ["p1_0_0", "p1_1_0"]

    release_attempt2_commit.set()
    await task2
    assert fake_tq.tags["train"]["p1"]["status"] == "finished"
    assert "rm_scores" not in fake_tq.fields["train"]["p1_0_0"]
    sampled_p1, _ = replay.sample(global_steps=3, partition_id="train", batch_size=1)
    assert sorted(sampled_p1.keys) == ["p1_0_0", "p1_1_0"] and "p1" not in fake_tq.tags["train"]
    fake_tq.kv_clear(keys=["p1_0_0", "p1_1_0"], partition_id="train")
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", orig_batch_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", orig_put)

    fake_tq.seed_prompt("p2", step=1)
    slow_started, release_slow = asyncio.Event(), asyncio.Event()

    async def slow_attempt1(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        slow_started.set()
        await release_slow.wait()
        return _output(step=1, reward=9.0, val=11)

    slow_task = asyncio.create_task(_run(_make_worker(slow_attempt1, n=2), "p2", step=1))
    await slow_started.wait()
    await _run(_make_worker(attempt2_clean, n=2), "p2", step=2)
    committed_attempt = fake_tq.tags["train"]["p2"][TAG_PUBLICATION_ATTEMPT_ID]
    puts_before_straggler = fake_tq.batch_put_calls

    release_slow.set()
    await slow_task
    assert fake_tq.batch_put_calls == puts_before_straggler
    assert fake_tq.tags["train"]["p2"][TAG_PUBLICATION_ATTEMPT_ID] == committed_attempt
    assert "rm_scores" not in fake_tq.fields["train"]["p2_0_0"]

    sampled, _ = replay.sample(global_steps=3, partition_id="train", batch_size=1)
    assert "p2" not in fake_tq.tags["train"] and sorted(sampled.keys) == ["p2_0_0", "p2_1_0"]

    late_spawns = 0

    async def late_duplicate(self, *args, **kwargs):
        nonlocal late_spawns
        del self, args, kwargs
        late_spawns += 1
        return _output(step=3)

    await _run(_make_worker(late_duplicate, n=2), "p2", step=3)
    assert late_spawns == 0 and "p2" not in fake_tq.tags["train"]
    assert "p2_0_0" in fake_tq.fields["train"] and "p2_1_0" in fake_tq.fields["train"]


@pytest.mark.asyncio
async def test_three_attempt_late_put_mid_rollback_takeover_and_missing_commit_row(monkeypatch):
    fake_tq = _InMemoryTQ().patch(monkeypatch)
    orig_put = fake_tq.async_kv_put
    orig_batch_put = fake_tq.async_kv_batch_put
    orig_clear = fake_tq.async_kv_clear

    fake_tq.seed_prompt("p3", step=1)
    a1_putting, release_a1_put = asyncio.Event(), asyncio.Event()
    a3_running, release_a3_sessions = asyncio.Event(), asyncio.Event()

    async def a1_with_reward(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        return _output(step=1, reward=9.0, val=11)

    async def a2_fails_all(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        raise RuntimeError("a2 failed")

    async def a3_no_reward(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, session_id, kwargs
        a3_running.set()
        await release_a3_sessions.wait()
        return _output(step=3, reward=None, val=33)

    first_p3_put = True

    async def delayed_first_put(**kwargs):
        nonlocal first_p3_put
        if first_p3_put and kwargs["keys"][0].startswith("p3_"):
            first_p3_put = False
            a1_putting.set()
            await release_a1_put.wait()
        return await orig_batch_put(**kwargs)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", delayed_first_put)
    t1 = asyncio.create_task(_run(_make_worker(a1_with_reward, n=2), "p3", step=1))
    await a1_putting.wait()
    await _run(_make_worker(a2_fails_all, n=2), "p3", step=2)
    assert fake_tq.tags["train"]["p3"]["status"] == "failure"

    t3 = asyncio.create_task(_run(_make_worker(a3_no_reward, n=2), "p3", step=3))
    await a3_running.wait()
    release_a1_put.set()
    await t1
    assert "rm_scores" in fake_tq.fields["train"]["p3_0_0"]

    release_a3_sessions.set()
    await t3
    assert fake_tq.tags["train"]["p3"]["status"] == "finished"
    assert "rm_scores" not in fake_tq.fields["train"]["p3_0_0"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", orig_batch_put)

    fake_tq.seed_prompt("p4", step=1)
    fake_tq.fail_on_batch_put = fake_tq.batch_put_calls + 2
    in_rollback, release_rollback = asyncio.Event(), asyncio.Event()
    p4_rollback_intercepted = False

    async def intercept_rollback(*, keys, partition_id):
        nonlocal p4_rollback_intercepted
        if not p4_rollback_intercepted and keys == ["p4_0_0", "p4_1_0"]:
            p4_rollback_intercepted = True
            fake_tq.fail_on_batch_put = None
            await orig_clear(keys=keys, partition_id=partition_id)
            in_rollback.set()
            await release_rollback.wait()
            return
        await orig_clear(keys=keys, partition_id=partition_id)

    async def mixed_p4(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        return _output(step=1, reward=9.0 if session_id == 0 else None)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", intercept_rollback)
    t4_old = asyncio.create_task(_run(_make_worker(mixed_p4, n=2), "p4", step=1))
    await in_rollback.wait()
    await _run(_make_worker(a1_with_reward, n=2), "p4", step=2)
    assert fake_tq.tags["train"]["p4"]["status"] == "finished"
    release_rollback.set()
    await t4_old
    assert fake_tq.tags["train"]["p4"]["status"] == "finished"
    assert "p4_0_0" in fake_tq.fields["train"] and "p4_1_0" in fake_tq.fields["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_clear", orig_clear)

    fake_tq.seed_prompt("p5", step=1)

    async def wipe_row_on_batch_put(**kwargs):
        res = await orig_batch_put(**kwargs)
        if "p5_1_0" in kwargs["keys"]:
            fake_tq.kv_clear(keys=["p5_1_0"], partition_id="train")
        return res

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", wipe_row_on_batch_put)
    await _run(_make_worker(a1_with_reward, n=2), "p5", step=1)
    assert fake_tq.tags["train"]["p5"]["status"] == "failure"
    assert fake_tq.tags["train"]["p5"][TAG_PUBLICATION_STATE] == PUBLICATION_STATE_FAILED
    assert "p5_0_0" not in fake_tq.tags["train"] and "p5_1_0" not in fake_tq.tags["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", orig_batch_put)

    fake_tq.seed_prompt("p6", step=1)

    async def consume_during_claim(*, key, partition_id, tag=None, fields=None):
        if key == "p6" and tag is not None and tag.get("status") == "running":
            fake_tq.kv_clear(keys=["p6"], partition_id=partition_id)
        return await orig_put(key=key, partition_id=partition_id, tag=tag, fields=fields)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", consume_during_claim)
    await _run(_make_worker(a1_with_reward, n=2), "p6", step=1)
    assert "p6" not in fake_tq.tags["train"] and "p6_0_0" not in fake_tq.tags["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", orig_put)

    fake_tq.seed_prompt("p7", step=1)
    p7_a1_in_put, release_p7_a1 = asyncio.Event(), asyncio.Event()
    p7_puts = 0

    async def late_inflight_put(**kwargs):
        nonlocal p7_puts
        if kwargs["keys"][0].startswith("p7_"):
            p7_puts += 1
            if p7_puts == 1:
                p7_a1_in_put.set()
                await release_p7_a1.wait()
            elif p7_puts == 2:
                release_p7_a1.set()
                await asyncio.sleep(0)
        return await orig_batch_put(**kwargs)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", late_inflight_put)
    t7_a1 = asyncio.create_task(_run(_make_worker(a1_with_reward, n=2), "p7", step=1))
    await p7_a1_in_put.wait()
    await _run(
        _make_worker(lambda s, *a, **kw: asyncio.sleep(0, result=_output(step=2, reward=None, val=44)), n=2),
        "p7",
        step=2,
    )
    await t7_a1
    assert fake_tq.tags["train"]["p7"]["status"] == "failure"
    assert "p7_0_0" not in fake_tq.fields["train"]
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", orig_batch_put)


@pytest.mark.asyncio
async def test_default_sync_single_survivor_readiness_and_zero_group_advantage(monkeypatch):
    import numpy as np

    from verl_omni.trainer.diffusion.diffusion_algos import (
        DiffusionNFTLoss,
        OmniNFTLoss,
        compute_flow_grpo_outcome_advantage,
    )

    fake_tq = _InMemoryTQ().patch(monkeypatch)
    fake_tq.seed_prompt("p1", step=1)

    async def one_survivor(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id < 2:
            raise RuntimeError(f"session {session_id} failed")
        return _output(step=1, reward=4.5, val=9)

    await _run(_make_worker(one_survivor, n=3, trainer_mode="sync", drop_incomplete=False), "p1", step=1)
    prompt_tag = fake_tq.tags["train"]["p1"]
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
    assert torch.equal(adv, torch.zeros_like(adv)) and torch.equal(ret, torch.zeros_like(ret))

    nft_multi_adv = DiffusionNFTLoss._compute_group_advantages(
        rewards=torch.tensor([4.5, 1.0, 3.0]),
        uid=np.array(["p1", "p2", "p2"], dtype=object),
        norm_by_std=True,
        global_std=True,
    )
    nft_multi_prob = DiffusionNFTLoss._advantage_to_reward_prob(nft_multi_adv, adv_clip_max=5.0, adv_mode="all")
    assert nft_multi_adv[0].item() == 0.0 and nft_multi_prob[0].item() == 0.5

    with pytest.warns(UserWarning, match="degrees of freedom"):
        nft_single_global = DiffusionNFTLoss._compute_group_advantages(
            rewards=torch.tensor([4.5]),
            uid=np.array(["p1"], dtype=object),
            norm_by_std=True,
            global_std=True,
        )
    assert torch.isnan(nft_single_global).all()

    nft_local_adv = DiffusionNFTLoss._compute_group_advantages(
        rewards=torch.tensor([4.5]),
        uid=np.array(["p1"], dtype=object),
        norm_by_std=True,
        global_std=False,
    )
    assert torch.equal(nft_local_adv, torch.zeros_like(nft_local_adv))

    omni_nft_adv = OmniNFTLoss._compute_component_advantages(
        scores=torch.tensor([[4.5]]),
        uid=["p1"],
        norm_by_std=True,
        global_std=True,
    )
    assert torch.equal(omni_nft_adv, torch.zeros_like(omni_nft_adv))
