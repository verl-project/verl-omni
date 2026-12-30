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
"""CPU tests for the TransferQueue composite agent loop."""

import asyncio
from types import MethodType, SimpleNamespace

import pytest
import torch
from tensordict import NonTensorData, NonTensorStack, TensorDict
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

from verl_omni.agent_loop import composite_agent_loop_tq
from verl_omni.agent_loop.composite_agent_loop_tq import (
    CompositeAgentLoopWorkerTQ,
    composite_ar_partition,
    composite_ar_row_keys,
    composite_session_id,
)
from verl_omni.pipelines.rollout_media import ArtifactContractError


def _worker_cls():
    return CompositeAgentLoopWorkerTQ.__ray_metadata__.modified_class


def _rollout_config(*, m=2, n=2, val_m=1, val_n=1, val_seed=7):
    ar = SimpleNamespace(top_p=1.0, top_k=0, temperature=1.0, repetition_penalty=1.0, response_length=8)
    return SimpleNamespace(
        m=m,
        n=n,
        pipeline={},
        algo={},
        ar=ar,
        calculate_log_probs=True,
        ar_calculate_log_probs=True,
        agent=SimpleNamespace(default_agent_loop="composite_single_turn_agent"),
        val_kwargs=SimpleNamespace(m=val_m, n=val_n, seed=val_seed, pipeline={}, algo={}, ar=ar),
    )


def _ar_output(*, score: float | None, trace_idx: int):
    return SimpleNamespace(
        prompt_ids=torch.tensor([[1, 2]]),
        response_ids=torch.tensor([[3, 4, 5]]),
        input_ids=torch.tensor([[1, 2, 3, 4, 5]]),
        attention_mask=torch.ones(1, 5, dtype=torch.long),
        position_ids=torch.arange(5).view(1, -1),
        response_mask=torch.ones(1, 3, dtype=torch.long),
        ar_response_logprobs=torch.zeros(1, 3),
        ar_reward_score=score,
        extra_fields={"text_encoder_responses": f"trace-{trace_idx}"},
    )


def _diffusion_output(session_id: int):
    return SimpleNamespace(
        prompt_ids=torch.tensor([[1, 2]]),
        response_diffusion_output=torch.zeros(1, 3, 2, 2),
        response_logprobs=None,
        reward_score=float(session_id),
        num_turns=1,
        extra_fields={},
    )


def _make_worker(monkeypatch, *, config=None):
    worker = object.__new__(_worker_cls())
    worker.rollout_config = config or _rollout_config()
    worker.background_tasks = set()
    worker._fatal_reward_error = None
    worker.async_reward_client = None
    worker.model_config = SimpleNamespace(condition_row_fields=[])
    worker.max_prompt_embed_length = 8
    monkeypatch.setattr(composite_agent_loop_tq, "_config_to_sampling_dict", lambda _cfg: {})
    return worker


def test_composite_session_id_is_trace_major():
    assert composite_session_id(0, 0, images_per_trace=2) == 0
    assert composite_session_id(0, 1, images_per_trace=2) == 1
    assert composite_session_id(1, 0, images_per_trace=2) == 2
    assert composite_session_id(1, 1, images_per_trace=2) == 3


def test_composite_ar_partition_and_row_keys():
    assert composite_ar_partition("train") == "ar"
    assert composite_ar_partition("val") == "val_ar"
    assert composite_ar_row_keys(["p0", "p1"], 2) == ["p0_0", "p0_1", "p1_0", "p1_1"]
    with pytest.raises(ValueError, match="train or val"):
        composite_ar_partition("ar")
    with pytest.raises(ValueError, match="positive"):
        composite_ar_row_keys(["p0"], 0)


@pytest.mark.asyncio
async def test_write_ar_rows_rm_scores_stack_to_batch_by_one(monkeypatch):
    """Per-row AR ``rm_scores`` must be shape ``[1]`` so TQ stacking yields ``[B, 1]``.

    A nested ``[[score]]`` stacks to ``[B, 1, 1]`` and breaks Flow-GRPO's 2-D assert
    during ``_compute_ar_advantage``.
    """
    worker = object.__new__(_worker_cls())
    captured = {}

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)

    results = [
        (trace_idx, _ar_output(score=score, trace_idx=trace_idx), ()) for trace_idx, score in enumerate((1.25, 0.5))
    ]
    await worker._write_ar_rows(
        results,
        uid="prompt0",
        validate=False,
        global_steps=7,
        prompt={"data_source": "dummy"},
    )

    fields = captured["fields"]
    assert captured["keys"] == ["prompt0_0", "prompt0_1"]
    assert captured["partition_id"] == "ar"
    assert fields["rm_scores"].shape == (2, 1)
    torch.testing.assert_close(fields["rm_scores"], torch.tensor([[1.25], [0.5]]))
    assert [tag["ar_trace_index"] for tag in captured["tags"]] == [0, 1]

    stacked = list_of_dict_to_tensordict(
        [{"rm_scores": torch.tensor([float(score)], dtype=torch.float32)} for score in (1.25, 0.5)]
    )
    assert stacked["rm_scores"].shape == (2, 1)


@pytest.mark.asyncio
async def test_write_ar_rows_uses_val_side_partition(monkeypatch):
    worker = object.__new__(_worker_cls())
    captured = {}

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, partition_id=partition_id)

    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)
    await worker._write_ar_rows(
        [(0, _ar_output(score=None, trace_idx=0), ())],
        uid="prompt0",
        validate=True,
        global_steps=1,
        prompt={},
    )
    assert captured["keys"] == ["prompt0_0"]
    assert captured["partition_id"] == "val_ar"


@pytest.mark.asyncio
async def test_run_prompt_writes_ar_side_rows_and_trace_major_diffusion_sessions(monkeypatch):
    worker = _make_worker(monkeypatch)
    status_tags = []
    diffusion_writes = []
    ar_writes = []

    async def fake_kv_put(*, key, partition_id, tag):
        status_tags.append((key, partition_id, tag))

    async def fake_write_ar_rows(self, results, *, uid, validate, global_steps, prompt):
        ar_writes.append(
            {
                "uid": uid,
                "validate": validate,
                "trace_ids": [trace_idx for trace_idx, _ar, _dit in results],
                "prompt": prompt,
            }
        )

    async def fake_write_diffusion(outputs, *, uid, trajectory, validate, global_steps, **kwargs):
        diffusion_writes.append(
            {
                "uid": uid,
                "session_ids": [session_id for session_id, _output in outputs],
                "validate": validate,
                "global_steps": global_steps,
                "kwargs": kwargs,
            }
        )
        return 4

    async def fake_run_agent_loop(self, sampling_params, *, agent_name, validate, diffusion_n, **kwargs):
        del self, sampling_params, agent_name, validate, kwargs
        return _ar_output(score=1.0, trace_idx=0), [_diffusion_output(i) for i in range(diffusion_n)]

    worker._write_ar_rows = MethodType(fake_write_ar_rows, worker)
    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    monkeypatch.setattr(composite_agent_loop_tq, "write_diffusion_trajectories_to_tq", fake_write_diffusion)

    prompt = {"uid": "p0", "agent_name": "composite_single_turn_agent", "data_source": "dummy"}
    await worker._run_prompt(
        prompt,
        {"global_steps": 4},
        validate=False,
        prompt_index=0,
        trace_count=2,
        images_per_trace=2,
        rollout_base_seed=None,
        global_steps=4,
    )

    assert status_tags == [
        ("p0", "train", {"status": "running"}),
        ("p0", "train", {"status": "finished", "global_steps": 5}),
    ]
    assert ar_writes == [{"uid": "p0", "validate": False, "trace_ids": [0, 1], "prompt": prompt}]
    assert diffusion_writes[0]["session_ids"] == [0, 1, 2, 3]
    assert diffusion_writes[0]["kwargs"]["data_source"] == "dummy"
    assert diffusion_writes[0]["kwargs"]["condition_row_fields"] == []
    assert diffusion_writes[0]["kwargs"]["max_prompt_embed_length"] == 8
    assert "uid" not in diffusion_writes[0]["kwargs"]


@pytest.mark.asyncio
@pytest.mark.parametrize("clear_fails", [False, True])
async def test_run_prompt_marks_failure_when_a_trace_raises(monkeypatch, clear_fails):
    worker = _make_worker(monkeypatch)
    status_tags = []
    started = []
    sibling_finished = []
    cleared = []

    async def fake_kv_put(*, key, partition_id, tag):
        if tag["status"] == "failure":
            assert sibling_finished == ["done"]
        status_tags.append(tag["status"])

    def fake_kv_clear(*, keys, partition_id):
        cleared.append((list(keys), partition_id))
        if clear_fails:
            raise RuntimeError("clear failed")

    async def fake_run_agent_loop(self, sampling_params, **kwargs):
        del self, sampling_params, kwargs
        started.append("trace")
        if len(started) == 1:
            await asyncio.sleep(0.01)
            raise RuntimeError("trace failed")
        await asyncio.sleep(0.05)
        sibling_finished.append("done")
        return _ar_output(score=1.0, trace_idx=1), [_diffusion_output(0)]

    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "kv_clear", fake_kv_clear)

    prompt = worker._run_prompt(
        {"uid": "p0", "agent_name": "composite_single_turn_agent"},
        {},
        validate=False,
        prompt_index=0,
        trace_count=2,
        images_per_trace=1,
        rollout_base_seed=None,
        global_steps=None,
    )

    if clear_fails:
        with pytest.raises(RuntimeError, match="clear failed"):
            await prompt
    else:
        await prompt

    assert status_tags == ["running", "failure"]
    assert sibling_finished == ["done"]
    assert cleared == [(["p0_0_0", "p0_1_0"], "train")]
    worker.raise_if_reward_failed()


@pytest.mark.asyncio
async def test_named_streaming_records_fatal_reward_failure(monkeypatch):
    worker = _make_worker(monkeypatch)
    worker.async_reward_client = SimpleNamespace(requires_drain=True)
    status_tags = []
    sibling_finished = []

    async def fake_kv_put(*, key, partition_id, tag):
        del key, partition_id
        if tag["status"] == "failure":
            assert sibling_finished == ["done"]
            with pytest.raises(ArtifactContractError, match="trace failed"):
                worker.raise_if_reward_failed()
        status_tags.append(tag["status"])

    started = []

    async def fake_run_agent_loop(self, sampling_params, **kwargs):
        del self, sampling_params, kwargs
        started.append("trace")
        if len(started) == 1:
            await asyncio.sleep(0.01)
            raise ArtifactContractError("trace failed")
        await asyncio.sleep(0.05)
        sibling_finished.append("done")
        return _ar_output(score=1.0, trace_idx=1), [_diffusion_output(0)]

    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "kv_clear", lambda **kwargs: None)

    await worker._run_prompt(
        {"uid": "p0", "agent_name": "composite_single_turn_agent"},
        {},
        validate=False,
        prompt_index=0,
        trace_count=2,
        images_per_trace=1,
        rollout_base_seed=None,
        global_steps=None,
    )

    assert status_tags == ["running", "failure"]
    assert sibling_finished == ["done"]
    with pytest.raises(ArtifactContractError, match="trace failed"):
        await worker.generate_sequences(TensorDict({}, batch_size=[0]))


@pytest.mark.asyncio
async def test_run_prompt_clears_ar_rows_when_diffusion_write_fails(monkeypatch):
    worker = _make_worker(monkeypatch)
    cleared = []
    status_tags = []

    async def fake_kv_put(*, key, partition_id, tag):
        status_tags.append(tag["status"])

    async def fake_write_ar_rows(self, results, *, uid, validate, global_steps, prompt):
        del self, results, uid, validate, global_steps, prompt

    async def fake_write_diffusion(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("diffusion write failed")

    async def fake_run_agent_loop(self, sampling_params, *, agent_name, validate, diffusion_n, **kwargs):
        del self, sampling_params, agent_name, validate, kwargs
        return _ar_output(score=1.0, trace_idx=0), [_diffusion_output(i) for i in range(diffusion_n)]

    async def fake_kv_clear(*, keys, partition_id):
        cleared.append((keys, partition_id))

    worker._write_ar_rows = MethodType(fake_write_ar_rows, worker)
    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_clear", fake_kv_clear)
    monkeypatch.setattr(composite_agent_loop_tq, "write_diffusion_trajectories_to_tq", fake_write_diffusion)

    await worker._run_prompt(
        {"uid": "p0", "agent_name": "composite_single_turn_agent"},
        {},
        validate=False,
        prompt_index=0,
        trace_count=2,
        images_per_trace=2,
        rollout_base_seed=None,
        global_steps=None,
    )

    assert status_tags == ["running", "failure"]
    assert cleared == [(["p0_0", "p0_1"], "ar"), (["p0_0_0", "p0_1_0", "p0_2_0", "p0_3_0"], "train")]


@pytest.mark.asyncio
async def test_run_prompt_raises_when_failure_clear_fails(monkeypatch):
    worker = _make_worker(monkeypatch)
    status_tags = []

    async def fake_kv_put(*, key, partition_id, tag):
        status_tags.append(tag["status"])

    async def fake_write_ar_rows(self, results, *, uid, validate, global_steps, prompt):
        del self, results, uid, validate, global_steps, prompt

    async def fake_write_diffusion(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("diffusion write failed")

    async def fake_run_agent_loop(self, sampling_params, *, agent_name, validate, diffusion_n, **kwargs):
        del self, sampling_params, agent_name, validate, kwargs
        return _ar_output(score=1.0, trace_idx=0), [_diffusion_output(i) for i in range(diffusion_n)]

    async def fake_kv_clear(*, keys, partition_id):
        del keys, partition_id
        raise RuntimeError("clear failed")

    worker._write_ar_rows = MethodType(fake_write_ar_rows, worker)
    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_clear", fake_kv_clear)
    monkeypatch.setattr(composite_agent_loop_tq, "write_diffusion_trajectories_to_tq", fake_write_diffusion)

    with pytest.raises(RuntimeError, match="clear failed"):
        await worker._run_prompt(
            {"uid": "p0", "agent_name": "composite_single_turn_agent"},
            {},
            validate=False,
            prompt_index=0,
            trace_count=2,
            images_per_trace=1,
            rollout_base_seed=None,
            global_steps=None,
        )

    assert status_tags == ["running", "failure"]


@pytest.mark.asyncio
async def test_close_cancels_and_settles_background_prompts():
    worker = object.__new__(_worker_cls())
    worker.async_reward_client = None
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def prompt():
        started.set()
        try:
            await asyncio.Future()
        finally:
            cleaned.set()

    task = asyncio.create_task(prompt())
    worker.background_tasks = {task}
    task.add_done_callback(worker.background_tasks.discard)
    await started.wait()
    await worker.close()
    assert cleaned.is_set() and task.cancelled() and not worker.background_tasks


@pytest.mark.asyncio
async def test_generate_sequences_fans_out_m_traces_without_waiting(monkeypatch):
    worker = _make_worker(monkeypatch, config=_rollout_config(m=2, n=2))
    seen = []

    async def fake_run_prompt(self, prompt, sampling_params, **kwargs):
        del self, sampling_params
        seen.append((prompt["uid"], kwargs["trace_count"], kwargs["images_per_trace"], kwargs["prompt_index"]))

    worker._run_prompt = MethodType(fake_run_prompt, worker)
    batch = TensorDict(
        {
            "uid": NonTensorStack("p0", "p1"),
            "index": NonTensorStack(3, 4),
            "global_steps": NonTensorData(9),
            "validate": NonTensorData(False),
        },
        batch_size=[2],
    )

    await worker.generate_sequences(batch)
    pending = list(worker.background_tasks)
    await asyncio.gather(*pending)

    assert seen == [("p0", 2, 2, 3), ("p1", 2, 2, 4)]
    assert "validate" not in batch
    assert "global_steps" not in batch


@pytest.mark.asyncio
async def test_run_trace_uses_trace_major_rollout_indices(monkeypatch):
    worker = _make_worker(monkeypatch, config=_rollout_config(m=2, n=2))
    captured = {}

    async def fake_run_agent_loop(self, sampling_params, *, agent_name, validate, **kwargs):
        captured.update(sampling_params=sampling_params, kwargs=kwargs, validate=validate, agent_name=agent_name)
        return _ar_output(score=None, trace_idx=1), [_diffusion_output(0), _diffusion_output(1)]

    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    trace_idx, _ar_row, diffusion_outputs = await worker._run_trace(
        {"uid": "p0", "agent_name": "composite_single_turn_agent"},
        {"global_steps": 3},
        validate=False,
        prompt_index=2,
        trace_idx=1,
        images_per_trace=2,
        rollout_base_seed=11,
    )

    assert trace_idx == 1
    assert len(diffusion_outputs) == 2
    assert captured["kwargs"]["diffusion_n"] == 2
    assert captured["kwargs"]["per_rollout_seeds"] is not None
    assert len(captured["kwargs"]["per_rollout_seeds"]) == 2
    assert captured["sampling_params"]["seed"] is not None


def _fake_queue(monkeypatch, worker, *, fail, hold):
    """Record queue calls by name, raising for those in ``fail`` and pausing the one in ``hold``."""
    queue = SimpleNamespace(calls=[], held=asyncio.Event(), release=asyncio.Event())

    async def call(name):
        if name == hold:
            queue.held.set()
            await queue.release.wait()
        if name in fail:
            queue.calls.append(f"{name} failed")
            raise RuntimeError(f"{name} failed")
        queue.calls.append(name)

    async def fake_run_agent_loop(self, sampling_params, *, diffusion_n, **kwargs):
        del self, sampling_params, kwargs
        return _ar_output(score=1.0, trace_idx=0), [_diffusion_output(i) for i in range(diffusion_n)]

    async def fake_write_diffusion(*args, **kwargs):
        del args, kwargs
        await call("write diffusion")
        return 4

    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    worker._write_ar_rows = lambda *args, **kwargs: call("write ar")
    monkeypatch.setattr(composite_agent_loop_tq, "write_diffusion_trajectories_to_tq", fake_write_diffusion)
    monkeypatch.setattr(
        composite_agent_loop_tq.tq, "async_kv_put", lambda *, tag, **kwargs: call(f"tag {tag['status']}")
    )
    monkeypatch.setattr(
        composite_agent_loop_tq.tq, "async_kv_clear", lambda *, partition_id, **kwargs: call(f"clear {partition_id}")
    )
    return queue


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fail", "cancel_during", "error", "calls"),
    [
        pytest.param(
            {"write diffusion", "clear val"},
            None,
            RuntimeError,
            ["write ar", "write diffusion failed", "clear val_ar", "clear val failed", "tag failure"],
            id="failed-diffusion-clear-still-clears-ar",
        ),
        pytest.param(
            {"write diffusion"},
            "clear val",
            asyncio.CancelledError,
            ["write ar", "write diffusion failed", "clear val_ar", "clear val", "tag failure"],
            id="cancel-does-not-interrupt-clear",
        ),
        pytest.param(
            {"tag finished"},
            "tag finished",
            asyncio.CancelledError,
            ["write ar", "write diffusion", "tag finished failed", "clear val_ar", "clear val", "tag failure"],
            id="cancel-during-failed-finished-tag",
        ),
        pytest.param(
            {"tag finished"},
            None,
            None,
            ["write ar", "write diffusion", "tag finished failed", "clear val_ar", "clear val", "tag failure"],
            id="failed-finished-tag",
        ),
        pytest.param(
            (),
            "write ar",
            asyncio.CancelledError,
            ["write ar", "write diffusion", "tag finished"],
            id="cancel-during-write-completes-it",
        ),
        pytest.param(
            {"write diffusion", "clear val_ar"},
            "write diffusion",
            RuntimeError,
            ["write ar", "write diffusion failed", "clear val_ar failed", "clear val", "tag failure"],
            id="failed-clear-surfaces-despite-cancel",
        ),
    ],
)
async def test_run_prompt_keeps_all_rows_or_none(monkeypatch, fail, cancel_during, error, calls):
    worker = _make_worker(monkeypatch)
    queue = _fake_queue(monkeypatch, worker, fail=fail, hold=cancel_during)
    task = asyncio.create_task(
        worker._run_prompt(
            {"uid": "p0", "agent_name": "composite_single_turn_agent"},
            {},
            validate=True,
            prompt_index=0,
            trace_count=2,
            images_per_trace=1,
            rollout_base_seed=None,
            global_steps=4,
        )
    )
    if cancel_during is not None:
        await asyncio.wait_for(queue.held.wait(), timeout=30)
        task.cancel()
        await asyncio.sleep(0)
        queue.release.set()
    (outcome,) = await asyncio.gather(task, return_exceptions=True)

    assert (outcome is None) if error is None else isinstance(outcome, error)
    assert queue.calls == ["tag running", *calls]
