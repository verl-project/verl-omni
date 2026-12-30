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
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import ray
import torch
from omegaconf import OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict
from transfer_queue import KVBatchMeta
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
from verl.protocol import DataProto
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.agent_loop import diffusion_agent_loop_tq
from verl_omni.agent_loop.composite_agent_loop_tq import CompositeAgentLoopWorkerTQ
from verl_omni.agent_loop.diffusion_agent_loop import (
    DiffusionAgentLoopOutput,
    DiffusionAgentLoopWorker,
    _pad_prompt_extra_field,
    _pad_reference_rows,
)
from verl_omni.agent_loop.diffusion_agent_loop_tq import (
    DiffusionAgentLoopManagerTQ,
    DiffusionAgentLoopWorkerTQ,
    create_diffusion_agent_loop_manager,
    write_diffusion_trajectories_to_tq,
)
from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
from verl_omni.agent_loop.utils import derive_rollout_seed, per_rollout_seeds_or_entropy
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.reward_loop.streaming import create_async_reward_client
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.streaming_dataloader import DiffusionStreamingDataloaderAsync
from verl_omni.workers.config.diffusion.rollout import DiffusionRolloutConfig
from verl_omni.workers.config.reward import StreamingRewardConfig


def _batch_reward_handle(score):
    async def batch(data):
        return [await score(data)]

    return SimpleNamespace(compute_score_batch=SimpleNamespace(remote=lambda d: asyncio.create_task(batch(d))))


class _FakeRemoteComputeScore:
    def __init__(self):
        self.received_data: DataProto | None = None

    async def remote(self, data: DataProto) -> dict:
        self.received_data = data
        return {"reward_score": 1.0, "reward_extra_info": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize("create", [create_diffusion_agent_loop_manager, DiffusionAgentLoopManagerTQ.create])
@pytest.mark.parametrize(
    ("default_agent_loop", "worker_cls"),
    [
        ("diffusion_single_turn_agent", DiffusionAgentLoopWorkerTQ),
        ("composite_single_turn_agent", CompositeAgentLoopWorkerTQ),
    ],
)
async def test_factory_and_class_creation_select_tq_workers(monkeypatch, create, default_agent_loop, worker_cls):
    def initialize(self):
        self.agent_loop_workers_class = object
        self.rollout_config = SimpleNamespace(agent=SimpleNamespace(default_agent_loop=default_agent_loop))

    async def init_workers(self):
        assert self.agent_loop_workers_class is worker_cls
        self.agent_loop_workers = ["selected_worker"]

    monkeypatch.setattr(diffusion_agent_loop_tq.AgentLoopManagerTQ, "__init__", initialize)
    monkeypatch.setattr(DiffusionAgentLoopManagerTQ, "_init_agent_loop_workers", init_workers)
    manager = await create()
    assert manager.agent_loop_workers == ["selected_worker"]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("worker_kind", ["diffusion", "custom", "missing_close", "missing_error_check"])
async def test_streaming_worker_contract_checked_before_allocation(monkeypatch, enabled, worker_kind):
    """Validate the selected Ray worker before delegating actor allocation upstream."""

    class CustomWorker(DiffusionAgentLoopWorkerTQ.__ray_actor_class__):
        pass

    if worker_kind == "missing_close":
        CustomWorker.close_reward_streaming = None
    elif worker_kind == "missing_error_check":
        CustomWorker.raise_if_reward_failed = None
    worker_cls = DiffusionAgentLoopWorkerTQ if worker_kind == "diffusion" else ray.remote(CustomWorker)
    manager = object.__new__(DiffusionAgentLoopManagerTQ)
    manager.config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "reward": {
                "streaming": {"enabled": enabled},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )
    manager.agent_loop_workers_class = worker_cls
    allocate = AsyncMock()

    monkeypatch.setattr(diffusion_agent_loop_tq.AgentLoopManagerTQ, "_init_agent_loop_workers", allocate)
    if enabled and worker_kind.startswith("missing"):
        with pytest.raises(ValueError, match="agent workers with callable"):
            await manager._init_agent_loop_workers()
        allocate.assert_not_awaited()
    else:
        await manager._init_agent_loop_workers()
        allocate.assert_awaited_once()


class _FakeRewardLoopWorkerHandle:
    def __init__(self):
        self.compute_score = _FakeRemoteComputeScore()


class _DummyDiffusionAgentLoopWorker:
    _compute_score = DiffusionAgentLoopWorker._compute_score

    def __init__(self, reward_loop_worker_handle: _FakeRewardLoopWorkerHandle):
        self.reward_loop_worker_handles = [reward_loop_worker_handle]
        self.async_reward_client = create_async_reward_client(self.reward_loop_worker_handles, StreamingRewardConfig())
        self.config = OmegaConf.create({"algorithm": {"trainer_type": "policy_gradient"}})


@pytest.mark.asyncio
async def test_close_cancels_and_settles_owned_prompt_tasks():
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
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


@pytest.mark.parametrize(
    ("cache_enabled", "affinity_enabled", "expected_request_id"),
    [
        (True, True, "sample-uid"),
        (True, False, None),
        (False, True, None),
    ],
)
def test_prompt_cache_routing_affinity(cache_enabled, affinity_enabled, expected_request_id):
    agent_loop = object.__new__(DiffusionSingleTurnAgentLoop)
    agent_loop.rollout_config = SimpleNamespace(
        enable_prompt_embed_cache=cache_enabled,
        enable_prompt_embed_cache_routing_affinity=affinity_enabled,
    )

    request_id = agent_loop._get_routing_request_id("sample-uid")

    if expected_request_id is None:
        assert request_id != "sample-uid"
    else:
        assert request_id == expected_request_id


def test_prompt_cache_routing_affinity_requires_sample_uid():
    agent_loop = object.__new__(DiffusionSingleTurnAgentLoop)
    agent_loop.rollout_config = SimpleNamespace(
        enable_prompt_embed_cache=True,
        enable_prompt_embed_cache_routing_affinity=True,
    )

    first_request_id = agent_loop._get_routing_request_id(None)
    second_request_id = agent_loop._get_routing_request_id(None)

    assert first_request_id != second_request_id


@pytest.mark.asyncio
async def test_single_turn_agent_forwards_all_multimodal_inputs():
    agent_loop = object.__new__(DiffusionSingleTurnAgentLoop)
    agent_loop.rollout_config = SimpleNamespace(
        enable_prompt_embed_cache=False,
        enable_prompt_embed_cache_routing_affinity=False,
    )
    agent_loop.extra_tokenizer_map = {}
    agent_loop._diffusion_prompt_preparer = None
    agent_loop.tokenizer = None
    agent_loop.dataset_cls = None
    agent_loop.data_config = {}
    agent_loop.loop = None
    agent_loop.mm_processor_kwargs = {"fps": 24}
    agent_loop.processor = None
    agent_loop.process_multi_modal_info = AsyncMock(
        return_value={"images": ["image"], "videos": ["video"], "audios": ["audio"]}
    )
    agent_loop.ct_build_initial_tokens = AsyncMock(return_value=[1, 2, 3])
    agent_loop._assert_mm_supported = lambda _: None
    agent_loop.server_manager = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                artifacts={},
                diffusion_output=torch.zeros(1),
                log_probs=None,
                num_preempted=None,
                extra_fields={},
            )
        )
    )

    await agent_loop.run({}, raw_prompt=[{"role": "user", "content": "prompt"}])

    call = agent_loop.server_manager.generate.await_args.kwargs
    assert call["image_data"] == ["image"]
    assert call["video_data"] == ["video"]
    assert call["audio_data"] == ["audio"]
    assert call["mm_processor_kwargs"] == {"fps": 24}


@pytest.mark.asyncio
async def test_single_turn_agent_accepts_numpy_negative_prompt():
    agent_loop = object.__new__(DiffusionSingleTurnAgentLoop)
    agent_loop.rollout_config = SimpleNamespace(
        enable_prompt_embed_cache=False,
        enable_prompt_embed_cache_routing_affinity=False,
    )
    agent_loop.extra_tokenizer_map = {"text_encoder": object()}
    agent_loop._diffusion_prompt_preparer = None
    agent_loop.tokenizer = None
    agent_loop.dataset_cls = None
    agent_loop.data_config = {}
    agent_loop.loop = None
    agent_loop.mm_processor_kwargs = {}
    agent_loop.processor = None
    agent_loop.process_multi_modal_info = AsyncMock(return_value={})
    agent_loop.ct_build_initial_tokens = AsyncMock(return_value=[1, 2, 3])
    agent_loop._tokenize_per_encoder = AsyncMock(return_value={"text_encoder": [1, 2, 3]})
    agent_loop._assert_mm_supported = lambda _: None
    agent_loop.server_manager = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                diffusion_output=torch.zeros(1),
                log_probs=None,
                num_preempted=None,
                extra_fields={},
            )
        )
    )
    raw_prompt = [{"role": "user", "content": "prompt"}]
    raw_negative_prompt = np.array(
        [
            {"role": "system", "content": "negative"},
            {"role": "user", "content": "blurry"},
        ]
    )

    await agent_loop.run({}, raw_prompt=raw_prompt, raw_negative_prompt=raw_negative_prompt)

    assert agent_loop.ct_build_initial_tokens.await_count == 2
    assert agent_loop.ct_build_initial_tokens.await_args_list[1].args[0] is raw_negative_prompt
    assert agent_loop._tokenize_per_encoder.await_count == 2
    assert agent_loop._tokenize_per_encoder.await_args_list[1].args[0] is raw_negative_prompt


@pytest.mark.parametrize(
    ("key", "value", "expected_shape"),
    [
        ("prompt_embeds", torch.ones(2, 4), (3, 4)),
        ("negative_prompt_embeds", torch.ones(2, 4), (3, 4)),
        ("prompt_embeds_mask", torch.ones(2), (3,)),
        ("negative_prompt_embeds_mask", torch.ones(2), (3,)),
    ],
)
def test_pad_prompt_extra_field_pads_without_truncation(key, value, expected_shape):
    padded = _pad_prompt_extra_field(key, value, target_length=3)

    assert padded.shape == expected_shape
    assert torch.equal(padded[:2], value)
    assert torch.count_nonzero(padded[2:]) == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("prompt_embeds", torch.ones(4, 2)),
        ("prompt_embeds_mask", torch.ones(4)),
    ],
)
def test_pad_prompt_extra_field_rejects_truncation(key, value):
    with pytest.raises(ValueError, match="exceeds max_prompt_embed_length=3"):
        _pad_prompt_extra_field(key, value, target_length=3)


def test_reference_rows_are_padded_to_the_global_limit():
    values = [torch.ones(1, 2, 96), torch.ones(1, 5, 96)]
    counts = [torch.tensor([[2]]), torch.tensor([[5]])]

    padded, masks = _pad_reference_rows("condition_video_rows", values, counts, target_length=7)

    assert [value.shape for value in padded] == [(1, 7, 96), (1, 7, 96)]
    assert [mask.sum().item() for mask in masks] == [2, 5]
    assert torch.count_nonzero(padded[0][:, 2:]) == 0
    assert torch.count_nonzero(padded[1][:, 5:]) == 0

    outputs = [
        DataProto(
            batch=TensorDict(
                {
                    "condition_video_rows": value,
                    "condition_video_rows_mask": mask,
                    "condition_video_row_count": count,
                },
                batch_size=1,
            )
        )
        for value, mask, count in zip(padded, masks, counts, strict=True)
    ]
    combined = DataProto.concat(outputs)
    assert combined.batch["condition_video_rows"].shape == (2, 7, 96)
    assert combined.batch["condition_video_rows_mask"].sum(dim=1).tolist() == [2, 5]


@pytest.mark.parametrize(
    ("value", "count", "target_length", "message"),
    [
        (torch.ones(1, 2, 96), torch.tensor([[1]]), 4, "row count 1 does not match tensor rows 2"),
        (torch.ones(1, 5, 96), torch.tensor([[5]]), 4, "exceeding max_prompt_embed_length=4"),
        (torch.ones(2, 2, 96), torch.tensor([[2]]), 4, "must have shape \\[1, rows, width\\]"),
    ],
)
def test_reference_row_padding_rejects_invalid_inputs(value, count, target_length, message):
    with pytest.raises(ValueError, match=message):
        _pad_reference_rows("condition_video_rows", [value], [count], target_length)


@pytest.mark.asyncio
async def test_tq_writer_preserves_allowlisted_non_tensor_trajectory_metadata(monkeypatch):
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    captured = {}
    img_shapes = [(1, 32, 32), (1, 64, 64)]
    internal = SimpleNamespace(
        prompt_ids=torch.tensor([[1, 2]]),
        response_diffusion_output=torch.zeros(1, 3, 2, 2),
        response_logprobs=None,
        reward_score=None,
        num_turns=2,
        extra_fields={
            "condition_image_latents": torch.zeros(1, 4096, 64),
            "audio": torch.zeros(1, 1, 16),
            "media_kind": "video",
            "img_shapes": img_shapes,
            "audio_sample_rate": 32_000,
            "unrelated_metadata": "do-not-forward",
        },
    )

    monkeypatch.setattr(diffusion_agent_loop_tq, "list_of_dict_to_tensordict", lambda rows: rows)

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)

    await worker._write_trajectories_to_tq(
        [(0, internal)],
        uid="sample",
        trajectory={"step": 3},
        validate=False,
    )

    field = captured["fields"][0]
    assert field["extra_fields"] == {
        "img_shapes": img_shapes,
        "media_kind": "video",
        "audio_sample_rate": 32_000,
        "min_global_steps": 3,
        "max_global_steps": 3,
    }
    assert "unrelated_metadata" not in field["extra_fields"]
    assert field["condition_image_latents"].shape == (4096, 64)
    assert field["audio"].shape == (1, 16)
    assert captured["tags"][0]["response_shape"] == (3, 2, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("base_seed", [42, None])
async def test_grouped_seeds(monkeypatch, base_seed):
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.async_reward_client = None
    worker.rollout_config = DiffusionRolloutConfig(name="vllm_omni", n=24, seed_group_size=6)
    requests = []

    async def record_request(self, sampling_params, **kwargs):
        requests.append(sampling_params)
        return SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.zeros(1, 3, 2, 2),
            response_logprobs=None,
            reward_score=0.5,
            num_turns=1,
            extra_fields={},
        )

    writer = AsyncMock()
    monkeypatch.setattr(DiffusionAgentLoopWorker, "_run_agent_loop", record_request)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", AsyncMock())
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", writer)
    for prompt_index in range(2):
        await worker._run_prompt(
            {
                "uid": f"p{prompt_index}",
                "agent_name": "diffusion_single_turn_agent",
                "index": prompt_index,
                "gen_batch_seq": 0,
            },
            {"global_steps": 1},
            {"validate": False, "step": 1},
            prompt_index,
            rollout_base_seed=base_seed,
        )
        written = writer.await_args.kwargs
        monkeypatch.setattr(tq_utils.tq, "kv_batch_get", lambda fields=written["fields"], **kwargs: fields)
        batch = tq_utils.diffusion_tq_batch_to_dataproto(SimpleNamespace(**written))
        assert batch.non_tensor_batch["initial_seed"].tolist() == [row["initial_seed"] for row in requests[-24:]]
    seeds = [row["initial_seed"] for row in requests]
    assert len(set(seeds)) == 8
    assert seeds == np.repeat(seeds[::6], 6).tolist()
    actions = {row["seed"] for row in requests}
    assert len(actions) == 48 and actions.isdisjoint(seeds)
    await worker._run_prompt(
        {"uid": "validation", "agent_name": "diffusion_single_turn_agent"},
        {"seed": 7},
        {"validate": True, "step": 1},
        0,
    )
    assert requests[-1] == {"seed": 7}


@pytest.mark.asyncio
async def test_run_prompt_batches_prompt_group_into_one_put(monkeypatch):
    """All of a prompt's session rows must land in a single batched TQ put."""
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._fatal_reward_error = None
    worker.async_reward_client = None
    worker.rollout_config = SimpleNamespace(n=2, val_kwargs=SimpleNamespace(n=2))

    def make_output(*, with_log_probs: bool):
        return SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.zeros(1, 3, 2, 2),
            response_logprobs=torch.zeros(1, 4) if with_log_probs else None,
            reward_score=0.5,
            num_turns=1,
            extra_fields={"media_kind": "image"},
        )

    captured = {}

    async def fake_run_agent_loop(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        return make_output(with_log_probs=True)

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    async def fake_kv_put(*, key, partition_id, tag):
        del key, partition_id, tag

    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", fake_kv_put)

    await worker._run_prompt(
        prompt={"uid": "sample", "agent_name": "diffusion_single_turn_agent"},
        sampling_params={"global_steps": 3},
        trajectory={"validate": False, "step": 3},
        prompt_index=0,
    )

    assert captured["keys"] == ["sample_0_0", "sample_1_0"]
    assert captured["partition_id"] == "train"
    assert len(captured["tags"]) == 2
    assert all(tag["status"] == "success" for tag in captured["tags"])
    # One batched put call: the real list_of_dict_to_tensordict stacks the rows.
    assert captured["fields"].batch_size == (2,)
    assert "rollout_log_probs" in captured["fields"].keys()
    assert "rm_scores" in captured["fields"].keys()


@pytest.mark.asyncio
async def test_tq_writer_batches_group_sessions_and_partitions_field_sets(monkeypatch):
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    puts = []

    def make_internal(with_reward: bool, step: int):
        internal = SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.zeros(1, 3, 2, 2),
            response_logprobs=None,
            reward_score=0.5 if with_reward else None,
            num_turns=1,
            extra_fields={"global_steps": step, "min_global_steps": step, "max_global_steps": step},
        )
        return internal

    monkeypatch.setattr(diffusion_agent_loop_tq, "list_of_dict_to_tensordict", lambda rows: rows)

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        puts.append({"keys": keys, "fields": fields, "tags": tags, "partition_id": partition_id})

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)

    # Session 1 carries rm_scores, sessions 0/2 do not: rows split by field
    # signature instead of crashing on missing keys.
    await worker._write_trajectories_to_tq(
        [(0, make_internal(False, 8)), (1, make_internal(True, 9)), (2, make_internal(False, 10))],
        uid="sample",
        trajectory={"step": 7},
        validate=False,
        index=3,
        gen_batch_seq=5,
    )

    assert [put["keys"] for put in puts] == [["sample_0_0", "sample_2_0"], ["sample_1_0"]]
    assert "rm_scores" in puts[1]["fields"][0]
    assert all("rm_scores" not in put["fields"][0] for put in puts[:1])
    for put in puts:
        for key, row, tag in zip(put["keys"], put["fields"], put["tags"], strict=True):
            step = 8 + int(key.split("_")[1])
            assert tag["global_steps"] == step
            assert row["extra_fields"]["min_global_steps"] == tag["min_global_steps"] == step
            assert row["extra_fields"]["max_global_steps"] == tag["max_global_steps"] == step
    # The prompt identity rides in the tags so the trainer can restore the
    # v0 prompt-major row order: batch-local position plus the per-run
    # generation-batch number.
    assert all(tag["prompt_index"] == 3 for put in puts for tag in put["tags"])
    assert all(tag["gen_batch_seq"] == 5 for put in puts for tag in put["tags"])


@pytest.mark.asyncio
@pytest.mark.parametrize("versions, threshold, expected_count", [([3, 4], 1, 0), ([3, 4], 2, 1)])
async def test_retried_group_freshness_uses_oldest_completed_sample(monkeypatch, versions, threshold, expected_count):
    """Replay eligibility follows the oldest successful session in a complete group."""
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.async_reward_client = None
    worker.rollout_config = SimpleNamespace(n=2, val_kwargs=SimpleNamespace(n=2))
    tags = {"sample": {"is_prompt": True, "status": "pending", "global_steps": 1}}

    async def put(*, key, partition_id, tag):
        assert partition_id == "train"
        tags.setdefault(key, {}).update(tag)

    async def batch_put(*, keys, tags: list[dict], **kwargs):
        for key, tag in zip(keys, tags, strict=True):
            await put(key=key, partition_id=kwargs["partition_id"], tag=tag)

    async def run_agent_loop(sampling_params, *, session_id, **kwargs):
        version = versions[session_id]
        return SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.zeros(1, 3, 2, 2),
            response_logprobs=None,
            reward_score=None,
            num_turns=1,
            extra_fields={"global_steps": version, "min_global_steps": version, "max_global_steps": version},
        )

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", batch_put)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "kv_list", lambda: {"train": tags})
    # A stale group is evicted by the data actor's poll pass; mirror the queue's clear on the fake.
    monkeypatch.setattr(
        diffusion_agent_loop_tq.tq, "kv_clear", lambda *, partition_id, keys: [tags.pop(k, None) for k in keys]
    )
    monkeypatch.setattr(diffusion_agent_loop_tq, "list_of_dict_to_tensordict", lambda value: value)
    worker._run_agent_loop = run_agent_loop
    await worker._run_prompt(
        prompt={"uid": "sample"},
        sampling_params={"global_steps": 1},
        trajectory={"step": 1, "validate": False},
        prompt_index=0,
    )

    actor = DiffusionStreamingDataloaderAsync.__new__(DiffusionStreamingDataloaderAsync)
    actor.trainer_mode = "colocate_async"
    actor._init_replay_state(
        max_off_policy_threshold=threshold,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=2.0,
    )
    sampleable, _, _ = actor.poll_once(5, "train", 0)
    assert len(sampleable) == expected_count
    if expected_count:
        assert tags["sample"] == {"is_prompt": True, "status": "finished", "global_steps": min(versions) + 1}
    else:
        # The consuming poll evicts a stale group from the queue.
        assert "sample" not in tags


def test_tq_batch_restores_non_tensor_trajectory_metadata(monkeypatch):
    img_shapes = [
        [(1, 32, 32), (1, 64, 64)],
        [(1, 32, 32), (1, 64, 64)],
    ]

    monkeypatch.setattr(
        tq_utils.tq,
        "kv_batch_get",
        lambda **kwargs: {
            "all_latents": torch.zeros(2, 4, 1024, 64),
            "extra_fields": [
                {"img_shapes": img_shapes[0], "media_kind": "video", "audio_sample_rate": 32_000},
                {"img_shapes": img_shapes[1]},
            ],
        },
    )

    data = tq_utils.diffusion_tq_batch_to_dataproto(
        KVBatchMeta(
            keys=["sample_0", "sample_1"],
            tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
            partition_id="train",
        )
    )

    assert data.non_tensor_batch["img_shapes"].tolist() == img_shapes
    assert data.non_tensor_batch["media_kind"].tolist() == ["video", None]
    assert data.non_tensor_batch["audio_sample_rate"].tolist() == [32_000, None]
    assert tu.get(data.to_tensordict(), "img_shapes") == img_shapes


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("failure", [RuntimeError, ArtifactContractError])
async def test_run_prompt_publishes_failure_after_siblings_settle(monkeypatch, named, failure):
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker._fatal_reward_error = None
    worker.rollout_config = SimpleNamespace(n=2, val_kwargs=SimpleNamespace(n=2))
    worker.async_reward_client = SimpleNamespace(requires_drain=named)
    lifecycle = []

    async def fake_kv_put(*, key, partition_id, tag):
        assert key == "sample"
        assert partition_id == "train"
        if tag["status"] == "failure" and named and failure is ArtifactContractError:
            with pytest.raises(ArtifactContractError, match="session failed"):
                worker.raise_if_reward_failed()
        lifecycle.append(tag["status"])

    async def fake_run_agent_loop(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 0:
            raise failure("session failed")
        await asyncio.sleep(0.01)
        lifecycle.append("sibling_settled")

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)

    written = []

    async def fake_write(outputs, **kwargs):
        del kwargs
        lifecycle.append("written")
        written.append(outputs)

    worker._write_trajectories_to_tq = fake_write

    await worker._run_prompt(
        prompt={"uid": "sample", "agent_name": "diffusion_single_turn_agent"},
        sampling_params={},
        trajectory={"validate": False},
        prompt_index=0,
    )

    if named and failure is ArtifactContractError:
        assert lifecycle == ["running", "sibling_settled", "failure"]
        assert not written
        # Refill cannot dispatch more work after a fatal contract failure.
        with pytest.raises(ArtifactContractError, match="session failed"):
            await worker.generate_sequences(TensorDict({}, batch_size=[0]))
        assert not written
    else:
        assert lifecycle == ["running", "sibling_settled", "written", "failure"]
        assert [session_id for session_id, _output in written[0]] == [1]
        worker.raise_if_reward_failed()


def test_actor_class_write_attr_is_already_bound():
    """Ray binds ActorClass._write_trajectories_to_tq to the ActorClass itself.

    Composite used to call ``ActorClass._write_...(self, rows, ...)``, which
    double-binds ``self`` and fails every rollout group (seen as empty sync
    replay-buffer materialization).
    """
    import inspect

    attr = DiffusionAgentLoopWorkerTQ._write_trajectories_to_tq
    assert inspect.ismethod(attr)
    assert attr.__self__ is DiffusionAgentLoopWorkerTQ


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "step", "validate", "expect_identity"),
    [(True, 1, False, True), (False, 1, False, False), (True, 2, False, False), (True, 1, True, False)],
)
async def test_write_diffusion_trajectories_helper_avoids_actorclass_bind(
    monkeypatch, enabled, step, validate, expect_identity
):
    """Exercise the module helper used by composite and read its row metadata back."""
    from verl_omni.tools.step1_training_capture import STEP1_CAPTURE_DIR_ENV, STEP1_ROW_KEY

    if enabled:
        monkeypatch.setenv(STEP1_CAPTURE_DIR_ENV, "/unused-step1-capture")
    else:
        monkeypatch.delenv(STEP1_CAPTURE_DIR_ENV, raising=False)
    captured = {}
    outputs = []
    for session in (1, 0):
        internal = SimpleNamespace(
            prompt_ids=torch.tensor([[1, 2]]),
            response_diffusion_output=torch.zeros(1, 3, 2, 2),
            response_logprobs=None,
            reward_score=10.0 + session,
            num_turns=1,
            extra_fields={"global_steps": step - 1},
        )
        outputs.append((session, internal))

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)

    await write_diffusion_trajectories_to_tq(
        outputs,
        uid="sample",
        trajectory={"validate": validate, "step": step},
        validate=validate,
        global_steps=step,
        index=3,
        gen_batch_seq=1,
    )

    assert captured["keys"] == ["sample_1_0", "sample_0_0"]
    assert captured["partition_id"] == ("val" if validate else "train")
    assert captured["tags"][0]["prompt_index"] == 3
    assert captured["tags"][0]["gen_batch_seq"] == 1
    assert captured["tags"][0]["global_steps"] == step - 1
    meta = KVBatchMeta(keys=captured["keys"], tags=captured["tags"], partition_id=captured["partition_id"])

    def get_rows(*, keys, **kwargs):
        return captured["fields"][[captured["keys"].index(key) for key in keys]]

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", get_rows)
    data = tq_utils.diffusion_tq_batch_to_dataproto(meta)
    torch.testing.assert_close(data.batch["rm_scores"].flatten(), torch.tensor([10.0, 11.0]))
    if expect_identity:
        assert data.non_tensor_batch[STEP1_ROW_KEY].tolist() == ["sample_0_0", "sample_1_0"]
    else:
        assert STEP1_ROW_KEY not in data.non_tensor_batch


def _seed_capturing_tq_worker(monkeypatch, *, val_seed: int = 0):
    """TQ agent loop worker (rollout.n=2) that records the request seed per (uid, session)."""
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.background_tasks = set()
    worker._fatal_reward_error = None
    worker.async_reward_client = None
    worker.rollout_config = SimpleNamespace(
        n=2,
        pipeline={},
        algo={},
        calculate_log_probs=False,
        agent=SimpleNamespace(default_agent_loop="diffusion_single_turn_agent"),
        val_kwargs=SimpleNamespace(n=2, seed=val_seed, pipeline={}, algo={}),
    )

    async def fake_kv_put(*, key, partition_id, tag):
        del key, partition_id, tag

    captured_seeds: dict[tuple[str, int], int | None] = {}

    async def fake_run_agent_loop(self, sampling_params, *, session_id, uid, **kwargs):
        del self, kwargs
        captured_seeds[(uid, session_id)] = sampling_params.get("seed")

    monkeypatch.setattr(diffusion_agent_loop_tq, "_config_to_sampling_dict", lambda cfg: {})
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", fake_kv_put)
    worker._run_agent_loop = MethodType(fake_run_agent_loop, worker)
    return worker, captured_seeds


def _seed_test_chunk(fields: dict[str, list[int]], uids: list[str], **non_tensor) -> TensorDict:
    return TensorDict(
        {
            **{name: torch.tensor(values) for name, values in fields.items()},
            "uid": NonTensorStack(*uids),
            "global_steps": NonTensorData(1),
            **{name: NonTensorData(value) for name, value in non_tensor.items()},
        },
        batch_size=[len(uids)],
    )


def test_per_rollout_seeds_or_entropy_falls_back_to_entropy():
    """Without ``rollout_seed`` every row gets a distinct in-range entropy seed."""
    seeds = per_rollout_seeds_or_entropy({"global_steps": 1}, 4)

    assert len(seeds) == 4
    assert all(isinstance(seed, int) and 0 <= seed < 2**63 for seed in seeds)
    assert len(set(seeds)) == 4


def test_per_rollout_seeds_or_entropy_derives_when_seeded():
    """A set ``rollout_seed`` keeps the derived-seed path (global indices honored)."""
    seeds = per_rollout_seeds_or_entropy({"rollout_seed": 42}, 3, global_indices=[7, 8, 9])

    assert seeds == [derive_rollout_seed(42, idx) for idx in (7, 8, 9)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        # One generation batch split across two workers (#561): chunk-local
        # positions restart at 0, global indices do not.
        [{"index": [0, 1]}, {"index": [2, 3]}],
        # The same batch as the trainer now stamps it: with one generation batch
        # per step the seed index equals ``index``, so seeds match the case above.
        [
            {"index": [0, 1], "rollout_seed_index": [0, 1]},
            {"index": [2, 3], "rollout_seed_index": [2, 3]},
        ],
        # One step spanning two generation batches (gen_batch_size < num_prompts,
        # refills): ``index`` restarts per batch, the step-wide seed index does not.
        [
            {"index": [0, 1], "rollout_seed_index": [0, 1]},
            {"index": [0, 1], "rollout_seed_index": [2, 3]},
        ],
    ],
)
async def test_generate_sequences_seeds_from_global_prompt_index(monkeypatch, chunks):
    """Per-request rollout seeds must follow the prompt's position among the step's prompts.

    Each agent worker only sees a chunk of the batch, and one step can span
    several generation batches; seeding from a position that repeats makes
    prompts reuse the same seed offsets and roll out duplicated noise. Every
    layout must seed prompt ``p``, session ``s`` with
    ``derive_rollout_seed(base, p * n + s)``.
    """
    worker, captured_seeds = _seed_capturing_tq_worker(monkeypatch)

    await worker.generate_sequences(_seed_test_chunk(chunks[0], ["a", "b"], rollout_seed=42))
    await worker.generate_sequences(_seed_test_chunk(chunks[1], ["c", "d"], rollout_seed=42))
    await asyncio.gather(*worker.background_tasks)

    assert captured_seeds == {
        (uid, session): derive_rollout_seed(42, position * 2 + session)
        for position, uid in enumerate("abcd")
        for session in range(2)
    }
    assert len(set(captured_seeds.values())) == 4 * 2  # no duplicated noise across workers


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
async def test_unseeded_training_gets_entropy_seeds_validation_keeps_val_seed(monkeypatch, validate):
    """Unseeded training requests carry explicit per-session entropy seeds.

    Without ``rollout.seed`` the requests must not stay unseeded: vLLM-Omni
    assigns absent seeds via ``random.randint`` in the engine-server process,
    where Ray-forked replicas share RNG state and draw colliding seeds for
    unseeded requests routed to different replicas. Validation keeps
    ``val_kwargs.seed`` even when a base seed is set.
    """
    worker, captured_seeds = _seed_capturing_tq_worker(monkeypatch, val_seed=123)
    non_tensor = {"validate": True, "rollout_seed": 42} if validate else {}
    chunk = _seed_test_chunk({"index": [0, 1], "rollout_seed_index": [2, 3]}, ["a", "b"], **non_tensor)

    await worker.generate_sequences(chunk)
    await asyncio.gather(*worker.background_tasks)

    seeds = list(captured_seeds.values())
    assert set(captured_seeds) == {(uid, session) for uid in "ab" for session in range(2)}
    if validate:
        assert captured_seeds == {
            ("a", 0): 123,
            ("a", 1): 124,
            ("b", 0): 123,
            ("b", 1): 124,
        }
    else:
        assert all(isinstance(seed, int) and 0 <= seed < 2**63 for seed in seeds)
        assert len(set(seeds)) == 4  # per-session entropy: no duplicated noise across replicas


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["train", "validate", "disabled", "precomputed"])
async def test_agent_scoring_and_validate_metadata(mode):
    handle = _FakeRewardLoopWorkerHandle()
    worker = _DummyDiffusionAgentLoopWorker(handle)
    if mode == "disabled":
        worker.async_reward_client = None
    existing = 2.0 if mode == "precomputed" else None
    image = torch.zeros(3, 2, 2, dtype=torch.uint8)
    output = DiffusionAgentLoopOutput(
        prompt_ids=[1, 2], response_diffusion_output=image, reward_score=existing, metrics=AgentLoopMetrics()
    )
    await worker._compute_score(output, torch.tensor([[1, 2]]), image.unsqueeze(0), {}, validate=mode == "validate")
    received = handle.compute_score.received_data
    if mode in {"disabled", "precomputed"}:
        assert received is None and output.reward_score == existing
    else:
        assert received.meta_info == {"validate": mode == "validate"}


@pytest.mark.asyncio
@pytest.mark.parametrize("validate", [False, True])
async def test_agent_scoring_reward_free_tdm_sets_zero(validate):
    handle = _FakeRewardLoopWorkerHandle()
    worker = _DummyDiffusionAgentLoopWorker(handle)
    worker.reward_loop_worker_handles = None
    worker.async_reward_client = None
    worker.config = OmegaConf.create({"algorithm": {"trainer_type": "distillation"}, "reward": {}})
    image = torch.zeros(3, 2, 2, dtype=torch.uint8)
    output = DiffusionAgentLoopOutput(
        prompt_ids=[1, 2], response_diffusion_output=image, reward_score=None, metrics=AgentLoopMetrics()
    )
    await worker._compute_score(output, torch.tensor([[1, 2]]), image.unsqueeze(0), {}, validate=validate)
    assert output.reward_score == 0.0
    assert output.extra_fields["reward_extra_info"] == {}
    assert handle.compute_score.received_data is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("validate", "expected"), [(False, 0.0), (True, None)])
async def test_agent_scoring_tdm_colocated_rm_validation_not_synthesized(validate, expected):
    handle = _FakeRewardLoopWorkerHandle()
    worker = _DummyDiffusionAgentLoopWorker(handle)
    worker.reward_loop_worker_handles = None
    worker.async_reward_client = None
    worker.config = OmegaConf.create(
        {
            "algorithm": {"trainer_type": "distillation"},
            "reward": {"reward_model": {"enable": True}},
        }
    )
    image = torch.zeros(3, 2, 2, dtype=torch.uint8)
    output = DiffusionAgentLoopOutput(
        prompt_ids=[1, 2], response_diffusion_output=image, reward_score=None, metrics=AgentLoopMetrics()
    )
    await worker._compute_score(output, torch.tensor([[1, 2]]), image.unsqueeze(0), {}, validate=validate)
    assert output.reward_score == expected
    assert handle.compute_score.received_data is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("validate", "expected"), [(False, 0.0), (True, 1.0)])
async def test_agent_scoring_tdm_multi_scorer_only_scores_validation(validate, expected):
    handle = _FakeRewardLoopWorkerHandle()
    worker = _DummyDiffusionAgentLoopWorker(handle)
    worker.config = OmegaConf.create(
        {
            "algorithm": {"trainer_type": "distillation"},
            "reward": {"reward_functions": {"jpeg": {"path": "jpeg.py", "name": "jpeg"}}},
        }
    )
    image = torch.zeros(3, 2, 2, dtype=torch.uint8)
    output = DiffusionAgentLoopOutput(
        prompt_ids=[1, 2], response_diffusion_output=image, reward_score=None, metrics=AgentLoopMetrics()
    )
    await worker._compute_score(output, torch.tensor([[1, 2]]), image.unsqueeze(0), {}, validate=validate)
    assert output.reward_score == expected
    if validate:
        assert handle.compute_score.received_data.meta_info == {"validate": True}
    else:
        assert handle.compute_score.received_data is None


def test_composite_constructor_retains_combined_reward_handle(monkeypatch):
    from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"max_prompt_embed_length": 2, "agent": {"agent_loop_config_path": None}},
                "model": {"tokenizer": None, "processor": None, "hf_config": {}},
            },
            "data": {},
            "reward": {"reward_functions": {"ar": {"weight": 0}}},
        }
    )
    monkeypatch.setattr("verl_omni.agent_loop.diffusion_agent_loop.omega_conf_to_dataclass", lambda value: value)
    monkeypatch.setattr("verl_omni.agent_loop.diffusion_agent_loop.get_dataset_class", lambda _: None)
    handle = _FakeRewardLoopWorkerHandle()
    worker = CompositeAgentLoopWorker(config, None, reward_loop_worker_handles=[handle])
    assert worker.reward_loop_worker_handles == [handle] and worker.async_reward_client is not None


@pytest.mark.asyncio
async def test_tq_close_cancels_prompts_and_drains_accepted_reward(monkeypatch):
    entered, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
    generating = asyncio.Event()
    generated = []
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.config = SimpleNamespace(data={})
    worker.rollout_config = SimpleNamespace(n=1)
    worker.server_manager = worker.processor = worker.dataset_cls = worker.hf_model_type = worker.tokenizer = None
    worker.model_config = SimpleNamespace(extra_tokenizer_map={}, architecture=None, algorithm=None)

    async def generate(params, uid, **kwargs):
        generated.append(uid)
        if uid == "slow":
            generating.set()
            await asyncio.Future()
        return uid

    async def reward(data):
        await generating.wait()
        entered.set()
        await release.wait()
        finished.set()
        return {"reward_score": 1.0}

    async def postprocess(output, **kwargs):
        return await worker.async_reward_client.compute_score(
            DataProto.from_dict(tensors={"responses": torch.zeros(1, 1)}, non_tensors={"uid": [output]})
        )

    worker.async_reward_client = create_async_reward_client(
        {"quality": (_batch_reward_handle(reward),)}, StreamingRewardConfig(max_inflight=2)
    )
    monkeypatch.setattr(
        "verl_omni.agent_loop.diffusion_agent_loop.hydra.utils.instantiate",
        lambda **kwargs: SimpleNamespace(run=generate),
    )
    monkeypatch.setattr(worker, "_agent_loop_postprocess", postprocess)
    put, write = AsyncMock(), AsyncMock()
    monkeypatch.setattr(worker, "_write_trajectories_to_tq", write)
    monkeypatch.setattr("transfer_queue.async_kv_put", put)
    uids = ("fast", "slow", "queued")
    tasks = [
        asyncio.create_task(
            worker._run_prompt({"uid": uid, "agent_name": "diffusion_single_turn_agent"}, {}, {"validate": False}, i)
        )
        for i, uid in enumerate(uids)
    ]
    worker.background_tasks = set(tasks)
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert generated == ["fast", "slow"]
            close = asyncio.create_task(worker.close_reward_streaming())
            await asyncio.sleep(0)
            assert not close.done()
            release.set()
            await close
        assert finished.is_set() and all(task.cancelled() for task in tasks)
        assert [call.kwargs for call in put.await_args_list] == [
            {"key": uid, "partition_id": "train", "tag": {"status": "running"}} for uid in uids
        ]
        write.assert_not_awaited()
    finally:
        release.set()
        await worker.close_reward_streaming()
