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
"""Exercise the client trace with real TQ message frames and overlapping async reads."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict
from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType

from verl_omni.tools.tq_trace import install_tq_trace


@pytest.mark.asyncio
async def test_concurrent_projection_and_failure_trace(tq_trace_dir, monkeypatch):
    storage = torch.arange(100)
    view = storage[4:6]
    fields = TensorDict(
        {
            "latents": view,
            "alias": view,
            "broadcast": NonTensorData({"clip": view}, batch_size=[2]),
            "inputs": NonTensorStack({"audio": np.zeros(8, np.float32)}, {"audio": b"source"}),
        },
        batch_size=[2],
    )
    frames_for_key = {}

    async def async_kv_batch_get(keys, partition_id, select_fields=None):
        await asyncio.sleep(0)
        msg = ZMQMessage.create(ZMQRequestType.GET_DATA_RESPONSE, keys[0], {"data": [1, 2]})
        frames = msg.serialize()
        frames_for_key[keys[0]] = sum(memoryview(f).nbytes for f in frames)
        await asyncio.sleep(0)
        ZMQMessage.deserialize(frames)
        if keys[0] == "missing":
            raise ValueError("missing row")
        return fields

    monkeypatch.setattr(tq, "async_kv_batch_get", async_kv_batch_get)
    install_tq_trace()
    installed = tq.async_kv_batch_get
    install_tq_trace()
    assert tq.async_kv_batch_get is installed
    result, error = await asyncio.gather(
        tq.async_kv_batch_get(["group_0_0", "group_1_0"], "train", list(fields.keys())),
        tq.async_kv_batch_get(["missing"], "train"),
        return_exceptions=True,
    )
    assert result is fields
    assert isinstance(error, ValueError)
    (path,) = tq_trace_dir.glob("*.jsonl")
    events = {e["keys"][0]: e for e in map(json.loads, path.read_text().splitlines())}
    success = events["group_0_0"]
    assert success["keys"] == ["group_0_0", "group_1_0"]
    assert success["select_fields"] == list(fields.keys())
    assert success["unique_tensor_storage_bytes"] == {"cpu": 800}
    assert success["fields"]["alias"]["tensor_bytes"] == 16
    assert success["fields"]["broadcast"]["tensor_bytes"] == 32
    assert success["fields"]["latents"]["tensor_bytes"] == 16
    assert success["fields"]["inputs"] == {"tensor_bytes": 0, "array_bytes": 32, "buffer_bytes": 6}
    assert events["missing"]["error_type"] == "ValueError"
    assert "fields" not in events["missing"]
    for key, event in events.items():
        assert event["partition"] == "train"
        assert event["elapsed_ns"] > 0
        sent, received = event["messages"]
        assert sent["request_id"] == received["request_id"]
        assert received["peer"] == key
        assert sent["frame_bytes"] == received["frame_bytes"] == frames_for_key[key]


def test_diffusion_consumer_times_real_driver_and_padded_worker_reads(tq_trace_dir, monkeypatch):
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
    from verl_omni.workers import engine_workers
    from verl_omni.workers.config.diffusion.model import DiffusionTrajectoryFieldsConfig

    row = TensorDict(
        {
            "prompts": torch.ones(1, 2),
            "rm_scores": torch.ones(1, 1),
            "all_timesteps": torch.ones(1, 2),
            "uid": NonTensorStack("g"),
            "latent": torch.tensor([[7, 8]]),
        },
        batch_size=[1],
    )

    def kv_batch_get(keys, partition_id, select_fields=None):
        return row.select(*select_fields, strict=False)

    monkeypatch.setattr(tq, "kv_batch_get", kv_batch_get)
    install_tq_trace()
    trainer = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0), worker_side_trajectory=True)
    meta = tq.KVBatchMeta(keys=["g_0_0"], tags=[{}], partition_id="train")
    batch = PolicyGradientDiffusionTrainerV1._read_training_batch(trainer, meta)
    result = engine_workers.materialize_diffusion_trajectory(
        batch.select_idxs([0, 0]).to_tensordict(), DiffusionTrajectoryFieldsConfig(required=["latent"])
    )
    assert result["latent"].tolist() == [[7, 8], [7, 8]]
    (path,) = tq_trace_dir.glob("*.jsonl")
    events = list(map(json.loads, path.read_text().splitlines()))
    driver_get, driver, worker_get, worker = events
    for fetch, consumer in ((driver_get, driver), (worker_get, worker)):
        assert fetch["consumer_id"] == consumer["id"]
        assert consumer["queue_ns"] == fetch["elapsed_ns"]
        assert consumer["elapsed_ns"] >= consumer["queue_ns"] + consumer["trace_finalize_ns"]
    assert driver["input_keys"] == worker_get["keys"] == ["g_0_0"]
    assert worker["input_keys"] == ["g_0_0", "g_0_0"]


def test_capture_disabled(monkeypatch):
    monkeypatch.delenv("VERL_OMNI_TQ_TRACE_DIR", raising=False)
    original = tq.kv_batch_get
    install_tq_trace()
    assert tq.kv_batch_get is original
