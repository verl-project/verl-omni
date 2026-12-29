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
"""Single-host SimpleStorage integration control. Run separately from CPU unit tests."""

import json

import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import NonTensorStack, TensorDict
from verl.utils.transferqueue_utils import _meta_to_realdata

from verl_omni.tools.tq_trace import install_tq_trace


@ray.remote
def _read_rows(keys):
    from verl_omni.workers import engine_workers
    from verl_omni.workers.config.diffusion.model import DIFFUSION_TQ_KEYS, DiffusionTrajectoryFieldsConfig

    tq.init()
    full = tq.kv_batch_get(keys=keys, partition_id="train")
    padded = TensorDict({DIFFUSION_TQ_KEYS: NonTensorStack(*keys, keys[0])}, batch_size=[3])
    projected = engine_workers.materialize_diffusion_trajectory(
        padded, DiffusionTrajectoryFieldsConfig(required=["latent"])
    )
    first, second = full["latent"].unbind()
    for got, expected in zip(projected["latent"].unbind(), (first, second, first), strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert projected["latent"][:, 0].tolist() == [2048, 0, 2048]
    selected = tq.get_client().kv_retrieve_meta(keys=keys, partition_id="train", create=False)
    inputs = _meta_to_realdata(selected.select_fields(["multi_modal_inputs"]))
    assert inputs.get("multi_modal_inputs").tolist()[0]["audio"].tolist() == [3, 4]
    return list(projected.keys())


def test_trace_real_queue(tq_trace_dir):
    worker_env = {
        "env_vars": {"VERL_OMNI_TQ_TRACE_DIR": str(tq_trace_dir)},
    }
    ray.init(
        address="local",
        num_cpus=3,
        num_gpus=0,
        include_dashboard=False,
        object_store_memory=128 * 2**20,
        runtime_env=worker_env,
    )

    @ray.remote
    def worker_loaded_project():
        import sys

        return "verl_omni" in sys.modules

    try:
        assert not ray.get(worker_loaded_project.remote())
        install_tq_trace()
        tq.init(
            OmegaConf.create(
                {
                    "backend": {
                        "storage_backend": "SimpleStorage",
                        "SimpleStorage": {"num_data_storage_units": 1, "total_storage_size": 16},
                    }
                }
            )
        )
        keys = ["group_0_0", "group_1_0"]
        data = TensorDict(
            {
                "latent": torch.arange(4096).reshape(2, 2048),
                "responses": torch.zeros(2, 8, 3, 64, 64, dtype=torch.uint8),
                "multi_modal_inputs": NonTensorStack({"audio": torch.tensor([1, 2])}, {"audio": torch.tensor([3, 4])}),
            },
            batch_size=[2],
        )
        tags = [{"prompt_index": 0, "rollout_retries": 1}, {"prompt_index": 0, "rollout_retries": 0}]
        tq.kv_put("failed-group", "train", tag={"status": "running"})
        tq.kv_put("failed-group", "train", tag={"status": "failure"})
        tq.kv_batch_put(keys, "train", data, tags)
        fields = ray.get(_read_rows.remote(keys[::-1]))
        assert fields == ["latent"]
        tq.kv_clear(keys, "train")
    finally:
        try:
            tq.close()
        finally:
            ray.shutdown()

    paths = list(tq_trace_dir.glob("*.jsonl"))
    assert len(paths) == 2
    events = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    records = [event for event in events if "api" in event]
    statuses = [r["row_tags"] for r in records if r["keys"] == ["failed-group"]]
    assert statuses == [[{"status": "running"}], [{"status": "failure"}]]
    assert len(records) == 7
    (put,) = (e for e in records if e["api"] == "kv_batch_put")
    assert put["row_tags"] == tags
    assert put["keys"] == keys
    full, projected = sorted(
        (e for e in records if e["api"] == "kv_batch_get"), key=lambda e: len(e["fields"]), reverse=True
    )
    (native,) = (e for e in records if e["api"] == "async_get_data")
    for record in (full, projected, native):
        assert record["storage_indexes"] == put["storage_indexes"][::-1]
        assert record["storage_partitions"] == ["train", "train"]
    assert native["select_fields"] == ["multi_modal_inputs"]
    assert set(native["fields"]) == {"multi_modal_inputs"}
    assert native["fields"]["multi_modal_inputs"]["tensor_bytes"] == 32
    assert projected["keys"] == full["keys"] == keys[::-1]
    assert projected["select_fields"] == ["latent"]
    (worker,) = (event for event in events if event.get("consumer") == "worker.trajectory")
    assert worker["input_keys"] == [keys[1], keys[0], keys[1]]
    assert projected["consumer_id"] == worker["id"]
    assert worker["queue_ns"] == projected["elapsed_ns"]
    assert full["select_fields"] is None
    sizes = [
        sum(m["frame_bytes"] for m in event["messages"] if m["type"] == "GET_DATA_RESPONSE")
        for event in (full, projected)
    ]
    assert sizes[0] > sizes[1] >= data["latent"].nbytes
    print(f"SimpleStorage GET_DATA_RESPONSE bytes: full={sizes[0]} projected={sizes[1]}")
