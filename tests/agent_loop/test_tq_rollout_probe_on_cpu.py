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

import hashlib
import importlib.util
import json
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from verl_omni.agent_loop import diffusion_agent_loop_tq
from verl_omni.tools import tq_rollout_probe

EXPECTED_ROWS = [[3, 5, 0, 0], [3, 5, 1, 0]]

_COMPARATOR = Path(__file__).resolve().parents[2] / "tools/consistency_checking/compare_tq_rollout.py"


@pytest.fixture(scope="module")
def compare_captures():
    spec = importlib.util.spec_from_file_location("compare_tq_rollout", _COMPARATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare_captures


def _output(value: float) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_ids=torch.tensor([[1, 2]]),
        response_diffusion_output=torch.zeros(1, 3, 2, 2),
        response_logprobs=torch.tensor([[value]], dtype=torch.float32),
        reward_score=None,
        num_turns=1,
        extra_fields={
            "all_latents": torch.tensor([[[value, 0.5]]], dtype=torch.bfloat16),
            "all_timesteps": torch.tensor([[10, 9]], dtype=torch.int64),
        },
    )


async def _write(worker):
    await worker._write_trajectories_to_tq(
        [(0, _output(0.0)), (1, _output(-0.0))],
        uid="fresh_run_uid",
        trajectory={"step": 8},
        validate=False,
        index=5,
        gen_batch_seq=3,
    )


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(tq_rollout_probe, "_PUT_SEQUENCE", count())
    cls = diffusion_agent_loop_tq.DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    return object.__new__(cls)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_writer_observes_stacked_payload_after_put_returns(worker, tmp_path, monkeypatch, enabled):
    submitted_fields = []
    monkeypatch.delenv(tq_rollout_probe.CAPTURE_DIR_ENV, raising=False)
    if enabled:
        monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path))

    async def put(*, keys, fields, tags, partition_id):
        assert not list(tmp_path.iterdir())
        assert keys == ["fresh_run_uid_0_0", "fresh_run_uid_1_0"]
        assert partition_id == "train"
        assert len(tags) == 2
        assert fields.batch_size == (2,)
        assert fields["all_latents"].dtype == torch.bfloat16
        submitted_fields.append(fields)
        # Like a normal put return, this stub supplies no controller ACK.

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    await _write(worker)
    paths = list(tmp_path.glob("*.jsonl"))
    assert len(submitted_fields) == 1
    assert len(paths) == int(enabled)
    if enabled:
        rows = json.loads(paths[0].read_text())["rows"]
        assert [row["row"] for row in rows] == EXPECTED_ROWS
        assert rows[0]["tensors"]["rollout_log_probs"]["sha256"] != rows[1]["tensors"]["rollout_log_probs"]["sha256"]
        latents = submitted_fields[0]["all_latents"][1]
        expected_digest = hashlib.sha256(latents.reshape(-1).view(torch.uint8).numpy()).hexdigest()
        assert rows[1]["tensors"]["all_latents"] == {
            "dtype": "torch.bfloat16",
            "shape": list(latents.shape),
            "sha256": expected_digest,
            "finite": True,
        }


@pytest.mark.asyncio
async def test_writer_failed_put_does_not_publish_receipt(worker, tmp_path, monkeypatch):
    monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path))

    async def put(**kwargs):
        raise RuntimeError("write rejected")

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    with pytest.raises(RuntimeError, match="write rejected"):
        await _write(worker)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("change", "values_equal", "order_equal"),
    [("none", True, True), ("order", True, False), ("value", False, True), ("nonfinite", False, True)],
)
def test_value_and_order_are_independent(tmp_path, compare_captures, change, values_equal, order_equal):
    def row(identity):
        return {
            "row": identity,
            "step": 8,
            "tensors": {
                name: {"dtype": "torch.float32", "shape": [2], "sha256": "a" * 64, "finite": True}
                for name in tq_rollout_probe.TENSOR_FIELDS
            },
        }

    def save(name, rows):
        path = tmp_path / name
        # Receipt lines can be reversed. put_index preserves submission order.
        puts = [
            {"schema_version": 1, "run_id": name, "put_index": index, "rows": [entry]}
            for index, entry in enumerate(rows)
        ]
        path.write_text("".join(json.dumps(put) + "\n" for put in reversed(puts)))
        return path

    a = save("a", [row(identity) for identity in EXPECTED_ROWS])
    rows = [row(identity) for identity in EXPECTED_ROWS]
    if change == "order":
        rows.reverse()
    if change == "value":
        rows[1]["tensors"]["rollout_log_probs"]["sha256"] = "b" * 64
    if change == "nonfinite":
        rows[1]["tensors"]["rollout_log_probs"].update(sha256="b" * 64, finite=False)
    b = save("b", rows)
    result = compare_captures(a, b, EXPECTED_ROWS)
    assert result["tensor_values_equal"] is values_equal
    assert result["raw_row_order_equal"] is order_equal
    assert result["nonfinite_rows"]["b"] == ([tuple(EXPECTED_ROWS[1])] if change == "nonfinite" else [])
    if change == "none":
        with pytest.raises(ValueError, match="two distinct run IDs"):
            compare_captures(a, a, EXPECTED_ROWS)


def test_missing_tensor_fields_cannot_pass(tmp_path, compare_captures):
    for name in ("a", "b"):
        rows = [{"row": row, "step": 8, "tensors": {}} for row in EXPECTED_ROWS]
        (tmp_path / name).write_text(json.dumps({"schema_version": 1, "run_id": name, "put_index": 0, "rows": rows}))
    with pytest.raises(ValueError, match="required tensor field"):
        compare_captures(tmp_path / "a", tmp_path / "b", EXPECTED_ROWS)


@pytest.mark.asyncio
async def test_receipt_io_failure_preserves_put_result(worker, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path / "missing"))
    accepted = []

    async def put(**kwargs):
        accepted.extend(kwargs["keys"])

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    await _write(worker)
    assert accepted == ["fresh_run_uid_0_0", "fresh_run_uid_1_0"]
    assert "Failed to record rollout put receipt" in caplog.text


@pytest.mark.asyncio
async def test_writer_records_nonfinite_bytes_without_changing_tq(worker, tmp_path, monkeypatch):
    monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path))

    async def put(*, fields, **kwargs):
        assert torch.isneginf(fields["rollout_log_probs"]).all()

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    await worker._write_trajectories_to_tq(
        [(0, _output(float("-inf")))],
        uid="sample",
        trajectory={"step": 8},
        validate=False,
        index=5,
        gen_batch_seq=3,
    )
    receipt = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert receipt["rows"][0]["tensors"]["rollout_log_probs"]["finite"] is False


@pytest.mark.asyncio
async def test_snapshot_failure_preserves_put_result(worker, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path))
    accepted = []

    async def put(**kwargs):
        accepted.extend(kwargs["keys"])

    def fail(*args):
        raise TypeError("invalid receipt")

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    monkeypatch.setattr(tq_rollout_probe, "snapshot_rollout_put", fail)
    await _write(worker)
    assert accepted == ["fresh_run_uid_0_0", "fresh_run_uid_1_0"]
    assert "invalid receipt" in caplog.text
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_indexed_writer_keeps_receipts_on_the_replay_schema(worker, tmp_path, monkeypatch):
    monkeypatch.setenv(tq_rollout_probe.CAPTURE_DIR_ENV, str(tmp_path))
    output = _output(0.25)
    timeline = torch.arange(12, dtype=torch.bfloat16).reshape(1, 3, 4)
    output.extra_fields.update(
        all_latents=timeline[:, :2],
        all_next_latents=timeline[:, 1:],
        trajectory_step_ids=torch.tensor([[4, 5]]),
        condition_image_latents=torch.ones(1, 1, 4),
    )
    output.response_logprobs = torch.zeros(1, 2)
    written = []

    async def put(**kwargs):
        written.append(kwargs["fields"])

    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", put)
    await worker._write_trajectories_to_tq(
        [(0, output)], uid="indexed", trajectory={"step": 8}, validate=False, index=5, gen_batch_seq=3
    )
    assert len(written) == 1
    fields = written[0]
    assert "all_latents" not in fields and "all_next_latents" not in fields
    torch.testing.assert_close(fields["trajectory_endpoints"], timeline, rtol=0, atol=0)
    torch.testing.assert_close(fields["condition_image_latents"], output.extra_fields["condition_image_latents"])
    assert fields["trajectory_endpoint_indices"].tolist() == [[[0, 1], [1, 2]]]
    receipt = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    digest = hashlib.sha256(timeline[0, :2].reshape(-1).view(torch.uint8).numpy()).hexdigest()
    assert receipt["rows"][0]["tensors"]["all_latents"]["sha256"] == digest
