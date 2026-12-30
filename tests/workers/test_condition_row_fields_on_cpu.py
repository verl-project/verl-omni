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

"""CPU contracts for the condition-row fields declared on DiffusionModelConfig."""

import pytest
import torch
from tensordict import TensorDict
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

from verl_omni.agent_loop import diffusion_agent_loop_tq
from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker, _InternalDiffusionAgentLoopOutput
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig
from verl_omni.workers.engine.fsdp.diffusers_impl import NFTDiffusersFSDPEngine

_REFERENCE_MODALITY_FIELDS = ["condition_video_rows", "condition_audio_rows", "condition_image_rows"]


def _model_config(tmp_path, **overrides) -> DiffusionModelConfig:
    """Build a real model config; the empty model dir keeps ``__post_init__`` off checkpoint loading."""
    fields = dict(
        path=str(tmp_path),
        architecture="StableDiffusion3Pipeline",
        algorithm="diffusion_nft",
        attn_backend="native",
        load_tokenizer=False,
        transformer_config={},
    )
    return DiffusionModelConfig(**(fields | overrides))


def test_condition_row_fields_default_to_the_reference_modalities(tmp_path):
    assert _model_config(tmp_path).condition_row_fields == _REFERENCE_MODALITY_FIELDS


@pytest.mark.parametrize(
    "fields",
    [
        ["condition_image"],
        ["condition_rows_rows"],
        ["condition_video_rows", "condition_video_rows"],
        [""],
        ["_rows"],
        [" _rows"],
        [17],
        None,
    ],
    ids=[
        "missing_suffix",
        "repeated_suffix",
        "duplicate",
        "empty",
        "bare_suffix",
        "whitespace_prefix",
        "not_a_name",
        "not_a_list",
    ],
)
def test_condition_row_fields_reject_malformed_or_duplicate_names(tmp_path, fields):
    with pytest.raises(ValueError, match="Invalid condition_row_fields"):
        _model_config(tmp_path, condition_row_fields=fields)


def test_engine_validates_only_declared_condition_row_fields(tmp_path):
    rows = torch.randn(2, 6, 3)
    mask = torch.tensor([[True, True, False, False, False, False], [True] * 4 + [False] * 2])
    micro_batch = TensorDict(
        {
            "condition_depth_rows": rows,
            "condition_depth_rows_mask": mask,
            "condition_depth_row_count": torch.tensor([[2], [3]]),
        },
        batch_size=2,
    )
    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine.model_config = _model_config(tmp_path)

    engine._unpad_condition_rows(micro_batch)
    assert micro_batch["condition_depth_rows"] is rows

    engine.model_config = _model_config(tmp_path, condition_row_fields=["condition_depth_rows"])
    with pytest.raises(ValueError, match=r"valid rows \[2, 4\] do not match condition_depth_row_count \[2, 3\]"):
        engine._unpad_condition_rows(micro_batch)


def test_agent_loop_pads_only_declared_condition_row_fields(tmp_path):
    worker = object.__new__(DiffusionAgentLoopWorker)
    worker.model_config = _model_config(tmp_path, condition_row_fields=["condition_depth_rows"])
    worker.max_prompt_embed_length = 16
    outputs = [
        _InternalDiffusionAgentLoopOutput(
            prompt_ids=torch.zeros(1, 2, dtype=torch.long),
            response_diffusion_output=torch.zeros(1, 3, 4, 4),
            metrics=AgentLoopMetrics(),
            extra_fields={
                "condition_depth_rows": torch.ones(1, rows, 3),
                "condition_depth_row_count": torch.tensor([[rows]]),
                "condition_extra_rows": torch.full((1, 2, 3), 7.0),
            },
        )
        for rows in (2, 5)
    ]

    batch = worker._postprocess(outputs)

    expected_mask = torch.zeros(2, 16, dtype=torch.bool)
    expected_mask[0, :2] = True
    expected_mask[1, :5] = True
    assert batch.batch["condition_depth_rows"].shape == (2, 16, 3)
    torch.testing.assert_close(batch.batch["condition_depth_rows_mask"], expected_mask)
    assert batch.batch["condition_depth_rows"][1, 5:].count_nonzero().item() == 0
    assert batch.batch["condition_depth_row_count"].flatten().tolist() == [2, 5]
    assert batch.batch["condition_extra_rows"].shape == (2, 2, 3)
    assert "condition_extra_rows_mask" not in batch.batch


@pytest.mark.parametrize(
    "field",
    [
        "condition_row_fields",
        "max_prompt_embed_length",
        "output",
        "outputs",
        "sampling_params",
        "session_id",
        "trajectory",
        "validate",
    ],
)
def test_extract_prompt_rejects_reserved_agent_loop_fields(field):
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class
    batch = TensorDict({"uid": torch.tensor([1]), field: torch.tensor([2])}, batch_size=[1])
    with pytest.raises(ValueError, match=rf"Prompt field '{field}' is reserved by the diffusion agent-loop path"):
        worker_cls._extract_prompt(batch, 0)


def _tq_worker(tmp_path, fields: list[str]):
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.model_config = _model_config(tmp_path, condition_row_fields=fields)
    worker.max_prompt_embed_length = 16
    return worker


def _tq_output(rows: int, declared: int | None = None) -> _InternalDiffusionAgentLoopOutput:
    return _InternalDiffusionAgentLoopOutput(
        prompt_ids=torch.zeros(1, 2, dtype=torch.long),
        response_diffusion_output=torch.zeros(1, 3, 4, 4),
        metrics=AgentLoopMetrics(),
        extra_fields={
            "condition_depth_rows": torch.ones(1, rows, 3),
            "condition_depth_row_count": torch.tensor([[rows if declared is None else declared]]),
        },
    )


@pytest.mark.asyncio
async def test_tq_writer_pads_declared_condition_row_fields(tmp_path, monkeypatch):
    worker = _tq_worker(tmp_path, ["condition_depth_rows"])
    captured = {}

    async def fake_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(diffusion_agent_loop_tq, "list_of_dict_to_tensordict", lambda rows: rows)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_put)

    await worker._write_trajectories_to_tq(
        [(0, _tq_output(2)), (1, _tq_output(5))],
        uid="sample",
        trajectory={"step": 1},
        validate=False,
    )

    rows = captured["fields"]
    assert [row["condition_depth_rows"].shape for row in rows] == [(16, 3), (16, 3)]
    expected = torch.zeros(2, 16, dtype=torch.bool)
    expected[0, :2] = True
    expected[1, :5] = True
    torch.testing.assert_close(torch.stack([row["condition_depth_rows_mask"] for row in rows]), expected)
    assert rows[1]["condition_depth_rows"][5:].count_nonzero().item() == 0
    assert [row["condition_depth_row_count"].flatten().tolist() for row in rows] == [[2], [5]]


@pytest.mark.asyncio
async def test_tq_writer_rejects_condition_row_count_mismatch(tmp_path, monkeypatch):
    worker = _tq_worker(tmp_path, ["condition_depth_rows"])
    called = []

    async def fake_put(**kwargs):
        called.append(kwargs)

    monkeypatch.setattr(diffusion_agent_loop_tq, "list_of_dict_to_tensordict", lambda rows: rows)
    monkeypatch.setattr(diffusion_agent_loop_tq.tq, "async_kv_batch_put", fake_put)

    with pytest.raises(ValueError, match="row count 1 does not match tensor rows 2"):
        await worker._write_trajectories_to_tq(
            [(0, _tq_output(2, declared=1))],
            uid="sample",
            trajectory={"step": 1},
            validate=False,
        )
    assert not called
