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
"""CPU tests for composite TransferQueue AR row writes."""

from types import SimpleNamespace

import pytest
import torch
from verl.utils.tensordict_utils import list_of_dict_to_tensordict

from verl_omni.agent_loop import composite_agent_loop_tq


@pytest.mark.asyncio
async def test_write_ar_rows_rm_scores_stack_to_batch_by_one(monkeypatch):
    """Per-row AR ``rm_scores`` must be shape ``[1]`` so TQ stacking yields ``[B, 1]``.

    A nested ``[[score]]`` stacks to ``[B, 1, 1]`` and breaks Flow-GRPO's 2-D assert
    during ``_compute_ar_advantage``.
    """
    worker_cls = composite_agent_loop_tq.CompositeAgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    captured = {}

    async def fake_kv_batch_put(*, keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(composite_agent_loop_tq.tq, "async_kv_batch_put", fake_kv_batch_put)

    results = []
    for trace_idx, score in enumerate((1.25, 0.5)):
        ar_output = SimpleNamespace(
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
        results.append((trace_idx, ar_output, ()))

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

    # Guard the writer convention independently of the TQ put path used above.
    stacked = list_of_dict_to_tensordict(
        [
            {"rm_scores": torch.tensor([float(score)], dtype=torch.float32)}
            for score in (1.25, 0.5)
        ]
    )
    assert stacked["rm_scores"].shape == (2, 1)
