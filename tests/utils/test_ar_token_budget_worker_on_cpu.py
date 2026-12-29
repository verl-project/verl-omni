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

"""CPU coverage of the AR replay admission and pack witnesses."""

import importlib
from pathlib import Path

import pytest
import torch

with pytest.MonkeyPatch.context() as path:
    path.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    worker = importlib.import_module("ar_token_budget_worker")

_training_data = worker._training_data
_validate_batch = worker._validate_batch
_validate_request = worker._validate_request
_verify_packs = worker._verify_packs
WorkloadIdentity = worker.WorkloadIdentity


@pytest.fixture
def captured_batch() -> dict[str, torch.Tensor]:
    """Use unequal prompt/response lengths and omit one attended label from the action mask."""
    prompts = torch.tensor([[1, 2, 3], [0, 2, 3], [1, 4, 5]])
    responses = torch.tensor([[6, 7, 8], [6, 7, 0], [2, 3, 0]])
    ids = torch.cat((prompts, responses), dim=1)
    attention = ids != 0
    return {
        "prompts": prompts,
        "responses": responses,
        "input_ids": ids,
        "attention_mask": attention,
        "position_ids": (attention.long().cumsum(dim=1) - 1).clamp_min(0),
        "response_mask": torch.tensor([[1, 0, 1], [1, 1, 0], [1, 1, 0]], dtype=torch.bool),
        "old_log_probs": torch.full((3, 3), -2.5),
        "advantages": torch.tensor([[1.0, 0, -0.5], [0.5, 1.0, 0], [-0.5, 1.0, 0]]),
    }


def _pack(payload: dict[str, torch.Tensor], rows: list[int]) -> dict[str, torch.Tensor]:
    pack = {key: value[rows] for key, value in payload.items()}
    for key in ("input_ids", "position_ids"):
        pack[key] = torch.nested.nested_tensor(
            [payload[key][row][payload["attention_mask"][row]] for row in rows], layout=torch.jagged
        )
    pack["replay_row_id"] = torch.tensor(rows)
    pack["loss_mask"] = pack["response_mask"].clone()
    return pack


def test_verified_packs_preserve_rows_masks_and_labels(captured_batch: dict[str, torch.Tensor]) -> None:
    assert _validate_batch(captured_batch, 3, 16) is captured_batch
    assert _verify_packs([_pack(captured_batch, [2, 1]), _pack(captured_batch, [0])], captured_batch, 9) == [9, 6]
    assert captured_batch["response_mask"].sum().item() == 6
    assert captured_batch["attention_mask"].sum().item() == 15


def test_rejects_over_budget_and_missing_or_duplicate_rows(captured_batch: dict[str, torch.Tensor]) -> None:
    with pytest.raises(ValueError, match="outside budget"):
        _verify_packs([_pack(captured_batch, [0, 2]), _pack(captured_batch, [1])], captured_batch, 10)
    with pytest.raises(ValueError, match="exactly once"):
        _verify_packs([_pack(captured_batch, [0]), _pack(captured_batch, [0, 1])], captured_batch, 20)


@pytest.mark.parametrize(
    "key", ["loss_mask", "response_mask", "position_ids", "input_ids", "old_log_probs", "advantages"]
)
def test_pack_cannot_modify_replay_values(captured_batch: dict[str, torch.Tensor], key: str) -> None:
    pack = _pack(captured_batch, [0])
    tensor = pack[key].values() if pack[key].is_nested else pack[key]
    tensor.flatten()[0] = 0 if tensor.flatten()[0] != 0 else 1
    with pytest.raises(ValueError, match="captured tensors changed"):
        _verify_packs([pack, _pack(captured_batch, [2, 1])], captured_batch, 9)


def test_rejects_action_on_padding_and_nonfinite_loss_input(captured_batch: dict[str, torch.Tensor]) -> None:
    wrong_mask = captured_batch["response_mask"].clone()
    wrong_mask[1, -1] = True
    with pytest.raises(ValueError, match="valid actions"):
        _validate_batch({**captured_batch, "response_mask": wrong_mask}, 3, 16)
    with pytest.raises(ValueError, match="finite fp32"):
        _validate_batch({**captured_batch, "old_log_probs": torch.full((3, 3), float("nan"))}, 3, 16)


def test_request_requires_matched_identity_and_one_update() -> None:
    workload = WorkloadIdentity.parse({"batch": "capture"})
    request = {
        "trial_id": 0,
        "steps": 1,
        "effective_batch": 3,
        "token_budget": 9,
        "workload": workload.mapping(),
        "workload_digest": workload.digest(),
    }
    assert _validate_request(request, workload) is request
    for edit in ({"steps": True}, {"steps": 2}, {"workload_digest": "wrong"}, {"token_budget": 0}):
        with pytest.raises(ValueError):
            _validate_request({**request, **edit}, workload)


def test_real_pinned_packer_replays_the_same_rows(captured_batch: dict[str, torch.Tensor]) -> None:
    pytest.importorskip("verl")
    from verl.workers.engine.utils import prepare_micro_batches

    counts = []
    for budget in (15, 9):
        packs, _ = prepare_micro_batches(_training_data(captured_batch, budget))
        counts.append(_verify_packs(packs, captured_batch, budget))
    assert counts[0] == [15]
    assert sorted(counts[1]) == [6, 9]


def test_real_ppo_loss_keeps_the_mini_batch_denominator(captured_batch: dict[str, torch.Tensor]) -> None:
    pytest.importorskip("verl")
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.config.actor import FSDPActorConfig
    from verl.workers.engine.utils import prepare_micro_batches
    from verl.workers.utils.losses import ppo_loss

    def run(budget: int, *, incorrect_local_denominator: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        scale = torch.tensor(0.005, requires_grad=True)
        actor = FSDPActorConfig(rollout_n=1, use_dynamic_bsz=True, loss_agg_mode="token-mean")
        packs, _ = prepare_micro_batches(_training_data(captured_batch, budget))
        total = torch.zeros(())
        for pack in packs:
            denominator = int(pack["loss_mask"].sum()) if incorrect_local_denominator else 6
            tu.assign_non_tensor(pack, batch_num_tokens=denominator, dp_size=1)
            logprobs = torch.nested.as_nested_tensor(
                [
                    torch.ones_like(ids, dtype=torch.float32) * (-2.5 + scale * (row + 1))
                    for row, ids in zip(pack["replay_row_id"], pack["input_ids"].unbind(), strict=True)
                ],
                layout=torch.jagged,
            )
            loss, _ = ppo_loss(actor, {"log_probs": logprobs}, pack)
            total = total + loss
        return total.detach(), torch.autograd.grad(total, scale)[0]

    baseline = run(15)
    torch.testing.assert_close(run(9), baseline)
    wrong = run(9, incorrect_local_denominator=True)
    assert not torch.isclose(wrong[0], baseline[0])
    assert not torch.isclose(wrong[1], baseline[1])
