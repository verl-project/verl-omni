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
"""CPU tests for the trainer's advantage gates: per-token credit and GRPO baseline exclusion.

``apply_advantage_gates`` is exercised as a pure function over a scored
``DataProto``, and ``OmniPPOTrainer._compute_advantage`` end to end over a
faked TransferQueue store.
"""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorStack
from verl.protocol import DataProto
from verl.trainer.ppo import core_algos

from verl_omni.trainer.omni.advantage_gates import apply_advantage_gates


def _scored(
    uids: list[str], rewards: list[list[float]], masks: list[list[int]], *, norm_adv_by_std_in_grpo: bool
) -> DataProto:
    """A batch as verl's ``_compute_advantage`` leaves it: GRPO advantages over the whole groups."""
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor(rewards, dtype=torch.float32),
            "response_mask": torch.tensor(masks, dtype=torch.int64),
        },
        non_tensors={"uid": np.array(uids, dtype=object)},
    )
    advantages, returns = core_algos.compute_grpo_outcome_advantage(
        data.batch["token_level_rewards"],
        data.batch["response_mask"],
        data.non_tensor_batch["uid"],
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
    )
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


def _gates(data: DataProto, extra_fields: list, *, adv_estimator: str = "grpo", norm_adv_by_std_in_grpo: bool = False):
    return apply_advantage_gates(
        data, extra_fields, adv_estimator=adv_estimator, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo
    )


@pytest.mark.parametrize("norm_adv_by_std_in_grpo", [False, True])
def test_clean_rows_are_rescored_against_the_clean_only_baseline(norm_adv_by_std_in_grpo):
    rewards = [[1.0, 0, 0, 0], [0.0, 0, 0, 0], [0.5, 0, 0, 0], [0.2, 0, 0, 0], [0.4, 0, 0, 0]]
    masks = [[1, 0, 1, 0]] * 5
    data = _scored(["g0", "g0", "g0", "g1", "g1"], rewards, masks, norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo)
    untouched_g1 = data.batch["advantages"][3:].clone()
    metrics = _gates(
        data, [{}, {"advantage_exclude": True}, {}, {}, {}], norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo
    )
    # g0's two clean rows equal verl's GRPO over the clean-only sub-batch; the excluded row is all zeros.
    clean_only = _scored(
        ["g0", "g0"], [rewards[0], rewards[2]], masks[:2], norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo
    )
    torch.testing.assert_close(data.batch["advantages"][[0, 2]], clean_only.batch["advantages"])
    torch.testing.assert_close(data.batch["returns"][[0, 2]], clean_only.batch["returns"])
    assert torch.count_nonzero(data.batch["advantages"][1]) == 0
    assert torch.count_nonzero(data.batch["returns"][1]) == 0
    # The dropped member's 0 reward no longer pulls the baseline: mean 0.75 over
    # [1.0, 0.5], verl's unbiased std 0.5/√2 on the std branch.
    expected_first = 0.25 if not norm_adv_by_std_in_grpo else 0.25 / (0.5 / np.sqrt(2))
    assert data.batch["advantages"][0, 0] == pytest.approx(expected_first, abs=1e-5)
    # A group without an excluded member is untouched.
    torch.testing.assert_close(data.batch["advantages"][3:], untouched_g1)
    assert metrics == {"advantage/gated_token_share": 0.0, "advantage/excluded_sample_share": pytest.approx(0.2)}


def test_a_group_reduced_to_one_clean_member_follows_verls_singleton_convention():
    rewards = [[1.0, 0], [0.0, 0], [0.0, 0]]
    data = _scored(["g0", "g0", "g0"], rewards, [[1, 0]] * 3, norm_adv_by_std_in_grpo=False)
    assert data.batch["advantages"][0, 0] == pytest.approx(2 / 3)  # verl's mean 1/3 over all three members
    _gates(data, [{}, {"advantage_exclude": True}, {"advantage_exclude": True}])
    # verl's GRPO gives a singleton group mean 0: the lone clean row keeps its raw reward.
    assert data.batch["advantages"][0].tolist() == [1.0, 0.0]
    assert data.batch["advantages"][1:].count_nonzero() == 0


def test_a_fully_excluded_group_is_all_zeros():
    data = _scored(["g0", "g0"], [[1.0, 0], [0.0, 0]], [[1, 0]] * 2, norm_adv_by_std_in_grpo=False)
    metrics = _gates(data, [{"advantage_exclude": True}, {"advantage_exclude": True}])
    assert data.batch["advantages"].count_nonzero() == 0
    assert data.batch["returns"].count_nonzero() == 0
    assert metrics == {"advantage/gated_token_share": 0.0, "advantage/excluded_sample_share": 1.0}


def test_per_token_gate_pads_a_short_mask_with_zeros_and_truncates_a_long_one():
    data = _scored(["g0", "g0"], [[1.0, 0, 0, 0], [0.0, 0, 0, 0]], [[1, 0, 1, 1]] * 2, norm_adv_by_std_in_grpo=False)
    before = data.batch["advantages"].clone()
    metrics = _gates(data, [{"advantage_mask": [1, 0, 1]}, {"advantage_mask": [0, 0, 1, 1, 1, 1]}])
    expected = before * torch.tensor([[1, 0, 1, 0], [0, 0, 1, 1]], dtype=torch.float32)
    torch.testing.assert_close(data.batch["advantages"], expected)
    torch.testing.assert_close(data.batch["returns"], before)  # the gate scales advantages only
    # Six response-masked positions; the gate zeroed row 0's tail and row 1's first.
    assert metrics == {"advantage/gated_token_share": pytest.approx(1 / 3), "advantage/excluded_sample_share": 0.0}


def test_identity_when_neither_column_is_present():
    data = _scored(["g0", "g0", "g1"], [[1.0, 0], [0.0, 0], [0.3, 0]], [[1, 0]] * 3, norm_adv_by_std_in_grpo=False)
    before = {key: data.batch[key].clone() for key in ("advantages", "returns")}
    metrics = _gates(data, [{}, None, {"reward_extra_info": {"duplex_pacing_corrupted": 0.0}}])
    for key, value in before.items():
        torch.testing.assert_close(data.batch[key], value)
    assert metrics == {"advantage/gated_token_share": 0.0, "advantage/excluded_sample_share": 0.0}


def test_exclusion_is_refused_under_another_estimator_but_the_gate_is_not():
    data = _scored(["g0", "g0"], [[1.0, 0], [0.0, 0]], [[1, 0]] * 2, norm_adv_by_std_in_grpo=False)
    with pytest.raises(NotImplementedError, match="adv_estimator='gae'"):
        _gates(data, [{"advantage_exclude": True}, {}], adv_estimator="gae")
    gated = _gates(data, [{"advantage_mask": [0, 0]}, {}], adv_estimator="gae")
    assert data.batch["advantages"][0].count_nonzero() == 0
    assert gated["advantage/gated_token_share"] == pytest.approx(0.5)


def test_row_count_mismatch_is_refused():
    data = _scored(["g0", "g0"], [[1.0, 0], [0.0, 0]], [[1, 0]] * 2, norm_adv_by_std_in_grpo=False)
    with pytest.raises(ValueError, match="1 extra_fields rows for a batch of 2 rows"):
        _gates(data, [{}])


# Three u0 members (one pacing-corrupted) and one u1 member, plus a padded
# row whose extras deep-copy the corrupted member's.
_KEYS = ["u0_0_0", "u0_1_0", "u0_2_0", "u1_0_0", "pad0_0_0"]  # verl's <uid>_<session>_<index> trajectory keys
_TAGS = [{"is_padding": False}] * 4 + [{"is_padding": True}]
_MASKS = [[1, 0, 1], [1, 0, 1], [1, 0, 1], [1, 0], [0]]
_SCORES = [[1.0, 0, 0], [0.0, 0, 0], [0.5, 0, 0], [0.2, 0], [0.0]]
_CORRUPTED = {"advantage_mask": [], "advantage_exclude": True}
_GATED_EXTRAS = [
    {"advantage_mask": [1, 0, 0], "advantage_exclude": False},
    _CORRUPTED,
    {"advantage_mask": [1, 0, 1], "advantage_exclude": False},
    {"advantage_mask": [1, 0], "advantage_exclude": False},
    dict(_CORRUPTED),  # padding: a deep copy of a real sample's extras
]
_VERL_GET = ["uid", "response_mask", "rm_scores", "rollout_log_probs", "old_log_probs", "ref_log_prob"]


def _trainer_over_store(monkeypatch, extras: list[dict], *, use_kl_in_reward: bool = False):
    """An ``OmniPPOTrainerSync`` whose TransferQueue is ``extras`` over the canonical store.

    ``kv_batch_put`` writes back into the store, as the real queue does, so the
    gates read what verl's ``_compute_advantage`` just wrote.
    """
    import transfer_queue as tq
    from transfer_queue import KVBatchMeta

    from verl_omni.trainer.omni import OmniPPOTrainerSync

    logprobs = [[-1.0] * len(mask) for mask in _MASKS]

    def jagged(rows):
        return torch.nested.as_nested_tensor(
            [torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged
        )

    store = TensorDict(
        {
            "uid": NonTensorStack("u0", "u0", "u0", "u1", "pad0"),
            "response_mask": jagged(_MASKS),
            "rm_scores": jagged(_SCORES),
            "rollout_log_probs": jagged(logprobs),
            "old_log_probs": jagged(logprobs),
            "ref_log_prob": jagged(logprobs),
            "extra_fields": NonTensorStack(*extras),
        },
        batch_size=[5],
    )
    gets: list[list[str]] = []
    puts: list[dict[str, object]] = []
    # The real put returns the stored tags (padding flag included) when none are passed.
    tags: list[dict[str, bool]] = list(_TAGS)

    def fake_get(*, keys, partition_id, select_fields):
        gets.append(list(select_fields))
        return store.select(*select_fields)

    def fake_put(*, keys, partition_id, fields):
        puts.append(dict(fields))
        for name, value in fields.items():
            store[name] = value
        return KVBatchMeta(keys=keys, partition_id=partition_id, tags=tags)

    monkeypatch.setattr(tq, "kv_batch_get", fake_get)
    monkeypatch.setattr(tq, "kv_batch_put", fake_put)
    trainer = OmniPPOTrainerSync.__new__(OmniPPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "algorithm": {
                "use_kl_in_reward": use_kl_in_reward,
                "adv_estimator": "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "norm_adv_by_std_in_grpo": False,
                "rollout_correction": None,
                "kl_ctrl": {"type": "fixed", "kl_coef": 0.0},
                "kl_penalty": "kl",
            },
            "actor_rollout_ref": {"rollout": {"n": 1}},
        }
    )
    trainer.use_critic = False
    trainer.kl_ctrl_in_reward = core_algos.get_kl_controller(trainer.config.algorithm.kl_ctrl)
    batch = KVBatchMeta(keys=_KEYS, partition_id="train", tags=list(_TAGS))
    return trainer, batch, store, gets, puts


def test_trainer_compute_advantage_wraps_verl_then_applies_the_gates(monkeypatch):
    trainer, batch, _, gets, puts = _trainer_over_store(monkeypatch, _GATED_EXTRAS)
    metrics: dict = {}
    out = trainer._compute_advantage(batch, metrics)
    assert out.keys == _KEYS
    # verl's own read, verl's write, then the gates' read of what verl wrote, and the gates' write.
    assert gets == [_VERL_GET, ["uid", "response_mask", "advantages", "returns", "extra_fields", "rm_scores"]]
    assert [sorted(put) for put in puts] == [
        ["advantages", "returns"],
        ["advantages", "returns"],
    ]
    # verl's [0.5, -0.5, 0] over u0 becomes the clean-only [0.25, 0, -0.25], the
    # row-0 gate drops its third position, u1 is untouched, the padded row stays 0.
    advantages_written = [row.tolist() for row in puts[-1]["advantages"]]
    for got, expected in zip(
        advantages_written,
        [[0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.25, 0.0, -0.25], [0.2, 0.0], [0.0]],
        strict=True,
    ):
        assert got == pytest.approx(expected)
    # Returns keep the ungated rescored values (the critic's targets, unused without a critic).
    for got, expected in zip(
        [row.tolist() for row in puts[-1]["returns"]],
        [[0.25, 0.0, 0.25], [0.0, 0.0, 0.0], [-0.25, 0.0, -0.25], [0.2, 0.0], [0.0]],
        strict=True,
    ):
        assert got == pytest.approx(expected)
    assert metrics == {"advantage/gated_token_share": pytest.approx(3 / 7), "advantage/excluded_sample_share": 0.25}
    # The written fields are nested tensors over the batch's rows, as verl writes them.
    assert puts[-1]["advantages"].is_nested and puts[-1]["advantages"].size(0) == len(_KEYS)


def test_trainer_compute_advantage_without_gate_columns_writes_only_verls_fields(monkeypatch):
    plain = [{"reward_extra_info": {"duplex_speak_ratio": 0.4}}, {}, {}, {}, {}]
    trainer, batch, store, gets, puts = _trainer_over_store(monkeypatch, plain)
    metrics: dict = {}
    trainer._compute_advantage(batch, metrics)
    # verl's write alone: the gates read, find nothing to do, and put nothing.
    assert len(puts) == 1 and sorted(puts[0]) == ["advantages", "returns"]
    assert gets == [_VERL_GET, ["uid", "response_mask", "advantages", "returns", "extra_fields", "rm_scores"]]
    assert metrics == {"advantage/gated_token_share": 0.0, "advantage/excluded_sample_share": 0.0}
    # The stored advantages are verl's: [0.5, -0.5, 0] over u0, [0.2] over the u1 singleton.
    stored = [row.tolist() for row in store["advantages"]]
    assert stored[0] == pytest.approx([0.5, 0.0, 0.5])
    assert stored[1] == pytest.approx([-0.5, 0.0, -0.5])


def test_trainer_gates_null_the_padded_rows_deep_copied_extras(monkeypatch):
    # The padded row's extras deep-copy the excluded member's; had they gated,
    # the row would count as excluded (share 2/4) and the store would carry a
    # second all-zero row.
    trainer, batch, _, _, puts = _trainer_over_store(monkeypatch, _GATED_EXTRAS)
    metrics: dict = {}
    trainer._compute_advantage(batch, metrics)
    assert metrics["advantage/excluded_sample_share"] == 0.25
    assert len(puts) == 2


def test_trainer_compute_advantage_reads_token_level_rewards_under_kl(monkeypatch):
    trainer, batch, _, gets, _ = _trainer_over_store(monkeypatch, _GATED_EXTRAS, use_kl_in_reward=True)
    metrics: dict = {}
    trainer._compute_advantage(batch, metrics)
    # Under KL verl writes ``token_level_rewards`` back and never stores ``rm_scores``
    # under the gates' name; the gates fetch that field instead.
    assert gets[1] == ["uid", "response_mask", "advantages", "returns", "extra_fields", "token_level_rewards"]
    assert metrics["advantage/excluded_sample_share"] == 0.25
