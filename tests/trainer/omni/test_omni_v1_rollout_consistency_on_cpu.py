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
"""Omni V1 rollout diagnostics at the two training anchor boundaries."""

from __future__ import annotations

from unittest.mock import ANY, Mock, patch

import pytest
import torch
from hydra import compose, initialize_config_module
from tensordict import TensorDict
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.trainer_base import PPOTrainer

from verl_omni.trainer.omni import OmniPPOTrainerColocateAsync, OmniPPOTrainerSeparateAsync, OmniPPOTrainerSync
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.trainer.utils.rollout_consistency import compute_rollout_corr_metrics_from_batch


def _trainer(cls: type[OmniPPOTrainer], *overrides: str, config_name: str = "omni_trainer") -> OmniPPOTrainer:
    trainer = object.__new__(cls)
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        trainer.config = compose(config_name=config_name, overrides=list(overrides))
    if isinstance(trainer, OmniPPOTrainerSeparateAsync):
        trainer.local_trigger_step = 0
        trainer.parameter_sync_step = 1
    return trainer


def _nested(rows: list[list[float]]) -> torch.Tensor:
    return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def _fields(padded: bool = False) -> TensorDict:
    return TensorDict(
        {
            "old_log_probs": _nested([[-1.25, -1.5], [-1.75]] + ([[-9.0]] if padded else [])),
            "rollout_log_probs": _nested([[-1.0, -1.0], [-1.0]] + ([[0.0]] if padded else [])),
            "response_mask": _nested([[1, 1], [1]] + ([[0]] if padded else [])),
        },
        batch_size=[3 if padded else 2],
    )


def _actor_fields(padded: bool = False) -> TensorDict:
    data = _fields(padded)
    data.pop("old_log_probs")
    data["responses"] = _nested([[12, 13], [14]] + ([[15]] if padded else []))
    data["log_probs"] = _nested([[-1.25, -1.5, 0.0], [0.0, -1.75, 0.0]] + ([[-9.0, 0.0]] if padded else []))
    data["entropy"] = _nested([[0.2, 0.4, 0.0], [0.0, 0.6, 0.0]] + ([[0.8, 0.0]] if padded else []))
    return data


def _monitor(trainer: OmniPPOTrainer, *, padded: bool = False, empty_mask: bool = False) -> dict[str, float]:
    data = _actor_fields(padded)
    if empty_mask:
        data["response_mask"].values().zero_()
    batch = KVBatchMeta(
        partition_id="train",
        keys=[str(i) for i in range(len(data))],
        tags=[{}] * len(data),
        extra_info={"existing": 1},
    )
    seen_extra: dict[str, object] = {}

    def _compute_log_prob(arg: KVBatchMeta) -> KVBatchMeta:
        seen_extra.update(arg.extra_info)
        return KVBatchMeta(partition_id=arg.partition_id, keys=list(arg.keys), tags=list(arg.tags))

    trainer.actor_rollout_wg = Mock()
    trainer.actor_rollout_wg.compute_log_prob.side_effect = _compute_log_prob
    metrics: dict[str, float] = {}
    with (
        patch("transfer_queue.kv_batch_get", return_value=data) as fetch,
        patch("transfer_queue.kv_batch_put") as put,
    ):
        assert trainer._compute_old_log_prob(batch, metrics) is put.return_value
    trainer.actor_rollout_wg.compute_log_prob.assert_called_once_with(batch)
    assert seen_extra == {
        "existing": 1,
        "calculate_entropy": True,
        "compute_loss": False,
        "temperature": trainer.config.actor_rollout_ref.rollout.temperature,
    }
    fetch.assert_called_once_with(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["entropy", "log_probs", "response_mask", "responses", "rollout_log_probs"],
    )
    put.assert_called_once_with(keys=batch.keys, partition_id=batch.partition_id, fields=ANY)
    fields = put.call_args.kwargs["fields"]
    assert set(fields.keys()) == {"old_log_probs", "entropy"}
    expected = _fields(padded).select("old_log_probs")
    expected["entropy"] = _nested([[0.2, 0.4], [0.6]] + ([[0.8]] if padded else []))
    for key in expected.keys():
        torch.testing.assert_close(fields[key].offsets(), expected[key].offsets())
        torch.testing.assert_close(fields[key].values(), expected[key].values(), rtol=0, atol=0)
    return metrics


@pytest.mark.parametrize("cls", [OmniPPOTrainerSync, OmniPPOTrainerColocateAsync, OmniPPOTrainerSeparateAsync])
@pytest.mark.parametrize(
    "correction", ["algorithm.rollout_correction=null", "algorithm.rollout_correction.bypass_mode=false"]
)
@pytest.mark.parametrize("config_name", ["omni_trainer", "omni_megatron_trainer"])
def test_masked_metrics(cls: type[OmniPPOTrainer], correction: str, config_name: str) -> None:
    trainer = _trainer(cls, correction, config_name=config_name)
    metrics = _monitor(trainer)
    if isinstance(trainer, OmniPPOTrainerSeparateAsync):
        trainer.actor_rollout_wg.save_model_to_cpu.assert_not_called()
        trainer.actor_rollout_wg.restore_model_from_cpu.assert_not_called()
        trainer.actor_rollout_wg.clear_cpu_model.assert_not_called()
    assert metrics["actor/entropy"] == pytest.approx(0.4)
    assert metrics["training/rollout_logprobs_diff_mean"] == pytest.approx(0.5)
    assert metrics["training/rollout_logprobs_diff_max"] == pytest.approx(0.75)
    assert "training/rollout_actor_probs_pearson_corr" in metrics
    expected = compute_rollout_corr_metrics_from_batch(_fields().to_padded_tensor(), bypass_mode=False)
    assert {key: value for key, value in metrics.items() if key.startswith("rollout_corr/")} == expected
    assert metrics["rollout_corr/logprob_abs_diff_mean"] == 0.5
    assert metrics["rollout_corr/logprob_abs_diff_max"] == 0.75
    assert metrics["rollout_corr/kl"] == 0.5
    padded = _monitor(trainer, padded=True)
    assert padded["actor/entropy"] == pytest.approx(0.4)
    assert padded["training/rollout_logprobs_diff_mean"] == pytest.approx(0.5)
    assert {key: value for key, value in padded.items() if key.startswith("rollout_corr/")} == expected


class _StatefulActor:
    def __init__(self) -> None:
        self.active_weights = "anchor0"
        self.cpu_slots: dict[int, str] = {}
        self.events: list[tuple[str, int | str]] = []
        self.data = _actor_fields()

    def save_model_to_cpu(self, slot: int) -> None:
        self.events.append(("save", slot))
        self.cpu_slots[slot] = self.active_weights

    def restore_model_from_cpu(self, slot: int) -> None:
        self.events.append(("restore", slot))
        self.active_weights = self.cpu_slots[slot]

    def clear_cpu_model(self, slot: int) -> None:
        self.events.append(("clear", slot))
        del self.cpu_slots[slot]

    def compute_log_prob(self, batch: KVBatchMeta) -> KVBatchMeta:
        self.events.append(("compute_log_prob", self.active_weights))
        self.data = _actor_fields()
        if self.active_weights == "updated_step1":
            self.data["log_probs"].values().sub_(2.0)
        return batch


def _separate_trainer(*overrides: str) -> tuple[OmniPPOTrainerSeparateAsync, _StatefulActor]:
    trainer = _trainer(
        OmniPPOTrainerSeparateAsync,
        "trainer.reuse_proximal_anchor=false",
        *overrides,
        config_name="omni_megatron_trainer",
    )
    assert isinstance(trainer, OmniPPOTrainerSeparateAsync)
    trainer.parameter_sync_step = 2
    trainer.use_critic = False
    trainer.global_steps = 1
    actor = _StatefulActor()
    trainer.actor_rollout_wg = actor
    return trainer, actor


def _run_cycle_batch(trainer: OmniPPOTrainerSeparateAsync, actor: _StatefulActor) -> dict[str, float]:
    batch = KVBatchMeta(partition_id="train", keys=["0", "1"], tags=[{}, {}], extra_info={})
    metrics: dict[str, float] = {}

    def fetch_fields(*, keys: list[str], partition_id: str, select_fields: list[str]) -> TensorDict:
        assert keys == batch.keys and partition_id == batch.partition_id
        return actor.data.select(*select_fields)

    with (
        patch("transfer_queue.kv_batch_get", side_effect=fetch_fields) as fetch,
        patch("transfer_queue.kv_batch_put", return_value=batch) as put,
    ):
        assert trainer._compute_old_log_prob(batch, metrics) is batch
    fetch.assert_called_once()
    put.assert_called_once_with(keys=batch.keys, partition_id=batch.partition_id, fields=ANY)
    actual = put.call_args.kwargs["fields"]["old_log_probs"]
    expected = _fields()["old_log_probs"]
    torch.testing.assert_close(actual.offsets(), expected.offsets())
    torch.testing.assert_close(actual.values(), expected.values(), rtol=0, atol=0)
    return metrics


@pytest.mark.parametrize(("calculate_log_probs", "reuse_anchor"), [(True, False), (False, False), (True, True)])
def test_separate_cycle_anchor(calculate_log_probs: bool, reuse_anchor: bool) -> None:
    trainer, actor = _separate_trainer(
        "algorithm.rollout_correction.bypass_mode=false",
        f"actor_rollout_ref.rollout.calculate_log_probs={calculate_log_probs}",
    )
    trainer.config.trainer.reuse_proximal_anchor = reuse_anchor
    expected = compute_rollout_corr_metrics_from_batch(_fields().to_padded_tensor(), bypass_mode=False)
    assert expected["rollout_corr/logprob_abs_diff_mean"] == 0.5
    first = _run_cycle_batch(trainer, actor)
    assert actor.events == [("save", 0), ("compute_log_prob", "anchor0")]
    assert actor.cpu_slots == {0: "anchor0"}

    actor.events.clear()
    actor.active_weights = "updated_step1"
    trainer.local_trigger_step = 1
    second = _run_cycle_batch(trainer, actor)
    assert actor.events == [
        ("save", 1),
        ("restore", 0),
        ("compute_log_prob", "anchor0"),
        ("restore", 1),
        ("clear", 1),
    ]
    assert actor.active_weights == "updated_step1"
    assert actor.cpu_slots == {0: "anchor0"}
    for metrics in (first, second):
        if reuse_anchor:
            assert metrics["actor/proximal_anchor_reused"] == 0.0
        actual = {key: value for key, value in metrics.items() if key.startswith("rollout_corr/")}
        assert actual == (expected if calculate_log_probs else {})


def test_separate_restore_failure_preserves_backup() -> None:
    trainer, actor = _separate_trainer()
    trainer.local_trigger_step = 1
    actor.cpu_slots[0] = "anchor0"
    actor.active_weights = "updated_step1"
    restore = actor.restore_model_from_cpu

    def fail_live_restore(slot: int) -> None:
        if slot == 1:
            raise RuntimeError("live restore failed")
        restore(slot)

    with (
        patch.object(actor, "restore_model_from_cpu", side_effect=fail_live_restore),
        pytest.raises(RuntimeError, match="live restore failed"),
        trainer._old_log_prob_weight_context(),
    ):
        assert actor.active_weights == "anchor0"
    assert ("clear", 1) not in actor.events
    assert actor.cpu_slots == {0: "anchor0", 1: "updated_step1"}


@pytest.mark.parametrize("step", [0, 1])
def test_separate_anchor_failure(step: int) -> None:
    trainer, actor = _separate_trainer(
        "algorithm.rollout_correction.bypass_mode=false", "actor_rollout_ref.rollout.calculate_log_probs=true"
    )
    trainer.local_trigger_step = step
    if step:
        actor.cpu_slots[0] = "anchor0"
        actor.active_weights = "updated_step1"
    batch = KVBatchMeta(partition_id="train", keys=["0"], tags=[{}], extra_info={})
    with (
        patch.object(actor, "compute_log_prob", side_effect=RuntimeError("actor failed")),
        pytest.raises(RuntimeError, match="actor failed"),
    ):
        trainer._compute_old_log_prob(batch, {})
    assert actor.active_weights == ("updated_step1" if step else "anchor0")
    assert actor.cpu_slots == ({0: "anchor0"} if step else {})
    assert actor.events == (
        [("save", 1), ("restore", 0), ("restore", 1), ("clear", 1)] if step else [("save", 0), ("clear", 0)]
    )


@pytest.mark.parametrize("step", [0, 1])
def test_separate_bypass_skips_snapshots(step: int) -> None:
    trainer, actor = _separate_trainer("algorithm.rollout_correction.bypass_mode=true")
    trainer.local_trigger_step = step
    batch = KVBatchMeta(partition_id="train", keys=["0", "1"], tags=[{}, {}], extra_info={})
    with patch.object(PPOTrainer, "_compute_old_log_prob", return_value=batch) as parent:
        assert trainer._compute_old_log_prob(batch, {}) is batch
    parent.assert_called_once_with(batch, {})
    assert actor.events == []


@pytest.mark.parametrize(
    "option", ["algorithm.rollout_correction.bypass_mode=true", "actor_rollout_ref.rollout.calculate_log_probs=false"]
)
def test_disabled_monitor_skips_fetch(option: str) -> None:
    trainer = _trainer(OmniPPOTrainerSync, option)
    batch = Mock()
    metrics = {}
    with (
        patch.object(PPOTrainer, "_compute_old_log_prob", return_value=batch) as parent,
        patch("transfer_queue.kv_batch_get") as fetch,
    ):
        assert trainer._compute_old_log_prob(batch, metrics) is batch
    parent.assert_called_once_with(batch, metrics)
    fetch.assert_not_called()
    assert metrics == {}


def test_empty_mask_without_correction() -> None:
    trainer = _trainer(OmniPPOTrainerSync, "algorithm.rollout_correction=null")
    metrics = _monitor(trainer, empty_mask=True)
    assert not any(key.startswith("rollout_corr/") for key in metrics)
    assert metrics["training/rollout_probs_diff_valid"] == 0


def _reused_anchor_metrics(correction: str) -> dict[str, float]:
    trainer = _trainer(
        OmniPPOTrainerSeparateAsync,
        "trainer.reuse_proximal_anchor=true",
        correction,
        config_name="omni_megatron_trainer",
    )
    batch = KVBatchMeta(
        partition_id="train", keys=["0", "1"], tags=[{}, {}], extra_info={"reuse_proximal_anchor": True}
    )
    data = _actor_fields()
    trainer.actor_rollout_wg = Mock()
    trainer.actor_rollout_wg.update_actor.return_value.extra_info = {"metrics": [{"mfu": [0.5]}]}
    metrics = {}
    with (
        patch("transfer_queue.kv_batch_get", return_value=data),
        patch("transfer_queue.kv_batch_put", return_value=batch),
    ):
        assert trainer._update_actor(batch, metrics) is batch
    assert "training/rollout_actor_probs_pearson_corr" in metrics
    return metrics


def test_reused_anchor_without_correction() -> None:
    metrics = _reused_anchor_metrics("algorithm.rollout_correction=null")
    expected = compute_rollout_corr_metrics_from_batch(_fields().to_padded_tensor(), bypass_mode=False)
    assert {key: value for key, value in metrics.items() if key.startswith("rollout_corr/")} == expected
    assert metrics["rollout_corr/logprob_abs_diff_mean"] == 0.5
    assert metrics["rollout_corr/logprob_abs_diff_max"] == 0.75


def test_reused_anchor_bypass_skips_rollout_metrics() -> None:
    metrics = _reused_anchor_metrics("algorithm.rollout_correction.bypass_mode=true")
    assert not any(key.startswith("rollout_corr/") for key in metrics)
