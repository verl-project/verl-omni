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

from unittest.mock import Mock, patch

import pytest
import torch
from hydra import compose, initialize_config_module
from tensordict import TensorDict
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.trainer_base import PPOTrainer

from verl_omni.trainer.omni import OmniPPOTrainerColocateAsync, OmniPPOTrainerSeparateAsync, OmniPPOTrainerSync
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.trainer.rollout_consistency import compute_rollout_corr_metrics_from_batch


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


def _monitor(trainer: OmniPPOTrainer, data: TensorDict) -> dict[str, float]:
    batch = KVBatchMeta(partition_id="train", keys=[str(i) for i in range(len(data))], tags=[{}] * len(data))
    original = Mock(extra_info={})
    metrics = {}
    with (
        patch.object(PPOTrainer, "_compute_old_log_prob", return_value=batch) as parent,
        patch("transfer_queue.kv_batch_get", return_value=data) as fetch,
    ):
        assert trainer._compute_old_log_prob(original, metrics) is batch
    parent.assert_called_once_with(original, metrics)
    fetch.assert_called_once_with(
        keys=batch.keys,
        partition_id=batch.partition_id,
        select_fields=["old_log_probs", "rollout_log_probs", "response_mask"],
    )
    return metrics


@pytest.mark.parametrize("cls", [OmniPPOTrainerSync, OmniPPOTrainerColocateAsync, OmniPPOTrainerSeparateAsync])
@pytest.mark.parametrize(
    "correction", ["algorithm.rollout_correction=null", "algorithm.rollout_correction.bypass_mode=false"]
)
@pytest.mark.parametrize("config_name", ["omni_trainer", "omni_megatron_trainer"])
def test_masked_metrics(cls: type[OmniPPOTrainer], correction: str, config_name: str) -> None:
    trainer = _trainer(cls, correction, config_name=config_name)
    data = _fields()
    metrics = _monitor(trainer, data)
    assert metrics == compute_rollout_corr_metrics_from_batch(data.to_padded_tensor(), bypass_mode=False)
    assert metrics["rollout_corr/logprob_abs_diff_mean"] == 0.5
    assert metrics["rollout_corr/logprob_abs_diff_max"] == 0.75
    assert metrics["rollout_corr/kl"] == 0.5
    assert _monitor(trainer, _fields(padded=True)) == metrics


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
    data = _fields()
    data["response_mask"].values().zero_()
    assert _monitor(trainer, data) == {}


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
    data = _fields()
    data.pop("old_log_probs")
    data["responses"] = _nested([[12, 13], [14]])
    data["log_probs"] = _nested([[-1.25, -1.5, 0.0], [0.0, -1.75, 0.0]])
    data["entropy"] = _nested([[0.2, 0.4, 0.0], [0.0, 0.6, 0.0]])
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
