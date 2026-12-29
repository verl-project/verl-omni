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
"""CPU regression tests for diffusion V1 parameter-sync cycles."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.single_controller.base.worker import DispatchInfo
from verl.trainer.config import HybridRolloutSwitchConfig
from verl.workers.engine_workers import DetachActorWorker

from verl_omni.trainer.diffusion.diffusion_algos import (
    DIFFUSION_ADV_ESTIMATOR_REGISTRY,
    ESTIMATOR_FIELDS_REGISTRY,
    compute_flow_grpo_outcome_advantage,
    register_diffusion_adv_est,
)
from verl_omni.trainer.diffusion.ray_diffusion_trainer import CompositePolicyGradientRayTrainer, compute_advantage
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.streaming_dataloader import (
    DiffusionStreamingDataloaderAsync,
    DiffusionStreamingDataloaderAsyncActor,
    create_diffusion_streaming_dataloader_actor_cls,
    resolve_poll_interval,
)
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.trainer.diffusion.v1.trainer_separate_async import (
    HybridEngineMode,
    PolicyGradientDiffusionTrainerV1SeparateAsync,
)
from verl_omni.workers import detach_actor_worker as detach_actor_worker_module
from verl_omni.workers.detach_actor_worker import DiffusionDetachActorWorker


def _separate_async_config(*, train_batch_size=8, ppo_mini_batch_size=2, parameter_sync_step=4):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": ppo_mini_batch_size},
                "rollout": {
                    "nnodes": 1,
                    "n_gpus_per_node": 1,
                    "checkpoint_engine": {"backend": "nccl"},
                },
            },
            "trainer": {
                "v1": {
                    "trainer_mode": "separate_async",
                    "sampler": {},
                    "separate_async": {
                        "parameter_sync_step": parameter_sync_step,
                        "num_warmup_batches": 0,
                        "sync_compatible": True,
                        "hybrid_rollout": {"_target_": "verl.trainer.config.HybridRolloutSwitchConfig"},
                    },
                }
            },
        }
    )


def test_separate_async_validates_parameter_sync_batches(monkeypatch):
    def base_init(self, config):
        self.config = config
        self.streaming_dataloader = None

    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "__init__", base_init)
    trainer = PolicyGradientDiffusionTrainerV1SeparateAsync(_separate_async_config())
    assert trainer.hybrid_rollout_config.enable_switch is False

    invalid_configs = [
        (_separate_async_config(train_batch_size=7), r"parameter_sync_step \* ppo_mini_batch_size"),
        (_separate_async_config(parameter_sync_step=0), "must be positive"),
    ]
    warmup_config = _separate_async_config()
    warmup_config.trainer.v1.separate_async.num_warmup_batches = 1
    invalid_configs.append((warmup_config, "requires num_warmup_batches=0"))
    for config, error in invalid_configs:
        with pytest.raises(AssertionError, match=error):
            PolicyGradientDiffusionTrainerV1SeparateAsync(config)


def test_separate_async_selects_the_async_streaming_dataloader():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.trainer_mode = "separate_async"
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {
                    "trainer_mode": "separate_async",
                    "separate_async": {"parameter_sync_step": 4},
                    "sampler": {
                        "max_off_policy_threshold": 8,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                        "max_incomplete_group_refill_rounds": 3,
                    },
                }
            }
        }
    )

    actor_cls = create_diffusion_streaming_dataloader_actor_cls(trainer.config)

    assert actor_cls is DiffusionStreamingDataloaderAsyncActor
    assert resolve_poll_interval("separate_async", trainer.config.trainer.v1.sampler.get("poll_interval", None)) == 2.0


def test_base_step_samples_one_mini_batch_per_local_update():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.config = OmegaConf.create({"data": {"train_batch_size": 8}})
    trainer.parameter_sync_step = 4
    trainer.sync_compatible = False
    trainer.timing_raw = {}
    trainer.current_mode = HybridEngineMode.TRAINER
    sample_sizes = []
    local_steps = []

    trainer._add_batch_to_generate = lambda: None

    def step_once(iter_metrics, timing_raw, sample_batch_size):
        del timing_raw
        sample_sizes.append(sample_batch_size)
        local_steps.append(trainer.local_trigger_step)
        iter_metrics["actor/loss/mean"] = float(trainer.local_trigger_step)
        iter_metrics["training/off_policy/evicted_samples"] = 1
        return KVBatchMeta(
            partition_id="train",
            keys=[f"sample-{trainer.local_trigger_step}"],
            tags=[{"is_padding": False}],
        )

    trainer._step_once = step_once
    metrics = {}
    batch = PolicyGradientDiffusionTrainerV1.step(trainer, metrics, {})

    assert sample_sizes == [2, 2, 2, 2]
    assert local_steps == [0, 1, 2, 3]
    assert batch.keys == ["sample-0", "sample-1", "sample-2", "sample-3"]
    assert metrics["actor/loss/mean"] == pytest.approx(1.5)
    assert metrics["training/off_policy/evicted_samples"] == 4


def _actor_dispatch_info(dp_size: int) -> list[DispatchInfo]:
    return [DispatchInfo(dp_rank=rank, is_mp_src=True) for rank in range(dp_size)]


@pytest.mark.parametrize(
    ("batch_size", "dp_size", "message"),
    [
        (2, 1, "refusing to pad copied trajectories"),
        (4, 3, "must be divisible by actor DP size 3"),
    ],
)
def test_separate_async_refuses_to_pad_invalid_local_batch(batch_size, dp_size, message):
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.trainer_mode = "separate_async"
    dispatch = _actor_dispatch_info(dp_size)
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: dispatch)
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 2},
                "rollout": {"n": 2},
            }
        }
    )
    data = DataProto.from_dict(tensors={"value": torch.zeros(batch_size)})

    with pytest.raises(ValueError, match=message):
        trainer._balance_batch(data, {})


class _SyncTrainerStub(PolicyGradientDiffusionTrainerV1):
    """Concrete stub: object.__new__ rejects the ABC since on_step_end/on_sample_end went abstract."""

    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


def test_sync_balance_batch_marks_duplicated_pad_rows():
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    dispatch = [DispatchInfo(dp_rank=rank, is_mp_src=src) for rank in range(4) for src in (True, False)]
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: dispatch)
    assert trainer._actor_dp_size == 4
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 2},
                "rollout": {"n": 2},
            }
        }
    )
    # 6 rows; dp_size=4, actor_global_mini_batch_size=4, batch_multiple=lcm(4,4)=4; 6%4=2 -> pad to 8.
    data = DataProto.from_dict(tensors={"advantages": torch.arange(1, 7, dtype=torch.float32)})

    padded = trainer._balance_batch(data, {})

    assert len(padded) == 8
    is_pad = padded.non_tensor_batch["_balance_is_pad"]
    assert is_pad.sum().item() == 2
    assert is_pad[-1] and is_pad[-2]
    assert not is_pad[:-2].any()


@pytest.mark.parametrize("global_std", [True, False])
def test_sync_pad_rows_do_not_shift_real_row_advantages(global_std):
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: _actor_dispatch_info(4))
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 2}, "rollout": {"n": 2}},
            "algorithm": {"adv_estimator": "flow_grpo", "global_std": global_std, "norm_adv_by_std_in_grpo": True},
        }
    )

    def rollout_batch():
        return DataProto.from_dict(
            tensors={
                "rm_scores": torch.tensor([[1.0], [0.0], [0.0], [1.0], [0.5], [0.25]]),
                "all_timesteps": torch.zeros(6, 2),
            },
            non_tensors={"uid": np.array(["p0", "p0", "p1", "p1", "p2", "p2"], dtype=object)},
        )

    expected = trainer._compute_advantage(rollout_batch()).batch["advantages"]
    # dp_size=4 and mini-batch 2 * n=2 pad the 6 rows to 8 with copies of the two p0 rows.
    padded = trainer._balance_batch(rollout_batch(), {})
    advantage_batch = trainer._compute_advantage(padded)
    advantages = advantage_batch.batch["advantages"]

    torch.testing.assert_close(advantages[:6], expected)
    assert torch.all(advantages[6:] == 0.0)
    assert "_balance_is_pad" not in advantage_batch.non_tensor_batch
    torch.testing.assert_close(advantage_batch.batch["valid_trajectory"], torch.arange(8) < 6)


def _rollout_corr_logprob_batch():
    old_log_probs = torch.zeros(6, 2)
    rollout_log_probs = torch.zeros(6, 2)
    rollout_log_probs[:2] = -1.0
    return DataProto.from_dict(
        tensors={
            "old_log_probs": old_log_probs,
            "rollout_log_probs": rollout_log_probs,
            "all_timesteps": torch.tensor([[10.0, 20.0]] * 6),
        }
    )


def test_sync_pad_rows_do_not_skew_rollout_correction():
    rc_config = OmegaConf.create(
        {
            "bypass_mode": False,
            "rollout_is": "sequence",
            "rollout_is_threshold": 2.0,
            "rollout_is_batch_normalize": True,
        }
    )
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: _actor_dispatch_info(4))
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 2}, "rollout": {"n": 2}},
            "algorithm": {"rollout_correction": rc_config},
        }
    )

    expected_metrics = {}
    expected_batch = trainer._apply_rollout_correction(
        _rollout_corr_logprob_batch(),
        metrics=expected_metrics,
        timing_raw={},
        rollout_corr_config=rc_config,
        bypass_mode=False,
    )

    padded = trainer._balance_batch(_rollout_corr_logprob_batch(), {})
    padded_metrics = {}
    corrected = trainer._apply_rollout_correction(
        padded,
        metrics=padded_metrics,
        timing_raw={},
        rollout_corr_config=rc_config,
        bypass_mode=False,
    )

    assert padded_metrics["rollout_corr/logprob_abs_diff_mean"] == pytest.approx(1.0 / 3.0)
    assert padded_metrics == pytest.approx(expected_metrics)
    torch.testing.assert_close(
        corrected.batch["rollout_is_weights"][:6],
        expected_batch.batch["rollout_is_weights"],
    )
    torch.testing.assert_close(
        corrected.batch["rollout_is_weights"][:6, 0],
        torch.tensor([1.5, 1.5, 0.75, 0.75, 0.75, 0.75]),
    )
    assert torch.all(corrected.batch["rollout_is_weights"][6:] == 0.0)
    assert "_balance_is_pad" in corrected.non_tensor_batch


def test_sync_pad_rows_do_not_skew_rollout_corr_diagnostics_only():
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: _actor_dispatch_info(4))
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 2}, "rollout": {"n": 2}},
        }
    )

    expected_metrics = {}
    trainer._apply_rollout_correction(
        _rollout_corr_logprob_batch(),
        metrics=expected_metrics,
        timing_raw={},
        rollout_corr_config=None,
        bypass_mode=False,
    )

    padded = trainer._balance_batch(_rollout_corr_logprob_batch(), {})
    padded_metrics = {}
    result = trainer._apply_rollout_correction(
        padded,
        metrics=padded_metrics,
        timing_raw={},
        rollout_corr_config=None,
        bypass_mode=False,
    )

    assert padded_metrics["rollout_corr/logprob_abs_diff_mean"] == pytest.approx(1.0 / 3.0)
    assert padded_metrics == pytest.approx(expected_metrics)
    assert "rollout_is_weights" not in result.batch
    assert "_balance_is_pad" in result.non_tensor_batch


@pytest.mark.parametrize("global_std", [True, False])
def test_sync_padded_single_score_has_zero_advantage(global_std):
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: _actor_dispatch_info(2))
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 1}, "rollout": {"n": 2}},
            "algorithm": {"adv_estimator": "flow_grpo", "global_std": global_std, "norm_adv_by_std_in_grpo": True},
        }
    )
    data = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.75]]), "all_timesteps": torch.zeros(1, 1)},
        non_tensors={"uid": np.array(["p0"], dtype=object)},
    )

    padded = trainer._balance_batch(data, {})
    advantages = trainer._compute_advantage(padded).batch["advantages"]

    torch.testing.assert_close(advantages, torch.zeros(2, 1))


@pytest.mark.parametrize("metadata", [False, True])
@patch.dict(DIFFUSION_ADV_ESTIMATOR_REGISTRY)
@patch.dict(ESTIMATOR_FIELDS_REGISTRY)
def test_estimator_fields(monkeypatch, metadata):
    @register_diffusion_adv_est("plain")
    @register_diffusion_adv_est("scaled", trajectory_fields=("all_timesteps", "scale"))
    def scaled_scores(sample_level_rewards, index, config, all_timesteps=None, scale=None):
        if scale is None:
            return sample_level_rewards, sample_level_rewards
        assert index.tolist() == ["a", "b"]
        assert scale.tolist() == [2, 3]
        scores = sample_level_rewards * all_timesteps * torch.tensor(scale.tolist())[:, None]
        return scores, scores

    trainer = object.__new__(_SyncTrainerStub)
    trainer.config = OmegaConf.create({"algorithm": {"adv_estimator": "scaled", "global_std": False}})
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.worker_side_trajectory = True
    trainer.trajectory_cache_max_bytes = 0
    stored = {
        "prompts": torch.ones(3, 1),
        "rm_scores": torch.ones(3, 1),
        "all_timesteps": torch.tensor([[3], [8], [4]]),
        "uid": ["a", "pad", "b"],
    }
    if metadata:
        stored["extra_fields"] = [{"scale": value} for value in (2, 0, 3)]
    else:
        stored["scale"] = torch.tensor([2, 0, 3])

    def get_fields(select_fields, **_):
        return {key: value for key, value in stored.items() if key in select_fields}

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", get_fields)
    meta = KVBatchMeta(
        partition_id="train",
        keys=["a_0_0", "pad_0_0", "b_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": idx} for idx in range(3)],
    )
    batch = trainer._read_training_batch(meta)
    batch.non_tensor_batch["_balance_is_pad"] = np.array([False, True, False])
    result = trainer._compute_advantage(batch)
    torch.testing.assert_close(result.batch["advantages"], torch.tensor([[6.0], [0.0], [12.0]]))
    del stored["extra_fields" if metadata else "scale"]
    with pytest.raises(ValueError, match="requires trajectory field 'scale'"):
        trainer._compute_advantage(trainer._read_training_batch(meta))
    trainer.config.algorithm.adv_estimator = "plain"
    result = trainer._compute_advantage(trainer._read_training_batch(meta))
    torch.testing.assert_close(result.batch["advantages"], stored["rm_scores"])


@patch.dict(DIFFUSION_ADV_ESTIMATOR_REGISTRY)
@patch.dict(ESTIMATOR_FIELDS_REGISTRY)
@pytest.mark.parametrize("field", ["index", "global_std"])
def test_reserved_field(field):
    register_diffusion_adv_est("reserved", trajectory_fields=(field,))(compute_flow_grpo_outcome_advantage)
    batch = DataProto.from_single_dict(
        {"sample_level_rewards": torch.ones(2, 1), "uid": np.array(["a", "a"]), field: np.array([1, 2])}
    )
    with pytest.raises(ValueError, match=f"'{field}' would replace"):
        compute_advantage(batch, "reserved")


@patch.dict(DIFFUSION_ADV_ESTIMATOR_REGISTRY)
@patch.dict(ESTIMATOR_FIELDS_REGISTRY)
def test_ar_advantages():
    @register_diffusion_adv_est("scaled", trajectory_fields=("all_timesteps", "old_log_probs"))
    def scaled_rewards(sample_level_rewards, index, config, all_timesteps=1, old_log_probs=2):
        return sample_level_rewards * all_timesteps * old_log_probs, sample_level_rewards

    trainer = object.__new__(CompositePolicyGradientRayTrainer)
    trainer.config = OmegaConf.create(
        {"algorithm": {"adv_estimator": "scaled", "global_std": False, "rollout_correction": {"bypass_mode": True}}}
    )
    trainer.freeze_diffusion = trainer.skip_old_log_prob = False
    trainer._update_actor = trainer._update_ar_actor = lambda batch: batch
    uid = np.array(["a", "b"])
    ar_batch = DataProto.from_single_dict({"rollout_ar_log_probs": torch.zeros(2, 1), "uid": uid})
    batch = DataProto.from_single_dict(
        {"rollout_log_probs": torch.ones(2, 1), "all_timesteps": torch.tensor([[3], [4]]), "uid": uid}
    )
    rewards = torch.ones(2, 1)
    ar_batch, batch, *_ = trainer._composite_step_policy_update(ar_batch, batch, {}, {}, rewards, {}, rewards, {})
    assert ar_batch.batch["advantages"].tolist() == [[2], [2]]
    assert batch.batch["advantages"].tolist() == [[3], [4]]

    sync_trainer = object.__new__(_SyncTrainerStub)
    sync_trainer.config = trainer.config
    ar_batch = DataProto.from_single_dict({"rm_scores": rewards, "old_log_probs": torch.zeros(2, 1), "uid": uid})
    assert sync_trainer._compute_ar_advantage(ar_batch).batch["advantages"].tolist() == [[2], [2]]


def test_sync_pad_rows_keep_reward_baselines(monkeypatch):
    def baseline_shift(sample_level_rewards, index, reward_baselines, config=None):
        advantages = sample_level_rewards - reward_baselines
        return advantages, advantages

    monkeypatch.setitem(DIFFUSION_ADV_ESTIMATOR_REGISTRY, "baseline_shift", baseline_shift)
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: _actor_dispatch_info(4))
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 1}, "rollout": {"n": 2}},
            "algorithm": {"adv_estimator": "baseline_shift", "global_std": True},
        }
    )
    data = DataProto.from_dict(
        tensors={
            "rm_scores": torch.tensor([[1.0], [0.0]]),
            "reward_baselines": torch.tensor([[0.5], [0.5]]),
            "all_timesteps": torch.zeros(2, 1),
        },
        non_tensors={"uid": np.array(["p0", "p0"], dtype=object)},
    )

    padded = trainer._balance_batch(data, {})
    advantages = trainer._compute_advantage(padded).batch["advantages"]

    torch.testing.assert_close(advantages, torch.tensor([[0.5], [-0.5], [0.0], [0.0]]))


@pytest.mark.parametrize(
    ("worker_group", "error", "message"),
    [
        (SimpleNamespace(), AttributeError, "_query_dispatch_info"),
        (SimpleNamespace(_query_dispatch_info=lambda _mesh_name: []), ValueError, "empty"),
    ],
    ids=["missing-query", "empty-mesh"],
)
def test_actor_dp_size_rejects_missing_dispatch_info(worker_group, error, message):
    trainer = object.__new__(_SyncTrainerStub)
    trainer.actor_rollout_wg = worker_group
    with pytest.raises(error, match=message):
        _ = trainer._actor_dp_size


@pytest.mark.parametrize("dp_size", [1, 2])
def test_sync_balance_batch_queries_actor_dispatch_info_once(dp_size):
    queries = []

    def query_dispatch_info(mesh_name):
        queries.append(mesh_name)
        return _actor_dispatch_info(dp_size)

    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=query_dispatch_info)
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 2}, "rollout": {"n": 2}}})
    data = DataProto.from_dict(tensors={"advantages": torch.arange(1, 5, dtype=torch.float32)})

    for _ in range(3):
        assert len(trainer._balance_batch(data, {})) == 4

    assert trainer._actor_dp_size == dp_size
    assert queries == ["actor"]


def test_separate_async_uses_single_prompt_generation_batches_for_exact_refill():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.trainer_mode = "separate_async"
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": 8, "gen_batch_size": 8},
            "trainer": {"v1": {"trainer_mode": "separate_async", "sampler": {"drop_incomplete_groups": False}}},
        }
    )
    actor = DiffusionStreamingDataloaderAsync.__new__(DiffusionStreamingDataloaderAsync)
    actor.config = trainer.config
    actor.trainer_mode = "separate_async"

    assert actor._generation_batch_size() == 1


def test_sync_compatible_prefetches_all_local_batches_before_training():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.config = OmegaConf.create({"data": {"train_batch_size": 4}})
    trainer.parameter_sync_step = 2
    trainer.sync_compatible = True
    trainer.timing_raw = {}
    trainer.current_mode = HybridEngineMode.TRAINER
    events = []
    trainer.on_sample_begin = lambda: events.append("sample_begin")
    trainer.on_sample_end = lambda: events.append("sample_end")

    def sample(batch_size):
        step = trainer.local_trigger_step
        events.append(f"sample_{step}")
        return (
            KVBatchMeta(
                partition_id="train",
                keys=[f"sample-{step}"],
                tags=[{"is_padding": False}],
            ),
            {},
        )

    def train(iter_metrics, _timing_raw, batch):
        events.append(f"train_{trainer.local_trigger_step}")
        iter_metrics["actor/loss/mean"] = float(trainer.local_trigger_step)
        return batch

    trainer._sample_training_batch = sample
    trainer._train_sampled_batch = train

    metrics = {}
    batch = PolicyGradientDiffusionTrainerV1.step(trainer, metrics, {})

    assert events == ["sample_begin", "sample_0", "sample_1", "sample_end", "train_0", "train_1"]
    assert batch.keys == ["sample-0", "sample-1"]
    assert metrics["actor/loss/mean"] == pytest.approx(0.5)


class _FakeSnapshotWorkerGroup:
    def __init__(self):
        self.current = "W0"
        self.snapshots = {}

    def save_model_to_cpu(self, snapshot_id):
        self.snapshots[snapshot_id] = self.current

    def restore_model_from_cpu(self, snapshot_id):
        self.current = self.snapshots[snapshot_id]

    def clear_cpu_model(self, snapshot_id):
        self.snapshots.pop(snapshot_id, None)


def test_old_policy_is_stable_across_local_updates(monkeypatch):
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.parameter_sync_step = 3
    trainer.actor_rollout_wg = _FakeSnapshotWorkerGroup()

    def compute_old_log_prob(self, data):
        del data
        return DataProto(meta_info={"policy_version": self.actor_rollout_wg.current})

    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "_compute_old_log_prob", compute_old_log_prob)

    versions = []
    for local_step, current_version in enumerate(("W0", "W1", "W2")):
        trainer.local_trigger_step = local_step
        trainer.actor_rollout_wg.current = current_version
        result = trainer._compute_old_log_prob(DataProto())
        versions.append(result.meta_info["policy_version"])
        assert trainer.actor_rollout_wg.current == current_version

    assert versions == ["W0", "W0", "W0"]
    assert trainer.actor_rollout_wg.snapshots == {}


def test_on_step_end_syncs_every_outer_step():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    events = []
    trainer.global_steps = 1
    trainer.curr_step_profile = False
    trainer.timing_raw = {}
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(enable_switch=False)
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        update_weights=lambda global_steps: events.append(("sync", global_steps))
    )
    trainer.sync_compatible = True
    trainer._standalone_paused = True

    def resume():
        events.append(("resume",))
        trainer._standalone_paused = False

    trainer._resume_standalone_generation = resume

    trainer.on_step_end()
    trainer.global_steps = 2
    trainer.on_step_end()

    assert events == [("sync", 1), ("resume",), ("sync", 2)]


@pytest.mark.parametrize(
    ("strategy", "save_handler_name", "restore_handler_name"),
    [
        ("fsdp", "fsdp1_sharded_save_to_cpu", "_restore_local_shards"),
        ("fsdp2", "fsdp2_sharded_save_to_cpu", "_restore_local_shards"),
        ("veomni", "fsdp2_sharded_save_to_cpu", "_restore_local_shards"),
    ],
)
def test_snapshot_worker_selects_sharded_strategy_handlers(strategy, save_handler_name, restore_handler_name):
    assert issubclass(DiffusionDetachActorWorker, DetachActorWorker)
    worker = object.__new__(DiffusionDetachActorWorker)
    worker.config = OmegaConf.create({"actor": {"strategy": strategy}})
    worker._strategy_handlers = None

    save_handler, restore_handler = worker._get_strategy_handlers()

    assert save_handler.__name__ == save_handler_name
    assert restore_handler.__name__ == restore_handler_name


def test_snapshot_worker_materializes_and_reoffloads_parameters(monkeypatch):
    worker = object.__new__(DiffusionDetachActorWorker)
    worker.config = OmegaConf.create({"actor": {"strategy": "fsdp2"}})
    module = torch.nn.Linear(1, 1, bias=False)
    device_transitions = []

    class _FakeEngine:
        is_param_offload_enabled = True

        def __init__(self):
            self.module = module

        def to(self, device, *, model, optimizer, grad):
            device_transitions.append((device, model, optimizer, grad))

    worker.actor = SimpleNamespace(engine=_FakeEngine())
    worker._strategy_handlers = (
        lambda actor_module: (actor_module.weight.detach(), "test-spec"),
        lambda actor_module, state, _global_spec: actor_module.weight.data.copy_(state),
    )
    worker.cpu_saved_models = {}
    monkeypatch.setattr(detach_actor_worker_module, "get_device_name", lambda: "cuda")

    original_weight = module.weight.detach().clone()
    worker.save_model_to_cpu(0)
    with torch.no_grad():
        module.weight.add_(1)
    assert torch.equal(worker.cpu_saved_models[0][0], original_weight)
    worker.restore_model_from_cpu(0)

    assert torch.equal(module.weight, original_weight)
    assert device_transitions == [
        ("cuda", True, False, False),
        ("cpu", True, False, False),
        ("cuda", True, False, False),
        ("cpu", True, False, False),
    ]
