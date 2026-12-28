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
"""Compare trainer steps that reuse the first mini-batch's training forward with the ordinary old-log-prob stage."""

import os
from contextlib import nullcontext
from functools import partial
from inspect import unwrap
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.single_controller.base.worker import DispatchInfo
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.profiler import DistProfiler
from verl.utils.tensor import tensordict_utils as tu

import verl_omni
from verl_omni.trainer import main_diffusion
from verl_omni.trainer.diffusion.diffusion_algos import DIFFUSION_ADV_ESTIMATOR_REGISTRY, ESTIMATOR_FIELDS_REGISTRY
from verl_omni.trainer.diffusion.diffusion_trainer_utils import reuse_proximal_anchor
from verl_omni.trainer.diffusion.rollout_correction import compute_rollout_corr_metrics_from_batch
from verl_omni.trainer.diffusion.v1 import trainer_base
from verl_omni.trainer.diffusion.v1.trainer_separate_async import PolicyGradientDiffusionTrainerV1SeparateAsync
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.utils.config import validate_config
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.engine_workers import TrainingWorker
from verl_omni.workers.utils.losses import diffusion_loss

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")
STEPS = 2
REUSE = "trainer.reuse_proximal_anchor=true"


def _config(*overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(
            config_name="diffusion_trainer",
            overrides=[
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2",
                "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2",
                "actor_rollout_ref.rollout.n=2",
                *overrides,
            ],
        )


def _trainer(config, worker_group=None, *, cls=PolicyGradientDiffusionTrainerV1Sync, mode="sync", sync_step=1):
    trainer = object.__new__(cls)
    trainer.config = config
    trainer.trainer_mode = mode
    trainer.parameter_sync_step = sync_step
    trainer.local_trigger_step = 0
    trainer.global_steps = 1
    trainer._is_direct_preference = False
    trainer.skip_old_log_prob = False
    trainer.reuse_proximal_anchor = reuse_proximal_anchor(config)
    trainer.use_rm = False
    trainer.use_reference_policy = False
    trainer.use_teacher_policy = False
    trainer.worker_side_trajectory = False
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    trainer.actor_rollout_wg = worker_group
    return trainer


def _rollouts(rows):
    generator = torch.Generator().manual_seed(7)

    def values(*shape):
        return torch.randn(*shape, generator=generator)

    return DataProto.from_dict(
        tensors={
            "all_latents": values(rows, STEPS + 1, 3, 2),
            "all_timesteps": torch.tensor([[900.0, 500.0]]).repeat(rows, 1),
            "prompt_embeds": values(rows, 3, 2),
            "rollout_log_probs": values(rows, STEPS),
            "rm_scores": values(rows, 1),
        },
        non_tensors={"uid": np.array([f"prompt{row // 2}" for row in range(rows)], dtype=object)},
    )


class _ActorWorkerGroup:
    """Run the diffusers engine and worker mini-batch loop in-process for a linear velocity model."""

    def __init__(self, config):
        engine = object.__new__(diffusers_impl.PPODiffusersFSDPEngine)
        engine.ulysses_sequence_parallel_size = 1
        engine.ulysses_device_mesh = None
        engine.model_config = SimpleNamespace(
            architecture="StableDiffusion3Pipeline", algorithm="flow_grpo", external_lib=None
        )
        engine.scheduler = None
        engine.module = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            engine.module.weight.copy_(torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
        engine.optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.5)
        engine.optimizer_config = SimpleNamespace(clip_grad=1000.0)
        engine.aux_optimizers = {}
        engine.raise_on_non_finite_optimizer_step = False
        engine.lr_scheduler_step = lambda: 0.5
        engine.prepare_model_inputs = lambda micro_batch, step: (None, None)
        engine.get_data_parallel_group = lambda: None
        engine.get_data_parallel_rank = lambda: 0
        engine.get_data_parallel_size = lambda: 1
        engine.train_mode = engine.eval_mode = lambda **_: nullcontext()

        worker = object.__new__(TrainingWorker)
        worker.config = None
        worker.device_name = "cpu"
        worker.flops_counter = None
        worker.model_config = {}
        worker.engine_config = SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=None,
            infer_max_token_len_per_gpu=None,
            micro_batch_size_per_gpu=2,
            infer_micro_batch_size_per_gpu=2,
            use_fused_kernels=False,
        )
        actor_config = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
        worker.loss_fn = partial(diffusion_loss, config=actor_config)
        worker.prepare_batch_fn = None
        worker.profiler = DistProfiler(rank=0)
        worker.engine = engine
        self.worker = worker
        self.infer_rows = []

    def _query_dispatch_info(self, _mesh_name):
        return [DispatchInfo(dp_rank=0, is_mp_src=True)]

    def infer_actor_batch(self, data):
        self.infer_rows.append(data["all_latents"][:, 0, 0, 0].tolist())
        return unwrap(TrainingWorker.infer_batch)(self.worker, data)

    def update_actor(self, data):
        return unwrap(TrainingWorker.train_mini_batch)(self.worker, data)


def _linear_transition(*, module, scheduler_inputs, step, **_):
    latents = scheduler_inputs["all_latents"]
    mean = module(latents[:, step])
    log_prob = -((latents[:, step + 1] - mean) ** 2).mean(dim=(1, 2))
    return log_prob, mean, torch.full((len(mean), 1, 1), 0.8), torch.full((len(mean),), 0.3)


@pytest.fixture
def patched_engine(monkeypatch):
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(diffusers_impl, "device_name", "cpu")
    monkeypatch.setattr(diffusers_impl, "forward_and_sample_previous_step", _linear_transition)
    monkeypatch.setattr(trainer_base, "extract_reward", lambda batch: (batch.batch["rm_scores"], {}))


def _meta(rows):
    return KVBatchMeta(
        partition_id="train",
        keys=[f"prompt{row // 2}_{row % 2}_0" for row in range(rows)],
        tags=[{"gen_batch_seq": 0, "prompt_index": row // 2} for row in range(rows)],
    )


def _run_step(rows, *overrides):
    config = _config(*overrides)
    workers = _ActorWorkerGroup(config)
    metrics, timing = {}, {}
    _trainer(config, workers)._train_sampled_batch(metrics, timing, _meta(rows), data=_rollouts(rows))
    return workers, metrics, timing


@pytest.mark.parametrize("loss_mode", ["flow_grpo", "grpo_guard", "flow_dppo"])
@pytest.mark.parametrize("updates", [1, 2, 3])
def test_reuse_gives_the_same_update_as_the_separate_forward(patched_engine, loss_mode, updates):
    rows = 4 * updates
    loss = f"actor_rollout_ref.actor.diffusion_loss.loss_mode={loss_mode}"
    ordinary, ordinary_metrics, _ = _run_step(rows, loss)
    reused, metrics, timing = _run_step(rows, loss, REUSE)

    start = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    weight = reused.worker.engine.module.weight
    assert not torch.equal(weight, start)
    torch.testing.assert_close(weight, ordinary.worker.engine.module.weight, rtol=0, atol=0)

    latents = _rollouts(rows).batch["all_latents"][:, 0, 0, 0].tolist()
    assert ordinary.infer_rows == [latents]
    assert reused.infer_rows == ([latents[4:]] if updates > 1 else [])
    assert ("old_log_prob" in timing) == (updates > 1)
    assert metrics["actor/proximal_anchor_reused"] == pytest.approx(1 / updates)
    assert "actor/proximal_anchor_reused" not in ordinary_metrics
    for key in ("actor/loss", "actor/grad_norm"):
        assert metrics[key] == pytest.approx(ordinary_metrics[key], abs=0)


@pytest.mark.parametrize(
    ("field", "reused"), [("all_timesteps", 0.5), ("old_log_probs", 0.0), ("old_prev_sample_mean", 0.0)]
)
def test_estimator_fields(monkeypatch, patched_engine, field, reused):
    received = []

    def record_field(sample_level_rewards, **kwargs):
        received.append(kwargs[field])
        return sample_level_rewards, sample_level_rewards

    monkeypatch.setitem(DIFFUSION_ADV_ESTIMATOR_REGISTRY, "reader", record_field)
    monkeypatch.setitem(ESTIMATOR_FIELDS_REGISTRY, "reader", ("all_latents", field))
    _run_step(8, "algorithm.adv_estimator=reader")
    _, metrics, _ = _run_step(8, "algorithm.adv_estimator=reader", REUSE)
    torch.testing.assert_close(*received, rtol=0, atol=0)
    assert metrics["actor/proximal_anchor_reused"] == reused


def test_single_update_keeps_the_rollout_diagnostics(patched_engine):
    _, ordinary, _ = _run_step(4)
    _, reused, _ = _run_step(4, REUSE)
    expected = {key: value for key, value in ordinary.items() if key.startswith("rollout_corr/")}
    assert expected["rollout_corr/logprob_abs_diff_max"] > 0
    assert {key: value for key, value in reused.items() if key.startswith("rollout_corr/")} == expected


def test_rollout_diagnostics_match_the_ordinary_stage_on_the_leftover_rows(patched_engine):
    config = _config()
    ordinary = _rollouts(8)
    ordinary = ordinary.union(_trainer(config, _ActorWorkerGroup(config))._compute_old_log_prob(ordinary))
    expected = compute_rollout_corr_metrics_from_batch(ordinary[4:], bypass_mode=False)
    assert expected["rollout_corr/logprob_abs_diff_max"] > 0

    _, reused, _ = _run_step(8, REUSE)
    assert {key: value for key, value in reused.items() if key.startswith("rollout_corr/")} == expected


@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("updates", [1, 2, 4])
def test_reused_rows_are_each_rank_first_mini_batch(dp_size, updates):
    mini_batch = 4 * dp_size
    config = _config(REUSE, f"actor_rollout_ref.actor.ppo_mini_batch_size={mini_batch // 2}")
    trainer = _trainer(config)
    trainer._actor_dp_size = dp_size
    data = DataProto.from_single_dict({"row": torch.arange(mini_batch * updates)})

    reused = trainer._proximal_anchor_rows(data)

    first_mini_batches = []
    for chunk in tu.chunk_tensordict(data.to_tensordict(), dp_size):
        loader = tu.make_iterator(chunk, mini_batch_size=4, epochs=1, seed=1, dataloader_kwargs={"shuffle": False})
        first_mini_batches.extend(next(loader)["row"].tolist())
    assert np.flatnonzero(reused).tolist() == first_mini_batches


@pytest.mark.parametrize(
    ("overrides", "missing"),
    [
        (["actor_rollout_ref.actor.ppo_epochs=2"], "ppo_epochs=1"),
        (["actor_rollout_ref.actor.shuffle=true"], "shuffle=false"),
        (["actor_rollout_ref.actor.strategy=veomni"], "an FSDP actor"),
        (["actor_rollout_ref.model.model_type=diffusion_composite_model"], "model_type=diffusion_model"),
        (["algorithm.rollout_correction.bypass_mode=true"], "bypass_mode"),
        (["algorithm.rollout_correction.rollout_is=sequence"], "rollout_is"),
        (["algorithm.rollout_correction.rollout_rs=seq_mean_k1"], "rollout_rs"),
        (["actor_rollout_ref.actor.rollout_correction.bypass_mode=true"], "actor rollout_correction"),
        (["actor_rollout_ref.actor.rollout_correction.rollout_is=sequence"], "actor rollout_correction"),
        (["actor_rollout_ref.actor.rollout_correction.rollout_rs=seq_mean_k1"], "actor rollout_correction"),
        (["trainer.use_v1=false"], "the V1 trainer"),
        (["algorithm.trainer_type=direct_preference"], "trainer_type=policy_gradient"),
        (["actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl"], "a loss that reads the old log-probs"),
    ],
)
def test_startup_names_the_unmet_requirement(overrides, missing):
    assert reuse_proximal_anchor(_config(*overrides)) is False
    with pytest.raises(ValueError, match=f"reuse_proximal_anchor=true requires .*{missing}"):
        reuse_proximal_anchor(_config(REUSE, *overrides))


def test_legacy_trainer_refuses_reuse_before_ray(monkeypatch):
    config = _config(REUSE)
    validate_config(config)
    monkeypatch.setattr(main_diffusion.ray, "is_initialized", lambda: pytest.fail("Ray was reached"))
    with pytest.raises(ValueError, match="requires the V1 trainer"):
        main_diffusion.run_diffusion(config)


def test_dropout_in_the_training_forward_is_refused_before_the_update(patched_engine):
    config = _config(REUSE)
    workers = _ActorWorkerGroup(config)
    engine = workers.worker.engine
    weight = engine.module.weight
    before = weight.detach().clone()
    engine.module = torch.nn.Sequential(torch.nn.Dropout(0.1), engine.module)
    with pytest.raises(ValueError, match="without dropout"):
        _trainer(config, workers)._train_sampled_batch({}, {}, _meta(4), data=_rollouts(4))
    torch.testing.assert_close(weight, before, rtol=0, atol=0)

    engine.module[0].p = 0.0
    _trainer(config, workers)._train_sampled_batch({}, {}, _meta(4), data=_rollouts(4))
    assert not torch.equal(weight, before)


def test_padded_batch_keeps_the_ordinary_stage():
    data = _rollouts(8)
    data.non_tensor_batch["_balance_is_pad"] = np.arange(8) >= 6
    assert _trainer(_config(REUSE))._proximal_anchor_rows(data) is None


def test_rows_left_must_fill_the_infer_micro_batches():
    config = _config(REUSE, "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8")
    assert _trainer(config, _ActorWorkerGroup(config))._proximal_anchor_rows(_rollouts(16)) is None


class _SnapshotWorkerGroup(_ActorWorkerGroup):
    """Keep weight snapshots the way the detached separate-async actor worker does."""

    def __init__(self, config):
        super().__init__(config)
        self.snapshots = {}

    def save_model_to_cpu(self, snapshot_id):
        self.snapshots[snapshot_id] = self.worker.engine.module.weight.detach().clone()

    def restore_model_from_cpu(self, snapshot_id):
        with torch.no_grad():
            self.worker.engine.module.weight.copy_(self.snapshots[snapshot_id])

    def clear_cpu_model(self, snapshot_id):
        self.snapshots.pop(snapshot_id, None)


@pytest.mark.parametrize("sync_step", [1, 2, 3])
def test_separate_async_cycle_matches_the_ordinary_stage(patched_engine, sync_step):
    weights, infer_calls, reused = [], [], []
    for overrides in ([], [REUSE]):
        config = _config(*overrides)
        workers = _SnapshotWorkerGroup(config)
        trainer = _trainer(
            config,
            workers,
            cls=PolicyGradientDiffusionTrainerV1SeparateAsync,
            mode="separate_async",
            sync_step=sync_step,
        )
        rollouts = _rollouts(4 * sync_step)
        for local_step in range(sync_step):
            trainer.local_trigger_step = local_step
            metrics = {}
            trainer._train_sampled_batch(metrics, {}, _meta(4), data=rollouts[4 * local_step : 4 * (local_step + 1)])
            reused.append(metrics.get("actor/proximal_anchor_reused"))
        assert workers.snapshots == {}
        weights.append(workers.worker.engine.module.weight.detach())
        infer_calls.append(len(workers.infer_rows))

    torch.testing.assert_close(weights[1], weights[0], rtol=0, atol=0)
    assert infer_calls == [sync_step, sync_step - 1]
    assert reused[sync_step:] == [1.0] + [0.0] * (sync_step - 1)
