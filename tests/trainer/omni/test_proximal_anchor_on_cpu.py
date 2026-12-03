# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Test eligibility, the existing actor RPC, and diagnostics for proximal reuse."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from tensordict import TensorDict
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync

from verl_omni.trainer.omni import ray_omni_trainer_separate_async as omni_separate_async
from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync

CONFIG_DIR = Path(__file__).resolve().parents[3] / "verl_omni" / "trainer" / "config"


@pytest.fixture
def build_trainer():
    def build(*overrides):
        with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
            config = compose(
                config_name="omni_megatron_trainer",
                overrides=[
                    "trainer.v1.trainer_mode=omni_separate_async",
                    "actor_rollout_ref.model.model_type=omni_model",
                    "actor_rollout_ref.actor.ppo_mini_batch_size=1",
                    "actor_rollout_ref.rollout.n=2",
                    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                    "actor_rollout_ref.actor.use_dynamic_bsz=false",
                    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
                    "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false",
                    "algorithm.adv_estimator=grpo",
                    "algorithm.rollout_correction.bypass_mode=false",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.attention_dropout=0.0",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.hidden_dropout=0.0",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_fusion=true",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_load_balancing_type=none",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=alltoall",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_model=true",
                    "+actor_rollout_ref.actor.megatron.override_transformer_config.freeze_audio_model=true",
                    *overrides,
                ],
            )
        trainer = object.__new__(OmniPPOTrainerSeparateAsync)
        trainer.config = config
        trainer.use_critic = False
        trainer.use_reference_policy = False
        trainer.use_teacher_policy = False
        trainer.parameter_sync_step = 1
        trainer.local_trigger_step = 0
        trainer.global_steps = 1
        trainer._enable_hybrid_replicas = False
        trainer._model_architecture = "Qwen3OmniMoeForConditionalGeneration"
        return trainer

    return build


@pytest.mark.parametrize(
    ("overrides", "count"),
    [
        ([], 2),
        (["+trainer.reuse_proximal_anchor=true"], 1),
        (["+trainer.reuse_proximal_anchor=true", "actor_rollout_ref.actor.shuffle=true"], 2),
        (["+trainer.reuse_proximal_anchor=true", "actor_rollout_ref.actor.ppo_epochs=2"], 2),
        (["+trainer.reuse_proximal_anchor=true", "algorithm.rollout_correction.bypass_mode=true"], 2),
        (["+trainer.reuse_proximal_anchor=true", "algorithm.rollout_correction.rollout_is=token"], 2),
    ],
)
def test_ineligible_batch_uses_existing_old_log_prob_rpc(build_trainer, monkeypatch, overrides, count):
    trainer = build_trainer(*overrides)
    batch = KVBatchMeta(partition_id="train", keys=[str(i) for i in range(count)], tags=[{}] * count)
    metrics = {}
    original = Mock(return_value=batch)
    monkeypatch.setattr(PPOTrainerSeparateAsync, "_compute_old_log_prob", original)

    assert trainer._compute_old_log_prob(batch, metrics) is batch
    original.assert_called_once_with(batch, metrics)
    assert "reuse_proximal_anchor" not in batch.extra_info


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("moe_router_fusion", None),
        ("moe_router_fusion", False),
        ("moe_router_load_balancing_type", "sinkhorn"),
        ("moe_token_dispatcher_type", "flex"),
        ("moe_router_enable_expert_bias", True),
        ("moe_num_hash_layers", 2),
        ("moe_virtual_expert_load_balance", True),
        ("fp8", "hybrid"),
        ("fp4", "nvfp4"),
    ],
)
def test_ineligible_router_uses_existing_old_log_prob_rpc(build_trainer, monkeypatch, field, value):
    trainer = build_trainer("+trainer.reuse_proximal_anchor=true")
    transformer = trainer.config.actor_rollout_ref.actor.megatron.override_transformer_config
    with open_dict(transformer):
        if value is None:
            del transformer[field]
        else:
            transformer[field] = value
    batch = KVBatchMeta(partition_id="train", keys=["0", "1"], tags=[{}, {}])
    original = Mock(return_value=batch)
    monkeypatch.setattr(PPOTrainerSeparateAsync, "_compute_old_log_prob", original)
    metrics = {}

    assert trainer._compute_old_log_prob(batch, metrics) is batch
    original.assert_called_once_with(batch, metrics)
    assert metrics["actor/proximal_anchor_reused"] == 0.0
    assert "reuse_proximal_anchor" not in batch.extra_info


@pytest.mark.parametrize("architecture", ["MiniCPMO", "UnregisteredArchitecture"])
def test_other_omni_architecture_uses_existing_old_log_prob_rpc(build_trainer, monkeypatch, architecture):
    trainer = build_trainer("+trainer.reuse_proximal_anchor=true")
    trainer._model_architecture = architecture
    batch = KVBatchMeta(partition_id="train", keys=["0", "1"], tags=[{}, {}])
    original = Mock(return_value=batch)
    monkeypatch.setattr(PPOTrainerSeparateAsync, "_compute_old_log_prob", original)
    metrics = {}

    assert trainer._compute_old_log_prob(batch, metrics) is batch
    original.assert_called_once_with(batch, metrics)
    assert metrics["actor/proximal_anchor_reused"] == 0.0


def _nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def test_reuse_updates_once_and_keeps_rollout_diagnostics(build_trainer, monkeypatch):
    trainer = build_trainer("+trainer.reuse_proximal_anchor=true")
    keys = ["prompt_0_0", "prompt_1_0"]

    def make_meta(**extra_info):
        return KVBatchMeta(partition_id="train", keys=keys, tags=[{}, {}], extra_info=extra_info)

    batch = make_meta()
    fields = TensorDict(
        {
            "response_mask": _nested([[1, 1], [1]]),
            "rm_scores": _nested([[0.0, 1.0], [0.0]]),
            "responses": _nested([[12, 13], [14]]),
            "rollout_log_probs": _nested([[-1.1, -1.2], [-1.3]]),
            "uid": ["group", "group"],
        },
        batch_size=[2],
    )

    def get_fields(*, keys, partition_id, select_fields):
        return fields.select(*select_fields)

    def put_fields(**args):
        fields.update(args["fields"])
        return make_meta()

    def update_actor(meta):
        assert meta.extra_info["reuse_proximal_anchor"] is True
        assert meta.extra_info["return_model_output"] is True
        assert meta.extra_info["mini_batch_size"] == 2
        assert "old_log_probs" not in fields
        assert torch.count_nonzero(fields["advantages"].values()) == 3
        fields["log_probs"] = _nested([[-1.2, -1.4, 0.0], [0.0, -1.6, 0.0]])
        fields["entropy"] = _nested([[0.2, 0.4, 0.0], [0.0, 0.6, 0.0]])
        return make_meta(metrics=[{"mfu": [0.5], "grad_norm": [1.0]}])

    monkeypatch.setattr(omni_separate_async.tq, "kv_batch_get", get_fields)
    monkeypatch.setattr(omni_separate_async.tq, "kv_batch_put", put_fields)
    trainer.actor_rollout_wg = Mock(update_actor=Mock(side_effect=update_actor))
    metrics = {}

    assert trainer._compute_old_log_prob(batch, metrics) is batch
    batch = trainer._compute_advantage(batch, metrics)
    trainer._update_actor(batch, metrics)

    trainer.actor_rollout_wg.compute_log_prob.assert_not_called()
    trainer.actor_rollout_wg.update_actor.assert_called_once()
    torch.testing.assert_close(fields["old_log_probs"].values(), torch.tensor([-1.2, -1.4, -1.6]))
    assert metrics["actor/proximal_anchor_reused"] == 1
    assert metrics["actor/grad_norm"] == 1
    assert metrics["perf/mfu/actor"] == 0.5
    assert metrics["actor/entropy"] == pytest.approx(0.4)
    assert "training/rollout_actor_probs_pearson_corr" in metrics
    assert "rollout_corr/kl" in metrics
