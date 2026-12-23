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
"""CPU tests for the v1 composite AR + DiT trainer step."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.single_controller.base.worker import DispatchInfo

import verl_omni
from verl_omni.agent_loop.composite_agent_loop_tq import (
    composite_ar_partition,
    composite_ar_row_keys,
    composite_session_id,
)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")
REPO_ROOT = Path(verl_omni.__file__).resolve().parents[1]


def compose_cfg(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="diffusion_trainer", overrides=list(overrides))


def composite_overrides(*extra_overrides, freeze=False):
    overrides = [
        "algorithm.trainer_type=composite_policy_gradient",
        "algorithm.adv_estimator=flow_grpo",
        "actor_rollout_ref.model.train_ar=true",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "actor_rollout_ref.rollout.m=2",
        "actor_rollout_ref.rollout.n=2",
        "actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent",
        "trainer.v1.trainer_mode=sync",
    ]
    if freeze:
        overrides.extend(
            [
                "actor_rollout_ref.model.freeze_diffusion=true",
                "actor_rollout_ref.rollout.load_format=safetensors",
            ]
        )
    else:
        # Joint AR reward reads reward/ar or reward/combined from a multi-reward manager.
        overrides.extend(
            [
                "reward.reward_manager.name=MultiVisualRewardManager",
                "+reward.reward_functions.quality.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility",
                "+reward.reward_functions.quality.name=compute_score",
            ]
        )
    overrides.extend(extra_overrides)
    return overrides


def make_trainer(overrides):
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    return PolicyGradientDiffusionTrainerV1Sync(compose_cfg(overrides))


def _diffusion_batch():
    rewards = np.array([1.0, 3.0, 0.0, 0.0, 4.0, 4.0, 2.0, 2.0], dtype=np.float32)
    uids = np.array(["p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1"], dtype=object)
    return DataProto.from_dict(
        tensors={
            "rm_scores": torch.tensor(rewards).unsqueeze(-1),
            "all_timesteps": torch.zeros(8, 2),
            "responses": torch.zeros(8, 1, 2, 2),
        },
        non_tensors={"uid": uids, "reward/combined": rewards},
        meta_info={"reward_extra_keys": ["reward/combined"]},
    )


def _ar_batch(*, rm_scores=None):
    tensors = {"responses": torch.zeros(4, 3, dtype=torch.long)}
    if rm_scores is not None:
        tensors["rm_scores"] = rm_scores
    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={"uid": np.array(["p0", "p0", "p1", "p1"], dtype=object)},
    )


def _batch_meta():
    tags = []
    keys = []
    for prompt_index, uid in enumerate(("p0", "p1")):
        for session in range(4):
            keys.append(f"{uid}_{session}_0")
            tags.append({"gen_batch_seq": 0, "prompt_index": prompt_index, "is_padding": False})
    return KVBatchMeta(partition_id="train", keys=keys, tags=tags)


def test_composite_key_layout_is_trace_major():
    assert composite_session_id(1, 0, images_per_trace=2) == 2
    assert composite_ar_partition("train") == "ar"
    assert composite_ar_partition("val") == "val_ar"
    assert composite_ar_row_keys(["p0", "p1"], 2) == ["p0_0", "p0_1", "p1_0", "p1_1"]


def test_composite_group_must_hold_m_times_n_diffusion_rows():
    trainer = make_trainer(composite_overrides())
    meta = KVBatchMeta(
        partition_id="train",
        keys=["p0_0_0", "p0_1_0", "p0_2_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}] * 3,
    )
    with pytest.raises(ValueError, match="m \\* rollout.n = 4"):
        trainer._require_composite_group_counts(meta, m=2, n=2)


def test_joint_step_updates_ar_then_dit_and_groups_by_prompt(monkeypatch):
    trainer = make_trainer(composite_overrides())
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    calls = []
    captured = {}

    def ar_infer(batch):
        calls.append("ar_infer")
        return DataProto.from_dict(
            tensors={
                "old_log_probs": torch.zeros(len(batch), 3),
                "entropys": torch.zeros(len(batch), 3),
            }
        )

    def dit_infer(batch):
        calls.append("dit_infer")
        return DataProto.from_dict(tensors={"old_log_probs": torch.zeros(len(batch), 2)})

    def ar_update(batch):
        calls.append("ar_update")
        captured["ar"] = batch
        return DataProto.from_single_dict(data={}, meta_info={"metrics": {}})

    def dit_update(batch):
        calls.append("dit_update")
        captured["dit"] = batch
        return DataProto.from_single_dict(data={}, meta_info={"metrics": {"actor/loss": 0.0}})

    monkeypatch.setattr(trainer, "_balance_batch", lambda data, metrics, samples_per_prompt=None: data)
    monkeypatch.setattr(trainer, "_read_composite_ar_batch", lambda batch_meta, m, n: _ar_batch())
    monkeypatch.setattr(trainer, "_compute_ar_old_log_prob", ar_infer)
    monkeypatch.setattr(trainer, "_compute_old_log_prob", dit_infer)
    monkeypatch.setattr(trainer, "_update_ar_actor", ar_update)
    monkeypatch.setattr(trainer, "_update_actor", dit_update)
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda *args, **kwargs: _diffusion_batch(),
    )

    result = trainer._train_sampled_batch({}, {}, _batch_meta())

    assert result.partition_id == "train"
    assert calls == ["ar_infer", "dit_infer", "ar_update", "dit_update"]
    ar_scores = captured["ar"].batch["rm_scores"].reshape(-1)
    torch.testing.assert_close(ar_scores, torch.tensor([2.0, 0.0, 4.0, 2.0]))
    assert captured["ar"].batch["advantages"].shape == (4, 3)
    assert captured["dit"].batch["advantages"].shape == (8, 2)
    ar_group = captured["ar"].batch["advantages"][:2, 0]
    dit_group = captured["dit"].batch["advantages"][:4, 0]
    torch.testing.assert_close(ar_group.sum(), torch.tensor(0.0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dit_group.sum(), torch.tensor(0.0), atol=1e-5, rtol=1e-5)


def test_joint_step_accepts_async_ar_rm_scores_already_on_ar_rows(monkeypatch):
    """Async reward writes AR ``rm_scores`` into the side partition before the trainer step.

    Per-row TQ fields must stack to ``[B, 1]``. A nested ``[[score]]`` stacks to
    ``[B, 1, 1]``; the trainer collapses trailing singleton dims so Flow-GRPO still
    sees a 2-D outcome reward.
    """
    trainer = make_trainer(composite_overrides())
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    captured = {}

    # Simulate the historical TQ writer bug: stacked per-row [[score]] -> [B, 1, 1].
    buggy_ar_scores = torch.tensor([2.0, 0.0, 4.0, 2.0], dtype=torch.float32).view(4, 1, 1)

    def ar_infer(batch):
        return DataProto.from_dict(
            tensors={
                "old_log_probs": torch.zeros(len(batch), 3),
                "entropys": torch.zeros(len(batch), 3),
            }
        )

    def dit_infer(batch):
        return DataProto.from_dict(tensors={"old_log_probs": torch.zeros(len(batch), 2)})

    monkeypatch.setattr(trainer, "_balance_batch", lambda data, metrics, samples_per_prompt=None: data)
    monkeypatch.setattr(
        trainer,
        "_read_composite_ar_batch",
        lambda batch_meta, m, n: _ar_batch(rm_scores=buggy_ar_scores),
    )
    monkeypatch.setattr(trainer, "_compute_ar_old_log_prob", ar_infer)
    monkeypatch.setattr(trainer, "_compute_old_log_prob", dit_infer)
    monkeypatch.setattr(
        trainer,
        "_update_ar_actor",
        lambda batch: (captured.update(ar=batch) or DataProto.from_single_dict(data={}, meta_info={"metrics": {}})),
    )
    monkeypatch.setattr(
        trainer,
        "_update_actor",
        lambda batch: DataProto.from_single_dict(data={}, meta_info={"metrics": {"actor/loss": 0.0}}),
    )
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda *args, **kwargs: _diffusion_batch(),
    )

    trainer._train_sampled_batch({}, {}, _batch_meta())

    assert captured["ar"].batch["sample_level_rewards"].shape == (4, 1)
    assert captured["ar"].batch["advantages"].shape == (4, 3)


def test_ar_only_step_skips_dit_infer_and_update(monkeypatch):
    trainer = make_trainer(composite_overrides(freeze=True))
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=object())
    calls = []

    def ar_infer(batch):
        calls.append("ar_infer")
        return DataProto.from_dict(
            tensors={"old_log_probs": torch.zeros(len(batch), 3), "entropys": torch.zeros(len(batch), 3)}
        )

    def forbidden(_batch):
        raise AssertionError("AR-only training must not call the DiT engine")

    monkeypatch.setattr(trainer, "_balance_batch", lambda data, metrics, samples_per_prompt=None: data)
    monkeypatch.setattr(trainer, "_read_composite_ar_batch", lambda batch_meta, m, n: _ar_batch())
    monkeypatch.setattr(trainer, "_compute_ar_old_log_prob", ar_infer)
    monkeypatch.setattr(trainer, "_compute_old_log_prob", forbidden)
    monkeypatch.setattr(trainer, "_update_actor", forbidden)
    monkeypatch.setattr(
        trainer,
        "_update_ar_actor",
        lambda batch: (calls.append("ar_update") or DataProto.from_single_dict(data={}, meta_info={"metrics": {}})),
    )
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda *args, **kwargs: _diffusion_batch(),
    )

    trainer._train_sampled_batch({}, {}, _batch_meta())
    assert calls == ["ar_infer", "ar_update"]
    assert trainer.freeze_diffusion is True


@pytest.mark.parametrize("global_std", [True, False])
def test_composite_ar_pad_rows_do_not_shift_real_row_advantages(global_std):
    """``_balance_batch`` pad copies must not enter AR GRPO stats or carry nonzero advantages."""
    trainer = make_trainer(
        composite_overrides(
            f"algorithm.global_std={str(global_std).lower()}",
            "actor_rollout_ref.actor.ppo_mini_batch_size=2",
        )
    )
    dispatch = [DispatchInfo(dp_rank=rank, is_mp_src=True) for rank in range(4)]
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: dispatch)

    def ar_rollout_batch():
        return DataProto.from_dict(
            tensors={
                "rm_scores": torch.tensor([[1.0], [0.0], [0.5], [0.25], [0.75], [0.1]]),
                "old_log_probs": torch.zeros(6, 3),
                "responses": torch.zeros(6, 3, dtype=torch.long),
            },
            non_tensors={"uid": np.array(["p0", "p0", "p1", "p1", "p2", "p2"], dtype=object)},
        )

    expected = trainer._compute_ar_advantage(ar_rollout_batch()).batch["advantages"]
    # samples_per_prompt=m=2 -> actor_global_mini_batch_size=4; dp_size=4; 6%4=2 -> pad to 8.
    padded = trainer._balance_batch(ar_rollout_batch(), {}, samples_per_prompt=2)
    advantage_batch = trainer._compute_ar_advantage(padded)
    advantages = advantage_batch.batch["advantages"]

    torch.testing.assert_close(advantages[:6], expected)
    assert torch.all(advantages[6:] == 0.0)
    assert "_balance_is_pad" not in advantage_batch.non_tensor_batch


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["trainer.v1.trainer_mode=separate_async"], "trainer_mode=sync"),
        (["algorithm.rollout_correction.bypass_mode=true"], "bypass_mode"),
        (["actor_rollout_ref.actor.use_kl_loss=true"], "reference model"),
        (["actor_rollout_ref.model.lora_rank=8"], "lora.merge=true"),
        (
            ["omni_skip.old_log_prob.enable=true", "omni_skip.old_log_prob.steps=[1]"],
            "omni_skip.old_log_prob",
        ),
        (
            ["omni_skip.actor_update.enable=true", "omni_skip.actor_update.steps=[1]"],
            "omni_skip.actor_update",
        ),
        ([], "default_agent_loop=composite_single_turn_agent"),
        (
            [
                "+actor_rollout_ref.rollout.agent.agent_loop_manager_class="
                "verl_omni.agent_loop.composite_agent_loop.CompositeAgentLoopManager"
            ],
            "DiffusionAgentLoopManagerTQ",
        ),
    ],
)
def test_composite_v1_config_rejects_unsupported_modes(extra, match):
    overrides = [
        "algorithm.trainer_type=composite_policy_gradient",
        "actor_rollout_ref.model.train_ar=true",
        "actor_rollout_ref.model.model_type=diffusion_composite_model",
        "reward.reward_manager.name=MultiVisualRewardManager",
        "+reward.reward_functions.quality.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility",
        "+reward.reward_functions.quality.name=compute_score",
        *extra,
    ]
    if "default_agent_loop=composite_single_turn_agent" not in match:
        overrides.append("actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent")
    with pytest.raises(ValueError, match=match):
        make_trainer(overrides)


@pytest.mark.parametrize(
    "extra",
    [
        ["omni_skip.old_log_prob.enable=true", "omni_skip.old_log_prob.steps=[1]"],
        ["omni_skip.actor_update.enable=true", "omni_skip.actor_update.steps=[1]"],
    ],
)
def test_freeze_diffusion_allows_omni_skip_stage_roles(extra):
    """AR-only composite keeps one call per SkipManager role, so stage replay stays valid."""
    make_trainer([*composite_overrides(freeze=True), *extra])


def _launch_script(tmp_path, script):
    args_path = tmp_path / "args.txt"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$V1_TEST_ARGS"\n')
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "OUTPUT_DIR": str(tmp_path / "output"),
        "V1_TEST_ARGS": str(args_path),
        "WORKSPACE": str(tmp_path),
    }
    subprocess.run(["bash", str(script)], env=env, check=True, capture_output=True, text=True)
    argv = args_path.read_text().splitlines()
    overrides = {}
    for arg in argv:
        if "=" not in arg:
            continue
        key, value = arg.split("=", 1)
        overrides[key.lstrip("+")] = value
    overrides["__argv__"] = argv
    return overrides


def test_v1_scripts_run_with_composite_tq_manager(tmp_path):
    """Joint V1 DualGRPO recipe must set the composite trainer type and model_type together."""
    overrides = _launch_script(tmp_path, REPO_ROOT / "examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh")
    assert overrides["trainer.use_v1"] == "true"
    assert overrides["trainer.v1.trainer_mode"] == "sync"
    assert overrides["algorithm.trainer_type"] == "composite_policy_gradient"
    assert overrides["actor_rollout_ref.model.model_type"] == "diffusion_composite_model"
    assert overrides["actor_rollout_ref.model.train_ar"] == "True"
    assert overrides["actor_rollout_ref.rollout.agent.default_agent_loop"] == "composite_single_turn_agent"
    assert "actor_rollout_ref.rollout.agent.agent_loop_manager_class" not in overrides
    assert "verl_omni.trainer.main_diffusion_v1" in overrides["__argv__"]
    assert "actor_rollout_ref.model.freeze_diffusion" not in overrides
