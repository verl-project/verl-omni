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
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.single_controller.base.worker import DispatchInfo

import verl_omni

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")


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
        "trainer.v1.sampler.drop_incomplete_groups=true",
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


def test_composite_group_must_hold_m_times_n_diffusion_rows():
    trainer = make_trainer(composite_overrides())
    meta = KVBatchMeta(
        partition_id="train",
        keys=["p0_0_0", "p0_1_0", "p0_2_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}] * 3,
    )
    with pytest.raises(ValueError, match="m \\* rollout.n = 4"):
        trainer._require_composite_group_counts(meta, m=2, n=2)


def test_drop_incomplete_composite_groups_keeps_full_prompts(monkeypatch):
    """Partial leftover rows from a failed write are cleared before the hard count check."""
    trainer = make_trainer(composite_overrides())
    cleared: list[tuple[list[str], str]] = []

    def _fake_clear(*, keys, partition_id):
        cleared.append((list(keys), partition_id))

    monkeypatch.setattr("verl_omni.trainer.diffusion.v1.trainer_base.tq.kv_clear", _fake_clear)
    meta = KVBatchMeta(
        partition_id="train",
        keys=[
            "p0_0_0",
            "p0_1_0",
            "p0_2_0",
            "p0_3_0",
            "p1_0_0",
            "p1_1_0",
            "p1_2_0",
        ],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}] * 4 + [{"gen_batch_seq": 0, "prompt_index": 1}] * 3,
    )
    kept = trainer._drop_incomplete_composite_groups(meta, m=2, n=2)
    assert kept.keys == ["p0_0_0", "p0_1_0", "p0_2_0", "p0_3_0"]
    assert trainer._require_composite_group_counts(kept, m=2, n=2) == ["p0"]
    assert ("p1_0_0", "p1_1_0", "p1_2_0", "p1") == tuple(cleared[0][0])
    assert cleared[0][1] == "train"
    assert cleared[1] == (["p1_0", "p1_1"], "ar")


def test_read_composite_ar_batch_unpacks_prescored_reward_extra_info(monkeypatch):
    """Pre-scored AR rows keep diagnostics in packed reward_extra_info; extract_reward needs columns."""
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import extract_reward

    trainer = make_trainer(composite_overrides())
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    packed = np.array(
        [
            {"reward/ar": 1.25, "reward/clap": 0.25},
            {"reward/ar": 0.5, "reward/clap": 0.75},
            {"reward/ar": 2.0, "reward/clap": 0.5},
            {"reward/ar": 3.0, "reward/clap": 1.0},
        ],
        dtype=object,
    )
    converted = DataProto.from_dict(
        tensors={
            "rm_scores": torch.tensor([[1.25], [0.5], [2.0], [3.0]]),
            "responses": torch.zeros(4, 3, dtype=torch.long),
            "prompts": torch.zeros(4, 2, dtype=torch.long),
        },
        non_tensors={"uid": np.array(["p0", "p0", "p1", "p1"], dtype=object), "reward_extra_info": packed},
    )
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda *args, **kwargs: converted,
    )

    ar_batch = trainer._read_composite_ar_batch(_batch_meta(), m=2, n=2)
    assert "reward_extra_info" not in ar_batch.non_tensor_batch
    assert ar_batch.meta_info["reward_extra_keys"] == ["reward/ar", "reward/clap"]
    _, extras = extract_reward(ar_batch)
    assert extras["reward/ar"].tolist() == pytest.approx([1.25, 0.5, 2.0, 3.0])
    assert extras["reward/clap"].tolist() == pytest.approx([0.25, 0.75, 0.5, 1.0])


def test_extend_aligned_reward_extra_infos_pads_sparse_diagnostic_columns():
    """Optional diagnostics that appear in only some validation batches must stay sample-aligned."""
    from collections import defaultdict

    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

    extras: dict[str, list] = defaultdict(list)
    extras["reward"].extend([1.0, 2.0])
    PolicyGradientDiffusionTrainerV1._extend_aligned_reward_extra_infos(
        extras,
        {"reward/ar": [1.0, 2.0], "reward/ar/errors": [1, 0]},
        num_rows=2,
    )
    extras["reward"].extend([3.0, 4.0])
    PolicyGradientDiffusionTrainerV1._extend_aligned_reward_extra_infos(
        extras,
        {"reward/ar": [3.0, 4.0]},
        num_rows=2,
    )
    extras["reward"].extend([5.0])
    PolicyGradientDiffusionTrainerV1._extend_aligned_reward_extra_infos(
        extras,
        {"reward/ar": [5.0], "reward/clap": [0.5]},
        num_rows=1,
    )

    assert len(extras["reward"]) == 5
    assert extras["reward/ar"] == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])
    assert extras["reward/ar/errors"] == [1, 0, None, None, None]
    assert extras["reward/clap"] == [None, None, None, None, 0.5]


def test_collect_composite_validation_ar_keeps_sparse_extras_aligned(monkeypatch):
    from collections import defaultdict

    trainer = make_trainer(composite_overrides())
    trainer.tokenizer = SimpleNamespace(pad_token_id=0, decode=lambda *_args, **_kwargs: "prompt")

    batches = [
        DataProto.from_dict(
            tensors={
                "rm_scores": torch.tensor([[1.0], [2.0]]),
                "prompts": torch.zeros(2, 2, dtype=torch.long),
                "responses": torch.zeros(2, 3, dtype=torch.long),
            },
            non_tensors={
                "uid": np.array(["p0", "p0"], dtype=object),
                "reward/ar": np.array([1.0, 2.0]),
                "reward/ar/errors": np.array([1, 0]),
            },
            meta_info={"reward_extra_keys": ["reward/ar", "reward/ar/errors"]},
        ),
        DataProto.from_dict(
            tensors={
                "rm_scores": torch.tensor([[3.0], [4.0]]),
                "prompts": torch.zeros(2, 2, dtype=torch.long),
                "responses": torch.zeros(2, 3, dtype=torch.long),
            },
            non_tensors={
                "uid": np.array(["p1", "p1"], dtype=object),
                "reward/ar": np.array([3.0, 4.0]),
            },
            meta_info={"reward_extra_keys": ["reward/ar"]},
        ),
    ]
    batch_iter = iter(batches)
    monkeypatch.setattr(trainer, "_read_composite_ar_batch", lambda *_args, **_kwargs: next(batch_iter))
    monkeypatch.setattr(trainer, "_clear_composite_ar_rows", lambda *_args, **_kwargs: None)

    ar_reward_extra_infos_dict: dict[str, list] = defaultdict(list)
    ar_sample_uids: list = []
    for _ in range(2):
        trainer._collect_composite_validation_ar(
            data=DataProto(),
            batch_meta=_batch_meta(),
            ar_sample_inputs=[],
            ar_sample_outputs=[],
            ar_sample_gts=[],
            ar_sample_scores=[],
            ar_sample_turns=[],
            ar_sample_uids=ar_sample_uids,
            ar_data_sources=[],
            ar_reward_extra_infos_dict=ar_reward_extra_infos_dict,
        )

    assert ar_sample_uids == ["p0", "p0", "p1", "p1"]
    assert len(ar_reward_extra_infos_dict["reward"]) == 4
    assert ar_reward_extra_infos_dict["reward/ar"] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert ar_reward_extra_infos_dict["reward/ar/errors"] == [1, 0, None, None]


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
    """``_balance_batch`` pad copies must not enter AR GRPO stats, advantages, or token-mean denom."""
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
                "response_mask": torch.ones(6, 3, dtype=torch.long),
            },
            non_tensors={"uid": np.array(["p0", "p0", "p1", "p1", "p2", "p2"], dtype=object)},
        )

    unpadded = ar_rollout_batch()
    real_token_count = int(unpadded.batch["response_mask"].sum().item())
    expected = trainer._compute_ar_advantage(unpadded).batch["advantages"]
    # samples_per_prompt=m=2 -> actor_global_mini_batch_size=4; dp_size=4; 6%4=2 -> pad to 8.
    padded = trainer._balance_batch(ar_rollout_batch(), {}, samples_per_prompt=2)
    assert len(padded) == 8
    assert int(padded.batch["response_mask"].sum().item()) == real_token_count + 2 * 3
    advantage_batch = trainer._compute_ar_advantage(padded)
    advantages = advantage_batch.batch["advantages"]
    response_mask = advantage_batch.batch["response_mask"]

    torch.testing.assert_close(advantages[:6], expected)
    assert torch.all(advantages[6:] == 0.0)
    assert torch.equal(response_mask[:6], torch.ones(6, 3, dtype=torch.long))
    assert torch.all(response_mask[6:] == 0)
    # Engine reassigns batch_num_tokens from response_mask; pad copies must not grow it.
    assert int(response_mask.sum().item()) == real_token_count
    assert "_balance_is_pad" not in advantage_batch.non_tensor_batch


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (["trainer.v1.trainer_mode=separate_async"], "trainer_mode=sync"),
        (["algorithm.rollout_correction.bypass_mode=true"], "bypass_mode"),
        (["trainer.v1.sampler.drop_incomplete_groups=false"], "drop_incomplete_groups"),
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
        (
            ["skip.rollout_tq.enable=true", "skip.rollout_tq.steps=[1]"],
            "skip.rollout_tq",
        ),
        (
            [
                "actor_rollout_ref.model.freeze_diffusion=true",
                "actor_rollout_ref.rollout.load_format=safetensors",
                "skip.rollout_tq.enable=true",
                "skip.rollout_tq.steps=[1]",
            ],
            "skip.rollout_tq",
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
        "trainer.v1.sampler.drop_incomplete_groups=true",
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
