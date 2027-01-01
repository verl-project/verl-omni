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

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn, tempflow_advantage
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.utils.misc.config import validate_config
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss


@pytest.mark.parametrize("smoke", [False, True])
def test_recipe_batches(tmp_path, smoke):
    root = Path(__file__).resolve().parents[3]
    recipe = root / "examples/tempflowgrpo_trainer/sd35/run_sd35_pickscore.sh"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\0" "$@"\n')
    python.chmod(0o755)
    variables = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    for name in ("MODEL_PATH", "PICKSCORE_MODEL_PATH", "PROCESSOR_PATH", "TRAIN_FILES", "VAL_FILES"):
        variables[name] = str(tmp_path / name)
    if smoke:
        variables.update(STEPS="2", PROMPTS="1", MINI_BATCH="1", AGENT_WORKERS="1", MICRO_BATCH="2", MAX_NUM_SEQS="4")
    result = subprocess.run(["bash", str(recipe)], env=variables, capture_output=True, text=True, check=True)
    command = result.stdout.rstrip("\0").split("\0")
    assert command[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    with initialize_config_dir(config_dir=str(root / "verl_omni/trainer/config"), version_base=None):
        recipe_cfg = compose(config_name="diffusion_trainer", overrides=command[2:])
    actor = recipe_cfg.actor_rollout_ref.actor
    rollout = recipe_cfg.actor_rollout_ref.rollout
    assert recipe_cfg.algorithm.adv_estimator == actor.diffusion_loss.loss_mode == "tempflow_grpo"
    assert rollout.algo.sde_window_seed is None and rollout.algo.sde_window_size == 1
    assert rollout.val_kwargs.algo.sde_window_range == [0, 1]
    assert (rollout.n, rollout.seed_group_size) == (24, 6)
    assert recipe_cfg.data.train_batch_size == (1 if smoke else 6)
    assert actor.ppo_mini_batch_size == (1 if smoke else 3)
    assert actor.ppo_micro_batch_size_per_gpu == (2 if smoke else 8)
    assert rollout.agent.num_workers == (1 if smoke else 3)
    assert rollout.max_num_seqs == (4 if smoke else 16)
    assert "max_num_seqs" not in rollout.engine_kwargs.vllm_omni
    assert recipe_cfg.trainer.total_training_steps == (2 if smoke else 10)
    assert actor.ppo_epochs == 1 and actor.use_kl_loss and actor.kl_loss_coef == 0.001
    assert recipe_cfg.trainer.n_gpus_per_node == 3 and recipe_cfg.reward.reward_model.n_gpus_per_node == 1
    validate_config(recipe_cfg)


@pytest.mark.parametrize(
    "key",
    [
        "algorithm.adv_estimator",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode",
    ],
)
def test_missing_groups(key):
    directory = Path(__file__).resolve().parents[3] / "verl_omni/trainer/config"
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        settings = compose("diffusion_trainer", overrides=[f"{key}=tempflow_grpo"])
    with pytest.raises(ValueError, match="seed_group_size"):
        validate_config(settings)


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("seed_type", ["integers", "scalars", "tensor"])
def test_shuffled_advantages(padded, seed_type):
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1Sync)
    trainer.config = OmegaConf.create({"algorithm": {"adv_estimator": "tempflow_grpo", "global_std": True}})
    seeds = torch.tensor([10, 20, 10, 10, 10, 10, 20, 10, 10, 10, 10])
    if seed_type != "tensor":
        rows = seeds.tolist() if seed_type == "integers" else list(seeds)
        seeds = np.fromiter(rows, dtype=object)
    batch = DataProto.from_single_dict(
        {
            "rm_scores": torch.tensor([1, 7, 5, 2, 3, 11, 7, 1, 3, 4, 99], dtype=torch.float32)[:, None],
            "all_timesteps": torch.tensor([8, 8, 4, 8, 8, 4, 8, 8, 8, 8, 8])[:, None],
            "uid": np.array(["a", "a", "a", "a", "a", "a", "a", "b", "b", "b", "a"], dtype=object),
            "initial_seed": seeds,
        }
    )
    if padded:
        batch.non_tensor_batch["_balance_is_pad"] = np.arange(11) == 10
    else:
        batch = batch[:10]
    result = trainer._compute_advantage(batch)
    unit = 1 / ((2 / 3) ** 0.5 + 1e-4)
    pair = 3 / 3.0001
    third = 1 / 3 / ((14 / 9) ** 0.5 + 1e-4)
    expected = [-unit, 0, -pair, 0, unit, pair, 0, -5 * third, third, 4 * third]
    if padded:
        expected.append(0)
    for field in ("advantages", "returns"):
        torch.testing.assert_close(result.batch[field], torch.tensor(expected)[:, None])


def test_constant_rewards():
    rewards = torch.full((7, 1), 22.3)
    seeds = np.array([10] * 6 + [20])
    advantages, _ = tempflow_advantage(rewards, np.array(["a"] * 7), seeds, torch.ones(7, 1))
    assert torch.count_nonzero(advantages) == 0


def test_step_groups():
    rewards = torch.tensor([[1.0], [2.0], [5.0], [9.0]])
    steps = torch.tensor([[900.0, 700.0], [900.0, 700.0], [900.0, 500.0], [900.0, 500.0]])
    advantages, _ = tempflow_advantage(rewards, np.array(["a"] * 4), np.array([10] * 4), steps)
    torch.testing.assert_close(advantages, torch.tensor([[-1.0], [1.0], [-1.0], [1.0]]), atol=1e-3, rtol=0)


@pytest.mark.parametrize("deferred", [False, True])
def test_policy_loss(deferred):
    actor = DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=4,
        diffusion_loss=DiffusionLossConfig(loss_mode="tempflow_grpo", clip_ratio=0.2, adv_clip_max=2.0),
        use_kl_loss=True,
        kl_loss_coef=0.001,
    )
    ratios = torch.tensor([1.6, 0.7, 1.1, 0.9])
    old = torch.tensor([-1.0, -1.0, -0.5, -0.5])
    current = (old + ratios.log()).requires_grad_()
    advantages = torch.tensor([3.0, -3.0, 1.0, -1.0])
    weights = torch.tensor([0.5, 1.0, 2.0, 0.5])
    batch = TensorDict(
        {
            "advantages": advantages,
            "old_log_probs": old,
            "rollout_is_weights": weights,
            "ref_prev_sample_mean": torch.zeros(4, 1, 2, 2),
        },
        batch_size=4,
    )
    tu.assign_non_tensor(batch, sp_size=1, defer_diffusion_metrics=deferred)
    predictions = {
        "log_probs": current,
        "prev_sample_mean": torch.arange(4.0).view(4, 1, 1, 1).expand(-1, 1, 2, 2),
        "std_dev_t": torch.full((4, 1, 1, 1), 0.5),
    }
    policy = get_diffusion_loss_fn("tempflow_grpo")(config=actor, model_output=predictions, data=batch)
    expected = (weights * torch.tensor([-2.4, 1.6, -1.1, 0.9])).mean()
    torch.testing.assert_close(policy.loss, expected)
    assert all(torch.is_tensor(value) == deferred for value in policy.metrics.values())
    total, _ = diffusion_loss(actor, predictions, batch)
    torch.testing.assert_close(total, expected + 0.001 * 7)
    total.backward()
    torch.testing.assert_close(current.grad, weights * torch.tensor([0.0, 0.0, -1.1, 0.9]) / 4)
