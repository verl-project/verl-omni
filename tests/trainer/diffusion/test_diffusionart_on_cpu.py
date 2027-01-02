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
"""CPU tests for the DiffusionART loss wiring, actor-batch preparation and config validation.

The loss reads cached ODE states, a per-prompt guidance tensor and the next flow time from
the batch; a wrong gather, a guidance assigned to the wrong prompt, or a config that silently falls
back to a stochastic rollout would train without any error. These tests pin the batch contract and
the start-up validation to what the Qwen-Image adapter hooks and the recipe assume.
"""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu

import verl_omni
from verl_omni.trainer.config.algorithm import DiffusionAlgoConfig
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss, get_diffusion_loss_fn
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss

C, H, W = 4, 3, 3


def make_actor(**loss_kwargs) -> DiffusionActorConfig:
    loss_cfg = DiffusionLossConfig(loss_mode="diffusion_art", **loss_kwargs)
    return DiffusionActorConfig(strategy="fsdp2", rollout_n=1, diffusion_loss=loss_cfg)


def make_inputs(batch=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    old = torch.randn(batch, C, H, W, generator=generator)
    raw = torch.randn(batch, C, H, W, generator=generator)
    guidance = raw / raw.flatten(1).square().mean(dim=1).sqrt()[:, None, None, None]
    t = torch.linspace(1.0, 0.1, batch)
    return {
        "forward_prediction": (old + 0.01 * torch.randn(batch, C, H, W, generator=generator)).requires_grad_(True),
        "old_prediction": old,
        "t_expanded": t.view(batch, 1, 1, 1),
        "art_guidance": guidance,
        "sigma_next": (t - 0.1).clamp_min(0.0),
    }


def run_loss(inputs, **loss_kwargs):
    model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
    data = TensorDict(
        {key: inputs[key] for key in DiffusionARTLoss.required_data_keys}, batch_size=[len(inputs["sigma_next"])]
    )
    return get_diffusion_loss_fn("diffusion_art")(
        config=make_actor(**loss_kwargs), model_output=model_output, data=data
    )


def test_registry_and_contract():
    loss_fn = get_diffusion_loss_fn("diffusion_art")
    assert isinstance(loss_fn, DiffusionARTLoss)
    assert loss_fn.uses_old_adapter and not loss_fn.requires_whole_groups
    assert DiffusionLossConfig(loss_mode="diffusion_art").art_mask_threshold == 1e-5


def test_loss_matches_the_pure_function_and_reports_metrics():
    inputs = make_inputs()
    result = run_loss(inputs, art_guidance_gain=0.5, art_mask_threshold=1e-3)
    terms = DiffusionARTLoss.loss_terms(
        inputs["forward_prediction"],
        inputs["old_prediction"],
        inputs["art_guidance"],
        inputs["t_expanded"].flatten(),
        inputs["sigma_next"],
        guidance_gain=0.5,
        mask_threshold=1e-3,
    )
    torch.testing.assert_close(result.loss, terms["per_item_loss"].mean())
    for key in (
        "actor/policy_loss",
        "actor/unmasked_loss",
        "actor/active_frac",
        "actor/mask_frac",
        "actor/outward_frac",
        "actor/old_deviate",
        "actor/movement_score",
        "actor/guidance_rms",
        "actor/total_loss",
    ):
        assert key in result.metrics, key
    assert result.metrics["actor/active_frac"] == 1.0
    assert result.metrics["actor/anchor_frac"] == 0.0
    assert result.metrics["actor/guidance_rms"] == pytest.approx(1.0, rel=1e-5)


def test_loss_restores_anchor_rows_toward_old():
    inputs = make_inputs()
    inputs["art_guidance"][1] = 0.0  # pairwise tie: no guidance
    anchor = torch.tensor([False, True, False, False])
    model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
    data = TensorDict(
        {"art_guidance": inputs["art_guidance"], "sigma_next": inputs["sigma_next"], "art_anchor": anchor},
        batch_size=[4],
    )
    result = get_diffusion_loss_fn("diffusion_art")(config=make_actor(), model_output=model_output, data=data)
    (grad,) = torch.autograd.grad(result.loss, inputs["forward_prediction"])
    assert result.metrics["actor/anchor_frac"] == pytest.approx(0.25)
    assert torch.count_nonzero(grad[1]) > 0  # anchor row trains (toward v_old)
    drift = inputs["forward_prediction"][1].detach() - inputs["old_prediction"][1]
    torch.testing.assert_close(grad[1], 2 * inputs["t_expanded"].flatten()[1] * drift / (4 * C * H * W))


def test_loss_accepts_full_shape_t_expanded_and_requires_its_inputs():
    inputs = make_inputs()
    inputs["t_expanded"] = inputs["t_expanded"].expand(-1, C, H, W)
    assert torch.isfinite(run_loss(inputs).loss)
    with pytest.raises(KeyError, match="art_guidance"):
        get_diffusion_loss_fn("diffusion_art")(
            config=make_actor(),
            model_output={key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys},
            data=TensorDict({"sigma_next": inputs["sigma_next"]}, batch_size=[4]),
        )


def test_through_the_worker_loss_entry_point_divides_by_gradient_accumulation():
    inputs = make_inputs()
    data = TensorDict({key: inputs[key] for key in DiffusionARTLoss.required_data_keys}, batch_size=[4])
    tu.assign_non_tensor(data, gradient_accumulation_steps=4, sp_size=1)
    model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
    loss, metrics = diffusion_loss(make_actor(), model_output, data)
    torch.testing.assert_close(loss, run_loss(inputs).loss / 4)
    assert "actor/mask_frac" in metrics


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"art_guidance_gain": 0.0}, "art_guidance_gain.*positive"),
        ({"art_mask_threshold": 0.0}, "art_mask_threshold.*positive"),
        ({"art_reference_noise_level": 0.0}, "art_reference_noise_level.*positive"),
    ],
)
def test_invalid_loss_config_values_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiffusionLossConfig(loss_mode="diffusion_art", **kwargs)


def test_algorithm_config_exposes_art_knobs():
    cfg = DiffusionAlgoConfig()
    assert cfg.art_pairwise_reward is False and cfg.art_exclude_final_step is True
    assert cfg.art_split_groups_across_updates is True and cfg.art_restore_zero_signal is False
    assert cfg.art_timestep_selection == "configured"
    with pytest.raises(ValueError, match="art_timestep_selection"):
        DiffusionAlgoConfig(art_timestep_selection="first")


def make_rollout_batch(uid, num_steps=5, seed=0):
    generator = torch.Generator().manual_seed(seed)
    batch_size = len(uid)
    schedule = torch.linspace(1000.0, 200.0, num_steps)
    return DataProto.from_dict(
        tensors={
            "all_latents": torch.randn(batch_size, num_steps + 1, C, H, W, generator=generator),
            "all_timesteps": schedule.expand(batch_size, -1).clone(),
            "all_log_probs": torch.zeros(batch_size, num_steps),
            "prompt_embeds": torch.zeros(batch_size, 7, 8),
        },
        non_tensors={"uid": np.array(uid, dtype=object)},
    )


def make_config(**algorithm_kwargs):
    algorithm = SimpleNamespace(
        norm_adv_by_std_in_grpo=True,
        global_std=True,
        timestep_fraction=1.0,
        art_pairwise_reward=False,
        art_exclude_final_step=False,
    )
    reward = algorithm_kwargs.pop("reward", None)
    for key, value in algorithm_kwargs.items():
        setattr(algorithm, key, value)
    algorithm.get = lambda key, default=None: getattr(algorithm, key, default)
    actor = SimpleNamespace(data_loader_seed=42)
    return SimpleNamespace(algorithm=algorithm, actor_rollout_ref=SimpleNamespace(actor=actor), reward=reward)


def test_prepare_actor_batch_writes_cached_states_and_shared_guidance():
    uid = ["b", "a", "b", "a", "c", "c"]
    batch = make_rollout_batch(uid)
    all_latents = batch.batch["all_latents"].clone()
    all_timesteps = batch.batch["all_timesteps"].clone()
    rewards = torch.tensor([0.1, 0.9, 0.3, 0.5, 0.2, 0.2])

    result = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_config())

    num_steps = all_timesteps.shape[1]
    assert result.batch["train_latents"].shape == (6, num_steps, C, H, W)
    assert result.batch["train_timesteps"].shape == (6, num_steps)
    assert result.batch["art_guidance"].shape == (6, C, H, W)
    assert "all_latents" not in result.batch.keys() and "all_log_probs" not in result.batch.keys()
    assert "prompt_embeds" in result.batch.keys()
    torch.testing.assert_close(result.batch["latents_clean"], all_latents[:, -1])

    # Every selected state is the latent the rollout visited at the selected timestep, and the next
    # timestep follows the schedule (0 after the last step).
    for row in range(6):
        for slot in range(num_steps):
            step = (all_timesteps[row] == result.batch["train_timesteps"][row, slot]).nonzero().item()
            torch.testing.assert_close(result.batch["train_latents"][row, slot], all_latents[row, step])
            expected_next = all_timesteps[row, step + 1] if step + 1 < num_steps else torch.tensor(0.0)
            assert result.batch["train_timesteps_next"][row, slot] == expected_next
    assert sorted(result.batch["train_timesteps"][0].tolist()) == sorted(all_timesteps[0].tolist())

    guidance = result.batch["art_guidance"]
    torch.testing.assert_close(guidance[0], guidance[2])  # same prompt "b"
    torch.testing.assert_close(guidance[1], guidance[3])  # same prompt "a"
    assert torch.count_nonzero(guidance[4]) == 0 and torch.count_nonzero(guidance[5]) == 0  # constant rewards
    assert guidance[0].square().mean().sqrt().item() == pytest.approx(1.0, rel=1e-5)
    assert result.batch["advantages"].shape == (6, num_steps)
    assert result.batch["sample_level_rewards"].shape == (6, num_steps)


def test_prepare_actor_batch_subsamples_states_and_supports_pairwise_labels():
    uid = ["a", "a", "a", "a"]
    batch = make_rollout_batch(uid, num_steps=6)
    rewards = torch.tensor([0.9, 0.1, 0.4, 0.6])
    result = DiffusionARTLoss.prepare_actor_batch(
        batch, rewards, make_config(timestep_fraction=0.5, art_pairwise_reward=True)
    )
    assert result.batch["train_latents"].shape == (4, 3, C, H, W)
    assert result.batch["train_timesteps"].shape == (4, 3)
    assert result.batch["art_guidance"][0].square().mean().sqrt().item() == pytest.approx(1.0, rel=1e-5)


def test_prepare_actor_batch_excludes_the_final_ode_position_by_default():
    batch = make_rollout_batch(["a", "a", "a", "a"], num_steps=5)
    schedule = batch.batch["all_timesteps"][0].clone()
    result = DiffusionARTLoss.prepare_actor_batch(
        batch, torch.tensor([0.1, 0.2, 0.3, 0.4]), make_config(art_exclude_final_step=True)
    )
    assert result.batch["train_timesteps"].shape == (4, 4)
    assert schedule[-1] not in result.batch["train_timesteps"][0]


def test_prepare_actor_batch_draws_a_fresh_state_subset_per_rollout():
    """timestep_fraction < 1: the subset changes with global_steps and is reproducible for the same step."""
    uid = ["a", "a", "a", "a"]
    rewards = torch.tensor([0.1, 0.2, 0.3, 0.4])

    def selection(step):
        batch = make_rollout_batch(uid, num_steps=8)
        batch.meta_info["global_steps"] = step
        result = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_config(timestep_fraction=0.5))
        return result.batch["train_timesteps"]

    first, second, first_again = selection(1), selection(2), selection(1)
    assert first.shape == (4, 4)
    torch.testing.assert_close(first, first_again)
    assert not torch.equal(first, second)
    # Without global_steps the uids (fresh every rollout) seed the draw deterministically.
    batch = make_rollout_batch(uid, num_steps=8)
    once = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_config(timestep_fraction=0.5)).batch[
        "train_timesteps"
    ]
    again = DiffusionARTLoss.prepare_actor_batch(
        make_rollout_batch(uid, num_steps=8), rewards, make_config(timestep_fraction=0.5)
    )
    torch.testing.assert_close(once, again.batch["train_timesteps"])


def test_prepare_actor_batch_pairwise_marks_ties_as_restore_anchors():
    uid = ["a", "a", "a", "a", "b", "b", "b", "b"]
    batch = make_rollout_batch(uid)
    # Group a: whichever random pairing is drawn, exactly one pair ties (0.9 vs 0.9) and one is decided.
    rewards = torch.tensor([0.9, 0.9, 0.9, 0.1, 0.3, 0.3, 0.3, 0.3])
    result = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_config(art_pairwise_reward=True))
    anchor = result.batch["art_anchor"]
    guidance = result.batch["art_guidance"]
    assert anchor.shape == (8,)
    decided = ~anchor
    # Tie rows carry no guidance but are anchors; decided rows share the prompt's unit-RMS direction.
    assert torch.count_nonzero(guidance[anchor]) == 0
    assert guidance[decided].flatten(1).square().mean(dim=1).sqrt().allclose(torch.ones(int(decided.sum())), atol=1e-5)
    assert anchor[:4].sum() == 2 and anchor[4:].all()  # group b is all ties -> all anchors (batch has decided pairs)


def make_post_rollout_batch(uid, step=3):
    """What the trainer hands prepare_actor_batch: trajectory tensors, tokenizer fields, per-sample
    ``global_steps`` stamped by the rollout strategy and reward-manager extra infos."""
    batch = make_rollout_batch(uid)
    batch_size = len(uid)
    extra = DataProto.from_dict(
        tensors={
            "input_ids": torch.zeros(batch_size, 4, dtype=torch.long),
            "attention_mask": torch.ones(batch_size, 4, dtype=torch.long),
        },
        non_tensors={
            "reward/ocr": np.linspace(0.1, 0.9, batch_size, dtype=np.float32),
            "extra_info": np.array([{"index": i // 3} for i in range(batch_size)], dtype=object),
            "data_source": np.array(["ocr"] * batch_size, dtype=object),
            "global_steps": np.array([step] * batch_size, dtype=object),
        },
    )
    return batch.union(extra)


def test_prepared_batch_converts_to_the_worker_tensordict():
    """The real driver->worker conversion must accept everything prepare_actor_batch adds (no key collisions)."""
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import _to_diffusion_worker_tensordict

    batch = make_post_rollout_batch(["a", "a", "a", "b", "b", "b"], step=3)
    rewards = torch.as_tensor(batch.non_tensor_batch["reward/ocr"])
    result = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_config(art_restore_zero_signal=True))
    td = _to_diffusion_worker_tensordict(result)
    assert {"art_guidance", "art_anchor", "train_latents", "train_timesteps_next"} <= set(td.keys())
    assert "global_steps" not in result.meta_info


def test_step_is_read_from_the_per_sample_rollout_field():
    uid = ["a", "a", "a", "b", "b", "b"]
    batch = make_post_rollout_batch(uid, step=11)
    assert DiffusionARTLoss._global_step(batch) == 11
    assert DiffusionARTLoss._step_seed(batch, 42) == 53
    without = make_rollout_batch(uid)
    assert DiffusionARTLoss._global_step(without) is None
    # The v1 agent loop forwards only min/max_global_steps (the weight version the rollout started on).
    without.non_tensor_batch["min_global_steps"] = np.array([None, 7, 7, 7, 7, 7], dtype=object)
    assert DiffusionARTLoss._global_step(without) == 7


def test_loss_metric_key_set_is_identical_across_micro_batches():
    """dp aggregation needs the same keys (one value each) on every micro batch and rank: empty buckets and
    all-inactive batches must still emit every key (0.0 + n_items_<bucket> = 0)."""

    def run(inputs):
        model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
        data = TensorDict({"art_guidance": inputs["art_guidance"], "sigma_next": inputs["sigma_next"]}, batch_size=[4])
        return get_diffusion_loss_fn("diffusion_art")(config=make_actor(), model_output=model_output, data=data).metrics

    normal = run(make_inputs())  # t = 1.0, 0.7, 0.4, 0.1 -> every bucket populated
    one_bucket = make_inputs()
    one_bucket["t_expanded"] = torch.full((4, 1, 1, 1), 0.9)  # only t_high populated
    one_bucket["sigma_next"] = torch.full((4,), 0.8)
    inactive = make_inputs()
    inactive["art_guidance"] = torch.zeros_like(inactive["art_guidance"])  # every group inactive
    for other in (run(one_bucket), run(inactive)):
        assert set(other) == set(normal)
        assert all(isinstance(v, float) for v in other.values())
    empty = run(one_bucket)
    assert empty["actor/n_items_t_low"] == 0.0 and empty["actor/mask_frac_t_low"] == 0.0
    assert empty["actor/n_items_t_high"] == 4.0
    assert run(inactive)["actor/n_items_t_high"] == 0.0 and run(inactive)["actor/active_frac"] == 0.0


def test_prepare_actor_batch_rejects_missing_or_truncated_trajectories():
    batch = make_rollout_batch(["a", "a"])
    with pytest.raises(ValueError, match="all_latents"):
        DiffusionARTLoss.prepare_actor_batch(
            DataProto.from_dict(
                tensors={"all_timesteps": batch.batch["all_timesteps"]},
                non_tensors={"uid": np.array(["a", "a"], dtype=object)},
            ),
            torch.tensor([0.0, 1.0]),
            make_config(),
        )
    truncated = make_rollout_batch(["a", "a"])
    truncated.batch["all_latents"] = truncated.batch["all_latents"][:, 1:]
    with pytest.raises(ValueError, match="full ODE trajectory"):
        DiffusionARTLoss.prepare_actor_batch(truncated, torch.tensor([0.0, 1.0]), make_config())


def compose_trainer_config(overrides):
    config_dir = Path(verl_omni.__file__).parent / "trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


ART_OVERRIDES = [
    "data.train_batch_size=24",
    "algorithm.trainer_type=direct_preference",
    "algorithm.sample_source=online",
    "actor_rollout_ref.model.algorithm=diffusion_art",
    "actor_rollout_ref.model.model_type=diffusion_nft_model",
    "actor_rollout_ref.model.lora_rank=64",
    'actor_rollout_ref.model.policy_state_adapters=["default","old"]',
    "actor_rollout_ref.actor.ppo_mini_batch_size=12",
    "actor_rollout_ref.rollout.rollout_adapter=old",
    "actor_rollout_ref.rollout.algo.noise_level=0.0",
    "actor_rollout_ref.rollout.n=8",
    "algorithm.old_policy_decay_schedule=copy",
    "algorithm.old_policy_update_interval=1",
    "trainer.v1.sampler.drop_incomplete_groups=true",
]


def test_validate_trainer_config_accepts_the_recipe_and_cascades_the_algorithm_name(caplog):
    config = compose_trainer_config(ART_OVERRIDES)
    assert config.actor_rollout_ref.actor.diffusion_loss.loss_mode == "diffusion_art"
    with caplog.at_level(logging.WARNING):
        DiffusionARTLoss.validate_trainer_config(config)
    assert "two disjoint updates" not in caplog.text


def test_validate_trainer_config_warns_on_a_single_update_per_rollout(caplog):
    config = compose_trainer_config(ART_OVERRIDES + ["actor_rollout_ref.actor.ppo_mini_batch_size=24"])
    with caplog.at_level(logging.WARNING):
        DiffusionARTLoss.validate_trainer_config(config)
    assert "two disjoint updates" in caplog.text


@pytest.mark.parametrize(
    "override, match",
    [
        ("actor_rollout_ref.rollout.rollout_adapter=default", "rollout_adapter must be old"),
        ("actor_rollout_ref.rollout.algo.noise_level=0.7", "noise_level must be 0.0"),
        ("actor_rollout_ref.rollout.algo.noise_level=null", "noise_level must be 0.0"),
        ("actor_rollout_ref.rollout.calculate_log_probs=true", "calculate_log_probs must be False"),
        ("actor_rollout_ref.model.lora_rank=0", "lora_rank must be > 0"),
        ('actor_rollout_ref.model.policy_state_adapters=["default"]', 'policy_state_adapters must include "old"'),
        ("actor_rollout_ref.rollout.algo.sde_window_size=2", "sde_window_size must be null"),
        ("actor_rollout_ref.actor.use_kl_loss=true", "use_kl_loss must be False"),
        ("actor_rollout_ref.actor.enable_timestep_staging=true", "enable_timestep_staging must be False"),
        ("algorithm.train_timestep_count=3", "only used by the dgpo, awm and crd losses"),
        ("actor_rollout_ref.model.algorithm=dgpo", "model.algorithm must be diffusion_art"),
        ("actor_rollout_ref.model.model_type=diffusion_dpo_model", "model_type must be diffusion_nft_model"),
        ("algorithm.old_policy_decay_schedule=linear_to_0_5", "old_policy_decay_schedule must be copy"),
        ("algorithm.old_policy_decay=0.5", "old_policy_decay must be null or 0.0"),
        ("algorithm.old_policy_update_interval=2", "old_policy_update_interval must be 1"),
        ("actor_rollout_ref.actor.ppo_epochs=2", "ppo_epochs must be 1"),
        ("actor_rollout_ref.rollout.n=1", "rollout.n must be >= 2"),
        ("actor_rollout_ref.model.pipeline.true_cfg_scale=2.0", "true_cfg_scale=2.0 must equal"),
    ],
)
def test_validate_trainer_config_rejects_unsupported_settings(override, match):
    config = compose_trainer_config(ART_OVERRIDES + [override])
    with pytest.raises(ValueError, match=match):
        DiffusionARTLoss.validate_trainer_config(config)


def test_validate_trainer_config_rejects_the_default_engine():
    overrides = [o for o in ART_OVERRIDES if not o.startswith("actor_rollout_ref.model.model_type=")]
    config = compose_trainer_config(overrides)
    assert config.actor_rollout_ref.model.model_type == "diffusion_model"
    with pytest.raises(ValueError, match="model_type must be diffusion_nft_model"):
        DiffusionARTLoss.validate_trainer_config(config)


@pytest.mark.parametrize(
    "n, mini, micro, gpus, ok",
    [
        (8, 16, 16, 8, True),  # 16 samples per rank, one micro batch of 16
        (2, 16, 16, 8, False),  # 4 samples per rank, micro 16 -> engine assertion
        (2, 16, 2, 8, True),  # K=2 fix: 4 samples per rank = 2 micro batches of 2
        (2, 16, 4, 8, True),  # also valid: one micro batch of 4
        (2, 16, 3, 8, False),  # 4 samples per rank not divisible by 3
        (4, 3, 1, 8, False),  # 12 samples not divisible by dp 8
    ],
)
def test_validate_trainer_config_checks_per_rank_micro_batching(n, mini, micro, gpus, ok):
    overrides = [
        o
        for o in ART_OVERRIDES
        if not o.startswith(("actor_rollout_ref.rollout.n=", "actor_rollout_ref.actor.ppo_mini_batch_size="))
    ]
    overrides += [
        f"actor_rollout_ref.rollout.n={n}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={mini}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={micro}",
        f"trainer.n_gpus_per_node={gpus}",
        "trainer.nnodes=1",
        f"data.train_batch_size={2 * mini}",
    ]
    config = compose_trainer_config(overrides)
    if ok:
        DiffusionARTLoss.validate_trainer_config(config)
    else:
        with pytest.raises(ValueError, match="divisible by"):
            DiffusionARTLoss.validate_trainer_config(config)


def test_validate_trainer_config_rejects_paired_preference():
    """The trainers double the mini batch for algorithm.paired_preference, which the per-rank micro-batching check
    does not model; DiffusionART's pairwise variant is algorithm.art_pairwise_reward."""
    config = compose_trainer_config(ART_OVERRIDES + ["algorithm.paired_preference=true"])
    with pytest.raises(ValueError, match="paired_preference"):
        DiffusionARTLoss.validate_trainer_config(config)


@pytest.mark.parametrize("n, ok", [(2, True), (4, True), (3, False), (5, False)])
def test_validate_trainer_config_rejects_odd_groups_for_pairwise(n, ok):
    """Pairwise ART splits each group into disjoint win/lose pairs, so an odd rollout.n must fail at start-up,
    not after the first full rollout."""
    overrides = [o for o in ART_OVERRIDES if not o.startswith("actor_rollout_ref.rollout.n=")]
    overrides += [f"actor_rollout_ref.rollout.n={n}", "algorithm.art_pairwise_reward=true"]
    config = compose_trainer_config(overrides)
    if ok:
        DiffusionARTLoss.validate_trainer_config(config)
    else:
        with pytest.raises(ValueError, match="must be even with algorithm.art_pairwise_reward"):
            DiffusionARTLoss.validate_trainer_config(config)


def make_trainer_config(mini_prompts, n, gpus, **algorithm_kwargs):
    """A DictConfig with what prepare_actor_batch reads for the per-prompt update split."""
    algorithm = {
        "norm_adv_by_std_in_grpo": True,
        "global_std": True,
        "timestep_fraction": 1.0,
        "art_pairwise_reward": False,
        "art_exclude_final_step": False,
        **algorithm_kwargs,
    }
    return OmegaConf.create(
        {
            "algorithm": algorithm,
            "actor_rollout_ref": {
                "actor": {"data_loader_seed": 42, "ppo_mini_batch_size": mini_prompts, "shuffle": False},
                "rollout": {"n": n},
            },
            "trainer": {"n_gpus_per_node": gpus, "nnodes": 1},
        }
    )


def test_prepare_actor_batch_splits_every_prompt_across_the_two_updates():
    """Reference (2026-10-17): each update gets n / 2 trajectories of every prompt, not all n of half the prompts."""
    uid = ["a"] * 4 + ["b"] * 4
    batch = make_rollout_batch(uid)
    endpoints = batch.batch["all_latents"][:, -1].clone()
    rewards = torch.tensor([0.1, 0.9, 0.3, 0.5, 0.2, 0.8, 0.4, 0.6])
    result = DiffusionARTLoss.prepare_actor_batch(batch, rewards, make_trainer_config(mini_prompts=1, n=4, gpus=1))
    order = [0, 1, 4, 5, 2, 3, 6, 7]
    assert list(result.non_tensor_batch["uid"]) == [uid[i] for i in order]
    # Rows move whole: every tensor still belongs to its own trajectory.
    torch.testing.assert_close(result.batch["latents_clean"], endpoints[order])
    torch.testing.assert_close(result.batch["sample_level_rewards"][:, 0], rewards[order])
    first_update, second_update = result.non_tensor_batch["uid"][:4], result.non_tensor_batch["uid"][4:]
    assert sorted(first_update) == sorted(second_update) == ["a", "a", "b", "b"]


@pytest.mark.parametrize(
    "mini_prompts, gpus, split, reordered",
    [
        (1, 1, True, True),
        (1, 1, False, False),  # disabled
        (2, 1, True, False),  # one update per rollout batch
        (1, 2, True, False),  # one prompt per rank is already split across that rank's two mini batches
    ],
)
def test_prepare_actor_batch_split_applies_only_with_several_updates(mini_prompts, gpus, split, reordered):
    uid = ["a"] * 4 + ["b"] * 4
    config = make_trainer_config(mini_prompts=mini_prompts, n=4, gpus=gpus, art_split_groups_across_updates=split)
    result = DiffusionARTLoss.prepare_actor_batch(make_rollout_batch(uid), torch.linspace(0, 1, 8), config)
    assert (list(result.non_tensor_batch["uid"]) != uid) == reordered


@pytest.mark.parametrize("gpus", [1, 2, 4])
def test_split_survives_the_rank_dispatch_and_the_worker_mini_batch_iterator(gpus):
    """The reordered batch goes through the real split: contiguous ``DataProto.chunk`` across ranks, then the
    worker's sequential ``make_iterator``. Every optimizer update must see n / updates trajectories of each
    prompt, on every rank and in total."""
    from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
        _to_diffusion_worker_tensordict,
        group_index_from_uid,
    )

    prompts, n, mini_prompts = 4, 8, 2
    updates = prompts // mini_prompts
    uid = [name for name in "abcd" for _ in range(n)]
    config = make_trainer_config(mini_prompts=mini_prompts, n=n, gpus=gpus)
    result = DiffusionARTLoss.prepare_actor_batch(make_rollout_batch(uid), torch.linspace(0, 1, prompts * n), config)
    result.batch["group"] = group_index_from_uid(result.non_tensor_batch["uid"])[0]

    per_update = [torch.zeros(prompts, dtype=torch.long) for _ in range(updates)]
    for rank, chunk in enumerate(result.chunk(chunks=gpus)):
        mini_batches = tu.make_iterator(
            _to_diffusion_worker_tensordict(chunk),
            mini_batch_size=mini_prompts * n // gpus,
            epochs=1,
            seed=42 + rank,
            dataloader_kwargs={"shuffle": False},
        )
        counts = [torch.bincount(mini_batch["group"], minlength=prompts) for mini_batch in mini_batches]
        assert len(counts) == updates
        for update, count in enumerate(counts):
            assert set(count[count > 0].tolist()) == {n // updates}
            per_update[update] += count
    for count in per_update:
        assert count.tolist() == [n // updates] * prompts


def test_prepare_actor_batch_restores_constant_reward_groups_when_enabled():
    """Reference ``restore_zero_signal`` (its video recipes): rows of zero-guidance groups train toward v_old."""
    uid = ["a", "a", "c", "c"]
    rewards = torch.tensor([0.1, 0.9, 0.2, 0.2])
    plain = DiffusionARTLoss.prepare_actor_batch(make_rollout_batch(uid), rewards, make_config())
    assert "art_anchor" not in plain.batch.keys()
    restored = DiffusionARTLoss.prepare_actor_batch(
        make_rollout_batch(uid), rewards, make_config(art_restore_zero_signal=True)
    )
    assert restored.batch["art_anchor"].tolist() == [False, False, True, True]
    # Pairwise mode keeps its own tie anchors.
    pairwise = DiffusionARTLoss.prepare_actor_batch(
        make_rollout_batch(uid), rewards, make_config(art_restore_zero_signal=True, art_pairwise_reward=True)
    )
    assert pairwise.batch["art_anchor"].shape == (4,)


def test_prepare_actor_batch_high_noise_trains_one_early_pair_per_rollout():
    """DiffusionART-Flash: the reference's pair for (data_loader_seed, global_steps), the same for every row."""
    uid = ["a", "a", "b", "b"]
    batch = make_rollout_batch(uid, num_steps=6)
    batch.meta_info["global_steps"] = 3
    all_timesteps = batch.batch["all_timesteps"].clone()
    result = DiffusionARTLoss.prepare_actor_batch(
        batch, torch.tensor([0.1, 0.9, 0.3, 0.5]), make_config(art_timestep_selection="high_noise")
    )
    positions = list(DiffusionARTLoss.high_noise_positions(42, 3))
    assert result.batch["train_timesteps"].shape == (4, 2)
    torch.testing.assert_close(result.batch["train_timesteps"], all_timesteps[:, positions])
    short = make_rollout_batch(uid, num_steps=3)
    with pytest.raises(ValueError, match="needs 4 eligible ODE positions"):
        DiffusionARTLoss.prepare_actor_batch(
            short, torch.tensor([0.1, 0.9, 0.3, 0.5]), make_config(art_timestep_selection="high_noise")
        )


@pytest.mark.parametrize(
    "extra, match",
    [
        (["actor_rollout_ref.rollout.n=3"], "divisible by the 2 updates"),
        (["actor_rollout_ref.actor.shuffle=true"], "shuffle must be False"),
        (
            ["algorithm.art_timestep_selection=high_noise", "algorithm.timestep_fraction=0.5"],
            "timestep_fraction must be 1.0",
        ),
        (["algorithm.art_timestep_selection=first"], "must be configured or high_noise"),
        (
            ["algorithm.art_timestep_selection=high_noise", "actor_rollout_ref.rollout.pipeline.num_inference_steps=4"],
            "needs 4 eligible ODE positions",
        ),
    ],
)
def test_validate_trainer_config_checks_split_and_flash_settings(extra, match):
    overrides = [o for o in ART_OVERRIDES if not o.startswith("actor_rollout_ref.rollout.n=")]
    if not any(o.startswith("actor_rollout_ref.rollout.n=") for o in extra):
        overrides.append("actor_rollout_ref.rollout.n=8")
    config = compose_trainer_config(overrides + extra)
    with pytest.raises(ValueError, match=match):
        DiffusionARTLoss.validate_trainer_config(config)


@pytest.mark.parametrize(
    "override, match",
    [
        ("trainer.v1.sampler.drop_incomplete_groups=false", "drop_incomplete_groups must be True"),
        ("trainer.v1.trainer_mode=separate_async", "must not be separate_async"),
    ],
)
def test_validate_trainer_config_requires_complete_on_policy_groups_on_v1(override, match):
    overrides = [o for o in ART_OVERRIDES if not o.startswith("trainer.v1.sampler.drop_incomplete_groups=")]
    if not override.startswith("trainer.v1.sampler."):
        overrides.append("trainer.v1.sampler.drop_incomplete_groups=true")
    with pytest.raises(ValueError, match=match):
        DiffusionARTLoss.validate_trainer_config(compose_trainer_config(overrides + [override]))


def test_validate_trainer_config_rejects_the_legacy_trainer():
    # main_diffusion forces trainer.use_v1=false.
    with pytest.raises(ValueError, match="trainer.use_v1 must be True"):
        DiffusionARTLoss.validate_trainer_config(compose_trainer_config(ART_OVERRIDES + ["trainer.use_v1=false"]))


def test_validate_trainer_config_accepts_flash_on_a_long_enough_schedule():
    overrides = ART_OVERRIDES + [
        "algorithm.art_timestep_selection=high_noise",
        "actor_rollout_ref.rollout.pipeline.num_inference_steps=5",
    ]
    DiffusionARTLoss.validate_trainer_config(compose_trainer_config(overrides))


def test_validate_trainer_config_allows_odd_n_without_the_split():
    overrides = [o for o in ART_OVERRIDES if not o.startswith("actor_rollout_ref.rollout.n=")]
    overrides += [
        "actor_rollout_ref.rollout.n=3",
        "algorithm.art_split_groups_across_updates=false",
        "data.train_batch_size=16",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
    ]
    DiffusionARTLoss.validate_trainer_config(compose_trainer_config(overrides))


# Audio-video latents: one unified ``[video | audio]`` token axis (dim 1) split at ``video_seq_len``.
VIDEO_TOKENS = 3
AV_UID = ["a", "a", "a", "b", "b", "b"]
AV_SCORES = {
    "look": [0.1, 0.9, 0.5, 0.2, 0.2, 0.2],  # constant for prompt b
    "sound": [0.3, 0.3, 0.3, 0.9, 0.1, 0.4],  # constant for prompt a
}
AV_REWARD = {
    "sound": {"routing_weights": {"video": 0.0, "audio": 0.5}},
    "look": {"routing_weights": {"video": 1.5, "audio": 0.0}},
}


def make_av_rollout_batch(scores=AV_SCORES, uid=AV_UID):
    batch = make_rollout_batch(uid)
    batch.batch["video_seq_len"] = torch.full((len(uid),), VIDEO_TOKENS)
    for name, values in scores.items():
        batch.non_tensor_batch[f"reward/{name}"] = np.array(values, dtype=np.float32)
    return batch


def make_av_config(reward_functions=AV_REWARD, **algorithm_kwargs):
    return make_config(reward=SimpleNamespace(reward_functions=reward_functions), **algorithm_kwargs)


def test_loss_averages_the_video_and_the_audio_loss_with_their_own_mask_and_anchor():
    inputs = make_inputs()
    inputs["video_seq_len"] = torch.full((4,), VIDEO_TOKENS)
    inputs["art_guidance"][1, :VIDEO_TOKENS] = 0.0  # no video signal for row 1: its video tokens restore
    inputs["art_anchor"] = torch.tensor([[False, False], [True, False], [False, False], [False, False]])
    model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
    data = TensorDict(
        {key: inputs[key] for key in ("art_guidance", "sigma_next", "art_anchor", "video_seq_len")}, batch_size=[4]
    )
    result = get_diffusion_loss_fn("diffusion_art")(config=make_actor(), model_output=model_output, data=data)

    expected = {}
    for column, (name, tokens) in enumerate((("video", slice(0, VIDEO_TOKENS)), ("audio", slice(VIDEO_TOKENS, C)))):
        expected[name] = DiffusionARTLoss.loss_terms(
            inputs["forward_prediction"][:, tokens],
            inputs["old_prediction"][:, tokens],
            inputs["art_guidance"][:, tokens],
            inputs["t_expanded"].flatten(),
            inputs["sigma_next"],
            mask_threshold=1e-5,
            restore_anchor=inputs["art_anchor"][:, column],
        )["per_item_loss"].mean()
        assert result.metrics[f"actor/{name}/policy_loss"] == pytest.approx(expected[name].item())
    torch.testing.assert_close(result.loss, (expected["video"] + expected["audio"]) / 2)
    assert result.metrics["actor/video/anchor_frac"] == pytest.approx(0.25)
    assert result.metrics["actor/audio/anchor_frac"] == 0.0
    # Every single-modality diagnostic exists once per modality and never unprefixed.
    plain = {key.removeprefix("actor/") for key in run_loss(make_inputs()).metrics} - {"policy_loss", "total_loss"}
    for name in ("video", "audio"):
        assert {key.removeprefix(f"actor/{name}/") for key in result.metrics if f"/{name}/" in key} == plain | {
            "policy_loss"
        }
    assert {key for key in result.metrics if key.count("/") == 1} == {"actor/policy_loss", "actor/total_loss"}

    data["video_seq_len"] = torch.tensor([3, 3, 2, 3])
    with pytest.raises(ValueError, match="one shared value"):
        get_diffusion_loss_fn("diffusion_art")(config=make_actor(), model_output=model_output, data=data)


def test_prepare_actor_batch_guides_each_modality_with_its_own_routed_reward():
    batch = make_av_rollout_batch()
    endpoints = batch.batch["all_latents"][:, -1].clone()
    result = DiffusionARTLoss.prepare_actor_batch(
        batch, torch.zeros(len(AV_UID)), make_av_config(art_restore_zero_signal=True)
    )
    guidance = result.batch["art_guidance"]

    # ``look`` moves only the video tokens of prompt a, ``sound`` only the audio tokens of prompt b.
    for tokens, name in ((slice(0, VIDEO_TOKENS), "look"), (slice(VIDEO_TOKENS, C), "sound")):
        alone = make_rollout_batch(AV_UID)
        alone.batch["all_latents"] = alone.batch["all_latents"][:, :, tokens]
        expected = DiffusionARTLoss.prepare_actor_batch(alone, torch.tensor(AV_SCORES[name]), make_config())
        torch.testing.assert_close(guidance[:, tokens], expected.batch["art_guidance"], atol=1e-5, rtol=1e-4)
    video_rms = guidance[:, :VIDEO_TOKENS].flatten(1).square().mean(dim=1).sqrt()
    audio_rms = guidance[:, VIDEO_TOKENS:].flatten(1).square().mean(dim=1).sqrt()
    torch.testing.assert_close(video_rms, torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(audio_rms, torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), atol=1e-5, rtol=1e-5)
    # One restore-anchor column per modality: each prompt restores the modality whose reward was constant.
    assert result.batch["art_anchor"].tolist() == [[False, True]] * 3 + [[True, False]] * 3
    torch.testing.assert_close(result.batch["latents_clean"], endpoints)
    assert result.batch["video_seq_len"].tolist() == [VIDEO_TOKENS] * len(AV_UID)  # the loss splits on it again


def test_segment_rewards_centre_each_function_per_prompt_and_route_it_by_name():
    scores = {"look": [0.0, 2.0, 1.0, 5.0], "sound": [4.0, 0.0, 3.0, 3.0], "sync": [1.0, 3.0, 0.0, 2.0]}
    reward_functions = {
        "sync": {"routing_weights": {"video": 1.0, "audio": 1.0}},
        "sound": {"routing_weights": {"video": 0.0, "audio": 0.5}},
        "look": {"routing_weights": {"video": 1.5, "audio": 0.0}},
    }
    uid = ["a", "a", "b", "b"]
    batch = make_av_rollout_batch(scores, uid)
    config = make_av_config(reward_functions, norm_adv_by_std_in_grpo=False)

    routed = DiffusionARTLoss._segment_rewards(batch, torch.zeros(4), config, 2)

    centred = {name: torch.tensor(values).view(2, 2) for name, values in scores.items()}
    centred = {name: (values - values.mean(dim=1, keepdim=True)).flatten() for name, values in centred.items()}
    torch.testing.assert_close(routed[:, 0], 1.5 * centred["look"] + centred["sync"])
    torch.testing.assert_close(routed[:, 1], 0.5 * centred["sound"] + centred["sync"])
    # A single-segment latent keeps the scalar reward and never reads the routing.
    scalar = torch.tensor([0.3, 0.1, 0.4, 0.1])
    torch.testing.assert_close(DiffusionARTLoss._segment_rewards(batch, scalar, make_config(), 1), scalar[:, None])


def test_segment_rewards_read_scores_from_the_rows_of_agent_loop_scoring():
    reward_functions = {
        "look": {"routing_weights": {"video": 1.0, "audio": 0.0}},
        "sound": {"routing_weights": {"video": 0.0, "audio": 1.0}},
    }
    scores = {"look": [0.0, 2.0, 1.0, 5.0], "sound": [4.0, 0.0, 3.0, 3.0]}
    uid = ["a", "a", "b", "b"]
    config = make_av_config(reward_functions, norm_adv_by_std_in_grpo=False)
    expected = DiffusionARTLoss._segment_rewards(make_av_rollout_batch(scores, uid), torch.zeros(4), config, 2)

    batch = make_av_rollout_batch(scores, uid)
    columns = {f"reward/{name}": batch.non_tensor_batch.pop(f"reward/{name}") for name in scores}
    rows = [{key: float(values[i]) for key, values in columns.items()} for i in range(4)]
    batch.non_tensor_batch["reward_extra_info"] = np.array(rows, dtype=object)
    torch.testing.assert_close(DiffusionARTLoss._segment_rewards(batch, torch.zeros(4), config, 2), expected)

    del rows[1]["reward/sound"]
    with pytest.raises(ValueError, match=r"reward/<name>.*\['sound'\]"):
        DiffusionARTLoss._segment_rewards(batch, torch.zeros(4), config, 2)


def test_prepare_actor_batch_rejects_audio_video_latents_without_routed_scores():
    with pytest.raises(ValueError, match=r"reward/<name>.*\['sound'\]"):
        DiffusionARTLoss.prepare_actor_batch(
            make_av_rollout_batch({"look": AV_SCORES["look"]}), torch.zeros(len(AV_UID)), make_av_config()
        )
    unrouted = {"look": {"routing_weights": None}, "sound": AV_REWARD["sound"]}
    with pytest.raises(ValueError, match="Reward 'look' must define routing_weights"):
        DiffusionARTLoss.prepare_actor_batch(
            make_av_rollout_batch(), torch.zeros(len(AV_UID)), make_av_config(unrouted)
        )
    not_finite = make_av_rollout_batch({"look": AV_SCORES["look"], "sound": [float("nan")] * len(AV_UID)})
    with pytest.raises(ValueError, match="finite score"):
        DiffusionARTLoss.prepare_actor_batch(not_finite, torch.zeros(len(AV_UID)), make_av_config())


def test_loss_uses_each_modality_flow_time_when_the_adapter_publishes_segment_times():
    inputs = make_inputs()
    inputs["video_seq_len"] = torch.full((4,), VIDEO_TOKENS)
    video_time, video_next = inputs["t_expanded"].flatten(), inputs["sigma_next"]
    # The audio tokens sit on another sigma grid: a different flow time and a different step length.
    audio_time, audio_next = 0.5 * video_time, 0.25 * video_next
    times = {"video": (video_time, video_next), "audio": (audio_time, audio_next)}
    model_output = {key: inputs[key] for key in DiffusionARTLoss.required_model_output_keys}
    keys = ("art_guidance", "sigma_next", "video_seq_len")

    def loss_with(segment_times):
        data = TensorDict({key: inputs[key] for key in keys}, batch_size=[4])
        if segment_times is not None:
            data["art_segment_times"] = segment_times
        return get_diffusion_loss_fn("diffusion_art")(config=make_actor(), model_output=model_output, data=data)

    result = loss_with(torch.stack([torch.stack(times[name], dim=-1) for name in ("video", "audio")], dim=1))

    expected = {}
    for name, tokens in (("video", slice(0, VIDEO_TOKENS)), ("audio", slice(VIDEO_TOKENS, C))):
        expected[name] = DiffusionARTLoss.loss_terms(
            inputs["forward_prediction"][:, tokens],
            inputs["old_prediction"][:, tokens],
            inputs["art_guidance"][:, tokens],
            *times[name],
            mask_threshold=1e-5,
        )["per_item_loss"].mean()
        assert result.metrics[f"actor/{name}/policy_loss"] == pytest.approx(expected[name].item())
    torch.testing.assert_close(result.loss, (expected["video"] + expected["audio"]) / 2)

    # Without the field, and with both modalities on the shared flow time, the loss is the shared-time loss.
    shared = loss_with(None)
    same = loss_with(torch.stack([video_time, video_next], dim=-1)[:, None].expand(-1, 2, -1))
    assert shared.loss.item() == same.loss.item() and shared.metrics == same.metrics
    assert shared.loss.item() != pytest.approx(result.loss.item())


def test_prepare_actor_batch_gathers_segment_timesteps_at_the_selected_states():
    batch = make_av_rollout_batch()
    all_timesteps = batch.batch["all_timesteps"].clone()
    batch.batch["all_segment_timesteps"] = torch.stack([all_timesteps, 0.5 * all_timesteps], dim=-1)

    result = DiffusionARTLoss.prepare_actor_batch(batch, torch.zeros(len(AV_UID)), make_av_config())

    current, following = result.batch["train_segment_timesteps"], result.batch["train_segment_timesteps_next"]
    assert current.shape == following.shape == (len(AV_UID), all_timesteps.shape[1], 2)
    torch.testing.assert_close(current[..., 0], result.batch["train_timesteps"])
    torch.testing.assert_close(current[..., 1], 0.5 * result.batch["train_timesteps"])
    torch.testing.assert_close(following[..., 0], result.batch["train_timesteps_next"])
    torch.testing.assert_close(following[..., 1], 0.5 * result.batch["train_timesteps_next"])
    assert "all_segment_timesteps" not in result.batch.keys()

    # A rollout that also carries DiffusionNFT's endpoint and full-schedule fields has them replaced.
    carried = make_av_rollout_batch()
    carried.batch["all_segment_timesteps"] = torch.stack([all_timesteps, 0.5 * all_timesteps], dim=-1)
    carried.batch["train_timesteps"] = all_timesteps.clone()
    carried.batch["latents_clean"] = torch.zeros_like(carried.batch["all_latents"][:, 0])
    endpoints = carried.batch["all_latents"][:, -1].clone()
    result = DiffusionARTLoss.prepare_actor_batch(
        carried, torch.zeros(len(AV_UID)), make_av_config(art_exclude_final_step=True)
    )
    kept = all_timesteps.shape[1] - 1
    assert result.batch["train_timesteps"].shape == (len(AV_UID), kept)
    assert result.batch["train_segment_timesteps"].shape == (len(AV_UID), kept, 2)
    torch.testing.assert_close(result.batch["latents_clean"], endpoints)

    wrong = make_av_rollout_batch()
    wrong.batch["all_segment_timesteps"] = all_timesteps[..., None]
    with pytest.raises(ValueError, match="one schedule per modality"):
        DiffusionARTLoss.prepare_actor_batch(wrong, torch.zeros(len(AV_UID)), make_av_config())


def routing_overrides(**weights):
    """Hydra overrides declaring ``routing_weights`` for reward functions; ``None`` leaves a function unrouted."""
    overrides = []
    for name, routing in weights.items():
        overrides.append(f"+reward.reward_functions.{name}.weight=1.0")
        if routing is not None:
            video, audio = routing
            overrides.append(f"+reward.reward_functions.{name}.routing_weights={{video:{video},audio:{audio}}}")
    return overrides


def test_validate_trainer_config_accepts_routing_that_reaches_both_modalities():
    DiffusionARTLoss.validate_trainer_config(
        compose_trainer_config(ART_OVERRIDES + routing_overrides(look=(1.5, 0.0), sound=(0.0, 0.5)))
    )
    # Without any routing the reward is one scalar for the whole latent: nothing to check.
    DiffusionARTLoss.validate_trainer_config(compose_trainer_config(ART_OVERRIDES + routing_overrides(look=None)))


@pytest.mark.parametrize(
    "weights, match",
    [
        ({"look": (1.5, 0.0), "sound": None}, "Reward 'sound' must define routing_weights"),
        ({"look": (1.5, 0.0), "clip": (1.0, 0.0)}, "No reward is routed to the audio latents"),
        ({"look": (0.0, 0.0), "sound": (1.0, 1.0)}, "Reward 'look' must route to at least one modality"),
        ({"look": (1.5, 0.0), "sound": ("nan", 0.5)}, "routing_weights must be finite"),
        ({"look": ("inf", 0.0), "sound": (0.0, 0.5)}, "routing_weights must be finite"),
    ],
)
def test_validate_trainer_config_rejects_unusable_reward_routing(weights, match):
    config = compose_trainer_config(ART_OVERRIDES + routing_overrides(**weights))
    with pytest.raises(ValueError, match=match):
        DiffusionARTLoss.validate_trainer_config(config)
