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

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl_omni.trainer.diffusion import diffusion_algos
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig, DiffusionLossConfig


@pytest.mark.parametrize("missing_modality", ["video", "audio"])
@pytest.mark.parametrize("explicit_null", [False, True])
def test_omni_nft_rejects_missing_routing_weight(missing_modality, explicit_null):
    weights = {"video": 1.0, "audio": 1.0}
    if explicit_null:
        weights[missing_modality] = None
    else:
        del weights[missing_modality]
    with pytest.raises(ValueError, match=rf"Reward 'quality' must define routing_weights\.{missing_modality}"):
        diffusion_algos.OmniNFTLoss._build_reward_routing_matrix(
            reward_names=["quality"],
            reward_functions={"quality": {"routing_weights": weights}},
            device=torch.device("cpu"),
            dtype=torch.float32,
        )


@pytest.mark.parametrize("overrides", [{}, {"video_ref_kl_coef": 1e-4, "audio_ref_kl_coef": 1e-4}])
def test_omni_nft_loss_with_declared_config(overrides):
    config = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="omni_nft", **overrides)
    )
    inputs = {}
    predictions = []
    for modality, length in (("video", 3), ("audio", 2)):
        prediction = torch.full((2, length, 4), 0.2, requires_grad=True)
        predictions.append(prediction)
        inputs.update(
            {
                f"{modality}_forward_prediction": prediction,
                f"{modality}_old_prediction": torch.zeros_like(prediction),
                f"{modality}_ref_forward_prediction": torch.zeros_like(prediction),
                f"{modality}_x0": torch.zeros_like(prediction),
                f"{modality}_xt": torch.ones_like(prediction),
                f"{modality}_t_expanded": torch.full((2, 1, 1), 0.5),
                f"{modality}_reward_prob": torch.tensor([0.7, 0.8]),
            }
        )
    loss, metrics = diffusion_algos.OmniNFTLoss.compute_loss(config=config, **inputs)
    expected = (
        sum(
            metrics[f"actor/{modality}/policy_loss"]
            + overrides.get(f"{modality}_ref_kl_coef", 0.0) * metrics[f"actor/{modality}/ref_kl_loss"]
            for modality in ("video", "audio")
        )
        / 2
    )
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    for prediction in predictions:
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()
        assert prediction.grad.abs().sum() > 0


@pytest.mark.parametrize("weights", [(1.0, 1.0), (2.0, 1.0), (0.0, 1.0), (1.0, 0.0), (0.0, 1e-10), (1e308, 1e308)])
def test_magi2_diffusion_nft_loss(weights):
    config = DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(
            loss_mode="magi2_diffusion_nft",
            video_weight=weights[0],
            audio_weight=weights[1],
            video_ref_kl_coef=1e-4,
            audio_ref_kl_coef=2e-4,
        ),
    )
    model_output = {}
    predictions = []

    for modality, length in (("video", 3), ("audio", 2)):
        prediction = torch.full((2, length, 4), 0.2, requires_grad=True)
        predictions.append(prediction)
        model_output.update(
            {
                f"{modality}_forward_prediction": prediction,
                f"{modality}_old_prediction": torch.zeros_like(prediction),
                f"{modality}_ref_forward_prediction": torch.zeros_like(prediction),
                f"{modality}_x0": torch.zeros_like(prediction),
                f"{modality}_xt": torch.ones_like(prediction),
                f"{modality}_t_expanded": torch.full((2, 1, 1), 0.5),
            }
        )

    reward_prob = torch.tensor(
        [
            [[0.1, 0.9], [0.3, 0.7]],
            [[0.2, 0.8], [0.4, 0.6]],
        ]
    )

    selected_step = 1
    selected_reward_prob = reward_prob[:, selected_step]

    result = diffusion_algos.get_diffusion_loss_fn("magi2_diffusion_nft")(
        config=config,
        model_output=model_output,
        data=TensorDict({"reward_prob": selected_reward_prob}, batch_size=[2]),
    )

    for index, modality in enumerate(("video", "audio")):
        prefix = f"{modality}_"
        expected_policy, _, _ = diffusion_algos.OmniNFTLoss._compute_modality_loss(
            **{
                key: model_output[prefix + key]
                for key in (
                    "forward_prediction",
                    "old_prediction",
                    "ref_forward_prediction",
                    "x0",
                    "xt",
                    "t_expanded",
                )
            },
            reward_prob=selected_reward_prob[:, index],
            config=config,
        )
        assert result.metrics[f"actor/{modality}/policy_loss"] == pytest.approx(expected_policy.item())

    weight_scale = max(weights)
    normalized_weights = [weight / weight_scale for weight in weights]
    expected = (
        normalized_weights[0]
        * (result.metrics["actor/video/policy_loss"] + 1e-4 * result.metrics["actor/video/ref_kl_loss"])
        + normalized_weights[1]
        * (result.metrics["actor/audio/policy_loss"] + 2e-4 * result.metrics["actor/audio/ref_kl_loss"])
    ) / sum(normalized_weights)

    assert result.loss.item() == pytest.approx(expected)
    result.loss.backward()

    for prediction, weight in zip(predictions, weights, strict=True):
        assert prediction.grad is not None
        assert torch.isfinite(prediction.grad).all()
        assert (prediction.grad.abs().sum() > 0).item() == (weight > 0)


@pytest.mark.parametrize("loss_name", ["omni_nft", "magi2_diffusion_nft"])
@pytest.mark.parametrize("actor_config", [{}, {"enable_timestep_staging": False}, {"enable_timestep_staging": True}])
def test_nft_trainer_rejects_timestep_staging(loss_name, actor_config):
    config = OmegaConf.create({"algorithm": {}, "actor_rollout_ref": {"actor": actor_config}})
    loss = diffusion_algos.get_diffusion_loss_fn(loss_name)
    if actor_config.get("enable_timestep_staging", False):
        with pytest.raises(ValueError, match="actor_rollout_ref.actor.enable_timestep_staging=False"):
            loss.validate_trainer_config(config)
    else:
        loss.validate_trainer_config(config)


@pytest.mark.parametrize("loss_name", ["omni_nft", "magi2_diffusion_nft"])
@pytest.mark.parametrize("key,value", [("train_timestep_range", [0, 2]), ("train_timestep_count", 2)])
def test_nft_retains_base_trainer_validation(loss_name, key, value):
    config = OmegaConf.create({"algorithm": {key: value}, "actor_rollout_ref": {"actor": {}}})
    with pytest.raises(ValueError, match=f"algorithm.{key} is only used by the dgpo, awm and crd losses"):
        diffusion_algos.get_diffusion_loss_fn(loss_name).validate_trainer_config(config)


@pytest.mark.parametrize("norm_adv_by_std_in_grpo", [True, False])
@pytest.mark.parametrize("global_std", [True, False])
def test_flow_grpo_advantage_return(norm_adv_by_std_in_grpo: bool, global_std: bool) -> None:
    batch_size = 8
    steps = 10
    sample_level_rewards = torch.randn((batch_size, steps), dtype=torch.float32)
    uid = np.array([f"uid-{idx}" for idx in range(batch_size)], dtype=object)

    advantages, returns = diffusion_algos.compute_flow_grpo_outcome_advantage(
        sample_level_rewards=sample_level_rewards,
        index=uid,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        global_std=global_std,
    )

    assert advantages.shape == returns.shape == (batch_size, steps)


def test_dance_grpo_loss_registered_and_callable():
    """``dance_grpo`` loss function is registered and can be invoked."""
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    batch_size = 8
    rollout_log_probs = torch.randn((batch_size,), dtype=torch.float32)
    current_log_probs = torch.randn((batch_size,), dtype=torch.float32)
    advantages = torch.randn((batch_size,), dtype=torch.float32)

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.loss_mode=dance_grpo",
                "diffusion_loss.clip_ratio=0.0001",
                "diffusion_loss.adv_clip_max=5.0",
                "ppo_micro_batch_size_per_gpu=8",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

    dance_grpo_loss = diffusion_algos.get_diffusion_loss_fn("dance_grpo")
    pg_loss, pg_metrics = dance_grpo_loss.compute_loss(
        old_log_prob=rollout_log_probs,
        log_prob=current_log_probs,
        advantages=advantages,
        config=actor_config,
    )

    assert pg_loss.shape == ()
    assert isinstance(pg_loss.item(), float)
    for key in ("actor/ppo_kl", "actor/pg_clipfrac", "actor/pg_clipfrac_higher", "actor/pg_clipfrac_lower"):
        assert key in pg_metrics


@pytest.mark.parametrize("norm_adv_by_std_in_grpo", [True, False])
@pytest.mark.parametrize("global_std", [True, False])
def test_flow_grpo_advantage_grouped_uids(norm_adv_by_std_in_grpo: bool, global_std: bool) -> None:
    """Exercises the len > 1 branch: multiple samples sharing the same prompt UID."""
    steps = 5
    # 4 samples: uid-0 × 2, uid-1 × 2  →  2 groups of size 2
    group_rewards = torch.tensor(
        [[1.0] * steps, [3.0] * steps, [0.0] * steps, [2.0] * steps],
        dtype=torch.float32,
    )
    uid = np.array(["uid-0", "uid-0", "uid-1", "uid-1"], dtype=object)

    advantages, returns = diffusion_algos.compute_flow_grpo_outcome_advantage(
        sample_level_rewards=group_rewards,
        index=uid,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        global_std=global_std,
    )

    assert advantages.shape == returns.shape == (4, steps)

    if not norm_adv_by_std_in_grpo:
        # Without std scaling: advantage = reward - group_mean
        # group uid-0 mean = (1+3)/2 = 2.0  →  advantages: -1, +1
        # group uid-1 mean = (0+2)/2 = 1.0  →  advantages: -1, +1
        torch.testing.assert_close(advantages[0], torch.full((steps,), -1.0))
        torch.testing.assert_close(advantages[1], torch.full((steps,), 1.0))
        torch.testing.assert_close(advantages[2], torch.full((steps,), -1.0))
        torch.testing.assert_close(advantages[3], torch.full((steps,), 1.0))
    else:
        # With std scaling: mean should be 0 for each group
        torch.testing.assert_close(advantages[0:2].mean(), torch.tensor(0.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(advantages[2:4].mean(), torch.tensor(0.0), atol=1e-6, rtol=1e-6)


def test_compute_policy_loss_flow_grpo() -> None:
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    batch_size = 8
    steps = 10
    rollout_log_probs = torch.randn((batch_size, steps), dtype=torch.float32)
    current_log_probs = torch.randn((batch_size, steps), dtype=torch.float32)
    advantages = torch.randn((batch_size, steps), dtype=torch.float32)

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.clip_ratio=0.0001",
                "diffusion_loss.adv_clip_max=5.0",
                "ppo_micro_batch_size_per_gpu=8",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

    flow_grpo_loss = diffusion_algos.get_diffusion_loss_fn("flow_grpo")
    for step in range(steps):
        pg_loss, pg_metrics = flow_grpo_loss.compute_loss(
            old_log_prob=rollout_log_probs[:, step],
            log_prob=current_log_probs[:, step],
            advantages=advantages[:, step],
            config=actor_config,
        )

        assert pg_loss.shape == ()
        assert isinstance(pg_loss.item(), float)
        assert "actor/ppo_kl" in pg_metrics
        assert "actor/pg_clipfrac" in pg_metrics
        assert "actor/pg_clipfrac_higher" in pg_metrics
        assert "actor/pg_clipfrac_lower" in pg_metrics


def _dual_grpo_actor_config():
    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    return FSDPDiffusionActorConfig(
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=10.0,
    )


def test_dual_grpo_dit_matches_flow_grpo() -> None:

    config = _dual_grpo_actor_config()
    old_log_prob = torch.tensor([0.1, -0.2, 0.3, 0.0])
    log_prob = torch.tensor([0.12, -0.1, 0.3, 0.05])
    advantages = torch.tensor([1.0, -1.5, 0.2, -0.4])
    data = TensorDict(
        {"old_log_probs": old_log_prob, "advantages": advantages},
        batch_size=[old_log_prob.shape[0]],
    )
    model_output = {
        "log_probs": log_prob,
        "prev_sample_mean": torch.zeros(4, 2),
    }
    dual = diffusion_algos.get_diffusion_loss_fn("dual_grpo")
    flow = diffusion_algos.get_diffusion_loss_fn("flow_grpo")
    dual_result = dual(config=config, model_output=model_output, data=data)
    flow_result = flow(config=config, model_output=model_output, data=data)

    torch.testing.assert_close(dual_result.loss, flow_result.loss)
    assert dual_result.metrics["actor/ppo_kl"] == pytest.approx(flow_result.metrics["actor/ppo_kl"])


def test_dual_grpo_ar_matches_vanilla_and_caps_negative_ratio() -> None:
    """A huge token ratio on a negative advantage is capped by clip_ratio_c."""
    from tensordict import TensorDict
    from verl.trainer.ppo.core_algos import get_policy_loss_fn
    from verl.utils import tensordict_utils as tu

    config = _dual_grpo_actor_config()
    old_log_prob = torch.zeros(1, 4)
    log_prob = torch.tensor([[5.0, 0.0, 0.0, 8.0]], requires_grad=True)
    advantages = torch.tensor([[-2.0, -2.0, 1.0, -2.0]])
    response_mask = torch.tensor([[1, 1, 1, 0]])
    data = TensorDict(
        {
            "old_log_probs": old_log_prob,
            "advantages": advantages,
            "response_mask": response_mask,
            "responses": torch.tensor([[11, 12, 13, 0]]),
        },
        batch_size=[1],
    )
    # Without global batch info, agg_loss uses the local mask sum (3 tokens).
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=3, global_batch_size=1)
    model_output = {"log_probs": log_prob}
    result = diffusion_algos.get_diffusion_loss_fn("dual_grpo")(config=config, model_output=model_output, data=data)
    # Keep vanilla's config.global_batch_info in sync; DualGRPO fills it before calling.
    config.global_batch_info.update(
        {"dp_size": 1, "batch_num_tokens": 3, "global_batch_size": 1, "loss_scale_factor": config.loss_scale_factor}
    )
    vanilla_loss, _ = get_policy_loss_fn("vanilla")(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask.bool(),
        loss_agg_mode=config.loss_agg_mode,
        config=config,
    )

    torch.testing.assert_close(result.loss, vanilla_loss)
    # Token 0 would contribute 2 * exp(5) without the dual-clip cap. clip_ratio_c=10
    # limits it to 20. Token 3 is padding and must not enter the mean.
    assert result.loss.item() == pytest.approx((20.0 + 2.0 - 1.0) / 3.0)
    assert "actor/pg_clipfrac" in result.metrics
    result.loss.backward()
    assert log_prob.grad is not None
    assert log_prob.grad[0, 3].item() == pytest.approx(0.0)


def test_dual_grpo_ar_loss_invariant_to_micro_batch_split() -> None:
    """Global token normalization must not scale with the number of micro-batches.

    Without filling ``config.global_batch_info``, each micro-batch uses a local
    masked mean, so summing two halves yields ~2x the full-batch loss.
    """
    from tensordict import TensorDict
    from verl.utils import tensordict_utils as tu

    config = _dual_grpo_actor_config()
    old_log_prob = torch.zeros(2, 4)
    log_prob = torch.tensor([[0.1, -0.2, 0.0, 0.3], [0.05, 0.1, -0.15, 0.0]])
    advantages = torch.tensor([[1.0, -1.0, 0.5, -0.5], [0.25, -0.25, 1.5, -1.5]])
    response_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    batch_num_tokens = int(response_mask.sum().item())  # 5
    dual = diffusion_algos.get_diffusion_loss_fn("dual_grpo")

    full = TensorDict(
        {
            "old_log_probs": old_log_prob,
            "advantages": advantages,
            "response_mask": response_mask,
            "responses": torch.tensor([[11, 12, 13, 0], [21, 22, 0, 0]]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(full, dp_size=1, batch_num_tokens=batch_num_tokens, global_batch_size=2)
    full_loss = dual(config=config, model_output={"log_probs": log_prob}, data=full).loss

    partial_losses = []
    for start in (0, 1):
        micro = TensorDict(
            {
                "old_log_probs": old_log_prob[start : start + 1],
                "advantages": advantages[start : start + 1],
                "response_mask": response_mask[start : start + 1],
                "responses": torch.tensor([[11, 12, 13, 0], [21, 22, 0, 0]])[start : start + 1],
            },
            batch_size=[1],
        )
        tu.assign_non_tensor(micro, dp_size=1, batch_num_tokens=batch_num_tokens, global_batch_size=2)
        partial_losses.append(
            dual(
                config=config,
                model_output={"log_probs": log_prob[start : start + 1]},
                data=micro,
            ).loss
        )

    torch.testing.assert_close(sum(partial_losses), full_loss)


def test_dual_grpo_rejects_ambiguous_log_prob() -> None:
    from tensordict import TensorDict

    config = _dual_grpo_actor_config()
    data = TensorDict(
        {"old_log_probs": torch.zeros(2), "advantages": torch.ones(2)},
        batch_size=[2],
    )
    with pytest.raises(ValueError, match="could not tell an AR token forward"):
        diffusion_algos.get_diffusion_loss_fn("dual_grpo")(
            config=config,
            model_output={"log_probs": torch.zeros(2)},
            data=data,
        )


def test_flow_grpo_loss_with_zeroed_pad_rows() -> None:
    """Pad rows zeroed by the v1 sync trainer must not bias the FlowGRPO objective (#561).

    ``_balance_batch`` pads by duplicating real rows. With the duplicated real
    advantages still in place the unmasked mean is inflated; after
    ``_zero_pad_row_advantages`` the loss is ``sum(real per_elem) / (N + P)`` —
    a uniform 1/(N+P) scale, deliberately not the unpadded mean, which would
    require a masked reduction or unpad-before-loss.
    """
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    n_real, n_pad = 4, 2
    old_log_prob = torch.tensor([0.1, 0.2, 0.3, 0.4])
    log_prob = torch.tensor([0.15, 0.1, 0.5, 0.2])
    advantages = torch.tensor([1.0, -2.0, 3.0, -4.0])

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.clip_ratio=0.2",
                "diffusion_loss.adv_clip_max=5.0",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)
    flow_grpo_loss = diffusion_algos.get_diffusion_loss_fn("flow_grpo")
    clip_ratio = actor_config.diffusion_loss.clip_ratio
    adv_clip_max = actor_config.diffusion_loss.adv_clip_max

    def per_elem_loss(adv: torch.Tensor, log_prob: torch.Tensor, old_log_prob: torch.Tensor) -> torch.Tensor:
        adv = torch.clamp(adv, -adv_clip_max, adv_clip_max)
        ratio = torch.exp(log_prob - old_log_prob)
        return torch.maximum(-adv * ratio, -adv * torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio))

    real_loss = per_elem_loss(advantages, log_prob, old_log_prob)
    # pad_dataproto_to_divisor duplicates head rows onto the tail.
    padded_old = torch.cat([old_log_prob, old_log_prob[:n_pad]])
    padded_log = torch.cat([log_prob, log_prob[:n_pad]])

    # Pre-fix: duplicated real advantages reach the unmasked mean and inflate it.
    duplicated_adv = torch.cat([advantages, advantages[:n_pad]])
    loss_duplicated, _ = flow_grpo_loss.compute_loss(
        old_log_prob=padded_old, log_prob=padded_log, advantages=duplicated_adv, config=actor_config
    )
    torch.testing.assert_close(loss_duplicated, per_elem_loss(duplicated_adv, padded_log, padded_old).mean())
    assert loss_duplicated > real_loss.mean()

    # Post-fix: pad-row advantages zeroed, loss = sum(real per_elem) / (N + P).
    zeroed_adv = torch.cat([advantages, torch.zeros(n_pad)])
    loss_zeroed, _ = flow_grpo_loss.compute_loss(
        old_log_prob=padded_old, log_prob=padded_log, advantages=zeroed_adv, config=actor_config
    )
    torch.testing.assert_close(loss_zeroed, real_loss.sum() / (n_real + n_pad))
    assert not torch.isclose(loss_zeroed, real_loss.mean())


def _reference_flow_dppo_loss(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    old_prev_sample_mean: torch.Tensor,
    prev_sample_mean: torch.Tensor,
    advantages: torch.Tensor,
    sigma_t: torch.Tensor,
    kl_mask_threshold: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the expected Flow-DPPO KL-advantage masking math."""
    log_diff = log_prob - old_log_prob
    ratio = torch.exp(log_diff)
    unclipped_loss = -advantages.detach() * ratio

    kl_per_elem = (prev_sample_mean - old_prev_sample_mean).pow(2) / (2 * sigma_t.pow(2))
    kl_per_sample = kl_per_elem.mean(dim=tuple(range(1, kl_per_elem.ndim)))
    kl_mask = kl_per_sample < kl_mask_threshold
    pos_rm_mask = (~kl_mask) & (ratio > 1.0) & (advantages > 0)
    neg_rm_mask = (~kl_mask) & (ratio < 1.0) & (advantages < 0)
    rm_mask = pos_rm_mask | neg_rm_mask
    keep_mask = (~rm_mask).detach()
    zero = torch.zeros((), dtype=unclipped_loss.dtype, device=unclipped_loss.device)
    loss = torch.where(keep_mask, unclipped_loss, zero).mean()
    return loss, {
        "kl_per_sample": kl_per_sample,
        "pos_rm_mask": pos_rm_mask,
        "neg_rm_mask": neg_rm_mask,
        "rm_mask": rm_mask,
    }


@pytest.mark.parametrize("add_kl_coefficient", [True, False])
def test_compute_policy_loss_flow_dppo_applies_asymmetric_kl_mask(add_kl_coefficient: bool) -> None:
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    old_log_prob = torch.zeros(4, dtype=torch.float32)
    log_prob = torch.log(torch.tensor([1.2, 0.8, 1.2, 0.8], dtype=torch.float32))
    advantages = torch.tensor([10.0, -10.0, -8.0, 8.0], dtype=torch.float32)
    old_prev_sample_mean = torch.zeros((4, 2, 2, 2), dtype=torch.float32)
    prev_sample_mean = torch.full_like(old_prev_sample_mean, 0.2)
    std_dev_t = torch.full((4, 1, 1, 1), 0.5, dtype=torch.float32)
    sqrt_dt = torch.full((4,), 0.5, dtype=torch.float32)
    kl_mask_threshold = 1e-5

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.loss_mode=flow_dppo",
                f"diffusion_loss.add_kl_coefficient={str(add_kl_coefficient)}",
                f"diffusion_loss.kl_mask_threshold={kl_mask_threshold}",
                "diffusion_loss.adv_clip_max=5.0",
                "ppo_micro_batch_size_per_gpu=4",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

    flow_dppo_loss = diffusion_algos.get_diffusion_loss_fn("flow_dppo")
    loss, metrics = flow_dppo_loss.compute_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        config=actor_config,
        old_prev_sample_mean=old_prev_sample_mean,
        prev_sample_mean=prev_sample_mean,
        std_dev_t=std_dev_t,
        sqrt_dt=sqrt_dt,
    )

    if add_kl_coefficient:
        sigma_t = std_dev_t * sqrt_dt.reshape(4, 1, 1, 1)
    else:
        sigma_t = torch.ones_like(std_dev_t)
    ref_loss, ref_masks = _reference_flow_dppo_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        old_prev_sample_mean=old_prev_sample_mean,
        prev_sample_mean=prev_sample_mean,
        advantages=advantages,
        sigma_t=sigma_t,
        kl_mask_threshold=kl_mask_threshold,
    )

    torch.testing.assert_close(loss, ref_loss)
    clamped_advantages = torch.clamp(
        advantages,
        -actor_config.diffusion_loss.adv_clip_max,
        actor_config.diffusion_loss.adv_clip_max,
    )
    clamped_ref_loss, _ = _reference_flow_dppo_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        old_prev_sample_mean=old_prev_sample_mean,
        prev_sample_mean=prev_sample_mean,
        advantages=clamped_advantages,
        sigma_t=sigma_t,
        kl_mask_threshold=kl_mask_threshold,
    )
    assert not torch.isclose(loss, clamped_ref_loss)
    assert ref_masks["pos_rm_mask"].tolist() == [True, False, False, False]
    assert ref_masks["neg_rm_mask"].tolist() == [False, True, False, False]
    assert ref_masks["rm_mask"].tolist() == [True, True, False, False]
    assert metrics["actor/masked_fraction"] == pytest.approx(0.5)
    assert metrics["actor/unmasked_fraction"] == pytest.approx(0.5)
    assert "actor/kl_new_old_mean" in metrics


@pytest.mark.parametrize("norm_by_std", [True, False])
@pytest.mark.parametrize("global_std", [True, False])
def test_compute_diffusion_nft_group_advantages(norm_by_std: bool, global_std: bool) -> None:
    # 4 samples in 2 groups of 2
    rewards = torch.tensor([1.0, 3.0, 0.0, 2.0])
    uid = np.array(["uid-0", "uid-0", "uid-1", "uid-1"], dtype=object)

    advantages = diffusion_algos.DiffusionNFTLoss._compute_group_advantages(
        rewards=rewards, uid=uid, norm_by_std=norm_by_std, global_std=global_std
    )

    assert advantages.shape == (4,)
    if not norm_by_std:
        torch.testing.assert_close(advantages[0], torch.tensor(-1.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(advantages[1], torch.tensor(1.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(advantages[2], torch.tensor(-1.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(advantages[3], torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    else:
        # group means are zero after std normalization
        torch.testing.assert_close(advantages[0:2].mean(), torch.tensor(0.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(advantages[2:4].mean(), torch.tensor(0.0), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("adv_mode", ["continuous", "positive_only", "negative_only", "one_only", "binary"])
def test_diffusion_nft_advantage_to_reward_prob(adv_mode: str) -> None:
    adv_clip_max = 5.0
    advantages = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])

    reward_prob = diffusion_algos.DiffusionNFTLoss._advantage_to_reward_prob(
        advantages, adv_clip_max=adv_clip_max, adv_mode=adv_mode
    )

    assert reward_prob.shape == advantages.shape
    assert (reward_prob >= 0).all() and (reward_prob <= 1).all(), "reward_prob must be in [0, 1]"

    if adv_mode == "continuous":
        # clipped to [-5, 5] → mapped to [0, 1]
        torch.testing.assert_close(reward_prob[1], torch.tensor(0.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward_prob[2], torch.tensor(0.5), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward_prob[3], torch.tensor(1.0), atol=1e-5, rtol=1e-5)
    elif adv_mode == "positive_only":
        assert (reward_prob >= 0.5).all()
    elif adv_mode == "negative_only":
        assert (reward_prob <= 0.5).all()
    elif adv_mode == "one_only":
        # advantages binarized to {0, 1}, then mapped via (adv / adv_clip_max) / 2 + 0.5
        torch.testing.assert_close(reward_prob[0:3], torch.full((3,), 0.5), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward_prob[3:5], torch.full((2,), 0.6), atol=1e-5, rtol=1e-5)
    elif adv_mode == "binary":
        # advantages signed to {-1, 0, 1}, then mapped via (adv / adv_clip_max) / 2 + 0.5
        torch.testing.assert_close(reward_prob[0:2], torch.full((2,), 0.4), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward_prob[2], torch.tensor(0.5), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(reward_prob[3:5], torch.full((2,), 0.6), atol=1e-5, rtol=1e-5)


def test_prepare_diffusion_nft_actor_batch() -> None:
    from types import SimpleNamespace

    from verl import DataProto

    B, T, C, H, W = 4, 6, 4, 8, 8
    rewards = torch.randn(B)
    uid = np.array([f"uid-{i // 2}" for i in range(B)], dtype=object)
    batch = DataProto.from_dict(
        tensors={
            "latents_clean": torch.randn(B, C, H, W),
            "train_timesteps": torch.randint(0, 1000, (B, T)),
            "prompts": torch.zeros(B, 16, dtype=torch.long),
        },
        non_tensors={"uid": uid},
    )
    algorithm_config = SimpleNamespace(
        norm_adv_by_std_in_grpo=True,
        global_std=True,
        adv_mode="continuous",
        timestep_fraction=0.5,
    )
    config = SimpleNamespace(
        algorithm=algorithm_config,
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                diffusion_loss=SimpleNamespace(adv_clip_max=5.0),
                data_loader_seed=42,
            )
        ),
    )

    result = diffusion_algos.DiffusionNFTLoss.prepare_actor_batch(batch, rewards, config)

    num_train = max(1, int(T * algorithm_config.timestep_fraction))
    assert result.batch["train_timesteps"].shape == (B, num_train)
    assert result.batch["advantages"].shape == (B, num_train)
    assert result.batch["reward_prob"].shape == (B, num_train)
    assert result.batch["returns"].shape == (B, num_train)
    assert result.batch["sample_level_rewards"].shape == (B, num_train)
    assert ((result.batch["reward_prob"] >= 0) & (result.batch["reward_prob"] <= 1)).all()


def test_prepare_omni_nft_actor_batch_restores_single_component_axis() -> None:
    from types import SimpleNamespace

    from verl import DataProto

    batch_size, num_timesteps = 4, 6
    scores = torch.tensor([[1.0], [0.0], [0.2], [0.8]])
    batch = DataProto.from_dict(
        tensors={
            "video_latents_clean": torch.randn(batch_size, 4, 2),
            "audio_latents_clean": torch.randn(batch_size, 4, 2),
            "train_timesteps": torch.randint(0, 1000, (batch_size, num_timesteps)),
            "rm_scores": scores,
        },
        non_tensors={"uid": np.array(["p0", "p0", "p1", "p1"], dtype=object)},
        meta_info={"reward_names": ["quality"]},
    )
    config = SimpleNamespace(
        algorithm=SimpleNamespace(
            norm_adv_by_std_in_grpo=True,
            global_std=True,
            adv_mode="continuous",
            timestep_fraction=0.5,
        ),
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                diffusion_loss=SimpleNamespace(adv_clip_max=5.0),
                data_loader_seed=42,
            )
        ),
        reward=SimpleNamespace(
            reward_functions={
                "quality": {"routing_weights": {"video": 1.0, "audio": 1.0}},
            }
        ),
    )

    result = diffusion_algos.OmniNFTLoss.prepare_actor_batch(batch, scores.squeeze(-1), config)

    selected_timesteps = max(1, int(num_timesteps * config.algorithm.timestep_fraction))
    centered = torch.tensor([[0.5], [-0.5], [-0.3], [0.3]])
    expected_prob = 0.5 + 0.5 * centered / (scores.std(correction=0) + 1e-4) / 5.0
    torch.testing.assert_close(result.batch["reward_prob"], expected_prob[:, None, :].expand(-1, selected_timesteps, 2))
    assert result.batch["reward_prob"].shape == (batch_size, selected_timesteps, 2)
    assert result.batch["sample_level_rewards"].shape == (batch_size, 1)


def test_prepare_online_dpo_actor_batch() -> None:
    from types import SimpleNamespace

    from verl import DataProto

    # Two prompts, two rollouts each; rewards pick high/low per uid.
    uid = np.array(["p0", "p0", "p1", "p1"], dtype=object)
    rewards = torch.tensor([1.0, 0.0, 0.5, 1.0])
    batch = DataProto.from_dict(
        tensors={"sample_level_scores": rewards.clone()},
        non_tensors={"uid": uid},
    )
    config = SimpleNamespace(algorithm=SimpleNamespace(sample_source="online"))

    result = diffusion_algos.DPOLoss.prepare_actor_batch(batch, rewards, config)

    assert len(result) == 4
    assert list(result.non_tensor_batch["uid"]) == ["p0", "p0", "p1", "p1"]
    chosen_rejected = result.batch["sample_level_scores"].squeeze(-1)
    assert chosen_rejected[0] >= chosen_rejected[1]
    assert chosen_rejected[2] >= chosen_rejected[3]


def test_compute_policy_loss_diffusion_nft() -> None:
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    B, C, H, W = 4, 4, 8, 8
    x0 = torch.randn(B, C, H, W)
    xt = torch.randn(B, C, H, W)
    t_expanded = torch.full((B, C, H, W), 0.5)
    forward_prediction = torch.randn(B, C, H, W)
    old_prediction = torch.randn(B, C, H, W)
    ref_forward_prediction = torch.randn(B, C, H, W)
    reward_prob = torch.rand(B)

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.loss_mode=diffusion_nft",
                "diffusion_loss.adv_clip_max=5.0",
                "ppo_micro_batch_size_per_gpu=4",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

    nft_loss = diffusion_algos.get_diffusion_loss_fn("diffusion_nft")
    loss, metrics = nft_loss.compute_loss(
        forward_prediction=forward_prediction,
        old_prediction=old_prediction,
        ref_forward_prediction=ref_forward_prediction,
        x0=x0,
        xt=xt,
        t_expanded=t_expanded,
        reward_prob=reward_prob,
        config=actor_config,
    )

    assert loss.shape == ()
    assert isinstance(loss.item(), float)
    for key in (
        "actor/policy_loss",
        "actor/positive_loss",
        "actor/negative_loss",
        "actor/contraction_scale",
        "actor/reward_term_scale",
        "actor/log10_signal_ratio",
        "actor/ref_kl_loss",
        "actor/ref_kl_contribution",
        "actor/old_deviate",
        "actor/reward_prob_mean",
        "actor/total_loss",
    ):
        assert key in metrics, key


def test_diffusion_nft_reward_signal_scaling() -> None:
    """Pin the gradient decomposition that the DiffusionNFT recipe knobs trade against.

    Because `old_prediction` is detached, `dL/dv_theta` splits into exactly two parts (with
    `A = adv_clip_max` and `w` the per-branch adaptive weight):

        dL/dv_theta  ~  A*2/w * ( [ beta * t * (v_theta - v_old) ]  -  [ 2*(r-0.5) * (x0_old - x0) ] )
                                 \\____________ A * beta ____________/     \\_______ adv, no A _______/

    The `1/beta` in `policy_loss_per_sample` is cancelled by `dx0/dv_theta = -+t*beta`, so the
    contraction scales with `A * beta` while the reward term scales with neither: it reduces to
    `adv * (x0_old - x0)` because `r - 0.5 = adv / (2*A)` and the loss then multiplies by `A`. That
    asymmetry is the whole basis for what the shipped recipe changes: lowering `adv_clip_max` from
    5.0 to 1.0 cuts the reward-free contraction 5x while leaving the learning signal intact,
    whereas *raising* `mix_beta` does the opposite -- it strengthens the contraction, so it is a
    signal-to-noise trade rather than a free win.

    The reported loss values hide all of this: `positive_loss`/`negative_loss` are dominated by a
    `1/beta` term whose gradient is `beta`-proportional, which is why the collapsed run showed
    `positive_loss` steadily *improving* while the graded reward fell.
    """
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    torch.manual_seed(0)
    B, C, H, W = 8, 4, 8, 8
    x0 = torch.randn(B, C, H, W)
    xt = torch.randn(B, C, H, W)
    t_expanded = torch.full((B, C, H, W), 0.5)
    # A small `v_theta - v_old` keeps the branches close, which is the collapsing-run regime that
    # motivated the instrumented metrics.
    old_prediction = torch.randn(B, C, H, W)
    forward_prediction = old_prediction + 0.02 * torch.randn(B, C, H, W)
    ref_forward_prediction = torch.zeros_like(old_prediction)
    # Keep |adv| < 1 so neither setting clips: that is where the `adv_clip_max` cancellation is
    # exact, isolated from the probability map's saturation (covered by the second half below).
    advantages = 0.3 * torch.randn(B)

    def metrics_for(
        mix_beta: float, adv_clip_max: float, adv_raw: torch.Tensor | None = None, ref_kl_coef: float | None = None
    ) -> dict:
        reward_prob = diffusion_algos.DiffusionNFTLoss._advantage_to_reward_prob(
            (advantages if adv_raw is None else adv_raw).clone(), adv_clip_max, "continuous"
        )
        with initialize_config_dir(
            config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
        ):
            cfg = compose(
                config_name="dp_diffusion_actor",
                overrides=[
                    "strategy=fsdp",
                    "diffusion_loss.loss_mode=diffusion_nft",
                    f"diffusion_loss.mix_beta={mix_beta}",
                    f"diffusion_loss.adv_clip_max={adv_clip_max}",
                    # Left at the config default when unset, which is how the audit below detects
                    # that `ref_kl_coef` contributes nothing out of the box.
                    *([f"diffusion_loss.ref_kl_coef={ref_kl_coef}"] if ref_kl_coef is not None else []),
                    "ppo_micro_batch_size_per_gpu=4",
                ],
            )
        actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)
        nft_loss = diffusion_algos.get_diffusion_loss_fn("diffusion_nft")
        _, metrics = nft_loss.compute_loss(
            forward_prediction=forward_prediction,
            old_prediction=old_prediction,
            ref_forward_prediction=ref_forward_prediction,
            x0=x0,
            xt=xt,
            t_expanded=t_expanded,
            reward_prob=reward_prob,
            config=actor_config,
        )
        return metrics

    inherited = metrics_for(mix_beta=0.1, adv_clip_max=5.0)
    rebalanced = metrics_for(mix_beta=0.1, adv_clip_max=1.0)

    # `A` cancels out of `reward_term` exactly (`reward_weight - 0.5 = clamp(adv,-A,A)/(2A)`), so
    # lowering `A` cuts only the reward-free contraction: this is the recipe's 5.0 -> 1.0.
    assert rebalanced["actor/contraction_scale"] < inherited["actor/contraction_scale"] / 4.0
    assert rebalanced["actor/reward_term_scale"] == pytest.approx(inherited["actor/reward_term_scale"], rel=0.05)
    # The gain is exact in log space; the raw ratio is a mean-of-ratios that a rounded-to-zero
    # micro-batch would blow up. Every |adv| < 1 here, so neither setting clips.
    assert rebalanced["actor/log10_signal_ratio"] == pytest.approx(
        inherited["actor/log10_signal_ratio"] + math.log10(5.0), abs=0.05
    )

    # `mix_beta` moves the other way: it scales the contraction and leaves the reward term alone, so
    # raising it is *not* a free reduction of the reward-free floor. Pinned here so the recipe's 0.1
    # is not "fixed" upward later on the mistaken belief that it buys signal-to-noise.
    raised_beta = metrics_for(mix_beta=1.0, adv_clip_max=5.0)
    assert raised_beta["actor/contraction_scale"] > inherited["actor/contraction_scale"] * 8.0
    assert raised_beta["actor/reward_term_scale"] == pytest.approx(inherited["actor/reward_term_scale"], rel=0.05)

    # With realistically-scaled advantages, `adv_clip_max=1.0` does clip beyond +-1 and so damps
    # those samples' weight -- the intended map, and it must cost only a bounded amount.
    raw_advantages = torch.randn(B)
    unit_inherited = metrics_for(mix_beta=0.1, adv_clip_max=5.0, adv_raw=raw_advantages)
    unit_rebalanced = metrics_for(mix_beta=0.1, adv_clip_max=1.0, adv_raw=raw_advantages)
    assert unit_rebalanced["actor/reward_term_scale"] > 0.5 * unit_inherited["actor/reward_term_scale"]
    # Clipping damps the reward weight of the saturated samples, so the ratio gain is smaller than
    # the unclipped 5x -- but it still has to improve substantially, not collapse.
    assert unit_rebalanced["actor/log10_signal_ratio"] > unit_inherited["actor/log10_signal_ratio"] + 0.4

    # The KL anchor ships at `ref_kl_coef=0.0`, so the inherited term contributes exactly
    # nothing and `adv_clip_max` is the only knob doing work. Pinned so that a future default
    # change cannot quietly make the anchor load-bearing without the audit below being revisited.
    assert inherited["actor/ref_kl_contribution"] == pytest.approx(0.0, abs=1e-12)

    # The other half of the recipe: `ref_kl_coef` 0.0 -> 10.0 must be a real term shaping the
    # update, not a decorative one -- substantial, yet not swamping `policy_loss`.
    anchored = metrics_for(mix_beta=0.1, adv_clip_max=1.0, ref_kl_coef=10.0)
    assert anchored["actor/ref_kl_contribution"] > 1.0
    assert anchored["actor/ref_kl_contribution"] < anchored["actor/total_loss"]
    # ~0.36 of the reported loss at these fixtures.
    assert 0.2 < anchored["actor/ref_kl_contribution"] / anchored["actor/total_loss"] < 0.6
    # The anchor is additive: on the identical policy objective it must leave `policy_loss` and the
    # reward decomposition untouched, otherwise `ref_kl_coef` would be re-scaling the reward signal.
    assert anchored["actor/policy_loss"] == pytest.approx(rebalanced["actor/policy_loss"], rel=1e-6)
    assert anchored["actor/log10_signal_ratio"] == pytest.approx(rebalanced["actor/log10_signal_ratio"], rel=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
@pytest.mark.parametrize("use_is_weights", [False, True])
def test_grpo_guard_ratio_statistics(dtype: torch.dtype, batch_size: int, use_is_weights: bool) -> None:
    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=2e-6))
    old_log_prob = torch.zeros(batch_size, dtype=dtype)
    log_prob = torch.linspace(-0.02, 0.04, batch_size, dtype=dtype).requires_grad_()
    old_mean = torch.zeros(batch_size, 2, 2, 2, dtype=dtype)
    current_mean = old_mean.clone().requires_grad_()
    weights = torch.linspace(0.5, 1.2, batch_size, dtype=dtype) if use_is_weights else None

    loss, metrics = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=torch.tensor([(-1) ** i for i in range(batch_size)], dtype=dtype),
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=current_mean,
        std_dev_t=torch.full((batch_size, 1, 1, 1), 0.5, dtype=dtype),
        sqrt_dt=torch.full((batch_size,), 0.5, dtype=dtype),
        rollout_is_weights=weights,
    )

    assert torch.isfinite(loss)
    assert all(math.isfinite(value) for value in metrics.values())
    gradients = torch.autograd.grad(loss, (log_prob, current_mean))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    if batch_size == 1:
        assert metrics["actor/ratio_std"] == 0.0
    else:
        ratios = torch.exp(log_prob.detach() * 0.25).double().tolist()
        mean = math.fsum(ratios) / batch_size
        expected_std = math.sqrt(math.fsum((ratio - mean) ** 2 for ratio in ratios) / batch_size)
        assert metrics["actor/ratio_std"] == pytest.approx(expected_std, rel=0.02, abs=2e-4)


def test_compute_policy_loss_grpo_guard() -> None:
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    from verl_omni.workers.config.diffusion.actor import FSDPDiffusionActorConfig

    batch_size = 4
    rollout_log_probs = torch.randn((batch_size,), dtype=torch.float32)
    current_log_probs = torch.randn((batch_size,), dtype=torch.float32)
    advantages = torch.randn((batch_size,), dtype=torch.float32)
    old_prev_sample_mean = torch.randn((batch_size, 16, 8, 8), dtype=torch.float32)
    prev_sample_mean = old_prev_sample_mean + 0.01 * torch.randn_like(old_prev_sample_mean)
    std_dev_t = torch.full((batch_size, 1, 1, 1), 0.5, dtype=torch.float32)
    sqrt_dt = torch.full((batch_size,), 0.3, dtype=torch.float32)

    with initialize_config_dir(
        config_dir=os.path.abspath("verl_omni/trainer/config/diffusion/actor"), version_base=None
    ):
        cfg = compose(
            config_name="dp_diffusion_actor",
            overrides=[
                "strategy=fsdp",
                "diffusion_loss.loss_mode=grpo_guard",
                "diffusion_loss.clip_ratio=2e-6",
                "diffusion_loss.adv_clip_max=5.0",
                "ppo_micro_batch_size_per_gpu=8",
            ],
        )
    actor_config: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

    grpo_guard_loss = diffusion_algos.get_diffusion_loss_fn("grpo_guard")
    pg_loss, pg_metrics = grpo_guard_loss.compute_loss(
        old_log_prob=rollout_log_probs,
        log_prob=current_log_probs,
        advantages=advantages,
        config=actor_config,
        old_prev_sample_mean=old_prev_sample_mean,
        prev_sample_mean=prev_sample_mean,
        std_dev_t=std_dev_t,
        sqrt_dt=sqrt_dt,
    )

    assert pg_loss.shape == ()
    assert isinstance(pg_loss.item(), float)
    for key in (
        "actor/ppo_kl",
        "actor/pg_clipfrac",
        "actor/pg_clipfrac_higher",
        "actor/pg_clipfrac_lower",
        "actor/ratio_mean",
        "actor/ratio_std",
    ):
        assert key in pg_metrics, key


def test_grpo_guard_per_sample_scale_and_dt_rescaling() -> None:
    """Heterogeneous per-sample timesteps must use per-sample scale and 1/sqrt_dt**2."""
    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=1e-2))
    old_log_prob = torch.tensor([-0.10, -0.25, -0.05, -0.30], dtype=torch.float32)
    log_prob = torch.tensor([-0.12, -0.21, -0.09, -0.24], dtype=torch.float32)
    advantages = torch.tensor([1.5, -0.8, 0.4, -1.2], dtype=torch.float32)
    old_mean = torch.zeros((4, 2, 4, 4), dtype=torch.float32)
    drift = torch.tensor([0.05, 0.12, 0.08, 0.15], dtype=torch.float32).view(4, 1, 1, 1)
    prev_mean = old_mean + drift
    std_dev_t = torch.tensor([5.0, 3.2, 2.5, 1.8], dtype=torch.float32).view(4, 1, 1, 1)
    sqrt_dt = torch.tensor([0.23, 0.26, 0.28, 0.31], dtype=torch.float32)

    loss, metrics = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=prev_mean,
        std_dev_t=std_dev_t,
        sqrt_dt=sqrt_dt,
    )

    sigma_ref = std_dev_t.reshape(4)
    scale_ref = sigma_ref * sqrt_dt
    mean_diff_sq = (prev_mean - old_mean).pow(2).mean(dim=(1, 2, 3))
    ratio_ref = torch.exp(((log_prob - old_log_prob) + mean_diff_sq / (2 * scale_ref.pow(2))) * scale_ref)
    unclipped = -advantages * ratio_ref
    clipped = -advantages * torch.clamp(ratio_ref, 1.0 - 1e-2, 1.0 + 1e-2)
    expected_loss = torch.mean(torch.maximum(unclipped, clipped) / sqrt_dt.pow(2))

    torch.testing.assert_close(loss, expected_loss)
    assert metrics["actor/ratio_mean"] == pytest.approx(ratio_ref.mean().item(), rel=1e-6, abs=1e-7)
    assert metrics["actor/ratio_std"] == pytest.approx(ratio_ref.std(unbiased=False).item(), rel=1e-6, abs=1e-7)
    assert metrics["actor/pg_clipfrac_higher"] == pytest.approx(
        (ratio_ref - 1.0 > 1e-2).float().mean().item(), abs=1e-7
    )
    assert metrics["actor/pg_clipfrac_lower"] == pytest.approx((1.0 - ratio_ref > 1e-2).float().mean().item(), abs=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_is_weights", [False, True])
def test_grpo_guard_micro_batch_size_invariance(dtype: torch.dtype, use_is_weights: bool) -> None:
    """Loss and gradients must be invariant to splitting a mixed-timestep batch across micro-batches."""
    torch.manual_seed(0)
    batch_size = 6
    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=1e-2))
    old_log_prob = torch.randn(batch_size, dtype=torch.float32).to(dtype)
    log_prob_base = (old_log_prob.float() + 0.02 * torch.randn(batch_size)).to(dtype)
    advantages = torch.tensor([1.2, -0.7, 0.5, -1.5, 0.9, -0.3], dtype=dtype)
    old_mean = torch.randn((batch_size, 4, 4, 4), dtype=torch.float32).to(dtype)
    prev_mean_base = (old_mean.float() + 0.05 * torch.randn_like(old_mean.float())).to(dtype)
    std_dev_t = torch.tensor([5.1, 4.9, 3.3, 2.5, 2.0, 1.6], dtype=dtype).view(batch_size, 1, 1, 1)
    sqrt_dt = torch.tensor([0.23, 0.25, 0.26, 0.28, 0.29, 0.32], dtype=dtype)
    weights = torch.linspace(0.5, 1.3, batch_size, dtype=dtype) if use_is_weights else None

    lp_full = log_prob_base.clone().requires_grad_()
    pm_full = prev_mean_base.clone().requires_grad_()
    loss_full, _ = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_log_prob,
        log_prob=lp_full,
        advantages=advantages,
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=pm_full,
        std_dev_t=std_dev_t,
        sqrt_dt=sqrt_dt,
        rollout_is_weights=weights,
    )
    grad_lp_full, grad_pm_full = torch.autograd.grad(loss_full, (lp_full, pm_full))

    loss_accum = torch.zeros((), dtype=loss_full.dtype)
    grad_lp_parts = []
    grad_pm_parts = []
    for i in range(batch_size):
        lp_i = log_prob_base[i : i + 1].clone().requires_grad_()
        pm_i = prev_mean_base[i : i + 1].clone().requires_grad_()
        w_i = weights[i : i + 1] if weights is not None else None
        loss_i, _ = diffusion_algos.GRPOGuardLoss.compute_loss(
            old_log_prob=old_log_prob[i : i + 1],
            log_prob=lp_i,
            advantages=advantages[i : i + 1],
            config=config,
            old_prev_sample_mean=old_mean[i : i + 1],
            prev_sample_mean=pm_i,
            std_dev_t=std_dev_t[i : i + 1],
            sqrt_dt=sqrt_dt[i : i + 1],
            rollout_is_weights=w_i,
        )
        g_lp_i, g_pm_i = torch.autograd.grad(loss_i / batch_size, (lp_i, pm_i))
        loss_accum = loss_accum + loss_i.detach() / batch_size
        grad_lp_parts.append(g_lp_i)
        grad_pm_parts.append(g_pm_i)

    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (2e-2, 2e-2)
    torch.testing.assert_close(loss_full.detach(), loss_accum, rtol=rtol, atol=atol)
    torch.testing.assert_close(grad_lp_full, torch.cat(grad_lp_parts, dim=0), rtol=rtol, atol=atol)
    torch.testing.assert_close(grad_pm_full, torch.cat(grad_pm_parts, dim=0), rtol=rtol, atol=atol)


def test_grpo_guard_exact_bias_cancellation_with_sde_scheduler() -> None:
    """With zero SDE noise realization across mixed timesteps, ratio_mean_bias cancels log_ratio exactly."""
    from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

    scheduler = FlowMatchSDEDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    scheduler.set_timesteps(10, device="cpu")

    step_indices = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
    timesteps = scheduler.timesteps[step_indices]
    batch_size = len(step_indices)
    torch.manual_seed(7)
    sample = torch.randn((batch_size, 4, 8, 8), dtype=torch.float32)
    v_old = torch.randn_like(sample)
    v_new = v_old + 0.05 * torch.randn_like(sample)

    # First obtain the exact old reverse-SDE mean, then evaluate both policies at prev_sample = old_mean (eps = 0).
    _, _, old_mean, _, _ = scheduler.sample_previous_step(
        model_output=v_old,
        timestep=timesteps,
        sample=sample,
        noise_level=1.2,
        sde_type="sde",
        return_logprobs=True,
        return_sqrt_dt=True,
    )
    _, old_lp, old_mean, _, _ = scheduler.sample_previous_step(
        model_output=v_old,
        timestep=timesteps,
        sample=sample,
        prev_sample=old_mean,
        noise_level=1.2,
        sde_type="sde",
        return_logprobs=True,
        return_sqrt_dt=True,
    )
    _, new_lp, new_mean, std_dev_t, sqrt_dt = scheduler.sample_previous_step(
        model_output=v_new,
        timestep=timesteps,
        sample=sample,
        prev_sample=old_mean,
        noise_level=1.2,
        sde_type="sde",
        return_logprobs=True,
        return_sqrt_dt=True,
    )

    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=2e-6))
    _, metrics = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_lp,
        log_prob=new_lp,
        advantages=torch.ones(batch_size, dtype=torch.float32),
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=new_mean,
        std_dev_t=std_dev_t,
        sqrt_dt=sqrt_dt,
    )

    assert metrics["actor/ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["actor/ratio_std"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["actor/pg_clipfrac"] == 0.0


@pytest.mark.parametrize(
    ("std_shape", "sqrt_dt_shape"),
    [
        ((), ()),
        ((1,), (1,)),
        ((1, 1, 1, 1), (1,)),
        ((4,), (4,)),
        ((4, 1, 1), (4,)),
        ((4, 1, 1, 1), (4, 1)),
        ((4, 1, 1, 1, 1), (4,)),
    ],
)
def test_grpo_guard_supported_scale_shapes(std_shape: tuple[int, ...], sqrt_dt_shape: tuple[int, ...]) -> None:
    """Scalar, singleton-batch, and per-sample (3D/4D/5D) scale tensors are all handled consistently."""
    batch_size = 4
    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=1e-2))
    old_lp = torch.zeros(batch_size, dtype=torch.float32)
    lp = torch.tensor([0.01, -0.02, 0.03, -0.01], dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32)
    old_mean = torch.zeros((batch_size, 2, 2, 2), dtype=torch.float32)
    prev_mean = torch.full_like(old_mean, 0.05)

    loss, metrics = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_lp,
        log_prob=lp,
        advantages=adv,
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=prev_mean,
        std_dev_t=torch.full(std_shape, 0.5, dtype=torch.float32),
        sqrt_dt=torch.full(sqrt_dt_shape, 0.4, dtype=torch.float32),
    )
    ref_loss, ref_metrics = diffusion_algos.GRPOGuardLoss.compute_loss(
        old_log_prob=old_lp,
        log_prob=lp,
        advantages=adv,
        config=config,
        old_prev_sample_mean=old_mean,
        prev_sample_mean=prev_mean,
        std_dev_t=torch.full((batch_size, 1, 1, 1), 0.5, dtype=torch.float32),
        sqrt_dt=torch.full((batch_size,), 0.4, dtype=torch.float32),
    )
    torch.testing.assert_close(loss, ref_loss)
    assert metrics["actor/ratio_mean"] == pytest.approx(ref_metrics["actor/ratio_mean"], rel=1e-6)


def test_grpo_guard_mismatched_scale_batch_size_raises() -> None:
    config = SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=5.0, clip_ratio=1e-2))
    kwargs = dict(
        old_log_prob=torch.zeros(4),
        log_prob=torch.zeros(4),
        advantages=torch.ones(4),
        config=config,
        old_prev_sample_mean=torch.zeros(4, 2, 2),
        prev_sample_mean=torch.zeros(4, 2, 2),
    )
    with pytest.raises(ValueError, match="std_dev_t batch size mismatch"):
        diffusion_algos.GRPOGuardLoss.compute_loss(
            **kwargs,
            std_dev_t=torch.full((3, 1, 1), 0.5),
            sqrt_dt=torch.full((4,), 0.4),
        )
    with pytest.raises(ValueError, match="sqrt_dt batch size mismatch"):
        diffusion_algos.GRPOGuardLoss.compute_loss(
            **kwargs,
            std_dev_t=torch.full((4, 1, 1), 0.5),
            sqrt_dt=torch.full((3,), 0.4),
        )


@pytest.mark.parametrize("norm_adv_by_std_in_grpo", [True, False])
@pytest.mark.parametrize("global_std", [True, False])
def test_dance_grpo_advantage_return(norm_adv_by_std_in_grpo: bool, global_std: bool) -> None:
    """``dance_grpo`` reuses the ``flow_grpo`` advantage estimator."""
    batch_size = 8
    steps = 10
    sample_level_rewards = torch.randn((batch_size, steps), dtype=torch.float32)
    uid = np.array([f"uid-{idx}" for idx in range(batch_size)], dtype=object)

    advantages, returns = diffusion_algos.compute_flow_grpo_outcome_advantage(
        sample_level_rewards=sample_level_rewards,
        index=uid,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        global_std=global_std,
    )

    assert advantages.shape == returns.shape == (batch_size, steps)


def test_magi2_adapter_preserves_native_dtypes():
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    assert Magi2DiffusionNFTAdapter.preserve_module_dtype()
    assert Magi2DiffusionNFTAdapter.preserve_fsdp_parameter_dtypes()


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp1", "ddp"])
def test_magi2_adapter_rejects_unsupported_strategy(strategy):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises(NotImplementedError, match="only FSDP2"):
        Magi2DiffusionNFTAdapter.validate_engine_config(
            SimpleNamespace(strategy=strategy, ulysses_sequence_parallel_size=1)
        )


@pytest.mark.parametrize("model_dtype", ["bfloat16", "bf16"])
def test_magi2_adapter_accepts_fsdp2(model_dtype):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    Magi2DiffusionNFTAdapter.validate_engine_config(
        SimpleNamespace(
            strategy="fsdp2",
            ulysses_sequence_parallel_size=1,
            model_dtype=model_dtype,
        )
    )


@pytest.mark.parametrize("model_dtype", ["fp32", "float16", "float32", "fp16"])
def test_magi2_adapter_rejects_unsupported_model_dtype(model_dtype):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises(ValueError, match="requires engine model_dtype"):
        Magi2DiffusionNFTAdapter.validate_engine_config(
            SimpleNamespace(
                strategy="fsdp2",
                ulysses_sequence_parallel_size=1,
                model_dtype=model_dtype,
            )
        )


@pytest.mark.parametrize("ulysses_size", [2, 4, 8])
def test_magi2_adapter_rejects_ulysses_parallelism(ulysses_size):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises(NotImplementedError, match="Ulysses"):
        Magi2DiffusionNFTAdapter.validate_engine_config(
            SimpleNamespace(strategy="fsdp2", ulysses_sequence_parallel_size=ulysses_size)
        )
