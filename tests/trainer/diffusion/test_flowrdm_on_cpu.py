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
"""CPU tests for FlowRDM configuration validation, RDM witness math, batch prep, and velocity loss."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu

import verl_omni
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss, FlowRDMLoss, get_diffusion_loss_fn
from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
    _to_diffusion_worker_tensordict,
    group_index_from_uid,
)
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig


def test_flowrdm_loss_config_defaults():
    cfg = DiffusionLossConfig()
    assert cfg.flowrdm_kernel == "gaussian"
    assert cfg.flowrdm_bandwidth_multiplier == 0.5
    assert cfg.flowrdm_step_size == 1.0
    assert cfg.flowrdm_representation_mode == "dit_text_latent"
    assert cfg.flowrdm_feature_chunk == 8
    assert cfg.flowrdm_pull_back_chunk == 4
    assert cfg.flowrdm_fixed_bandwidths is None


def test_flowrdm_loss_config_accepts_valid_overrides():
    cfg = DiffusionLossConfig(
        flowrdm_kernel="linear",
        flowrdm_bandwidth_multiplier=1.25,
        flowrdm_step_size=0.5,
        flowrdm_representation_mode="latent",
        flowrdm_feature_chunk=16,
        flowrdm_pull_back_chunk=2,
        flowrdm_fixed_bandwidths={"latent": 1.5, "dit_text": 2.0},
    )
    assert cfg.flowrdm_kernel == "linear"
    assert cfg.flowrdm_bandwidth_multiplier == pytest.approx(1.25)
    assert cfg.flowrdm_step_size == pytest.approx(0.5)
    assert cfg.flowrdm_representation_mode == "latent"
    assert cfg.flowrdm_feature_chunk == 16
    assert cfg.flowrdm_pull_back_chunk == 2
    assert cfg.flowrdm_fixed_bandwidths == {"latent": 1.5, "dit_text": 2.0}


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"flowrdm_kernel": "laplacian"}, "flowrdm_kernel"),
        ({"flowrdm_bandwidth_multiplier": 0.0}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_bandwidth_multiplier": float("nan")}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_bandwidth_multiplier": True}, "flowrdm_bandwidth_multiplier"),
        ({"flowrdm_step_size": -1.0}, "flowrdm_step_size"),
        ({"flowrdm_step_size": float("inf")}, "flowrdm_step_size"),
        ({"flowrdm_step_size": True}, "flowrdm_step_size"),
        ({"flowrdm_representation_mode": "unknown"}, "flowrdm_representation_mode"),
        ({"flowrdm_feature_chunk": 0}, "flowrdm_feature_chunk"),
        ({"flowrdm_feature_chunk": True}, "flowrdm_feature_chunk"),
        ({"flowrdm_pull_back_chunk": 0}, "flowrdm_pull_back_chunk"),
        ({"flowrdm_pull_back_chunk": False}, "flowrdm_pull_back_chunk"),
        ({"flowrdm_fixed_bandwidths": {}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": 0.0}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": float("nan")}}, "flowrdm_fixed_bandwidths"),
        ({"flowrdm_fixed_bandwidths": {"latent": True}}, "flowrdm_fixed_bandwidths"),
    ],
)
def test_flowrdm_loss_config_rejects_invalid_values(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DiffusionLossConfig(**kwargs)


def _make_flowrdm_actor_config(**loss_kwargs) -> DiffusionActorConfig:
    loss_cfg = DiffusionLossConfig(**loss_kwargs)
    return DiffusionActorConfig(strategy="fsdp2", rollout_n=1, diffusion_loss=loss_cfg)


def test_flowrdm_centered_weights_and_witness_gradient_match_reference():
    generator = torch.Generator().manual_seed(20261225)
    num_groups, group_size, dim = 3, 4, 6
    features = torch.randn(num_groups * group_size, dim, generator=generator, dtype=torch.float32)
    rewards = torch.tensor(
        [0.2, 1.5, -0.4, 0.9, -1.2, 0.3, 2.1, -0.6, 3.0, 1.0, 2.5, -0.5],
        dtype=torch.float32,
    )
    group_index = torch.arange(num_groups, dtype=torch.long).repeat_interleave(group_size)

    alpha, active = FlowRDMLoss.centered_weights(rewards, group_index, num_groups)
    assert alpha.dtype == torch.float64
    assert active.dtype == torch.bool
    assert active.tolist() == [True, True, True]

    f64 = features.double()
    r64 = rewards.double()
    expected_alpha = torch.zeros_like(r64)
    pair_dists = []
    for group in range(num_groups):
        rows = group_index == group
        r_g = r64[rows]
        centered = r_g - r_g.mean()
        mad = centered.abs().mean()
        expected_alpha[rows] = centered / ((group_size - 1) * mad)
        assert alpha[rows].sum().item() == pytest.approx(0.0, abs=1e-12)

        x_g = f64[rows]
        dists = torch.cdist(x_g, x_g)
        tri_i, tri_j = torch.triu_indices(group_size, group_size, 1)
        pair_dists.append(dists[tri_i, tri_j])

    torch.testing.assert_close(alpha, expected_alpha, rtol=1e-6, atol=1e-6)

    bandwidth = FlowRDMLoss.median_bandwidth(features, group_index, num_groups, multiplier=0.5)
    expected_bandwidth = 0.5 * float(torch.cat(pair_dists).median().item())
    assert isinstance(bandwidth, float)
    assert bandwidth == pytest.approx(expected_bandwidth, rel=1e-6, abs=1e-6)

    d_lin, mmd2_lin = FlowRDMLoss.witness_gradient(
        features,
        alpha,
        group_index,
        num_groups,
        kernel="linear",
    )
    d_gauss, mmd2_gauss = FlowRDMLoss.witness_gradient(
        features,
        alpha,
        group_index,
        num_groups,
        kernel="gaussian",
        bandwidth=bandwidth,
    )
    assert d_lin.dtype == torch.float64 and mmd2_lin.dtype == torch.float64
    assert d_gauss.dtype == torch.float64 and mmd2_gauss.dtype == torch.float64

    expected_d_lin = torch.zeros_like(f64)
    expected_mmd2_lin = torch.zeros(num_groups, dtype=torch.float64)
    expected_d_gauss = torch.zeros_like(f64)
    expected_mmd2_gauss = torch.zeros(num_groups, dtype=torch.float64)

    for group in range(num_groups):
        rows = (group_index == group).nonzero(as_tuple=True)[0]
        x_g = f64[rows]
        w_g = expected_alpha[rows]

        k_lin = x_g @ x_g.T
        expected_d_lin[rows] = (w_g[:, None] * x_g).sum(dim=0, keepdim=True).expand_as(x_g)
        expected_mmd2_lin[group] = w_g @ k_lin @ w_g

        k_gauss = torch.exp(-torch.cdist(x_g, x_g).square() / (2.0 * expected_bandwidth**2))
        expected_mmd2_gauss[group] = w_g @ k_gauss @ w_g
        for local_idx, global_idx in enumerate(rows.tolist()):
            point = x_g[local_idx].clone().requires_grad_(True)
            sq_dist = (point[None, :] - x_g).square().sum(dim=1)
            witness = (w_g * torch.exp(-sq_dist / (2.0 * expected_bandwidth**2))).sum()
            (grad_point,) = torch.autograd.grad(witness, point)
            expected_d_gauss[global_idx] = grad_point

    torch.testing.assert_close(d_lin, expected_d_lin, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(mmd2_lin, expected_mmd2_lin, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(d_gauss, expected_d_gauss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(mmd2_gauss, expected_mmd2_gauss, rtol=1e-6, atol=1e-6)

    normed, has_signal = FlowRDMLoss.normalize_group_rms(d_gauss, group_index, num_groups, active)
    assert normed.dtype == torch.float32
    assert has_signal.dtype == torch.bool
    assert has_signal.tolist() == [True, True, True]
    for group in range(num_groups):
        rows = group_index == group
        group_rms = d_gauss[rows].square().mean().sqrt()
        torch.testing.assert_close(normed[rows], (d_gauss[rows] / group_rms).float(), rtol=1e-6, atol=1e-6)
        assert normed[rows].square().mean().sqrt().item() == pytest.approx(1.0, abs=1e-6)

    perm = torch.tensor([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11], dtype=torch.long)
    alpha_perm, active_perm = FlowRDMLoss.centered_weights(rewards[perm], group_index[perm], num_groups)
    h_perm = FlowRDMLoss.median_bandwidth(features[perm], group_index[perm], num_groups, multiplier=0.5)
    d_perm, _ = FlowRDMLoss.witness_gradient(
        features[perm], alpha_perm, group_index[perm], num_groups, kernel="gaussian", bandwidth=h_perm
    )
    normed_perm, _ = FlowRDMLoss.normalize_group_rms(d_perm, group_index[perm], num_groups, active_perm)
    assert h_perm == pytest.approx(bandwidth, rel=1e-6, abs=1e-6)
    torch.testing.assert_close(normed_perm, normed[perm], rtol=1e-6, atol=1e-6)


def test_flowrdm_linear_latent_matches_diffusion_art_proposition_1():
    generator = torch.Generator().manual_seed(7)
    num_groups, group_size = 4, 4
    latents = torch.randn(num_groups * group_size, 2, 3, 3, generator=generator, dtype=torch.float32)
    rewards = torch.tensor(
        [
            -0.5,
            0.2,
            1.4,
            2.1,
            3.0,
            -1.0,
            0.0,
            0.5,
            0.1,
            0.9,
            0.4,
            -0.2,
            0.7,
            0.7,
            0.7,
            0.7,
        ],
        dtype=torch.float32,
    )
    group_index = torch.arange(num_groups, dtype=torch.long).repeat_interleave(group_size)

    alpha, active = FlowRDMLoss.centered_weights(rewards, group_index, num_groups)
    d_lin, _ = FlowRDMLoss.witness_gradient(latents, alpha, group_index, num_groups, kernel="linear")
    flowrdm_guidance, has_signal = FlowRDMLoss.normalize_group_rms(
        d_lin.reshape_as(latents), group_index, num_groups, active
    )

    art_direction, art_active = DiffusionARTLoss.guidance(latents, rewards, group_index, num_groups)
    art_guidance = art_direction[group_index]

    assert has_signal.tolist() == [True, True, True, False]
    assert has_signal.tolist() == art_active.tolist()

    active_rows = group_index < 3
    cos = F.cosine_similarity(
        flowrdm_guidance[active_rows].flatten(1),
        art_guidance[active_rows].flatten(1),
        dim=1,
    )
    assert bool((cos > 0.999999).all())
    torch.testing.assert_close(flowrdm_guidance, art_guidance, rtol=1e-5, atol=1e-5)


def test_flowrdm_gaussian_kernel_separates_bimodal_clusters():
    bandwidth = 1.0
    features = torch.tensor(
        [
            [-5.0, 0.0, 0.0, 0.0],
            [-4.2, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0],
            [4.2, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    rewards = torch.tensor([1.0, -1.0, 1.2, -1.0], dtype=torch.float32)
    group_index = torch.zeros(4, dtype=torch.long)

    alpha, active = FlowRDMLoss.centered_weights(rewards, group_index, 1)
    assert active.tolist() == [True]

    d_lin, _ = FlowRDMLoss.witness_gradient(features, alpha, group_index, 1, kernel="linear")
    d_gauss, _ = FlowRDMLoss.witness_gradient(features, alpha, group_index, 1, kernel="gaussian", bandwidth=bandwidth)

    torch.testing.assert_close(d_lin[0], d_lin[1], rtol=0, atol=1e-12)
    torch.testing.assert_close(d_lin[1], d_lin[3], rtol=0, atol=1e-12)
    assert d_lin[1, 0].item() > 0.0

    to_mode_a = (features[0] - features[1]).double()
    to_mode_b = (features[2] - features[3]).double()
    cos_a = F.cosine_similarity(d_gauss[1].unsqueeze(0), to_mode_a.unsqueeze(0)).item()
    cos_b = F.cosine_similarity(d_gauss[3].unsqueeze(0), to_mode_b.unsqueeze(0)).item()
    assert d_gauss[1, 0].item() < 0.0
    assert d_gauss[3, 0].item() > 0.0
    assert cos_a > 0.9999
    assert cos_b > 0.9999
    assert float(torch.dot(d_gauss[1], d_gauss[3]).item()) < 0.0


def test_inactive_and_nonfinite_groups_and_degenerate_bandwidth():
    generator = torch.Generator().manual_seed(99)
    features = torch.randn(8, 4, generator=generator, dtype=torch.float32)
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.5, -1.0, 0.5, 2.0], dtype=torch.float32)
    group_index = torch.tensor([0, 0, 0, 0, 1, 2, 2, 2], dtype=torch.long)

    alpha, active = FlowRDMLoss.centered_weights(rewards, group_index, 3)
    assert active.tolist() == [False, False, True]
    assert torch.isfinite(alpha).all()
    assert torch.count_nonzero(alpha[group_index != 2]) == 0

    bandwidth = FlowRDMLoss.median_bandwidth(features, group_index, 3)
    assert bandwidth > 0.0

    for kernel in ("gaussian", "linear"):
        kw = {"bandwidth": bandwidth} if kernel == "gaussian" else {}
        d_raw, mmd2 = FlowRDMLoss.witness_gradient(features, alpha, group_index, 3, kernel=kernel, **kw)
        normed, has_signal = FlowRDMLoss.normalize_group_rms(d_raw.reshape(8, 2, 2), group_index, 3, active)
        assert torch.isfinite(d_raw).all()
        assert torch.isfinite(mmd2).all()
        assert torch.isfinite(normed).all()
        assert torch.count_nonzero(d_raw[group_index != 2]) == 0
        assert mmd2[:2].tolist() == [0.0, 0.0]
        assert has_signal.tolist() == [False, False, True]
        assert torch.count_nonzero(normed[group_index != 2]) == 0
        assert normed[group_index == 2].square().mean().sqrt().item() == pytest.approx(1.0, abs=1e-6)

    corrupted = torch.randn(6, 4, generator=generator, dtype=torch.float64)
    corrupted[0, 1] = float("nan")
    corrupted[2:4] = 0.0
    normed_corrupted, signal_corrupted = FlowRDMLoss.normalize_group_rms(
        corrupted,
        torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        3,
        torch.tensor([True, True, True]),
    )
    assert torch.isfinite(normed_corrupted).all()
    assert signal_corrupted.tolist() == [False, False, True]
    assert torch.count_nonzero(normed_corrupted[:4]) == 0

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_rewards = rewards.clone()
        bad_rewards[0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            FlowRDMLoss.centered_weights(bad_rewards, group_index, 3)

        bad_features = features.clone()
        bad_features[0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            FlowRDMLoss.median_bandwidth(bad_features, group_index, 3)
        with pytest.raises(ValueError, match="finite"):
            FlowRDMLoss.witness_gradient(bad_features, alpha, group_index, 3, kernel="linear")

    identical_features = torch.ones(6, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="degenerate|zero"):
        FlowRDMLoss.median_bandwidth(identical_features, torch.tensor([0, 0, 0, 1, 1, 1]), 2)

    with pytest.raises(ValueError, match="two"):
        FlowRDMLoss.median_bandwidth(torch.randn(3, 4), torch.tensor([0, 1, 2]), 3)


def test_flowrdm_compute_loss_matches_art_loss_terms_and_respects_step_size():
    loss_fn = get_diffusion_loss_fn("flow_rdm")
    assert isinstance(loss_fn, FlowRDMLoss)
    assert loss_fn.uses_old_adapter is True
    assert loss_fn.requires_advantages is False
    assert loss_fn.requires_old_log_probs is False
    assert loss_fn.requires_whole_groups is True

    generator = torch.Generator().manual_seed(123)
    batch_size = 4
    old_pred = torch.randn(batch_size, 2, 3, 3, generator=generator, dtype=torch.float32)
    raw_guidance = torch.randn(batch_size, 2, 3, 3, generator=generator, dtype=torch.float32)
    guidance = raw_guidance / raw_guidance.flatten(1).square().mean(dim=1).sqrt()[:, None, None, None]
    guidance[3] = 0.0

    sigma = torch.tensor([0.9, 0.7, 0.5, 0.3], dtype=torch.float32)
    sigma_next = torch.tensor([0.8, 0.6, 0.4, 0.2], dtype=torch.float32)
    t_expanded = sigma.view(batch_size, 1, 1, 1)

    forward_pred = torch.stack(
        [
            old_pred[0] - 0.5 * guidance[0],
            old_pred[1] + 0.5 * guidance[1],
            old_pred[2] - 1e-4 * guidance[2],
            old_pred[3] + 0.2,
        ]
    ).requires_grad_(True)
    old_with_grad = old_pred.clone().requires_grad_(True)
    guidance_with_grad = guidance.clone().requires_grad_(True)

    cfg = _make_flowrdm_actor_config(
        flowrdm_step_size=0.75,
        art_mask_threshold=1e-5,
        art_reference_noise_level=0.8,
    )
    loss, metrics = FlowRDMLoss.compute_loss(
        forward_prediction=forward_pred,
        old_prediction=old_with_grad,
        t_expanded=t_expanded,
        flowrdm_guidance=guidance_with_grad,
        sigma_next=sigma_next,
        config=cfg,
    )

    expected_terms = DiffusionARTLoss.loss_terms(
        forward_pred.detach(),
        old_pred,
        guidance,
        sigma,
        sigma_next,
        guidance_gain=0.75,
        mask_threshold=1e-5,
        reference_noise_level=0.8,
    )
    torch.testing.assert_close(loss.detach(), expected_terms["per_item_loss"].mean(), rtol=1e-6, atol=1e-6)
    assert expected_terms["masked"].tolist() == [True, False, False, False]
    assert expected_terms["active"].tolist() == [True, True, True, False]

    for key in ("flowrdm/loss", "flowrdm/masked_fraction", "flowrdm/active_fraction", "flowrdm/movement_score"):
        assert key in metrics
    assert metrics["flowrdm/loss"] == pytest.approx(loss.item(), abs=1e-6)
    assert metrics["flowrdm/masked_fraction"] == pytest.approx(0.25, abs=1e-6)
    assert metrics["flowrdm/active_fraction"] == pytest.approx(0.75, abs=1e-6)
    assert metrics["flowrdm/movement_score"] == pytest.approx(expected_terms["movement_score"].mean().item(), abs=1e-6)

    loss.backward()
    assert forward_pred.grad is not None and torch.isfinite(forward_pred.grad).all()
    assert torch.count_nonzero(forward_pred.grad[0]) == 0
    assert torch.count_nonzero(forward_pred.grad[1]) > 0
    assert torch.count_nonzero(forward_pred.grad[2]) > 0
    assert torch.count_nonzero(forward_pred.grad[3]) == 0
    assert old_with_grad.grad is None
    assert guidance_with_grad.grad is None

    zero_drift_half = old_pred.clone().requires_grad_(True)
    loss_half, _ = FlowRDMLoss.compute_loss(
        forward_prediction=zero_drift_half,
        old_prediction=old_pred,
        t_expanded=t_expanded,
        flowrdm_guidance=guidance,
        sigma_next=sigma_next,
        config=_make_flowrdm_actor_config(flowrdm_step_size=0.5),
    )
    zero_drift_triple = old_pred.clone().requires_grad_(True)
    loss_triple, _ = FlowRDMLoss.compute_loss(
        forward_prediction=zero_drift_triple,
        old_prediction=old_pred,
        t_expanded=t_expanded,
        flowrdm_guidance=guidance,
        sigma_next=sigma_next,
        config=_make_flowrdm_actor_config(flowrdm_step_size=1.5),
    )
    assert loss_triple.item() == pytest.approx(9.0 * loss_half.item(), rel=1e-6, abs=1e-6)
    (grad_half,) = torch.autograd.grad(loss_half, zero_drift_half)
    (grad_triple,) = torch.autograd.grad(loss_triple, zero_drift_triple)
    torch.testing.assert_close(grad_triple, 3.0 * grad_half, rtol=1e-6, atol=1e-6)

    anchor = torch.tensor([False, False, False, True])
    anchored_pred = forward_pred.detach().clone().requires_grad_(True)
    result = loss_fn(
        config=cfg,
        model_output={
            "forward_prediction": anchored_pred,
            "old_prediction": old_pred,
            "t_expanded": t_expanded,
        },
        data=TensorDict(
            {"flowrdm_guidance": guidance, "sigma_next": sigma_next, "flowrdm_anchor": anchor},
            batch_size=[batch_size],
        ),
    )
    (anchored_grad,) = torch.autograd.grad(result.loss, anchored_pred)
    assert torch.count_nonzero(anchored_grad[3]) > 0


def test_flowrdm_loss_config_accepts_flow_rdm_loss_mode():
    cfg = DiffusionLossConfig(loss_mode="flow_rdm")
    assert cfg.loss_mode == "flow_rdm"


@pytest.mark.parametrize(
    "num_prompts,group_size,num_updates,dp_size",
    [
        (4, 6, 2, 4),
        (2, 8, 2, 4),
        (8, 16, 2, 8),
        (3, 4, 1, 3),
    ],
)
def test_whole_group_window_order_keeps_complete_groups_across_dp_ranks(num_prompts, group_size, num_updates, dp_size):
    batch_size = num_prompts * group_size
    uid = [f"prompt_{i % num_prompts}" for i in range(batch_size)]
    group_id, group_count = group_index_from_uid(np.array(uid, dtype=object))
    assert group_count == num_prompts

    order = FlowRDMLoss.whole_group_window_order(group_id, num_updates, dp_size)
    assert order.dtype == torch.int64
    assert order.shape == (batch_size,)
    assert sorted(order.tolist()) == list(range(batch_size))

    batch = DataProto.from_dict(
        tensors={
            "group_id": group_id,
            "row_id": torch.arange(batch_size, dtype=torch.long),
        },
        non_tensors={"uid": np.array(uid, dtype=object)},
    )
    batch.reorder(order)

    prompts_per_window = num_prompts // num_updates
    mini_rows_per_rank = (prompts_per_window * group_size) // dp_size
    rank_windows: list[list[TensorDict]] = []
    for rank, rank_chunk in enumerate(batch.chunk(chunks=dp_size)):
        iterator = tu.make_iterator(
            _to_diffusion_worker_tensordict(rank_chunk),
            mini_batch_size=mini_rows_per_rank,
            epochs=1,
            seed=42 + rank,
            dataloader_kwargs={"shuffle": False},
        )
        rank_mini_batches = list(iterator)
        assert len(rank_mini_batches) == num_updates
        rank_windows.append(rank_mini_batches)

    seen_groups: set[int] = set()
    for window_idx in range(num_updates):
        gathered_groups = torch.cat([rank_windows[rank][window_idx]["group_id"] for rank in range(dp_size)])
        gathered_rows = torch.cat([rank_windows[rank][window_idx]["row_id"] for rank in range(dp_size)])
        unique_groups, counts = torch.unique(gathered_groups, sorted=True, return_counts=True)
        assert unique_groups.numel() == prompts_per_window
        assert counts.tolist() == [group_size] * prompts_per_window
        window_set = set(unique_groups.tolist())
        assert seen_groups.isdisjoint(window_set)
        seen_groups |= window_set
        for grp in unique_groups.tolist():
            grp_rows = gathered_rows[gathered_groups == grp].tolist()
            assert grp_rows == sorted(grp_rows)

    assert seen_groups == set(range(num_prompts))


@pytest.mark.parametrize(
    "group_index,num_updates,dp_size,match",
    [
        (torch.tensor([0, 0, 0, 1, 1], dtype=torch.long), 1, 1, "same size"),
        (torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long), 2, 1, "divisible by num_updates"),
        (torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long), 2, 2, "divisible by dp_size"),
        (torch.tensor([], dtype=torch.long), 1, 1, "same size|non-empty"),
        (torch.tensor([0.0, 0.0, 1.0, 1.0]), 1, 1, "integer"),
        (torch.tensor([0, 0, 1, 1], dtype=torch.long), 0, 1, "num_updates"),
        (torch.tensor([0, 0, 1, 1], dtype=torch.long), 1, 0, "dp_size"),
    ],
)
def test_whole_group_window_order_rejects_invalid_layouts(group_index, num_updates, dp_size, match):
    with pytest.raises(ValueError, match=match):
        FlowRDMLoss.whole_group_window_order(group_index, num_updates, dp_size)


def _make_flowrdm_rollout_batch(uid: list[str], num_steps: int = 5, seed: int = 17) -> DataProto:
    generator = torch.Generator().manual_seed(seed)
    batch_size = len(uid)
    schedule = torch.linspace(1000.0, 100.0, num_steps)
    return DataProto.from_dict(
        tensors={
            "all_latents": torch.randn(batch_size, num_steps + 1, 4, 3, 3, generator=generator),
            "all_timesteps": schedule.expand(batch_size, -1).clone(),
            "all_log_probs": torch.zeros(batch_size, num_steps),
            "prompt_embeds": torch.randn(batch_size, 5, 8, generator=generator),
        },
        non_tensors={"uid": np.array(uid, dtype=object)},
    )


def _make_flowrdm_prep_config(mini_prompts: int, n_resp: int, gpus: int, **loss_overrides):
    loss_dict = {
        "loss_mode": "flow_rdm",
        "flowrdm_kernel": "gaussian",
        "flowrdm_bandwidth_multiplier": 0.5,
        "flowrdm_step_size": 1.0,
        "flowrdm_representation_mode": "dit_text_latent",
        "flowrdm_feature_chunk": 8,
        "flowrdm_pull_back_chunk": 4,
        "flowrdm_fixed_bandwidths": None,
        **loss_overrides,
    }
    return OmegaConf.create(
        {
            "algorithm": {
                "old_policy_decay_schedule": "copy",
                "old_policy_update_interval": 1,
            },
            "actor_rollout_ref": {
                "actor": {
                    "ppo_mini_batch_size": mini_prompts,
                    "shuffle": False,
                    "fsdp_config": {"ulysses_sequence_parallel_size": 1},
                    "diffusion_loss": loss_dict,
                },
                "rollout": {"n": n_resp},
            },
            "trainer": {"n_gpus_per_node": gpus, "nnodes": 1},
        }
    )


def test_prepare_actor_batch_produces_flowrdm_tensors_and_meta_info():
    uid_single = ["p0", "p0", "p0", "p0", "p1", "p1", "p1", "p1"]
    batch_single = _make_flowrdm_rollout_batch(uid_single, num_steps=5)
    orig_latents = batch_single.batch["all_latents"].clone()
    orig_timesteps = batch_single.batch["all_timesteps"].clone()
    rewards_single = torch.linspace(-1.0, 2.0, len(uid_single), dtype=torch.float64)

    cfg_single = _make_flowrdm_prep_config(
        mini_prompts=2,
        n_resp=4,
        gpus=2,
        flowrdm_kernel="linear",
        flowrdm_bandwidth_multiplier=0.75,
        flowrdm_step_size=1.25,
        flowrdm_representation_mode="latent",
        flowrdm_feature_chunk=12,
        flowrdm_pull_back_chunk=3,
        flowrdm_fixed_bandwidths={"latent": 2.5},
    )
    prepared = FlowRDMLoss.prepare_actor_batch(batch_single, rewards_single, cfg_single)

    torch.testing.assert_close(prepared.batch["train_latents"], orig_latents[:, :-1])
    torch.testing.assert_close(prepared.batch["train_timesteps"], orig_timesteps)
    torch.testing.assert_close(prepared.batch["train_timesteps_next"][:, :-1], orig_timesteps[:, 1:])
    assert bool((prepared.batch["train_timesteps_next"][:, -1] == 0).all())
    torch.testing.assert_close(prepared.batch["latents_clean"], orig_latents[:, -1])
    assert prepared.batch["flowrdm_group_id"].dtype == torch.int64
    assert prepared.batch["flowrdm_group_id"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert prepared.batch["flowrdm_rewards"].dtype == torch.float32
    torch.testing.assert_close(prepared.batch["flowrdm_rewards"], rewards_single.float())
    assert "all_latents" not in prepared.batch.keys()
    assert "all_log_probs" not in prepared.batch.keys()

    assert prepared.meta_info["flowrdm_kernel"] == "linear"
    assert prepared.meta_info["flowrdm_bandwidth_multiplier"] == pytest.approx(0.75)
    assert prepared.meta_info["flowrdm_step_size"] == pytest.approx(1.25)
    assert prepared.meta_info["flowrdm_representation_mode"] == "latent"
    assert prepared.meta_info["flowrdm_feature_chunk"] == 12
    assert prepared.meta_info["flowrdm_pull_back_chunk"] == 3
    assert prepared.meta_info["flowrdm_fixed_bandwidths"] == {"latent": 2.5}
    assert isinstance(prepared.meta_info["flowrdm_fixed_bandwidths"], dict)
    assert prepared.meta_info["old_policy_decay"] == 0.0

    worker_td = _to_diffusion_worker_tensordict(prepared)
    assert tu.get_non_tensor_data(worker_td, "flowrdm_kernel", default=None) == "linear"
    assert tu.get_non_tensor_data(worker_td, "flowrdm_fixed_bandwidths", default=None) == {"latent": 2.5}

    uid_multi = [f"g{i % 4}" for i in range(16)]
    batch_multi = _make_flowrdm_rollout_batch(uid_multi, num_steps=4, seed=29)
    multi_latents = batch_multi.batch["all_latents"].clone()
    rewards_multi = torch.arange(16, dtype=torch.float32)
    raw_group_id, _ = group_index_from_uid(np.array(uid_multi, dtype=object))
    expected_order = FlowRDMLoss.whole_group_window_order(raw_group_id, num_updates=2, dp_size=4)

    prepared_multi = FlowRDMLoss.prepare_actor_batch(
        batch_multi,
        rewards_multi,
        _make_flowrdm_prep_config(mini_prompts=2, n_resp=4, gpus=4),
    )
    torch.testing.assert_close(prepared_multi.batch["latents_clean"], multi_latents[expected_order, -1])
    torch.testing.assert_close(prepared_multi.batch["flowrdm_rewards"], rewards_multi[expected_order])
    assert prepared_multi.batch["flowrdm_group_id"].tolist() == raw_group_id[expected_order].tolist()

    with pytest.raises(ValueError, match="uid"):
        FlowRDMLoss.prepare_actor_batch(
            DataProto.from_dict(tensors={"all_latents": orig_latents, "all_timesteps": orig_timesteps}),
            rewards_single.float(),
            cfg_single,
        )
    truncated = _make_flowrdm_rollout_batch(uid_single, num_steps=5)
    truncated.batch["all_latents"] = truncated.batch["all_latents"][:, 1:]
    with pytest.raises(ValueError, match="all_latents"):
        FlowRDMLoss.prepare_actor_batch(truncated, rewards_single.float(), cfg_single)


def _compose_diffusion_trainer_config(overrides: list[str]):
    config_dir = Path(verl_omni.__file__).parent / "trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


FLOWRDM_RECIPE_OVERRIDES = [
    "data.train_batch_size=8",
    "algorithm.trainer_type=direct_preference",
    "algorithm.sample_source=online",
    "algorithm.timestep_fraction=1.0",
    "algorithm.old_policy_decay_schedule=copy",
    "algorithm.old_policy_update_interval=1",
    "actor_rollout_ref.model.algorithm=flow_rdm",
    "actor_rollout_ref.model.model_type=diffusion_nft_model",
    "actor_rollout_ref.model.lora_rank=32",
    'actor_rollout_ref.model.policy_state_adapters=["default","old"]',
    "actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_rdm",
    "actor_rollout_ref.actor.ppo_mini_batch_size=4",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4",
    "actor_rollout_ref.actor.ppo_epochs=1",
    "actor_rollout_ref.actor.shuffle=false",
    "actor_rollout_ref.actor.use_kl_loss=false",
    "actor_rollout_ref.actor.strategy=fsdp2",
    "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1",
    "actor_rollout_ref.rollout.n=16",
    "actor_rollout_ref.rollout.calculate_log_probs=false",
    "actor_rollout_ref.rollout.rollout_adapter=old",
    "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
    "actor_rollout_ref.rollout.algo.noise_level=0.7",
    "actor_rollout_ref.rollout.algo.sde_window_size=null",
    "actor_rollout_ref.rollout.algo.sde_window_range=null",
    "trainer.n_gpus_per_node=8",
    "trainer.nnodes=1",
    "trainer.use_v1=true",
    "trainer.v1.trainer_mode=sync",
    "trainer.v1.sampler.drop_incomplete_groups=true",
]


@pytest.mark.parametrize(
    "extra_overrides",
    [
        [],
        ["trainer.n_gpus_per_node=2"],
        [
            "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=2",
            "actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode=latent",
        ],
        ["actor_rollout_ref.rollout.algo.noise_level=0.0"],
        ["actor_rollout_ref.rollout.pipeline.guidance_scale=4.5"],
    ],
)
def test_validate_trainer_config_accepts_live_recipe_configs(extra_overrides):
    cfg = _compose_diffusion_trainer_config(FLOWRDM_RECIPE_OVERRIDES + extra_overrides)
    assert cfg.actor_rollout_ref.actor.diffusion_loss.loss_mode == "flow_rdm"
    FlowRDMLoss.validate_trainer_config(cfg)


@pytest.mark.parametrize(
    "bad_overrides,match",
    [
        (["trainer.use_v1=false"], "use_v1"),
        (["trainer.v1.trainer_mode=separate_async"], "separate_async"),
        (["trainer.v1.trainer_mode=colocate_async"], "colocate_async"),
        (["+trainer.trainer_mode=colocate_async"], "colocate_async"),
        (["trainer.v1.sampler.drop_incomplete_groups=false"], "drop_incomplete_groups"),
        (["actor_rollout_ref.model.model_type=diffusion_model"], "diffusion_nft_model"),
        (["actor_rollout_ref.model.algorithm=diffusion_art"], "model.algorithm must be flow_rdm"),
        (["actor_rollout_ref.model.lora_rank=0"], "lora_rank"),
        (['actor_rollout_ref.model.policy_state_adapters=["default"]'], "policy_state_adapters"),
        (["actor_rollout_ref.rollout.rollout_adapter=default"], "rollout_adapter"),
        (["actor_rollout_ref.actor.use_kl_loss=true"], "use_kl_loss"),
        (["actor_rollout_ref.actor.enable_timestep_staging=true"], "enable_timestep_staging"),
        (["actor_rollout_ref.actor.shuffle=true"], "shuffle"),
        (["actor_rollout_ref.actor.ppo_epochs=2"], "ppo_epochs"),
        (["actor_rollout_ref.actor.ppo_epochs=null"], "ppo_epochs"),
        (["actor_rollout_ref.actor.ppo_epochs=true"], "ppo_epochs"),
        (["actor_rollout_ref.rollout.n=1"], "rollout.n"),
        (["data.train_batch_size=10"], "train_batch_size"),
        (
            [
                "data.train_batch_size=6",
                "actor_rollout_ref.actor.ppo_mini_batch_size=3",
                "actor_rollout_ref.rollout.n=6",
            ],
            "divisible by.*dp",
        ),
        (["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=3"], "ppo_micro_batch_size_per_gpu"),
        (["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null"], "ppo_micro_batch_size_per_gpu"),
        (["actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=2"], "ulysses_sequence_parallel_size"),
        (["actor_rollout_ref.rollout.calculate_log_probs=true"], "calculate_log_probs"),
        (["actor_rollout_ref.rollout.algo.sde_window_size=2"], "sde_window_size"),
        (["actor_rollout_ref.rollout.algo.sde_window_range=[0,4]"], "sde_window_range"),
        (["actor_rollout_ref.rollout.algo.noise_level=-0.1"], "noise_level"),
        (["actor_rollout_ref.rollout.algo.noise_level=null"], "noise_level"),
        (["algorithm.old_policy_decay_schedule=ema"], "old_policy_decay_schedule"),
        (["algorithm.old_policy_decay_schedule=linear_to_0_5"], "old_policy_decay_schedule"),
        (["algorithm.old_policy_decay=0.5"], "old_policy_decay"),
        (["algorithm.old_policy_update_interval=2"], "old_policy_update_interval"),
        (["algorithm.old_policy_update_interval=null"], "old_policy_update_interval"),
        (["algorithm.old_policy_update_interval=true"], "old_policy_update_interval"),
        (["actor_rollout_ref.model.pipeline.guidance_scale=4.5"], "guidance_scale"),
        (["actor_rollout_ref.model.pipeline.true_cfg_scale=2.0"], "true_cfg_scale"),
        (["algorithm.paired_preference=true"], "paired_preference"),
        (["algorithm.timestep_fraction=0.5"], "timestep_fraction"),
        (["algorithm.timestep_fraction=null"], "timestep_fraction"),
        (["algorithm.train_timestep_range=[0,2]"], "train_timestep_range"),
        (["algorithm.train_timestep_count=3"], "train_timestep_count"),
    ],
)
def test_validate_trainer_config_accepts_valid_and_rejects_misconfigurations(bad_overrides, match):
    cfg = _compose_diffusion_trainer_config(FLOWRDM_RECIPE_OVERRIDES + bad_overrides)
    with pytest.raises(ValueError, match=match):
        FlowRDMLoss.validate_trainer_config(cfg)
