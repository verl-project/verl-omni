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
"""CPU tests for FlowRDM configuration validation, RDM witness math, and velocity loss."""

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from verl_omni.trainer.diffusion.diffusion_algos import DiffusionARTLoss, FlowRDMLoss, get_diffusion_loss_fn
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
