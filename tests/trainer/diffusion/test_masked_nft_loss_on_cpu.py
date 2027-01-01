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

import pytest
import torch
from tensordict import TensorDict

from verl_omni.pipelines.ltx2_flow_grpo.common import apply_x0_cfg
from verl_omni.trainer.diffusion import diffusion_algos
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig, DiffusionLossConfig

_UNSET = object()


def _nft_config(*, loss_mode: str = "diffusion_nft", **loss_overrides: object) -> DiffusionActorConfig:
    return DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(loss_mode=loss_mode, **loss_overrides),
    )


def _make_branch(
    seed: int,
    shape: tuple[int, ...] = (3, 6, 4),
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    t_shape = (*shape[:-1], 1) if len(shape) > 1 else shape
    old_prediction = torch.randn(shape, generator=gen).to(dtype)
    return {
        "forward_prediction": (old_prediction.float() + 0.05 * torch.randn(shape, generator=gen)).to(dtype).detach(),
        "old_prediction": old_prediction,
        "ref_forward_prediction": torch.randn(shape, generator=gen).to(dtype),
        "x0": torch.randn(shape, generator=gen).to(dtype),
        "xt": torch.randn(shape, generator=gen).to(dtype),
        "t_expanded": (torch.rand(t_shape, generator=gen) * 0.8 + 0.1).to(dtype),
        "reward_prob": torch.linspace(0.2, 0.8, shape[0]).to(dtype),
    }


def _slice_tokens(branch: dict[str, torch.Tensor], start: int) -> dict[str, torch.Tensor]:
    return {k: (v[:, start:] if v.ndim >= 2 else v) for k, v in branch.items()}


def _select_rows(branch: dict[str, torch.Tensor], rows: list[int]) -> dict[str, torch.Tensor]:
    return {k: v[rows] for k, v in branch.items()}


def _run_nft(
    branch: dict[str, torch.Tensor],
    config: DiffusionActorConfig,
    *,
    loss_mask: object = _UNSET,
    backward: bool = True,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor | None]:
    pred = branch["forward_prediction"].detach().clone().requires_grad_(True)
    kwargs: dict[str, object] = {**branch, "forward_prediction": pred, "config": config}
    if loss_mask is not _UNSET:
        kwargs["loss_mask"] = loss_mask
    loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(**kwargs)
    if backward:
        loss.backward()
    return loss, metrics, pred.grad


def _run_omni(
    video: dict[str, torch.Tensor],
    audio: dict[str, torch.Tensor],
    config: DiffusionActorConfig,
    *,
    video_loss_mask: object = _UNSET,
    audio_loss_mask: object = _UNSET,
    backward: bool = True,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor | None, torch.Tensor | None]:
    v_pred = video["forward_prediction"].detach().clone().requires_grad_(True)
    a_pred = audio["forward_prediction"].detach().clone().requires_grad_(True)
    kwargs: dict[str, object] = {
        **{f"video_{k}": v for k, v in video.items()},
        **{f"audio_{k}": v for k, v in audio.items()},
        "video_forward_prediction": v_pred,
        "audio_forward_prediction": a_pred,
        "config": config,
    }
    if video_loss_mask is not _UNSET:
        kwargs["video_loss_mask"] = video_loss_mask
    if audio_loss_mask is not _UNSET:
        kwargs["audio_loss_mask"] = audio_loss_mask
    loss, metrics = diffusion_algos.OmniNFTLoss.compute_loss(**kwargs)
    if backward:
        loss.backward()
    return loss, metrics, v_pred.grad, a_pred.grad


def _bad_value_mask(value: float, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mask = torch.ones((2, 4, 1), dtype=torch.float32)
    mask[0, 0, 0] = value
    return mask.to(dtype)


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, tol: float = 1e-6) -> None:
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def _assert_zero(tensor: torch.Tensor) -> None:
    _assert_exact(tensor, torch.zeros_like(tensor))


def _assert_metrics_close(actual: dict[str, float], expected: dict[str, float], *, exact: bool = False) -> None:
    if exact:
        assert actual == expected
        return
    assert set(actual) == set(expected)
    for key, exp in expected.items():
        assert actual[key] == pytest.approx(exp, rel=1e-5, abs=1e-6), key


def _assert_nft_match(
    actual: tuple[torch.Tensor, dict[str, float], torch.Tensor | None],
    expected: tuple[torch.Tensor, dict[str, float], torch.Tensor | None],
    *,
    exact: bool = False,
) -> None:
    loss_a, metrics_a, grad_a = actual
    loss_e, metrics_e, grad_e = expected
    if exact:
        _assert_exact(loss_a, loss_e)
        _assert_exact(grad_a, grad_e)
    else:
        _assert_close(loss_a, loss_e)
        _assert_close(grad_a, grad_e)
    _assert_metrics_close(metrics_a, metrics_e, exact=exact)


def test_none_mask_is_bit_identical():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=1)
    _assert_nft_match(_run_nft(base, nft_cfg, loss_mask=None), _run_nft(base, nft_cfg), exact=True)

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.3, audio_ref_kl_coef=0.2)
    video, audio = _make_branch(seed=2, shape=(3, 5, 4)), _make_branch(seed=3, shape=(3, 4, 4))
    oloss_a, ometrics_a, vg_a, ag_a = _run_omni(video, audio, omni_cfg)
    oloss_b, ometrics_b, vg_b, ag_b = _run_omni(video, audio, omni_cfg, video_loss_mask=None, audio_loss_mask=None)
    _assert_exact(oloss_b, oloss_a)
    _assert_exact(vg_b, vg_a)
    _assert_exact(ag_b, ag_a)
    _assert_metrics_close(ometrics_b, ometrics_a, exact=True)


@pytest.mark.parametrize("mask_channels", [1, 4])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_diffusion_nft_mask_matches_sliced_unmasked_tokens(mask_channels: int, mask_dtype: torch.dtype):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.25, adv_clip_max=2.5)
    base = _make_branch(seed=7, shape=(3, 6, 4))
    mask = torch.ones((3, 6, mask_channels), dtype=mask_dtype)
    mask[:, :2, :] = 0

    loss_m, metrics_m, grad_m = _run_nft(base, config, loss_mask=mask)
    _assert_nft_match((loss_m, metrics_m, grad_m[:, 2:]), _run_nft(_slice_tokens(base, 2), config))
    _assert_zero(grad_m[:, :2])


@pytest.mark.parametrize("mask_channels", [1, 4])
def test_omni_nft_mask_matches_sliced_unmasked_tokens(mask_channels: int):
    config = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.3, audio_ref_kl_coef=0.1, adv_clip_max=2.0)
    video, audio = _make_branch(seed=13, shape=(3, 5, 4)), _make_branch(seed=19, shape=(3, 4, 4))
    v_mask = torch.ones((3, 5, mask_channels), dtype=torch.bool)
    v_mask[:, :2, :] = False
    a_mask = torch.ones((3, 4, mask_channels), dtype=torch.float32)
    a_mask[:, :1, :] = 0.0

    loss_m, metrics_m, vg_m, ag_m = _run_omni(video, audio, config, video_loss_mask=v_mask, audio_loss_mask=a_mask)
    loss_s, metrics_s, vg_s, ag_s = _run_omni(_slice_tokens(video, 2), _slice_tokens(audio, 1), config)

    _assert_close(loss_m, loss_s)
    _assert_close(vg_m[:, 2:], vg_s)
    _assert_close(ag_m[:, 1:], ag_s)
    _assert_zero(vg_m[:, :2])
    _assert_zero(ag_m[:, :1])
    _assert_metrics_close(metrics_m, metrics_s)


def test_partial_zero_rows_do_not_dilute_active_rows():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=23, shape=(3, 5, 4))
    mask = torch.ones((3, 5, 1), dtype=torch.bool)
    mask[1] = False

    loss_full, metrics_full, grad_full = _run_nft(base, config, loss_mask=mask)
    _assert_nft_match((loss_full, metrics_full, grad_full[[0, 2]]), _run_nft(_select_rows(base, [0, 2]), config))
    _assert_zero(grad_full[1])


def test_all_zero_microbatch_returns_fsdp_safe_zero_loss():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5)
    loss, metrics, grad = _run_nft(
        _make_branch(seed=31, shape=(2, 4, 3)), nft_cfg, loss_mask=torch.zeros((2, 4, 1), dtype=torch.bool)
    )
    assert loss.requires_grad and loss.item() == 0.0 and all(v == 0.0 for v in metrics.values())
    assert grad is not None and torch.isfinite(grad).all()
    _assert_zero(grad)

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.2, audio_ref_kl_coef=0.2)
    video, audio = _make_branch(seed=37, shape=(2, 4, 3)), _make_branch(seed=41, shape=(2, 3, 3))
    v_zero = torch.zeros((2, 4, 1), dtype=torch.bool)

    half_loss, half_metrics, vg_half, ag_half = _run_omni(
        video, audio, omni_cfg, video_loss_mask=v_zero, audio_loss_mask=torch.ones((2, 3, 1), dtype=torch.bool)
    )
    assert half_loss.requires_grad
    assert half_metrics["actor/video/policy_loss"] == 0.0 and half_metrics["actor/audio/policy_loss"] > 0.0
    _assert_zero(vg_half)
    assert torch.isfinite(ag_half).all() and ag_half.abs().sum() > 0

    both_loss, both_metrics, vg_both, ag_both = _run_omni(
        video, audio, omni_cfg, video_loss_mask=v_zero, audio_loss_mask=torch.zeros((2, 3, 1), dtype=torch.bool)
    )
    assert both_loss.requires_grad and both_loss.item() == 0.0 and all(v == 0.0 for v in both_metrics.values())
    _assert_zero(vg_both)
    _assert_zero(ag_both)


def test_all_zero_microbatch_nan_and_inf_preserve_finite_zero_linear_grads():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5)
    base = _make_branch(seed=127, shape=(2, 4, 4))
    zero_mask = torch.zeros((2, 4, 1), dtype=torch.bool)

    torch.manual_seed(128)
    linear = torch.nn.Linear(4, 4)
    out = linear(torch.randn(2, 4, 4))
    out = torch.where(torch.tensor([True, False, False, False]).view(1, 4, 1), torch.tensor(float("inf")), out)
    out = torch.where(torch.tensor([False, True, False, False]).view(1, 4, 1), torch.tensor(float("nan")), out)

    loss, metrics = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": out}, config=config, loss_mask=zero_mask
    )
    assert loss.requires_grad and loss.item() == 0.0 and all(v == 0.0 for v in metrics.values())
    loss.backward()
    for param in (linear.weight, linear.bias):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        _assert_zero(param.grad)

    leaf_fwd = base["forward_prediction"].clone()
    leaf_fwd[0, 0, 0], leaf_fwd[1, 2, 1] = float("inf"), float("nan")
    leaf_loss, leaf_metrics, leaf_grad = _run_nft({**base, "forward_prediction": leaf_fwd}, config, loss_mask=zero_mask)
    assert leaf_loss.requires_grad and leaf_loss.item() == 0.0 and all(v == 0.0 for v in leaf_metrics.values())
    assert leaf_grad is not None and torch.isfinite(leaf_grad).all()
    _assert_zero(leaf_grad)


@pytest.mark.parametrize("mask_source", ["model_output", "data", "override"])
def test_callable_dispatch_reads_optional_loss_masks(mask_source: str):
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.1)
    base = _make_branch(seed=79, shape=(2, 4, 3))
    mask_data = torch.tensor([[[0], [1], [1], [1]], [[1], [1], [1], [1]]], dtype=torch.bool)
    mask_out = torch.tensor([[[1], [1], [0], [0]], [[0], [1], [1], [0]]], dtype=torch.bool)

    nft_out: dict[str, object] = {k: v for k, v in base.items() if k != "reward_prob"}
    nft_out["loss_mask"] = None if mask_source == "data" else mask_out
    nft_data = {
        "reward_prob": base["reward_prob"],
        **({} if mask_source == "model_output" else {"loss_mask": mask_data}),
    }
    expected_mask = mask_data if mask_source == "data" else mask_out

    nft_res = diffusion_algos.get_diffusion_loss_fn("diffusion_nft")(
        config=nft_cfg, model_output=nft_out, data=TensorDict(nft_data, batch_size=[2])
    )
    exp_loss, exp_metrics, _ = _run_nft(base, nft_cfg, loss_mask=expected_mask, backward=False)
    _assert_exact(nft_res.loss, exp_loss)
    _assert_metrics_close(nft_res.metrics, exp_metrics, exact=True)

    omni_cfg = _nft_config(loss_mode="omni_nft")
    video, audio = _make_branch(seed=43, shape=(2, 4, 3)), _make_branch(seed=47, shape=(2, 3, 3))
    v_data = torch.tensor([[[0], [1], [1], [1]], [[0], [0], [1], [1]]], dtype=torch.bool)
    a_data = torch.tensor([[[1], [1], [0]], [[1], [1], [1]]], dtype=torch.bool)
    v_out = torch.tensor([[[1], [0], [1], [0]], [[1], [1], [0], [0]]], dtype=torch.bool)
    a_out = torch.tensor([[[0], [1], [1]], [[1], [0], [1]]], dtype=torch.bool)

    omni_out: dict[str, object] = {
        **{f"video_{k}": v for k, v in video.items() if k != "reward_prob"},
        **{f"audio_{k}": v for k, v in audio.items() if k != "reward_prob"},
        **({} if mask_source == "data" else {"video_loss_mask": v_out, "audio_loss_mask": a_out}),
    }
    omni_data = {
        "reward_prob": torch.stack([video["reward_prob"], audio["reward_prob"]], dim=1),
        **({} if mask_source == "model_output" else {"video_loss_mask": v_data, "audio_loss_mask": a_data}),
    }
    exp_vm, exp_am = (v_data, a_data) if mask_source == "data" else (v_out, a_out)

    omni_res = diffusion_algos.get_diffusion_loss_fn("omni_nft")(
        config=omni_cfg, model_output=omni_out, data=TensorDict(omni_data, batch_size=[2])
    )
    exp_oloss, exp_ometrics, _, _ = _run_omni(
        video, audio, omni_cfg, video_loss_mask=exp_vm, audio_loss_mask=exp_am, backward=False
    )
    _assert_exact(omni_res.loss, exp_oloss)
    _assert_metrics_close(omni_res.metrics, exp_ometrics, exact=True)


@pytest.mark.parametrize(
    ("bad_mask", "exc_type", "match"),
    [
        (torch.ones(2, 4), ValueError, "must match target ndim"),
        (torch.ones(3, 4, 1), ValueError, "must match target ndim and batch size"),
        (torch.ones(2, 5, 1), ValueError, "not broadcastable"),
        (_bad_value_mask(-1.0), ValueError, "non-negative"),
        (_bad_value_mask(float("nan")), ValueError, "finite"),
        (_bad_value_mask(float("inf")), ValueError, "finite"),
        (_bad_value_mask(-1.0, torch.float8_e4m3fn), ValueError, "non-negative"),
        (_bad_value_mask(float("nan"), torch.float8_e4m3fn), ValueError, "finite"),
        (_bad_value_mask(-1.0, torch.float8_e5m2), ValueError, "non-negative"),
        (_bad_value_mask(float("inf"), torch.float8_e5m2), ValueError, "finite"),
        (torch.ones(2, 4, 1).to(torch.cfloat), TypeError, "real-valued or boolean"),
        ([[[1.0]]], TypeError, "torch.Tensor"),
    ],
)
def test_invalid_loss_mask_raises(bad_mask: object, exc_type: type[Exception], match: str):
    config = _nft_config(loss_mode="diffusion_nft")
    base = _make_branch(seed=53, shape=(2, 4, 3))
    with pytest.raises(exc_type, match=match):
        diffusion_algos.DiffusionNFTLoss.compute_loss(**base, config=config, loss_mask=bad_mask)


@pytest.mark.parametrize("mask_val", [1.0, 0.05])
def test_uniform_weighted_mask_is_detached_and_scale_invariant(mask_val: float):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.4, adv_clip_max=2.0)
    base = _make_branch(seed=61, shape=(2, 4, 3))
    mask = torch.full((2, 4, 3), mask_val, dtype=torch.float32, requires_grad=True)
    _assert_nft_match(_run_nft(base, config, loss_mask=mask), _run_nft(base, config))
    assert mask.grad is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp16_and_bf16_large_latent_and_step0_stay_finite(dtype: torch.dtype):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    shape = (2, 1024, 68)
    assert shape[1] * shape[2] > torch.finfo(torch.float16).max
    branch = _make_branch(seed=67, shape=shape, dtype=dtype)
    branch["t_expanded"] = torch.full((2, 1024, 1), 0.5, dtype=dtype)
    branch["forward_prediction"] = branch["old_prediction"].clone()
    mask = torch.ones((2, 1024, 1), dtype=torch.bool)
    mask[:, :16, :] = False

    loss, metrics, grad = _run_nft(branch, config, loss_mask=mask)
    assert torch.isfinite(loss) and all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert grad is not None and torch.isfinite(grad).all()
    _assert_zero(grad[:, :16])


@pytest.mark.parametrize("shape,mask_shape", [((2, 4, 4, 4), (2, 1, 4, 4)), ((2, 3, 4, 2, 2), (2, 1, 4, 1, 1))])
def test_4d_and_5d_layouts_and_locked_t0_frame(shape: tuple[int, ...], mask_shape: tuple[int, ...]):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.3, adv_clip_max=2.0)
    branch = _make_branch(seed=71, shape=shape)
    branch["t_expanded"] = torch.full(shape, 0.5)
    mask = torch.ones(mask_shape, dtype=torch.bool)
    mask[:, :, :1] = False
    branch["xt"][:, :, :1] = branch["x0"][:, :, :1]
    branch["t_expanded"][:, :, :1] = 0.0

    _, _, grad = _run_nft(branch, config, loss_mask=mask)
    _assert_zero(grad[:, :, :1])
    assert grad[:, :, 1:].abs().sum() > 0


def test_masked_ltx2_apply_x0_cfg_t0_nan_matches_active_slice():
    base = _make_branch(seed=101, shape=(2, 5, 4))
    t, xt = base["t_expanded"].clone(), base["xt"].clone()
    t[:, :2, :] = 0.0
    xt[:, :2, :] = base["x0"][:, :2, :]
    gen = torch.Generator().manual_seed(102)
    with torch.no_grad():
        old_cfg = apply_x0_cfg(xt, torch.randn(xt.shape, generator=gen), torch.randn(xt.shape, generator=gen), t, 3.0)
        ref_cfg = apply_x0_cfg(xt, torch.randn(xt.shape, generator=gen), torch.randn(xt.shape, generator=gen), t, 3.0)
    assert torch.isnan(old_cfg[:, :2]).all() and torch.isnan(ref_cfg[:, :2]).all()

    video = {**base, "old_prediction": old_cfg, "ref_forward_prediction": ref_cfg, "xt": xt, "t_expanded": t}
    mask = torch.ones((2, 5, 1), dtype=torch.bool)
    mask[:, :2, :] = False

    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.1, adv_clip_max=2.0)
    loss_m, metrics_m, grad_m = _run_nft(video, nft_cfg, loss_mask=mask)
    _assert_nft_match((loss_m, metrics_m, grad_m[:, 2:]), _run_nft(_slice_tokens(video, 2), nft_cfg))
    _assert_zero(grad_m[:, :2])

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.1, audio_ref_kl_coef=0.1)
    audio = _make_branch(seed=103, shape=(2, 3, 4))
    omni_loss, omni_metrics, vg, ag = _run_omni(
        video, audio, omni_cfg, video_loss_mask=mask, audio_loss_mask=torch.ones((2, 3, 1), dtype=torch.bool)
    )
    assert torch.isfinite(omni_loss) and all(torch.isfinite(torch.tensor(v)) for v in omni_metrics.values())
    assert torch.isfinite(vg[:, 2:]).all() and torch.isfinite(ag).all()
    _assert_zero(vg[:, :2])


def test_inactive_row_nan_reward_and_ref_kl_zero_masked_nan_are_isolated():
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=107, shape=(3, 5, 4))
    row_mask = torch.ones((3, 5, 1), dtype=torch.bool)
    row_mask[1] = False

    rp_poisoned = base["reward_prob"].clone()
    rp_poisoned[1] = float("nan")
    poisoned = {**base, "reward_prob": rp_poisoned}

    loss_pad, metrics_pad, grad_pad = _run_nft(poisoned, nft_cfg, loss_mask=row_mask)
    _assert_nft_match((loss_pad, metrics_pad, grad_pad[[0, 2]]), _run_nft(_select_rows(base, [0, 2]), nft_cfg))
    _assert_zero(grad_pad[1])

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.5, audio_ref_kl_coef=0.5)
    audio = _make_branch(seed=109, shape=(3, 4, 4))
    omni_loss, omni_metrics, vg, _ = _run_omni(
        poisoned, audio, omni_cfg, video_loss_mask=row_mask, audio_loss_mask=torch.ones((3, 4, 1), dtype=torch.bool)
    )
    assert torch.isfinite(omni_loss)
    assert omni_metrics["actor/video/reward_prob_mean"] == pytest.approx(base["reward_prob"][[0, 2]].mean().item())
    assert torch.isfinite(vg[[0, 2]]).all()
    _assert_zero(vg[1])

    zero_kl_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0)
    ref_nan = base["ref_forward_prediction"].clone()
    ref_nan[:, 0, :] = float("nan")
    tok_mask = torch.ones((3, 5, 1), dtype=torch.bool)
    tok_mask[:, 0, :] = False
    loss_zkl, metrics_zkl, grad_zkl = _run_nft(
        {**base, "ref_forward_prediction": ref_nan}, zero_kl_cfg, loss_mask=tok_mask
    )
    assert torch.isfinite(loss_zkl) and all(torch.isfinite(torch.tensor(v)) for v in metrics_zkl.values())
    assert torch.isfinite(grad_zkl[:, 1:]).all()
    _assert_zero(grad_zkl[:, :1])


@pytest.mark.parametrize(
    ("dtype", "poison_mode", "poison_val"),
    [
        (torch.float16, "old_and_fwd", 50000.0),
        (torch.bfloat16, "x0", 1e20),
        (torch.float32, "old_and_fwd_opposite", 3e38),
    ],
)
def test_finite_extreme_values_at_masked_tokens_do_not_overflow(
    dtype: torch.dtype,
    poison_mode: str,
    poison_val: float,
):
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    branch = _make_branch(seed=113, shape=(2, 5, 4), dtype=dtype)
    mask = torch.ones((2, 5, 1), dtype=torch.bool)
    mask[:, 0, :] = False

    loss_clean, metrics_clean, grad_clean = _run_nft(branch, config, loss_mask=mask)
    poisoned = {k: v.clone() for k, v in branch.items()}
    if poison_mode == "old_and_fwd":
        poisoned["old_prediction"][:, 0, :] = poison_val
        poisoned["forward_prediction"][:, 0, :] = poison_val
    elif poison_mode == "x0":
        poisoned["x0"][:, 0, :] = poison_val
    else:
        poisoned["old_prediction"][:, 0, :] = -poison_val
        poisoned["forward_prediction"][:, 0, :] = poison_val
    assert all(torch.isfinite(v).all() for v in poisoned.values())

    loss_p, metrics_p, grad_p = _run_nft(poisoned, config, loss_mask=mask)
    _assert_nft_match((loss_p, metrics_p, grad_p[:, 1:]), (loss_clean, metrics_clean, grad_clean[:, 1:]), exact=True)
    _assert_zero(grad_p[:, :1])


def test_weighted_mask_scale_invariance_across_extreme_fp32_bf16_and_fp64_ranges():
    cfg_small = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0, adv_clip_max=5.0, mix_beta=0.1)
    base = _make_branch(seed=131, shape=(2, 6, 4))
    unit_mask = torch.zeros((2, 6, 4), dtype=torch.float32)
    unit_mask[:, 0, 0] = 1.0
    unit_res = _run_nft(base, cfg_small, loss_mask=unit_mask)

    for dtype, val in ((torch.float32, 2.0e-38), (torch.float32, 1.2e-38), (torch.bfloat16, 1.2e-38)):
        scaled = torch.zeros((2, 6, 4), dtype=dtype)
        scaled[:, 0, 0] = val
        _assert_nft_match(_run_nft(base, cfg_small, loss_mask=scaled), unit_res)

    omni_small = _nft_config(loss_mode="omni_nft", adv_clip_max=5.0, mix_beta=0.1)
    audio, a_ones = _make_branch(seed=133, shape=(2, 6, 4)), torch.ones((2, 6, 1), dtype=torch.bool)
    omni_unit_loss, _, v_unit_grad, _ = _run_omni(
        base, audio, omni_small, video_loss_mask=unit_mask, audio_loss_mask=a_ones
    )
    small_vm = torch.zeros((2, 6, 4), dtype=torch.float32)
    small_vm[:, 0, 0] = 1.2e-38
    omni_small_loss, _, v_small_grad, _ = _run_omni(
        base, audio, omni_small, video_loss_mask=small_vm, audio_loss_mask=a_ones
    )
    _assert_close(omni_small_loss, omni_unit_loss)
    _assert_close(v_small_grad, v_unit_grad)

    cfg_std = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    big = _make_branch(seed=137, shape=(2, 1024, 68))
    loss_big_ref, _, _ = _run_nft(big, cfg_std, backward=False)
    loss_big, _, _ = _run_nft(
        big, cfg_std, loss_mask=torch.full((2, 1024, 1), 1e34, dtype=torch.float32), backward=False
    )
    _assert_close(loss_big, loss_big_ref, tol=1e-5)

    base_weights = torch.tensor(
        [[[0.0], [1.0], [3.0], [7.0], [0.0], [2.0]], [[2.0], [0.0], [5.0], [1.0], [4.0], [0.0]]],
        dtype=torch.float64,
    )
    wref_res = _run_nft(base, cfg_std, loss_mask=base_weights)
    _assert_nft_match(wref_res, _run_nft(base, cfg_std, loss_mask=base_weights.expand_as(base["x0"])))
    for scale in (1e-50, 1e40):
        _assert_nft_match(_run_nft(base, cfg_std, loss_mask=base_weights * scale), wref_res)

    ref_u_res = _run_nft(base, cfg_std)
    for extreme_fp64 in (5e-324, 1e308):
        _assert_nft_match(
            _run_nft(base, cfg_std, loss_mask=torch.full((2, 6, 4), extreme_fp64, dtype=torch.float64)),
            ref_u_res,
        )


@pytest.mark.parametrize("fp64_field", ["x0", "t_expanded"])
def test_fp64_input_dtype_promotion_matches_unmasked_on_active_and_all_zero_paths(fp64_field: str):
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.0, adv_clip_max=2.0)
    zeros_32 = torch.zeros((2, 4, 3), dtype=torch.float32)
    branch = {
        **_make_branch(seed=139, shape=(2, 4, 3)),
        "forward_prediction": zeros_32,
        "old_prediction": zeros_32,
        "ref_forward_prediction": zeros_32,
        "t_expanded": torch.full((2, 4, 1), 0.5, dtype=torch.float32),
        "reward_prob": torch.tensor([0.3, 0.7], dtype=torch.float32),
    }
    if fp64_field == "x0":
        branch["x0"] = torch.full((2, 4, 3), 1.0 + 1e-8, dtype=torch.float64)
        branch["xt"] = torch.ones((2, 4, 3), dtype=torch.float32)
    else:
        branch["t_expanded"] = torch.full((2, 4, 1), 0.5, dtype=torch.float64)

    loss_ref, _, grad_ref = _run_nft(branch, cfg)
    loss_ones, _, grad_ones = _run_nft(branch, cfg, loss_mask=torch.ones((2, 4, 1), dtype=torch.bool))
    loss_zero, _, _ = _run_nft(branch, cfg, loss_mask=torch.zeros((2, 4, 1), dtype=torch.bool), backward=False)

    assert loss_ref.dtype == loss_ones.dtype == loss_zero.dtype == torch.float64
    if fp64_field == "x0":
        assert loss_ones.item() > 0.0
    _assert_close(loss_ones, loss_ref, tol=1e-12)
    _assert_close(grad_ones, grad_ref)


def test_1d_batch_masked_loss_matches_2d_singleton_and_isolates_inactive_row():
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.3, adv_clip_max=2.0)
    branch_1d = {
        "forward_prediction": torch.tensor([0.2, float("nan"), 0.4]),
        "old_prediction": torch.tensor([0.1, 0.2, 0.3]),
        "ref_forward_prediction": torch.tensor([0.0, -0.1, 0.2]),
        "x0": torch.tensor([1.0, 2.0, 3.0]),
        "xt": torch.tensor([1.5, 2.5, 3.5]),
        "t_expanded": torch.tensor([0.5, 0.5, 0.5]),
        "reward_prob": torch.tensor([0.2, float("nan"), 0.8]),
    }
    mask_1d = torch.tensor([True, False, True])
    branch_2d = {k: (v if k == "reward_prob" else v.unsqueeze(1)) for k, v in branch_1d.items()}

    loss_1d, metrics_1d, grad_1d = _run_nft(branch_1d, cfg, loss_mask=mask_1d)
    loss_2d, metrics_2d, grad_2d = _run_nft(branch_2d, cfg, loss_mask=mask_1d.unsqueeze(1))

    _assert_nft_match((loss_1d, metrics_1d, grad_1d), (loss_2d, metrics_2d, grad_2d.squeeze(1)), exact=True)
    assert grad_1d[1].item() == 0.0
    assert torch.isfinite(grad_1d).all() and grad_1d[[0, 2]].abs().sum() > 0


@pytest.mark.parametrize(
    "mask_dtype",
    [torch.uint16, torch.uint32, torch.uint64, torch.float8_e4m3fn, torch.float8_e5m2],
)
def test_uint_and_float8_masks_are_validated_and_match_bool_mask(mask_dtype: torch.dtype):
    cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.2, adv_clip_max=2.0)
    base = _make_branch(seed=149, shape=(2, 4, 3))
    bool_mask = torch.tensor([[[False], [True], [True], [False]], [[True], [True], [False], [True]]])

    _assert_nft_match(
        _run_nft(base, cfg, loss_mask=bool_mask.to(torch.float32).to(mask_dtype)),
        _run_nft(base, cfg, loss_mask=bool_mask),
        exact=True,
    )


def test_partial_active_row_masked_nan_and_inf_preserve_finite_linear_grads_under_anomaly():
    config = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5, adv_clip_max=2.0)
    base = _make_branch(seed=151, shape=(2, 4, 4))
    mask = torch.tensor(
        [[[False], [False], [True], [True]], [[True], [False], [True], [False]]],
        dtype=torch.bool,
    )

    torch.manual_seed(152)
    linear_clean = torch.nn.Linear(4, 4)
    linear_poison = torch.nn.Linear(4, 4)
    linear_poison.load_state_dict(linear_clean.state_dict())
    x_in = torch.randn(2, 4, 4)

    out_clean = linear_clean(x_in)
    loss_clean, metrics_clean = diffusion_algos.DiffusionNFTLoss.compute_loss(
        **{**base, "forward_prediction": out_clean}, config=config, loss_mask=mask
    )
    loss_clean.backward()

    with torch.autograd.detect_anomaly():
        out_poison = linear_poison(x_in)
        inf_pos = torch.tensor([[[True], [False], [False], [False]], [[False], [True], [False], [False]]])
        nan_pos = torch.tensor([[[False], [True], [False], [False]], [[False], [False], [False], [True]]])
        out_poison = torch.where(inf_pos, torch.tensor(float("inf")), out_poison)
        out_poison = torch.where(nan_pos, torch.tensor(float("nan")), out_poison)

        loss_poison, metrics_poison = diffusion_algos.DiffusionNFTLoss.compute_loss(
            **{**base, "forward_prediction": out_poison}, config=config, loss_mask=mask
        )
        loss_poison.backward()

    _assert_exact(loss_poison, loss_clean)
    _assert_metrics_close(metrics_poison, metrics_clean, exact=True)
    for p_poison, p_clean in zip(linear_poison.parameters(), linear_clean.parameters(), strict=True):
        assert p_poison.grad is not None and torch.isfinite(p_poison.grad).all()
        _assert_exact(p_poison.grad, p_clean.grad)


@pytest.mark.parametrize(
    ("extreme_x0", "small_weight", "adaptive_weight_min", "reward_prob", "expected_policy_loss"),
    [
        (1e18, 1e-25, 1e-5, 0.5, 4.0e16),
        (1e19, 1e-40, 1e-5, 0.5, 4000.0),
        (2e19, 1e-40, 1e-5, 1.0, 16000.0),
    ],
)
def test_post_reduction_adaptive_weight_division_avoids_fp32_overflow(
    extreme_x0: float,
    small_weight: float,
    adaptive_weight_min: float,
    reward_prob: float,
    expected_policy_loss: float,
):
    cfg = _nft_config(
        loss_mode="diffusion_nft",
        ref_kl_coef=0.0,
        mix_beta=0.5,
        adv_clip_max=2.0,
        adaptive_weight_min=adaptive_weight_min,
    )
    zeros = torch.zeros((1, 2, 1), dtype=torch.float32)
    branch = {
        "forward_prediction": zeros.clone(),
        "old_prediction": zeros.clone(),
        "ref_forward_prediction": torch.tensor([[[0.0], [extreme_x0]]], dtype=torch.float32),
        "x0": torch.tensor([[[0.0], [extreme_x0]]], dtype=torch.float32),
        "xt": zeros.clone(),
        "t_expanded": torch.full((1, 2, 1), 0.5, dtype=torch.float32),
        "reward_prob": torch.tensor([reward_prob], dtype=torch.float32),
    }
    mask = torch.tensor([[[1.0], [small_weight]]], dtype=torch.float64)

    with torch.autograd.detect_anomaly():
        loss, metrics, grad = _run_nft(branch, cfg, loss_mask=mask)

    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(expected_policy_loss, rel=1e-4)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert grad is not None and torch.isfinite(grad).all()


@pytest.mark.parametrize(
    "mask_shape",
    [(2, 0, 1), (2, 0, 4), (2, 1, 1)],
)
def test_zero_length_non_batch_dim_returns_fsdp_safe_zero_loss(mask_shape: tuple[int, ...]):
    nft_cfg = _nft_config(loss_mode="diffusion_nft", ref_kl_coef=0.5)
    empty = _make_branch(seed=157, shape=(2, 0, 4))
    mask = torch.ones(mask_shape, dtype=torch.bool)

    loss, metrics, grad = _run_nft(empty, nft_cfg, loss_mask=mask)
    assert loss.requires_grad and loss.item() == 0.0 and all(v == 0.0 for v in metrics.values())
    assert grad is not None and grad.shape == (2, 0, 4)

    omni_cfg = _nft_config(loss_mode="omni_nft", video_ref_kl_coef=0.2, audio_ref_kl_coef=0.2)
    video = _make_branch(seed=159, shape=(2, 5, 4))
    omni_loss, omni_metrics, vg, ag = _run_omni(
        video,
        empty,
        omni_cfg,
        video_loss_mask=torch.ones((2, 5, 1), dtype=torch.bool),
        audio_loss_mask=mask,
    )
    assert omni_loss.requires_grad and torch.isfinite(omni_loss)
    assert omni_metrics["actor/audio/policy_loss"] == 0.0 and omni_metrics["actor/video/policy_loss"] > 0.0
    assert vg is not None and torch.isfinite(vg).all() and vg.abs().sum() > 0
    assert ag is not None and ag.shape == (2, 0, 4)
