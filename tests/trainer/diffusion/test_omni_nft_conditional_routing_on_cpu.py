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

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import ray
import torch
import verl.trainer.config
from hydra import compose, initialize_config_dir
from omegaconf import MISSING, OmegaConf, open_dict
from verl import DataProto
from verl.trainer.config.algorithm import AlgoConfig
from verl.trainer.ppo.utils import Role

from verl_omni.trainer import main_diffusion_v1, main_omni
from verl_omni.trainer.config.algorithm import VALID_ROUTING_WEIGHT_NORMS, DiffusionAlgoConfig, OmniAlgoConfig
from verl_omni.trainer.diffusion import diffusion_algos
from verl_omni.trainer.diffusion.diffusion_trainer_utils import _to_diffusion_worker_tensordict
from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
    CompositePolicyGradientRayTrainer,
    DirectPreferenceRayTrainer,
    PolicyGradientRayTrainer,
)
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.trainer.omni.ray_omni_trainer import OmniDirectPreferenceRayTrainer, OmniPPOTrainerSync
from verl_omni.trainer.omni.ray_omni_trainer_colocate_async import OmniPPOTrainerColocateAsync
from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync
from verl_omni.utils.misc.config import validate_config, validate_routing_weight_norm
from verl_omni.workers.config.diffusion.actor import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.config.omni import OmniActorConfig
from verl_omni.workers.config.reward import named_streaming_enabled

CONFIG_DIR = os.path.abspath("verl_omni/trainer/config")
OmniNFTLoss = diffusion_algos.OmniNFTLoss


def _make_omni_nft_batch(
    scores: torch.Tensor,
    uid: list[str],
    reward_names: list[str],
    valid_mask: torch.Tensor | None = None,
) -> DataProto:
    bsz = scores.shape[0]
    tensors: dict[str, torch.Tensor] = {
        "video_latents_clean": torch.zeros(bsz, 3, 2),
        "audio_latents_clean": torch.zeros(bsz, 2, 2),
        "train_timesteps": torch.tensor([[100, 500]], dtype=torch.long).repeat(bsz, 1),
        "rm_scores": scores,
    }
    if valid_mask is not None:
        tensors["reward_valid_mask"] = valid_mask
    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={"uid": np.array(uid, dtype=object)},
        meta_info={"reward_names": reward_names},
    )


def _make_omni_nft_config(
    routing_by_name: dict[str, dict[str, float]],
    *,
    routing_weight_norm: str = "none",
    adv_clip_max: float | None = 2.5,
    adv_mode: str = "continuous",
    norm_adv_by_std: bool = True,
    global_std: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        algorithm=SimpleNamespace(
            trainer_type="direct_preference",
            norm_adv_by_std_in_grpo=norm_adv_by_std,
            global_std=global_std,
            adv_mode=adv_mode,
            timestep_fraction=1.0,
            routing_weight_norm=routing_weight_norm,
        ),
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(diffusion_loss=SimpleNamespace(adv_clip_max=adv_clip_max), data_loader_seed=42)
        ),
        reward=SimpleNamespace(
            reward_functions={name: {"routing_weights": weights} for name, weights in routing_by_name.items()}
        ),
    )


def _comp_adv(
    scores: torch.Tensor,
    uid: list[str],
    *,
    valid_mask: torch.Tensor | None = None,
    reward_names: list[str] | None = None,
    std_ema_state: dict[str, float] | None = None,
    norm_by_std: bool = True,
    global_std: bool = True,
) -> torch.Tensor:
    return OmniNFTLoss._compute_component_advantages(
        scores=scores,
        uid=uid,
        norm_by_std=norm_by_std,
        global_std=global_std,
        valid_mask=valid_mask,
        reward_names=reward_names,
        std_ema_state=std_ema_state,
    )


@pytest.mark.parametrize(
    ("valid_mask", "match"),
    [
        (torch.tensor([[True, True], [False, True]], dtype=torch.bool), "invariant across rollouts"),
        (torch.ones((2, 1), dtype=torch.bool), "bool with shape"),
        (torch.ones((2, 2), dtype=torch.float32), "bool with shape"),
    ],
)
def test_omni_nft_rejects_invalid_or_per_uid_mismatched_valid_mask(valid_mask: torch.Tensor, match: str) -> None:
    scores = torch.tensor([[0.2, 0.4], [0.8, 0.6]])
    with pytest.raises(ValueError, match=match):
        _comp_adv(scores, ["p0", "p0"], valid_mask=valid_mask)


def test_omni_nft_masked_global_std_and_ema_guard_with_step0_fallback() -> None:
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    valid = torch.tensor([[False, True], [False, True], [True, True], [True, True]], dtype=torch.bool)
    names = ["rare", "dense"]

    scores0 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [1.0, 0.1], [3.0, 0.9]])
    adv0 = _comp_adv(scores0, uid, valid_mask=valid, reward_names=names, std_ema_state=ema_state)
    torch.testing.assert_close(adv0[:2, 0], torch.zeros(2))
    expected_std0 = torch.tensor([1.0, 3.0]).std(correction=0)
    assert ema_state["rare"] == pytest.approx(expected_std0.item())
    torch.testing.assert_close(adv0[2:, 0], torch.tensor([-1.0, 1.0]) / (expected_std0 + 1e-4))

    scores1 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [0.0, 0.1], [20.0, 0.9]])
    adv1 = _comp_adv(scores1, uid, valid_mask=valid, reward_names=names, std_ema_state=ema_state)
    expected_ema1 = 0.9 * expected_std0.item() + 0.1 * torch.tensor([0.0, 20.0]).std(correction=0).item()
    assert ema_state["rare"] == pytest.approx(expected_ema1)
    torch.testing.assert_close(adv1[2:, 0], torch.tensor([-10.0, 10.0]) / (expected_ema1 + 1e-4))

    prev_ema = ema_state["rare"]
    all_false = torch.tensor([[False, True]] * 4, dtype=torch.bool)
    adv_none = _comp_adv(scores1, uid, valid_mask=all_false, reward_names=names, std_ema_state=ema_state)
    torch.testing.assert_close(adv_none[:, 0], torch.zeros(4))
    assert ema_state["rare"] == prev_ema


def test_unconditional_small_batch_keeps_exact_batch_std_across_steps() -> None:
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    all_valid = torch.ones((4, 1), dtype=torch.bool)
    for scores in (torch.tensor([[0.0], [2.0], [0.0], [2.0]]), torch.tensor([[0.0], [10.0], [0.0], [10.0]])):
        adv_with_ema = _comp_adv(scores, uid, valid_mask=all_valid, reward_names=["quality"], std_ema_state=ema_state)
        torch.testing.assert_close(adv_with_ema, _comp_adv(scores, uid), rtol=0.0, atol=0.0)


def test_step0_zero_variance_does_not_poison_ema_and_dense_batch_uses_batch_std() -> None:
    ema_state: dict[str, float] = {}
    uid = ["p0", "p0", "p1", "p1"]
    valid_sparse = torch.tensor([[False], [False], [True], [True]], dtype=torch.bool)

    adv0 = _comp_adv(
        torch.tensor([[0.0], [0.0], [1.0], [1.0]]),
        uid,
        valid_mask=valid_sparse,
        reward_names=["rare"],
        std_ema_state=ema_state,
    )
    torch.testing.assert_close(adv0, torch.zeros_like(adv0))
    assert "rare" not in ema_state

    adv1 = _comp_adv(
        torch.tensor([[0.0], [0.0], [0.0], [1.0]]),
        uid,
        valid_mask=valid_sparse,
        reward_names=["rare"],
        std_ema_state=ema_state,
    )
    assert ema_state["rare"] == pytest.approx(0.5)
    torch.testing.assert_close(adv1[2:, 0], torch.tensor([-0.5, 0.5]) / (0.5 + 1e-4))

    uid5 = [f"q{i // 2}" for i in range(10)]
    valid5 = torch.tensor([[False]] * 2 + [[True]] * 8, dtype=torch.bool)
    scores5 = torch.tensor([[0.0], [0.0], [0.0], [4.0], [0.0], [4.0], [0.0], [4.0], [0.0], [4.0]])
    adv2 = _comp_adv(scores5, uid5, valid_mask=valid5, reward_names=["rare"], std_ema_state=ema_state)
    assert ema_state["rare"] == pytest.approx(0.9 * 0.5 + 0.1 * 2.0)
    torch.testing.assert_close(adv2[2:, 0], torch.tensor([-2.0, 2.0] * 4) / (2.0 + 1e-4))


@pytest.mark.parametrize(("norm_by_std", "global_std"), [(False, True), (True, False)])
def test_masked_advantages_handle_all_inapplicable_prompt_and_nan_inapplicable_slots(
    norm_by_std: bool, global_std: bool
) -> None:
    scores = torch.tensor([[float("nan"), float("inf")], [float("nan"), float("inf")], [1.0, 2.0], [3.0, 6.0]])
    valid_mask = torch.tensor([[False, False], [False, False], [True, True], [True, True]], dtype=torch.bool)
    adv = _comp_adv(
        scores, ["p0", "p0", "p1", "p1"], valid_mask=valid_mask, norm_by_std=norm_by_std, global_std=global_std
    )
    assert torch.isfinite(adv).all()
    torch.testing.assert_close(adv[:2], torch.zeros(2, 2))


@pytest.mark.parametrize("norm", sorted(VALID_ROUTING_WEIGHT_NORMS))
def test_routing_weight_norm_config_and_math(norm: str) -> None:
    assert DiffusionAlgoConfig(routing_weight_norm=norm).routing_weight_norm == norm

    scores = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    valid_mask = torch.tensor([[True, False, False], [True, False, False], [True, True, True], [True, True, True]])
    routing = {
        "r0": {"video": 1.0, "audio": 0.0},
        "r1": {"video": 2.0, "audio": 1.0},
        "r2": {"video": 2.0, "audio": 1.0},
    }
    batch = _make_omni_nft_batch(scores, ["p0", "p0", "p1", "p1"], ["r0", "r1", "r2"], valid_mask)
    config = _make_omni_nft_config(routing, routing_weight_norm=norm, norm_adv_by_std=False, adv_clip_max=10.0)
    out = OmniNFTLoss.prepare_actor_batch(batch, scores, config)

    video_raw = torch.tensor([1.0, -1.0, 11.0, -11.0])
    audio_raw = torch.tensor([0.0, 0.0, 5.0, -5.0])
    if norm == "none":
        v_exp, a_exp = video_raw, audio_raw
    elif norm == "l1":
        v_exp, a_exp = video_raw / torch.tensor([1.0, 1.0, 5.0, 5.0]), audio_raw / torch.tensor([1.0, 1.0, 2.0, 2.0])
    else:
        v_exp = video_raw / torch.tensor([1.0, 1.0, 3.0, 3.0])
        a_exp = audio_raw / torch.tensor([1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0)])
    expected_prob = torch.clamp((torch.stack([v_exp, a_exp], dim=1) / 10.0) / 2.0 + 0.5, 0.0, 1.0)
    torch.testing.assert_close(out.batch["reward_prob"][:, 0, :], expected_prob, rtol=1e-6, atol=1e-6)


def test_l2_routing_preserves_unit_modality_std_across_active_subsets() -> None:
    adv = torch.randn(20000, 4, generator=torch.Generator().manual_seed(123))
    routing_matrix = torch.tensor([[1.0, 0.0], [0.5, 1.5], [2.0, 0.5], [0.75, 1.0]])
    for k_active in (1, 2, 3, 4):
        mask = torch.zeros(20000, 4, dtype=torch.bool)
        mask[:, :k_active] = True
        routed = OmniNFTLoss._route_component_advantages(
            adv * mask.float(), routing_matrix, valid_mask=mask, routing_weight_norm="l2"
        )
        assert routed[:, 0].std(correction=0).item() == pytest.approx(1.0, abs=0.03)
        if k_active >= 2:
            assert routed[:, 1].std(correction=0).item() == pytest.approx(1.0, abs=0.03)


def test_trainer_prepare_actor_batch_persists_ema_without_leaking_into_worker_batch() -> None:
    routing = {"rare": {"video": 1.0, "audio": 0.0}, "dense": {"video": 1.0, "audio": 1.0}}
    config = _make_omni_nft_config(routing, routing_weight_norm="l2")
    valid = torch.tensor([[False, True], [False, True], [True, True], [True, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]

    for trainer_cls in (PolicyGradientDiffusionTrainerV1Sync, DirectPreferenceRayTrainer):
        trainer = object.__new__(trainer_cls)
        trainer.config = config
        trainer._loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")
        trainer._reward_std_ema = {}

        scores0 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [1.0, 0.1], [3.0, 0.9]])
        batch0 = _make_omni_nft_batch(scores0, uid, ["rare", "dense"], valid)
        out0 = trainer._prepare_actor_batch(batch0, scores0)
        assert "reward_std_ema" not in out0.meta_info and "reward_std_ema" not in batch0.meta_info
        assert "reward_std_ema" not in _to_diffusion_worker_tensordict(out0).keys()
        assert trainer._reward_std_ema["rare"] == pytest.approx(1.0)

        scores1 = torch.tensor([[0.0, 0.2], [0.0, 0.8], [0.0, 0.1], [20.0, 0.9]])
        out1 = trainer._prepare_actor_batch(_make_omni_nft_batch(scores1, uid, ["rare", "dense"], valid), scores1)
        assert "reward_std_ema" not in out1.meta_info
        assert trainer._reward_std_ema["rare"] == pytest.approx(0.9 * 1.0 + 0.1 * 10.0)


def test_omninft_ema_transactional_on_error_and_immune_to_nonfinite_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    scores = torch.tensor([[1.0, 0.2], [3.0, 0.8], [0.0, 0.1], [0.0, 0.9]])
    mask = torch.tensor([[True, True], [True, True], [False, True], [False, True]], dtype=torch.bool)
    uid = ["p0", "p0", "p1", "p1"]
    names = ["rare", "dense"]
    routing = {"rare": {"video": 1.0, "audio": 0.0}, "dense": {"video": 1.0, "audio": 1.0}}

    for trainer_cls in (DirectPreferenceRayTrainer, PolicyGradientDiffusionTrainerV1Sync):
        for initial_ema in ({}, {"rare": 2.5}):
            trainer = object.__new__(trainer_cls)
            trainer._loss_fn = diffusion_algos.get_diffusion_loss_fn("omni_nft")
            trainer._reward_std_ema = dict(initial_ema)

            trainer.config = _make_omni_nft_config({"rare": {"video": 1.0, "audio": 0.0}}, routing_weight_norm="l2")
            with pytest.raises(ValueError, match="routing matrix must have shape"):
                trainer._prepare_actor_batch(_make_omni_nft_batch(scores, uid, ["rare"], mask), scores)
            assert trainer._reward_std_ema == initial_ema

            trainer.config = _make_omni_nft_config(routing, routing_weight_norm="invalid")
            with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
                trainer._prepare_actor_batch(_make_omni_nft_batch(scores, uid, names, mask), scores)
            assert trainer._reward_std_ema == initial_ema

    for bad_names in (["rare"], ["rare", "dense", "extra"]):
        ema_state = {"rare": 2.5}
        with pytest.raises(ValueError, match="reward_names count"):
            _comp_adv(scores, uid, valid_mask=mask, reward_names=bad_names, std_ema_state=ema_state)
        assert ema_state == {"rare": 2.5}

    ema_state = {"rare": 2.0}
    batch = _make_omni_nft_batch(scores, uid, names, mask)
    bad_clip_cfg = _make_omni_nft_config(routing, routing_weight_norm="l2", adv_clip_max=None)
    with pytest.raises(TypeError):
        OmniNFTLoss.prepare_actor_batch(batch, scores, bad_clip_cfg, std_ema_state=ema_state)
    assert ema_state == {"rare": 2.0}

    good_cfg = _make_omni_nft_config(routing, routing_weight_norm="l2", adv_clip_max=2.5)
    with monkeypatch.context() as mp:
        mp.setattr(
            OmniNFTLoss,
            "_advantage_to_reward_prob",
            staticmethod(lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad adv_mode"))),
        )
        with pytest.raises(ValueError, match="bad adv_mode"):
            OmniNFTLoss.prepare_actor_batch(batch, scores, good_cfg, std_ema_state=ema_state)
        assert ema_state == {"rare": 2.0}

    OmniNFTLoss.prepare_actor_batch(batch, scores, good_cfg, std_ema_state=ema_state)
    assert ema_state["rare"] == pytest.approx(0.9 * 2.0 + 0.1 * 1.0) and "dense" in ema_state

    for bad_value in (float("nan"), float("inf")):
        scores_bad = torch.tensor([[bad_value, 0.2], [0.5, 0.8], [0.0, 0.1], [0.0, 0.9]])

        seeded = {"rare": 2.0}
        _comp_adv(scores_bad, uid, valid_mask=mask, reward_names=names, std_ema_state=seeded)
        assert seeded["rare"] == pytest.approx(2.0)
        adv_next = _comp_adv(scores, uid, valid_mask=mask, reward_names=names, std_ema_state=seeded)
        assert torch.isfinite(adv_next).all() and seeded["rare"] == pytest.approx(1.9)
        torch.testing.assert_close(adv_next[:2, 0], torch.tensor([-1.0, 1.0]) / (1.9 + 1e-4))

        unseeded: dict[str, float] = {}
        _comp_adv(scores_bad, uid, valid_mask=mask, reward_names=names, std_ema_state=unseeded)
        assert "rare" not in unseeded
        adv_after = _comp_adv(scores, uid, valid_mask=mask, reward_names=names, std_ema_state=unseeded)
        assert torch.isfinite(adv_after).all() and unseeded["rare"] == pytest.approx(1.0)

    for corrupted in (float("nan"), 0.0, -1.0):
        corrupted_ema = {"rare": corrupted}
        adv_healed = _comp_adv(scores, uid, valid_mask=mask, reward_names=names, std_ema_state=corrupted_ema)
        assert torch.isfinite(adv_healed).all() and corrupted_ema["rare"] == pytest.approx(1.0)


def test_preserve_components_rejects_streaming_reward() -> None:
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "algorithm": {"trainer_type": "policy_gradient"},
            "reward": {
                "aggregation": "preserve_components",
                "streaming": {"enabled": True, "prefer_local_workers": False},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )
    with pytest.raises(ValueError, match="aggregation=weighted_sum"):
        named_streaming_enabled(config)


@pytest.mark.parametrize("bad_norm", ["max", "l3", None, 2, True])
def test_invalid_routing_weight_norm_values_and_missing_rejected(bad_norm: Any) -> None:
    with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
        DiffusionAlgoConfig(routing_weight_norm=bad_norm)

    for cfg in (
        OmegaConf.create({"algorithm": {"routing_weight_norm": bad_norm}}),
        {"algorithm": {"routing_weight_norm": bad_norm}},
        SimpleNamespace(algorithm=SimpleNamespace(routing_weight_norm=bad_norm)),
    ):
        with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
            validate_routing_weight_norm(cfg)

    for missing_cfg in (
        OmegaConf.create({"algorithm": {"routing_weight_norm": MISSING}}),
        OmegaConf.create({"algorithm": {"routing_weight_norm": "${unset}"}, "unset": MISSING}),
    ):
        with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
            validate_routing_weight_norm(missing_cfg)


def test_routing_weight_norm_validation_handles_base_config_subclasses() -> None:
    cfg_omni_default = SimpleNamespace(
        algorithm=OmniAlgoConfig(),
        trainer=SimpleNamespace(resume_mode="disable", total_training_steps=None),
        actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace()),
    )
    validate_config(cfg_omni_default)
    assert validate_routing_weight_norm(cfg_omni_default) == "none"

    cfg_algo_default = SimpleNamespace(
        algorithm=AlgoConfig(), actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace())
    )
    OmniNFTLoss.validate_trainer_config(cfg_algo_default)
    assert validate_routing_weight_norm(cfg_algo_default) == "none"

    omni_actor = OmniActorConfig(rollout_n=1, ppo_mini_batch_size=1, ppo_micro_batch_size_per_gpu=1)
    cfg_omni_l2 = SimpleNamespace(
        algorithm=DiffusionAlgoConfig(trainer_type="direct_preference", routing_weight_norm="l2"),
        actor_rollout_ref=SimpleNamespace(actor=omni_actor),
    )
    with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
        validate_routing_weight_norm(cfg_omni_l2)

    cfg_diffusion_l2 = SimpleNamespace(
        algorithm=DiffusionAlgoConfig(trainer_type="direct_preference", routing_weight_norm="l2"),
        actor_rollout_ref=SimpleNamespace(
            actor=DiffusionActorConfig(
                strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="omni_nft")
            )
        ),
    )
    assert validate_routing_weight_norm(cfg_diffusion_l2) == "l2"
    OmniNFTLoss.validate_trainer_config(cfg_diffusion_l2)

    cfg_staged = SimpleNamespace(
        algorithm=DiffusionAlgoConfig(trainer_type="direct_preference", routing_weight_norm="l2"),
        actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(enable_timestep_staging=True)),
    )
    with pytest.raises(ValueError, match="does not support timestep staging"):
        OmniNFTLoss.validate_trainer_config(cfg_staged)


@pytest.mark.parametrize("loss_mode", sorted(n for n in diffusion_algos.DIFFUSION_LOSS_REGISTRY if n != "omni_nft"))
@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_all_non_omni_nft_losses_reject_non_default_routing_weight_norm(loss_mode: str, norm: str) -> None:
    cfg = OmegaConf.create(
        {
            "algorithm": {"trainer_type": "direct_preference", "routing_weight_norm": norm},
            "actor_rollout_ref": {"actor": {}, "model": {}, "rollout": {"n": 2}},
            "trainer": {"n_gpus_per_node": 1, "nnodes": 1},
            "data": {"train_batch_size": 2},
        }
    )
    with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
        diffusion_algos.get_diffusion_loss_fn(loss_mode).validate_trainer_config(cfg)


@pytest.mark.parametrize(
    ("trainer_type", "loss_mode", "norm", "extra"),
    [
        ("policy_gradient", "flow_grpo", "l2", []),
        ("policy_gradient", "dance_grpo", "l2", []),
        ("policy_gradient", "flow_dppo", "l2", []),
        ("policy_gradient", "grpo_guard", "l2", []),
        ("policy_gradient", "omni_nft", "l2", []),
        (
            "composite_policy_gradient",
            "dual_grpo",
            "l1",
            [
                "actor_rollout_ref.model.train_ar=true",
                "actor_rollout_ref.model.model_type=diffusion_composite_model",
                "actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent",
                "trainer.v1.sampler.drop_incomplete_groups=true",
            ],
        ),
        (
            "distillation",
            "tdm",
            "l2",
            [
                "algorithm.distillation_method=tdm",
                "actor_rollout_ref.model.algorithm=tdm",
                "actor_rollout_ref.model.lora_rank=8",
                "actor_rollout_ref.model.policy_state_adapters=[default,fake]",
                "trainer.n_gpus_per_node=4",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=4",
                "actor_rollout_ref.rollout.n=1",
                "actor_rollout_ref.rollout.pipeline.num_inference_steps=4",
                "actor_rollout_ref.rollout.algo.sde_window_size=4",
                "actor_rollout_ref.rollout.algo.sde_window_range=[0,4]",
                "actor_rollout_ref.rollout.algo.noise_level=0.0",
                "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
            ],
        ),
    ],
)
def test_routing_weight_norm_rejected_on_non_omni_nft_trainers(
    trainer_type: str, loss_mode: str, norm: str, extra: list[str]
) -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                f"algorithm.trainer_type={trainer_type}",
                f"actor_rollout_ref.actor.diffusion_loss.loss_mode={loss_mode}",
                f"algorithm.routing_weight_norm={norm}",
                *extra,
            ],
        )
    for fn in (
        lambda: validate_config(cfg),
        lambda: PolicyGradientDiffusionTrainerV1Sync(cfg),
        lambda: PolicyGradientRayTrainer(cfg, None, {}, None),
    ):
        with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
            fn()


@pytest.mark.parametrize("norm", ["l1", "l2"])
def test_v0_pg_and_composite_trainers_reject_routing_weight_norm_even_for_omni_nft_config(norm: str) -> None:
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "algorithm.trainer_type=direct_preference",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=omni_nft",
                f"algorithm.routing_weight_norm={norm}",
                "actor_rollout_ref.model.train_ar=false",
            ],
        )
    validate_config(cfg)
    OmniNFTLoss.validate_trainer_config(cfg)

    dummy_dataset = MagicMock()
    dummy_dataset.__len__.return_value = 4
    kwargs = dict(
        config=cfg,
        tokenizer=MagicMock(),
        role_worker_mapping={Role.ActorRollout: MagicMock()},
        resource_pool_manager=MagicMock(),
        train_dataset=dummy_dataset,
        val_dataset=dummy_dataset,
    )
    for trainer_cls in (PolicyGradientRayTrainer, CompositePolicyGradientRayTrainer):
        with patch.object(trainer_cls, "_create_dataloader", return_value=None):
            with pytest.raises(ValueError, match="routing_weight_norm.*only supported by the omni_nft loss"):
                trainer_cls(**kwargs)

    with patch.object(DirectPreferenceRayTrainer, "_create_dataloader", return_value=None):
        assert DirectPreferenceRayTrainer(**kwargs)._reward_std_ema == {}


def test_omni_trainers_and_launchers_reject_routing_weight_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    verl_cfg_dir = verl.trainer.config.__path__[0]
    for norm in ("l2", "l1", "invalid", None, MISSING):
        dp_cfg = OmegaConf.create(
            {
                "algorithm": {
                    "trainer_type": "direct_preference",
                    "sample_source": "offline",
                    "routing_weight_norm": norm,
                },
                "actor_rollout_ref": {
                    "hybrid_engine": True,
                    "model": {"model_type": "omni_model", "lora_rank": 0},
                    "actor": {"omni_loss": {"loss_mode": "dpo"}, "diffusion_loss": {"loss_mode": "omni_nft"}},
                },
                "data": {"train_batch_size": 4},
                "trainer": {"device": "cpu"},
            }
        )
        with pytest.raises(ValueError, match="routing_weight_norm"):
            OmniDirectPreferenceRayTrainer(dp_cfg)

    base_ov = [f"++hydra.searchpath=[file://{verl_cfg_dir}]", "actor_rollout_ref.model.path=/tmp/dummy"]
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        sync_cfg = compose(config_name="omni_trainer", overrides=base_ov)
        coloc_cfg = compose(
            config_name="omni_trainer", overrides=[*base_ov, "trainer.v1.trainer_mode=omni_colocate_async"]
        )
        sep_cfg = compose(
            config_name="omni_trainer",
            overrides=[
                *base_ov,
                "trainer.v1.trainer_mode=omni_separate_async",
                "actor_rollout_ref.rollout.nnodes=1",
                "actor_rollout_ref.rollout.n_gpus_per_node=1",
                "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
                "data.train_batch_size=32",
                "actor_rollout_ref.actor.ppo_mini_batch_size=8",
            ],
        )
        diff_v1_cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "algorithm.trainer_type=policy_gradient",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo",
                "algorithm.routing_weight_norm=l2",
            ],
        )

    launch_calls: list[object] = []
    monkeypatch.setattr(main_omni, "launch_ray_task_runner", lambda *args, **kwargs: launch_calls.append(args))
    for norm in ("l2", "l1", "invalid", None, MISSING):
        for trainer_cls, base_cfg in (
            (OmniPPOTrainerSync, sync_cfg),
            (OmniPPOTrainerColocateAsync, coloc_cfg),
            (OmniPPOTrainerSeparateAsync, sep_cfg),
        ):
            cfg_copy = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=False))
            with open_dict(cfg_copy):
                cfg_copy.algorithm.routing_weight_norm = norm
            with pytest.raises(ValueError, match="routing_weight_norm"):
                trainer_cls(cfg_copy)
        cfg_omni_launch = OmegaConf.create(OmegaConf.to_container(sync_cfg, resolve=False))
        with open_dict(cfg_omni_launch):
            cfg_omni_launch.algorithm.routing_weight_norm = norm
        with pytest.raises(ValueError, match="routing_weight_norm"):
            main_omni.run_omni(cfg_omni_launch)
    assert launch_calls == []

    ray_init_calls: list[object] = []
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "init", lambda *args, **kwargs: ray_init_calls.append(kwargs))
    with pytest.raises(ValueError, match="routing_weight_norm"):
        main_diffusion_v1.run_diffusion_v1(diff_v1_cfg)
    assert ray_init_calls == []

    for bad_val in ("invalid", None, 2, MISSING):
        bad_diff = OmegaConf.create(OmegaConf.to_container(diff_v1_cfg, resolve=False))
        with open_dict(bad_diff):
            bad_diff.algorithm.trainer_type = "direct_preference"
            bad_diff.actor_rollout_ref.actor.diffusion_loss.loss_mode = "omni_nft"
            bad_diff.algorithm.routing_weight_norm = bad_val
        with pytest.raises(ValueError, match="Invalid routing_weight_norm"):
            validate_config(bad_diff)
    bad_omni = OmegaConf.create(OmegaConf.to_container(sync_cfg, resolve=False))
    with open_dict(bad_omni):
        bad_omni.algorithm.routing_weight_norm = "l2"
    with pytest.raises(ValueError, match="only supported by the omni_nft loss"):
        validate_config(bad_omni)

    for bad_algo in (
        {"trainer_type": None, "routing_weight_norm": "l2"},
        {"trainer_type": MISSING, "routing_weight_norm": "l2"},
        {"routing_weight_norm": "l2"},
    ):
        missing_tt_cfg = OmegaConf.create(
            {
                "algorithm": bad_algo,
                "actor_rollout_ref": {"actor": {"diffusion_loss": {"loss_mode": "omni_nft"}}},
            }
        )
        with pytest.raises(ValueError, match="only supported by the omni_nft loss"):
            OmniNFTLoss.validate_trainer_config(missing_tt_cfg)
