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
"""CPU contracts for excluding driver-only pixels and named media artifacts from diffusion worker RPCs."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.protocol.rollout_media import ARTIFACT_CONTEXT, ARTIFACT_SPECS, PREVIEW_ARTIFACT, PRIMARY_ARTIFACT
from verl_omni.trainer.diffusion.diffusion_trainer_utils import MEDIA_ARTIFACT_METADATA_FIELDS
from verl_omni.trainer.diffusion.ray_diffusion_trainer import _to_diffusion_worker_tensordict
from verl_omni.trainer.diffusion.teacher_manager import DiffusionTeacherManager
from verl_omni.trainer.diffusion.v1 import trainer_base
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

ARTIFACT_METADATA_KEYS = frozenset({ARTIFACT_SPECS, PRIMARY_ARTIFACT, PREVIEW_ARTIFACT, ARTIFACT_CONTEXT})


def _make_config():
    return OmegaConf.create(
        {
            "algorithm": {"paired_preference": False},
            "actor_rollout_ref": {
                "model": {
                    "pipeline": {"height": 64, "width": 64},
                    "vae_scale_factor": 8,
                },
                "actor": {
                    "ppo_mini_batch_size": 2,
                    "ppo_epochs": 1,
                    "data_loader_seed": 0,
                    "shuffle": False,
                },
                "rollout": {"n": 1, "multi_turn": {"enable": False}},
            },
        }
    )


def _make_batch(*, include_responses: bool = True):
    latents = torch.arange(16, dtype=torch.float32).reshape(2, 2, 2, 2)
    tensors = {
        "latents": latents,
        # Reward/dump-only payload that must never reach compute workers.
        "media_artifact__image_preview": torch.randint(256, (2, 3, 4, 4), dtype=torch.uint8),
        "media_artifact__image_latent": latents * 2,
    }
    if include_responses:
        tensors["responses"] = torch.randint(256, (2, 3, 4, 4), dtype=torch.uint8)
    specs = {"image_preview": {"modality": "image", "representation": "decoded", "layout": "CHW"}}
    return DataProto.from_dict(
        tensors=tensors,
        non_tensors={
            "sample_id": np.array(["sample-0", "sample-1"], dtype=object),
            ARTIFACT_SPECS: np.array([specs, specs], dtype=object),
            PRIMARY_ARTIFACT: np.array(["image_preview"] * 2, dtype=object),
            PREVIEW_ARTIFACT: np.array(["image_preview"] * 2, dtype=object),
            ARTIFACT_CONTEXT: np.array(["pipeline=Test, request_id=['r0', 'r1']"] * 2, dtype=object),
        },
        meta_info={"driver_tag": "keep-me"},
    )


def _make_infer_output():
    shape = (2, 1)
    return tu.get_tensordict(
        {
            "log_probs": torch.zeros(shape),
            "prev_sample_mean": torch.zeros(shape),
            "noise_pred": torch.zeros(shape),
            "noise": torch.zeros(shape),
            "timesteps": torch.zeros(shape),
        },
        non_tensor_dict={"metrics": {}},
    )


def _make_worker_groups():
    actor = MagicMock()
    ref = MagicMock()
    actor.infer_actor_batch.return_value = _make_infer_output()
    actor.infer_teacher_batch.return_value = _make_infer_output()
    actor.update_actor.return_value = tu.get_tensordict({}, non_tensor_dict={"metrics": {}})
    ref.infer_ref_batch.return_value = _make_infer_output()
    return actor, ref


def _assert_worker_projection(sent_batch, driver_batch):
    assert "responses" not in sent_batch
    assert "responses" in driver_batch.batch
    assert "media_artifact__image_preview" not in sent_batch
    assert "media_artifact__image_latent" not in sent_batch
    assert "media_artifact__image_preview" in driver_batch.batch
    assert sent_batch["latents"].data_ptr() == driver_batch.batch["latents"].data_ptr()
    _assert_artifact_metadata_projection(sent_batch, driver_batch)


def _assert_artifact_metadata_projection(sent_batch, driver_batch):
    for key in ARTIFACT_METADATA_KEYS:
        assert key not in sent_batch
        assert key in driver_batch.non_tensor_batch
    assert tu.get(sent_batch, "sample_id") == ["sample-0", "sample-1"]


def test_worker_artifact_metadata_names_match_rollout_media():
    assert MEDIA_ARTIFACT_METADATA_FIELDS == ARTIFACT_METADATA_KEYS


@pytest.mark.parametrize("include_responses", [True, False])
def test_worker_projection_preserves_driver_batch_and_shared_tensor_storage(include_responses):
    driver_batch = _make_batch(include_responses=include_responses)
    responses = driver_batch.batch.get("responses")

    worker_batch = _to_diffusion_worker_tensordict(driver_batch)

    assert "responses" not in worker_batch
    assert ("responses" in driver_batch.batch) is include_responses
    assert driver_batch.batch.get("responses") is responses
    assert "media_artifact__image_preview" not in worker_batch
    assert "media_artifact__image_preview" in driver_batch.batch
    assert worker_batch["latents"].data_ptr() == driver_batch.batch["latents"].data_ptr()
    _assert_artifact_metadata_projection(worker_batch, driver_batch)
    assert tu.get(worker_batch, "driver_tag") == "keep-me"


def test_direct_preference_releases_driver_media_after_scoring(monkeypatch):
    batch = _make_batch()
    stored_media = batch.batch["responses"]
    latents = batch.batch["latents"]
    trainer = SimpleNamespace(
        _prepare_composite_training_batch_meta=lambda meta: meta,
        _is_distillation=False,
        _is_direct_preference=True,
        _is_composite=False,
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=None),
        use_rm=True,
    )

    def reward(data):
        assert data.batch["responses"] is stored_media
        scores = torch.tensor([0.4, 0.6])
        return DataProto.from_dict(tensors={"rm_scores": scores})

    def update(metrics, timing, meta, data):
        assert set(data.batch.keys()) == {"latents", "rm_scores"}
        assert data.batch["latents"] is latents
        assert set(data.non_tensor_batch) == {"sample_id"}
        assert stored_media.numel()
        return meta

    trainer._compute_reward_colocate = reward
    trainer._train_direct_preference_batch = update
    monkeypatch.setattr(trainer_base, "marked_timer", lambda *a, **k: nullcontext())
    meta = object()
    assert PolicyGradientDiffusionTrainerV1._train_sampled_batch(trainer, {}, {}, meta, batch) is meta


def test_worker_projection_rejects_a_meta_info_key_that_collides_with_a_batch_field():
    """``DataProto.to_tensordict`` folds ``meta_info`` into the TensorDict, so a trainer must not write a
    ``meta_info`` key that the rollout already stamps per sample."""
    driver_batch = _make_batch()
    driver_batch.meta_info["sample_id"] = "sample-0"
    with pytest.raises(AssertionError):
        _to_diffusion_worker_tensordict(driver_batch)


def test_teacher_manager_hop_excludes_responses():
    actor, _ = _make_worker_groups()
    manager = DiffusionTeacherManager.__new__(DiffusionTeacherManager)
    manager.model_config = _make_config().actor_rollout_ref.model
    manager.teacher_wg = {"default": actor}
    driver_batch = _make_batch()

    manager._infer(driver_batch, "default")

    sent_batch = actor.infer_teacher_batch.call_args.args[0]
    _assert_worker_projection(sent_batch, driver_batch)


@pytest.mark.parametrize(
    ("method_name", "worker_attr", "remote_method"),
    [
        ("_compute_old_log_prob", "actor_rollout_wg", "infer_actor_batch"),
        ("_compute_ref_log_prob", "ref_policy_wg", "infer_ref_batch"),
        ("_compute_ref_noise_pred", "ref_policy_wg", "infer_ref_batch"),
        ("_update_actor", "actor_rollout_wg", "update_actor"),
    ],
)
def test_v1_diffusion_worker_hops_exclude_responses(method_name, worker_attr, remote_method):
    actor, ref = _make_worker_groups()
    trainer = SimpleNamespace(
        config=_make_config(),
        ref_in_actor=False,
        actor_rollout_wg=actor,
        ref_policy_wg=ref,
    )
    driver_batch = _make_batch()

    method = getattr(PolicyGradientDiffusionTrainerV1, method_name)
    method(trainer, driver_batch)

    worker = getattr(trainer, worker_attr)
    sent_batch = getattr(worker, remote_method).call_args.args[0]
    _assert_worker_projection(sent_batch, driver_batch)
