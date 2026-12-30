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
"""CPU tests for V1 offline actor-only distillation and dual-modality DMD2 loss."""

import os
from unittest.mock import Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict
from torch.utils.data import Dataset
from verl.trainer.ppo.utils import Role
from verl.utils.tensor import tensordict_utils as tu

import verl_omni
from verl_omni.trainer.config import DiffusionAlgoConfig
from verl_omni.trainer.diffusion.diffusion_algos import DMDLoss
from verl_omni.trainer.diffusion.diffusion_trainer_utils import NoOpCheckpointManager
from verl_omni.utils.config import validate_config
from verl_omni.workers.config import DiffusionActorConfig, DiffusionDMDConfig, DiffusionLossConfig
from verl_omni.workers.utils.losses import diffusion_loss

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")


def compose_cfg(overrides=()):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="diffusion_trainer", overrides=list(overrides))


OFFLINE_DMD2 = [
    "algorithm.trainer_type=distillation",
    "algorithm.distillation_method=dmd2",
    "algorithm.sample_source=offline",
    "actor_rollout_ref.model.algorithm=dmd2",
    "actor_rollout_ref.model.load_tokenizer=false",
    "actor_rollout_ref.model.lora_rank=32",
    "+actor_rollout_ref.model.policy_state_adapters=[default,fake,ema]",
    "actor_rollout_ref.actor.diffusion_loss.loss_mode=dmd2",
    "actor_rollout_ref.actor.strategy=fsdp2",
    "actor_rollout_ref.actor.ppo_epochs=1",
    "actor_rollout_ref.actor.ppo_mini_batch_size=4",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
    "actor_rollout_ref.actor.use_kl_loss=false",
    "data.train_batch_size=4",
    "trainer.n_gpus_per_node=2",
    "trainer.nnodes=1",
    "dmd.video_timestep_shift=7.0",
    "dmd.audio_timestep_shift=3.0",
    "dmd.score_timestep_mode=teacher_grid",
    "dmd.teacher_num_inference_steps=16",
    "dmd.backward_sim_steps=4",
    "dmd.export_role=student_ema",
]


class _TinyOfflineDataset(Dataset):
    def __init__(self, size: int = 8):
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> dict:
        return {
            "prompt_id": torch.tensor(idx, dtype=torch.long),
            "prompt_embeds": torch.full((2, 4), float(idx)),
        }


class TestOfflineDistillationConfigAndValidation:
    def test_algo_config_accepts_dmd2_and_offline_sample_source(self):
        cfg = DiffusionAlgoConfig(
            trainer_type="distillation",
            distillation_method="dmd2",
            sample_source="offline",
        )
        assert cfg.distillation_method == "dmd2"
        assert cfg.sample_source == "offline"

        with pytest.raises(ValueError, match="sample_source"):
            DiffusionAlgoConfig(sample_source="streaming")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"video_timestep_shift": 0.5},
            {"audio_timestep_shift": float("nan")},
            {"score_timestep_mode": "bogus"},
            {"teacher_num_inference_steps": 1},
            {"teacher_num_inference_steps": True},
            {"backward_sim_steps": 0},
            {"backward_sim_steps": False},
            {"backward_sim_step_sampling": "random"},
            {"student_lr": 0.0},
            {"student_lr": True},
            {"max_grad_norm": -1.0},
        ],
    )
    def test_dmd_config_new_fields_fail_closed(self, kwargs):
        with pytest.raises(ValueError):
            DiffusionDMDConfig(**kwargs)

    @pytest.mark.parametrize(
        "weights,match",
        [
            ({"video_weight": -1.0}, "video_weight"),
            ({"audio_weight": float("nan")}, "audio_weight"),
            ({"video_weight": float("inf")}, "video_weight"),
            ({"audio_weight": True}, "audio_weight"),
            ({"video_weight": 0.0, "audio_weight": 0.0}, "positive"),
        ],
    )
    def test_dmd2_rejects_invalid_modality_weights(self, weights, match):
        with pytest.raises(ValueError, match=match):
            DiffusionLossConfig(loss_mode="dmd2", **weights)

    def test_offline_distillation_validates_without_online_rollout_window(self):
        cfg = compose_cfg(OFFLINE_DMD2)
        validate_config(cfg)

    @pytest.mark.parametrize("method", ["tdm", "pdmd"])
    def test_offline_non_dmd2_rejected(self, method):
        cfg = compose_cfg(
            OFFLINE_DMD2
            + [
                f"algorithm.distillation_method={method}",
                f"actor_rollout_ref.model.algorithm={method}",
                f"actor_rollout_ref.actor.diffusion_loss.loss_mode={method}",
            ]
        )
        with pytest.raises(ValueError, match="Offline actor-only distillation"):
            validate_config(cfg)

    def test_online_dmd2_rejected_fail_closed(self):
        cfg = compose_cfg(OFFLINE_DMD2 + ["algorithm.sample_source=online"])
        with pytest.raises(NotImplementedError, match="Online trajectory-replay DMD2"):
            validate_config(cfg)

    @pytest.mark.parametrize(
        "extra,match",
        [
            (["distillation.enabled=true", "distillation.teacher_models.teacher_model.model_path=/t"], "enabled=false"),
            (["trainer.val_only=true"], "val_only|no online rollout server"),
            (["trainer.rollout_data_dir=/tmp/rollouts"], "trainer.rollout_data_dir"),
            (["actor_rollout_ref.actor.ppo_epochs=2"], "ppo_epochs=1"),
            (["data.train_batch_size=8"], "train_batch_size"),
            (["actor_rollout_ref.model.algorithm=flow_grpo"], "model.algorithm"),
            (["+actor_rollout_ref.model.policy_state_adapters=[default]"], "policy_state_adapters"),
            (["+actor_rollout_ref.model.policy_state_adapters=[default,fake]"], "ema"),
            (["trainer.v1.worker_side_trajectory=true"], "worker_side_trajectory"),
            (["actor_rollout_ref.actor.use_kl_loss=true"], "use_kl_loss"),
            (["actor_rollout_ref.actor.strategy=fsdp"], "fsdp2"),
            (["actor_rollout_ref.model.lora_rank=0"], "LoRA"),
            (["algorithm.rollout_correction.rollout_is=sequence"], "rollout_correction"),
        ],
    )
    def test_offline_distillation_rejects_invalid_settings(self, extra, match):
        cfg = compose_cfg(OFFLINE_DMD2 + extra)
        with pytest.raises(ValueError, match=match):
            validate_config(cfg)

    def test_offline_distillation_allows_omitting_ema_when_disabled(self):
        cfg = compose_cfg(
            OFFLINE_DMD2
            + [
                "+actor_rollout_ref.model.policy_state_adapters=[default,fake]",
                "dmd.ema_decay=0.0",
                "dmd.export_role=student",
            ]
        )
        validate_config(cfg)


class TestOfflineDistillationTrainerLifecycle:
    def test_trainer_uses_actor_only_role_and_skips_tokenizer_when_disabled(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        cfg = compose_cfg(
            OFFLINE_DMD2
            + [
                "actor_rollout_ref.actor.optim.lr=5e-5",
                "dmd.student_lr=1e-5",
                "dmd.max_grad_norm=0.5",
                "reward.reward_model.enable=true",
                "reward.reward_model.enable_resource_pool=true",
            ]
        )
        trainer = PolicyGradientDiffusionTrainerV1Sync(cfg)
        assert trainer._is_offline_distillation is True
        assert cfg.actor_rollout_ref.actor.optim.lr == pytest.approx(1e-5)
        assert cfg.actor_rollout_ref.actor.optim.clip_grad == pytest.approx(0.5)

        trainer.init_tokenizer()
        assert trainer.tokenizer is None
        assert trainer.processor is None
        assert trainer._tokenizer_initialized is True

        trainer._init_resource_pool_mgr()
        assert set(trainer.role_worker_mapping.keys()) == {Role.Actor}
        assert trainer.mapping == {Role.Actor: "global_pool"}
        assert trainer.resource_pool_manager.resource_pool_spec == {"global_pool": [2]}

    def test_student_lr_null_preserves_actor_optim_lr(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        cfg = compose_cfg(OFFLINE_DMD2 + ["actor_rollout_ref.actor.optim.lr=4e-5"])
        PolicyGradientDiffusionTrainerV1Sync(cfg)
        assert cfg.actor_rollout_ref.actor.optim.lr == pytest.approx(4e-5)

    def test_step_pulls_offline_batches_and_passes_dmd_metadata(self, monkeypatch):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        cfg = compose_cfg(
            OFFLINE_DMD2
            + [
                "actor_rollout_ref.actor.data_loader_seed=77",
                "dmd.fake_update_ratio=3",
                "dmd.fake_score_optim.lr=3e-5",
                "data.dataloader_num_workers=0",
                "data.shuffle=false",
                "trainer.total_epochs=2",
            ]
        )
        monkeypatch.setattr(
            "verl_omni.utils.dataset.rl_dataset.create_rl_dataset",
            lambda *args, **kwargs: _TinyOfflineDataset(size=8),
        )
        monkeypatch.setattr(
            "verl_omni.utils.dataset.rl_dataset.get_collate_fn",
            lambda *args, **kwargs: None,
        )

        trainer = PolicyGradientDiffusionTrainerV1Sync(cfg)
        trainer.init_tokenizer()
        trainer._init_dataloader()
        assert trainer.val_dataset is None
        assert trainer.val_dataloader is None
        assert trainer.steps_per_epoch == 2
        assert trainer.total_training_steps == 4

        trainer.actor_rollout_wg = Mock()
        trainer.actor_rollout_wg.update_actor.return_value = tu.get_tensordict(
            {}, non_tensor_dict={"metrics": {"dmd/loss": 0.25}}
        )

        seen_prompt_ids = []
        for step_idx in (1, 2, 3):
            trainer.global_steps = step_idx
            metrics = {}
            batch_meta = trainer.step(metrics, {})
            assert batch_meta.keys == []
            assert metrics["actor/dmd/loss"] == pytest.approx(0.25)
            sent = trainer.actor_rollout_wg.update_actor.call_args.args[0]
            seen_prompt_ids.append(sent["prompt_id"].tolist())
            assert tu.get_non_tensor_data(sent, "dmd_video_timestep_shift", None) == pytest.approx(7.0)
            assert tu.get_non_tensor_data(sent, "dmd_audio_timestep_shift", None) == pytest.approx(3.0)
            assert tu.get_non_tensor_data(sent, "dmd_score_timestep_mode", None) == "teacher_grid"
            assert tu.get_non_tensor_data(sent, "dmd_teacher_num_inference_steps", None) == 16
            assert tu.get_non_tensor_data(sent, "dmd_backward_sim_steps", None) == 4
            assert tu.get_non_tensor_data(sent, "dmd_fake_update_ratio", None) == 3
            assert tu.get_non_tensor_data(sent, "dmd_fake_score_lr", None) == pytest.approx(3e-5)
            assert tu.get_non_tensor_data(sent, "dmd_seed", None) == 77
            assert tu.get_non_tensor_data(sent, "dmd_update_index", None) == step_idx

        # Epoch wraps cleanly after 2 batches of size 4.
        assert seen_prompt_ids == [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 3]]
        trainer._shutdown_dataloaders()

    def test_checkpoint_saves_and_restores_offline_dataloader_state(self, monkeypatch, tmp_path):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        cfg = compose_cfg(
            OFFLINE_DMD2
            + [
                f"trainer.default_local_dir={tmp_path}",
                "data.dataloader_num_workers=0",
                "data.shuffle=false",
                "trainer.total_epochs=2",
            ]
        )
        monkeypatch.setattr(
            "verl_omni.utils.dataset.rl_dataset.create_rl_dataset",
            lambda *args, **kwargs: _TinyOfflineDataset(size=8),
        )
        monkeypatch.setattr(
            "verl_omni.utils.dataset.rl_dataset.get_collate_fn",
            lambda *args, **kwargs: None,
        )

        trainer = PolicyGradientDiffusionTrainerV1Sync(cfg)
        trainer.init_tokenizer()
        trainer._init_dataloader()
        trainer.actor_rollout_wg = Mock()
        trainer.checkpoint_manager = NoOpCheckpointManager()

        first = trainer._next_offline_batch()
        assert first.batch["prompt_id"].tolist() == [0, 1, 2, 3]
        trainer.global_steps = 1
        trainer._save_checkpoint()

        data_ckpt = tmp_path / "global_step_1" / "data.pt"
        assert data_ckpt.is_file()

        resumed = PolicyGradientDiffusionTrainerV1Sync(cfg)
        resumed.init_tokenizer()
        resumed._init_dataloader()
        resumed.actor_rollout_wg = Mock()
        resumed._load_checkpoint()
        assert resumed.global_steps == 1
        resumed._restore_dataloader_state()
        second = resumed._next_offline_batch()
        assert second.batch["prompt_id"].tolist() == [4, 5, 6, 7]

        data_ckpt.unlink()
        with pytest.raises(FileNotFoundError, match="global_step_1/data.pt"):
            resumed._restore_dataloader_state()


class TestDualModalityDMDLoss:
    def _actor(self, video_weight: float = 1.0, audio_weight: float = 1.0):
        return DiffusionActorConfig(
            strategy="fsdp2",
            rollout_n=1,
            diffusion_loss=DiffusionLossConfig(
                loss_mode="dmd2",
                video_weight=video_weight,
                audio_weight=audio_weight,
            ),
        )

    def _batch(self, size: int, stage: str = "student"):
        batch = TensorDict({}, batch_size=[size])
        tu.assign_non_tensor_data(batch, "dmd_stage", stage)
        tu.assign_non_tensor_data(batch, "gradient_accumulation_steps", 1)
        tu.assign_non_tensor_data(batch, "sp_size", 1)
        return batch

    def test_dual_modality_student_uses_independent_normalizers_and_weights(self):
        gen_v = torch.tensor([[1.0, 3.0], [4.0, 8.0]], requires_grad=True)
        gen_a = torch.tensor([[2.0, 6.0, 10.0], [1.0, 1.0, 1.0]], requires_grad=True)
        teacher_v = torch.zeros_like(gen_v, requires_grad=True)
        teacher_a = torch.zeros_like(gen_a, requires_grad=True)
        fake_v = torch.ones_like(gen_v, requires_grad=True)
        fake_a = torch.full_like(gen_a, 2.0, requires_grad=True)

        single_v, _ = DMDLoss.compute_loss(generated_x0=gen_v.detach(), fake_x0=fake_v, teacher_x0=teacher_v)
        single_a, _ = DMDLoss.compute_loss(generated_x0=gen_a.detach(), fake_x0=fake_a, teacher_x0=teacher_a)

        result = DMDLoss()(
            config=self._actor(video_weight=1.5, audio_weight=0.5),
            model_output={
                "generated_x0": (gen_v, gen_a),
                "teacher_x0": (teacher_v, teacher_a),
                "fake_x0": (fake_v, fake_a),
            },
            data=self._batch(2, "student"),
        )
        torch.testing.assert_close(result.loss, 1.5 * single_v + 0.5 * single_a)
        torch.testing.assert_close(result.metrics["dmd/video_loss"], single_v)
        torch.testing.assert_close(result.metrics["dmd/audio_loss"], single_a)
        result.loss.backward()
        assert gen_v.grad is not None and gen_a.grad is not None
        assert teacher_v.grad is None and teacher_a.grad is None
        assert fake_v.grad is None and fake_a.grad is None

        # Also verify diffusion_loss registry dispatch for dual-modality tuples.
        loss, _ = diffusion_loss(
            self._actor(video_weight=1.5, audio_weight=0.5),
            {
                "generated_x0": (gen_v.detach().requires_grad_(True), gen_a.detach().requires_grad_(True)),
                "teacher_x0": (teacher_v, teacher_a),
                "fake_x0": (fake_v, fake_a),
            },
            self._batch(2, "student"),
        )
        torch.testing.assert_close(loss, 1.5 * single_v + 0.5 * single_a)

    def test_zero_audio_weight_excludes_audio_from_student_loss(self):
        video = torch.ones(1, 2, requires_grad=True)
        audio = torch.ones(1, 2, requires_grad=True)
        result = DMDLoss()(
            config=self._actor(audio_weight=0.0),
            model_output={
                "generated_x0": (video, audio),
                "teacher_x0": (torch.zeros_like(video), torch.zeros_like(audio)),
                "fake_x0": (video.detach(), audio.detach()),
            },
            data=self._batch(1),
        )
        result.loss.backward()
        assert video.grad.abs().sum() > 0
        torch.testing.assert_close(audio.grad, torch.zeros_like(audio))

    def test_dual_modality_fake_score_respects_weights_and_masks(self):
        pred_v = torch.ones(2, 2, requires_grad=True)
        pred_a = torch.full((2, 3), 2.0, requires_grad=True)
        gen_v = torch.zeros_like(pred_v, requires_grad=True)
        gen_a = torch.zeros_like(pred_a, requires_grad=True)
        noise_v = torch.zeros_like(pred_v, requires_grad=True)
        noise_a = torch.zeros_like(pred_a, requires_grad=True)
        mask_v = torch.tensor([[True, False], [True, True]])
        mask_a = torch.tensor([[True, True, False], [False, True, True]])

        result = DMDLoss()(
            config=self._actor(video_weight=2.0, audio_weight=0.25),
            model_output={
                "noise_pred": (pred_v, pred_a),
                "noise": (noise_v, noise_a),
                "generated_x0": (gen_v, gen_a),
                "gradient_mask": (mask_v, mask_a),
            },
            data=self._batch(2, "fake_score"),
        )
        # pred_v^2 = 1.0, pred_a^2 = 4.0 -> 2.0 * 1.0 + 0.25 * 4.0 = 3.0
        torch.testing.assert_close(result.loss, torch.tensor(3.0))
        assert result.metrics["fake_score/active_elements"] == mask_v.sum().item() + mask_a.sum().item()
        result.loss.backward()
        assert pred_v.grad is not None and pred_a.grad is not None
        assert gen_v.grad is None and gen_a.grad is None
        assert noise_v.grad is None and noise_a.grad is None

    def test_dual_modality_rejects_mismatched_tuples(self):
        t = torch.ones(2, 2)
        with pytest.raises(ValueError, match="exactly 2 tensors"):
            DMDLoss.compute_loss(generated_x0=(t,), fake_x0=(t, t), teacher_x0=(t, t))
        with pytest.raises(ValueError, match="all be pairs"):
            DMDLoss.compute_loss(generated_x0=(t, t), fake_x0=t, teacher_x0=(t, t))
        with pytest.raises(ValueError, match="gradient_mask"):
            DMDLoss.compute_loss(
                generated_x0=(t, t),
                fake_x0=(t, t),
                teacher_x0=(t, t),
                gradient_mask=torch.ones(2, 2, dtype=torch.bool),
            )
