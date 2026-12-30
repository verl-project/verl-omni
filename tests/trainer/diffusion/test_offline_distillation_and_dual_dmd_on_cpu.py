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
            (["trainer.use_v1=false"], "use_v1"),
            (["trainer.v1.trainer_mode=separate_async"], "trainer_mode"),
            (["trainer.v1.trainer_mode=colocate_async"], "colocate_async|trainer_mode"),
            (["actor_rollout_ref.actor.diffusion_loss.video_weight=-1"], "video_weight"),
            (["actor_rollout_ref.actor.diffusion_loss.audio_weight=.nan"], "audio_weight"),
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
    @pytest.fixture
    def make_trainer(self, monkeypatch, tmp_path):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
        from verl_omni.utils.dataset import rl_dataset

        monkeypatch.setattr(rl_dataset, "create_rl_dataset", lambda *args, **kwargs: _TinyOfflineDataset())
        monkeypatch.setattr(rl_dataset, "get_collate_fn", lambda config: None)

        def build(*overrides):
            cfg = compose_cfg(
                OFFLINE_DMD2
                + [
                    f"trainer.default_local_dir={tmp_path}",
                    "trainer.logger=[console]",
                    "data.dataloader_num_workers=0",
                    "trainer.total_epochs=3",
                ]
                + list(overrides)
            )
            trainer = PolicyGradientDiffusionTrainerV1Sync(cfg)
            trainer.init_tokenizer()
            trainer._init_dataloader()
            trainer.actor_rollout_wg = Mock()
            trainer.actor_rollout_wg.update_actor.return_value = tu.get_tensordict(
                {}, non_tensor_dict={"metrics": {"dmd/loss": 0.25}}
            )
            trainer.checkpoint_manager = NoOpCheckpointManager()
            return trainer

        return build

    @pytest.mark.parametrize("mode", ["separate_async", "colocate_async"])
    def test_direct_async_trainer_rejects_offline_distillation(self, mode):
        from verl_omni.trainer.diffusion.v1 import get_diffusion_trainer_cls

        cfg = compose_cfg(OFFLINE_DMD2)
        trainer_cls = get_diffusion_trainer_cls(mode)
        with pytest.raises(ValueError, match="sync trainer"):
            trainer_cls(cfg)
        cfg.trainer.v1.trainer_mode = mode
        with pytest.raises(ValueError, match="trainer_mode=sync"):
            trainer_cls(cfg)

    def test_offline_batch_geometry_error_omits_rollout_count(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        cfg = compose_cfg(OFFLINE_DMD2 + ["trainer.n_gpus_per_node=3"])
        with pytest.raises(ValueError, match="ppo_mini_batch_size") as exc:
            PolicyGradientDiffusionTrainerV1Sync(cfg)
        assert "rollout.n" not in str(exc.value)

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

    def test_step_pulls_offline_batches_and_passes_dmd_metadata(self, make_trainer):
        trainer = make_trainer(
            "actor_rollout_ref.actor.data_loader_seed=77",
            "dmd.fake_update_ratio=3",
            "dmd.fake_score_optim.lr=3e-5",
            "data.shuffle=false",
            "trainer.total_epochs=2",
        )
        assert trainer.val_dataset is None
        assert trainer.val_dataloader is None
        assert trainer.steps_per_epoch == 2
        assert trainer.total_training_steps == 4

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

    def test_offline_loader_uses_custom_sampler(self, make_trainer, monkeypatch):
        def reverse(data_source, data_config):
            return range(len(data_source) - 1, -1, -1)

        monkeypatch.setattr("verl_omni.utils.dataset.rl_dataset.load_extern_object", lambda path, name: reverse)
        trainer = make_trainer(
            "data.shuffle=false", "data.sampler.class_path=custom.py", "data.sampler.class_name=reverse"
        )
        assert trainer._next_offline_batch().batch["prompt_id"].tolist() == [7, 6, 5, 4]

    @pytest.mark.parametrize(
        "saved_step,shuffle,deterministic", [(1, False, False), (1, True, False), (1, True, True), (2, True, True)]
    )
    def test_checkpoint_saves_and_restores_offline_dataloader_state(
        self, make_trainer, tmp_path, saved_step, shuffle, deterministic
    ):
        overrides = [f"data.shuffle={shuffle}", "data.seed=77"]
        if deterministic:
            overrides.extend(["trainer.determinism.enable=true", "trainer.determinism.seed=77"])
        trainer = make_trainer(*overrides)
        first = trainer._next_offline_batch().batch["prompt_id"]
        expected = torch.randperm(8, generator=torch.Generator().manual_seed(77)) if shuffle else torch.arange(8)
        torch.testing.assert_close(first, expected[:4])
        if saved_step == 2:
            torch.testing.assert_close(trainer._next_offline_batch().batch["prompt_id"], expected[4:])
        trainer.global_steps = saved_step
        trainer._save_checkpoint()

        data_ckpt = tmp_path / f"global_step_{saved_step}" / "data.pt"
        assert data_ckpt.is_file()
        resumed = make_trainer(*overrides)
        resumed._load_checkpoint()
        assert resumed.global_steps == saved_step
        resumed._restore_dataloader_state()
        for _ in range(saved_step, trainer.total_training_steps):
            continuous = trainer._next_offline_batch().batch["prompt_id"]
            torch.testing.assert_close(resumed._next_offline_batch().batch["prompt_id"], continuous)

        data_ckpt.unlink()
        with pytest.raises(FileNotFoundError, match=f"global_step_{saved_step}/data.pt"):
            resumed._restore_dataloader_state()

    def test_offline_fit_skips_validation_and_saves_checkpoints(self, make_trainer, tmp_path):
        trainer = make_trainer("trainer.val_before_train=true", "trainer.test_freq=1", "trainer.save_freq=3")
        trainer._init_dump_executor()
        trainer._validate = Mock(side_effect=AssertionError("offline validation"))
        trainer.fit(streaming_dataloader=None)

        assert trainer.actor_rollout_wg.update_actor.call_count == 6
        assert [call.args[2] for call in trainer.actor_rollout_wg.save_checkpoint.call_args_list] == [3, 6]
        for step in (3, 6):
            assert (tmp_path / f"global_step_{step}" / "data.pt").is_file()
        assert trainer._offline_train_iter is None
        assert trainer.train_dataloader._iterator is None

    def test_offline_fit_rejects_val_only(self, make_trainer):
        trainer = make_trainer("trainer.val_only=true")
        with pytest.raises(ValueError, match="no online rollout server"):
            trainer.fit(streaming_dataloader=None)
        trainer.actor_rollout_wg.update_actor.assert_not_called()

    def test_offline_fit_releases_iterator_on_update_failure(self, make_trainer):
        trainer = make_trainer()
        trainer.actor_rollout_wg.update_actor.side_effect = RuntimeError("actor update failed")
        with pytest.raises(RuntimeError, match="actor update failed"):
            trainer.fit(streaming_dataloader=None)
        assert trainer._offline_train_iter is None
        assert trainer.train_dataloader._iterator is None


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
        assert audio.grad is None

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

    @pytest.mark.parametrize(
        "stage,disabled,masked",
        [
            ("student", "audio", True),
            ("student", "video", False),
            ("fake_score", "video", True),
            ("fake_score", "audio", False),
        ],
    )
    def test_disabled_modality_does_not_contribute(self, stage, disabled, masked):
        shared = torch.nn.Parameter(torch.ones(1, 2))
        active = shared.square()
        inactive = shared * torch.tensor([[float("nan"), float("inf")]])
        inactive.retain_grad()
        zero = torch.zeros_like(active)

        def pair(enabled, ignored):
            return (enabled, ignored) if disabled == "audio" else (ignored, enabled)

        weights = {f"{disabled}_weight": 0.0}
        mask = torch.zeros_like(inactive, dtype=torch.bool) if masked else None
        outputs = {"gradient_mask": pair(None, mask)}
        if stage == "student":
            outputs.update(
                generated_x0=pair(active, inactive),
                teacher_x0=(zero, zero),
                fake_x0=pair(active.detach(), inactive.detach()),
            )
            expected_loss = 0.5
        else:
            outputs.update(noise_pred=pair(active, inactive), noise=(zero, zero), generated_x0=(zero, zero))
            expected_loss = 1.0
        result = DMDLoss()(config=self._actor(**weights), model_output=outputs, data=self._batch(1, stage))
        prefix = "dmd" if stage == "student" else "fake_score"
        torch.testing.assert_close(result.loss, torch.tensor(expected_loss))
        assert result.metrics[f"{prefix}/active_elements"] == active.numel()
        assert result.metrics[f"{prefix}/{disabled}_loss"] == 0
        if stage == "student":
            assert result.metrics["dmd/normalizer"] == 1
            assert result.metrics["dmd/nonfinite"] == 0
        result.loss.backward()
        expected_grad = 1.0 if stage == "student" else 2.0
        torch.testing.assert_close(shared.grad, torch.full_like(shared, expected_grad))
        assert inactive.grad is None

        outputs["gradient_mask"] = pair(torch.zeros_like(active, dtype=torch.bool), None)
        with pytest.raises(ValueError, match="all-masked"):
            DMDLoss()(config=self._actor(**weights), model_output=outputs, data=self._batch(1, stage))

    @pytest.mark.parametrize("stage", ["student", "fake_score"])
    def test_mixed_tensors_and_pairs_or_invalid_masks_raise_value_error(self, stage):
        t = torch.ones(2, 2)
        keys = (
            ("generated_x0", "fake_x0", "teacher_x0") if stage == "student" else ("noise_pred", "noise", "generated_x0")
        )
        loss = DMDLoss()
        actor, data = self._actor(), self._batch(2, stage)
        for key in (*keys, "gradient_mask"):
            with pytest.raises(ValueError, match="pairs|gradient_mask"):
                loss(config=actor, model_output={**dict.fromkeys(keys, t), key: (t, t)}, data=data)
        with pytest.raises(ValueError, match="gradient_mask"):
            loss(config=actor, model_output={**dict.fromkeys(keys, (t, t)), "gradient_mask": (None, True)}, data=data)

    def test_direct_loss_calls_validate_modality_weights(self):
        pair = (torch.ones(2, 2), torch.ones(2, 2))
        with pytest.raises(ValueError, match="video_weight"):
            DMDLoss.compute_loss(generated_x0=pair, fake_x0=pair, teacher_x0=pair, video_weight=-1)
        with pytest.raises(ValueError, match="audio_weight"):
            DMDLoss._compute_fake_score_loss(
                noise_pred=pair,
                noise=pair,
                generated_x0=pair,
                gradient_mask=None,
                video_weight=1.0,
                audio_weight=float("nan"),
            )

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
