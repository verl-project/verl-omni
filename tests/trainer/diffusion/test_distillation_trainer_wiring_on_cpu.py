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
"""CPU tests for the diffusion distillation trainer wiring."""

import os

import pytest
from hydra import compose, initialize_config_dir

import verl_omni
from verl_omni.trainer.config import DiffusionAlgoConfig
from verl_omni.utils.misc.config import validate_config

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")

ENABLE = [
    "distillation.enabled=true",
    "distillation.teacher_models.teacher_model.model_path=/ckpt/teacher",
]

# TDM route: distillation trainer + TDM loss + full deterministic rollout window.
TDM = [
    "algorithm.trainer_type=distillation",
    "algorithm.distillation_method=tdm",
    "actor_rollout_ref.model.algorithm=tdm",
    "+actor_rollout_ref.model.policy_state_adapters=[default,fake,ema]",
    "actor_rollout_ref.actor.diffusion_loss.loss_mode=tdm",
    "actor_rollout_ref.actor.ppo_epochs=1",
    "actor_rollout_ref.actor.ppo_mini_batch_size=4",
    "actor_rollout_ref.rollout.n=1",
    "data.train_batch_size=4",
    "actor_rollout_ref.model.pipeline.num_inference_steps=4",
    "actor_rollout_ref.rollout.pipeline.num_inference_steps=4",
    "actor_rollout_ref.rollout.algo.sde_window_size=4",
    "actor_rollout_ref.rollout.algo.sde_window_range=[0,4]",
    "actor_rollout_ref.rollout.algo.noise_level=0.0",
]


def compose_cfg(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


class TestValidateDistillationConfig:
    def test_pure_distill_kl_passes(self):
        validate_config(compose_cfg(ENABLE + ["actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl"]))

    def test_auxiliary_distill_loss_passes(self):
        validate_config(compose_cfg(ENABLE + ["actor_rollout_ref.actor.use_distill_loss=true"]))

    def test_default_config_passes(self):
        validate_config(compose_cfg([]))

    def test_enabled_but_no_distill_loss_raises(self):
        with pytest.raises(ValueError, match="distill"):
            validate_config(compose_cfg(ENABLE))

    def test_distill_loss_but_no_teacher_raises(self):
        with pytest.raises(ValueError, match="teacher"):
            validate_config(compose_cfg(["actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl"]))

    def test_auxiliary_velocity_rejected(self):
        with pytest.raises(NotImplementedError, match="distill_fm_mse"):
            validate_config(
                compose_cfg(
                    ENABLE
                    + [
                        "actor_rollout_ref.actor.use_distill_loss=true",
                        "actor_rollout_ref.actor.distill_loss_mode=distill_fm_mse",
                    ]
                )
            )

    @pytest.mark.parametrize(
        "conflict", ["rollout.algo.noise_level=0.7", "model.algo.noise_level=0.7", "actor.use_kl_loss=true"]
    )
    def test_velocity_conflict(self, conflict):
        """A start with noisy steps or the reference KL is refused; the settings that the message names fix it."""
        overrides = ENABLE + [
            "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_fm_mse",
            "actor_rollout_ref.rollout.algo.noise_level=0.0",
            f"actor_rollout_ref.{conflict}",
        ]
        with pytest.raises(ValueError, match="noise-free"):
            validate_config(compose_cfg(overrides))
        fixes = ["actor_rollout_ref.model.algo.noise_level=0.0", "actor_rollout_ref.actor.use_kl_loss=false"]
        validate_config(compose_cfg(overrides + fixes))

    def test_teacher_cfg_without_student_cfg_raises(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            validate_config(
                compose_cfg(
                    ENABLE
                    + [
                        "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl",
                        "distillation.teacher_models.teacher_model.guidance_scale=4.5",
                        "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
                    ]
                )
            )

    def test_inherited_teacher_cfg_without_student_cfg_raises(self):
        with pytest.raises(ValueError, match="model.pipeline.guidance_scale"):
            validate_config(
                compose_cfg(
                    ENABLE
                    + [
                        "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl",
                        "actor_rollout_ref.model.pipeline.guidance_scale=4.5",
                        "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
                    ]
                )
            )

    def test_teacher_cfg_with_student_cfg_passes(self):
        validate_config(
            compose_cfg(
                ENABLE
                + [
                    "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl",
                    "distillation.teacher_models.teacher_model.guidance_scale=4.5",
                    "actor_rollout_ref.rollout.pipeline.guidance_scale=4.5",
                ]
            )
        )

    def test_teacher_without_cfg_under_cfg_free_student_passes(self):
        validate_config(
            compose_cfg(
                ENABLE
                + [
                    "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl",
                    "distillation.teacher_models.teacher_model.guidance_scale=1.0",
                    "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
                ]
            )
        )

    def test_direct_preference_trainer_rejected(self):
        with pytest.raises(NotImplementedError, match="policy_gradient"):
            validate_config(
                compose_cfg(
                    ENABLE
                    + [
                        "actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl",
                        "algorithm.trainer_type=direct_preference",
                    ]
                )
            )

    def test_tdm_uses_the_shared_base_teacher_without_a_teacher_runtime(self):
        validate_config(compose_cfg(TDM))

    @pytest.mark.parametrize(
        "overrides, degree",
        [
            ([], "fsdp_config.ulysses_sequence_parallel_size"),
            (["diffusion/model_engine=veomni_diffusion"], "veomni_config.ulysses_parallel_size"),
        ],
    )
    def test_tdm_batch_geometry_reads_the_active_engine(self, overrides, degree):
        from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

        options = TDM + overrides + ["trainer.n_gpus_per_node=4", "trainer.nnodes=1"]
        for override in ([], [f"actor_rollout_ref.actor.{degree}=0"]):
            cfg = compose_cfg(options + override)
            PolicyGradientDiffusionTrainerV1._validate_tdm_batch_geometry(cfg)
            cfg.actor_rollout_ref.actor.ppo_mini_batch_size = 3
            with pytest.raises(ValueError, match=r"data-parallel size \(4\)"):
                PolicyGradientDiffusionTrainerV1._validate_tdm_batch_geometry(cfg)

        cfg = compose_cfg(options + [f"actor_rollout_ref.actor.{degree}=3"])
        with pytest.raises(ValueError, match="ulysses=3"):
            PolicyGradientDiffusionTrainerV1._validate_tdm_batch_geometry(cfg)

    def test_tdm_rejects_the_legacy_teacher_runtime(self):
        with pytest.raises(ValueError, match="distillation.enabled=false"):
            validate_config(compose_cfg(TDM + ENABLE))

    def test_tdm_requires_the_full_rollout_window(self):
        with pytest.raises(ValueError, match="sde_window_range"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.algo.sde_window_range=[0,3]"]))

    def test_tdm_requires_a_configured_rollout_window(self):
        with pytest.raises(ValueError, match="sde_window_range"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.algo.sde_window_range=null"]))

    def test_tdm_requires_a_matching_window_size(self):
        with pytest.raises(ValueError, match="sde_window_size"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.algo.sde_window_size=3"]))

    def test_tdm_requires_a_configured_window_size(self):
        with pytest.raises(ValueError, match="sde_window_size"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.algo.sde_window_size=null"]))

    def test_tdm_rejects_a_scheduler_mismatched_with_the_rollout(self):
        with pytest.raises(ValueError, match="model.pipeline.num_inference_steps"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.model.pipeline.num_inference_steps=50"]))

    def test_tdm_rejects_multiple_ppo_epochs(self):
        with pytest.raises(ValueError, match="ppo_epochs=1"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.actor.ppo_epochs=2"]))

    def test_tdm_rejects_multiple_mini_batches_per_step(self):
        with pytest.raises(ValueError, match="train_batch_size"):
            validate_config(compose_cfg(TDM + ["data.train_batch_size=8"]))

    def test_tdm_rejects_train_batch_size_scaled_by_rollout_n(self):
        with pytest.raises(ValueError, match="train_batch_size"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.n=2", "data.train_batch_size=8"]))

    def test_tdm_accepts_rollout_n_with_one_mini_batch(self):
        validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.n=2", "data.train_batch_size=4"]))

    def test_tdm_rejects_wrong_model_algorithm(self):
        with pytest.raises(ValueError, match="model.algorithm"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.model.algorithm=flow_grpo"]))

    def test_tdm_rejects_missing_fake_adapter(self):
        with pytest.raises(ValueError, match="policy_state_adapters"):
            validate_config(compose_cfg(TDM + ["+actor_rollout_ref.model.policy_state_adapters=[default]"]))

    def test_tdm_rejects_missing_ema_adapter(self):
        with pytest.raises(ValueError, match="policy_state_adapters"):
            validate_config(
                compose_cfg(
                    TDM
                    + [
                        "+actor_rollout_ref.model.policy_state_adapters=[default,fake]",
                        "tdm.ema_decay=0.999",
                    ]
                )
            )

    def test_tdm_rejects_worker_side_trajectory(self):
        with pytest.raises(ValueError, match="worker_side_trajectory"):
            validate_config(compose_cfg(TDM + ["trainer.v1.worker_side_trajectory=true"]))

    @pytest.mark.parametrize("shape", ["height", "width"])
    def test_tdm_rejects_a_resolution_mismatched_with_the_rollout(self, shape):
        with pytest.raises(ValueError, match="height/width"):
            validate_config(compose_cfg(TDM + [f"actor_rollout_ref.model.pipeline.{shape}=768"]))

    def test_tdm_rejects_stochastic_student_rollout(self):
        with pytest.raises(ValueError, match="noise_level=0.0"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.algo.noise_level=0.5"]))

    def test_tdm_rejects_guided_student_rollout(self):
        with pytest.raises(ValueError, match="guidance_scale"):
            validate_config(compose_cfg(TDM + ["actor_rollout_ref.rollout.pipeline.guidance_scale=4.5"]))

    def test_tdm_loss_under_policy_gradient_raises(self):
        with pytest.raises(ValueError, match="trainer_type=distillation"):
            validate_config(compose_cfg(ENABLE + ["actor_rollout_ref.actor.diffusion_loss.loss_mode=tdm"]))

    def test_distillation_trainer_requires_tdm_loss(self):
        with pytest.raises(ValueError, match="loss_mode=tdm"):
            validate_config(
                compose_cfg(ENABLE + ["algorithm.trainer_type=distillation", "algorithm.distillation_method=tdm"])
            )


class TestDiffusionAlgoConfigTrainerType:
    def test_distillation_trainer_type_is_accepted(self):
        config = DiffusionAlgoConfig(trainer_type="distillation", distillation_method="tdm")
        assert config.trainer_type == "distillation"
        assert config.distillation_method == "tdm"

    def test_policy_gradient_default_is_unchanged(self):
        config = DiffusionAlgoConfig()
        assert config.trainer_type == "policy_gradient"

    @pytest.mark.parametrize("trainer_type", ["bogus", "distill", "tdm"])
    def test_unknown_trainer_type_is_rejected(self, trainer_type):
        with pytest.raises(ValueError, match="trainer_type"):
            DiffusionAlgoConfig(trainer_type=trainer_type)

    @pytest.mark.parametrize("method", ["bogus", "dmd2", "opd"])
    def test_unknown_distillation_method_is_rejected(self, method):
        with pytest.raises(ValueError, match="distillation_method"):
            DiffusionAlgoConfig(trainer_type="distillation", distillation_method=method)


class TestTrainerRouting:
    def test_tdm_config_resolves_tdm_trainer(self):
        from verl_omni.trainer.diffusion.v1 import (
            DIFFUSION_TRAINER_REGISTRY,
            PolicyGradientDiffusionTrainerV1Sync,
            resolve_diffusion_trainer_cls,
        )

        config = compose_cfg(TDM)
        assert "tdm" not in DIFFUSION_TRAINER_REGISTRY
        assert resolve_diffusion_trainer_cls(config) is PolicyGradientDiffusionTrainerV1Sync

    def test_policy_gradient_distill_kl_still_resolves_sync(self):
        from verl_omni.trainer.diffusion.v1 import (
            PolicyGradientDiffusionTrainerV1Sync,
            resolve_diffusion_trainer_cls,
        )

        config = compose_cfg(ENABLE + ["actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl"])
        assert resolve_diffusion_trainer_cls(config) is PolicyGradientDiffusionTrainerV1Sync

    def test_tdm_requires_sync_trainer_mode(self):
        from verl_omni.trainer.diffusion.v1 import resolve_diffusion_trainer_cls

        config = compose_cfg(TDM + ENABLE + ["trainer.v1.trainer_mode=separate_async"])
        with pytest.raises(NotImplementedError, match="trainer_mode='separate_async'"):
            resolve_diffusion_trainer_cls(config)

    def test_v0_entry_rejects_distillation(self):
        from verl_omni.trainer.main_diffusion import _get_trainer_cls

        with pytest.raises(NotImplementedError, match="distillation"):
            _get_trainer_cls(compose_cfg(TDM + ENABLE))

    def test_tdm_uses_shared_trainer_hooks(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        assert hasattr(PolicyGradientDiffusionTrainerV1Sync, "_train_tdm_batch")
        assert hasattr(PolicyGradientDiffusionTrainerV1Sync, "_set_tdm_update_metadata")

    def test_tdm_rejects_gpu_count_that_cannot_split_mini_batch(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        config = compose_cfg(
            TDM
            + [
                "actor_rollout_ref.actor.ppo_mini_batch_size=4",
                "trainer.n_gpus_per_node=3",
                "trainer.nnodes=1",
            ]
        )
        with pytest.raises(ValueError, match="data-parallel size"):
            PolicyGradientDiffusionTrainerV1Sync(config)

    def test_tdm_trainer_rejects_invalid_objective_variant(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        config = compose_cfg(TDM + ["tdm.objective_variant=bogus"])
        with pytest.raises(ValueError, match="objective_variant"):
            PolicyGradientDiffusionTrainerV1Sync(config)


class TestTDMSeedsAndRewards:
    def test_tdm_zeroes_reward_workers_when_unconfigured(self):
        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

        config = compose_cfg(TDM)
        PolicyGradientDiffusionTrainerV1Sync._configure_reward_workers(config)
        assert config.reward.num_workers == 0

        configured = compose_cfg(TDM + ["reward.reward_model.enable=true"])
        PolicyGradientDiffusionTrainerV1Sync._configure_reward_workers(configured)
        assert configured.reward.num_workers == 8

    def test_reward_scoring_configured_detects_multi_scorers(self):
        from verl_omni.workers.config.reward import normalize_reward_config, reward_scoring_configured

        config = compose_cfg(
            [
                "+reward.scorers.jpeg={path: /tmp/jpeg.py, name: jpeg}",
                "reward.reward_manager.name=MultiVisualRewardManager",
            ]
        )
        assert reward_scoring_configured(config) is True
        normalized = normalize_reward_config(config)
        assert normalized.reward.reward_functions.jpeg.path == "/tmp/jpeg.py"
        assert normalized.reward.reward_functions.jpeg.name == "jpeg"

    def test_multi_scorer_list_is_rejected_before_launch(self):
        from verl_omni.workers.config.reward import normalize_reward_config

        with pytest.raises(ValueError, match="non-empty mapping"):
            normalize_reward_config(compose_cfg(["+reward.scorers=[jpeg]"]))

    def test_update_ordinal_follows_the_resumed_step(self):
        from types import SimpleNamespace

        from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
        from verl_omni.workers.config import DiffusionTDMConfig

        def metadata(global_steps):
            trainer = object.__new__(PolicyGradientDiffusionTrainerV1Sync)
            trainer.tdm_config = DiffusionTDMConfig()
            trainer.config = compose_cfg(TDM)
            trainer.global_steps = global_steps
            data = SimpleNamespace(meta_info={})
            trainer._set_tdm_update_metadata(data)
            return data.meta_info

        continuous = metadata(3)
        resumed = metadata(3)
        assert continuous["tdm_update_index"] == 3
        assert resumed["tdm_update_index"] == 3
        assert continuous["tdm_seed"] == resumed["tdm_seed"] == 42
        assert metadata(4)["tdm_update_index"] == 4
        assert metadata(4)["tdm_seed"] == continuous["tdm_seed"]

    def test_reward_scoring_configured_detects_model_free_scorers(self):
        from verl_omni.workers.config.reward import reward_scoring_configured

        assert reward_scoring_configured(compose_cfg(["reward.reward_model.enable=false"])) is False
        assert reward_scoring_configured(compose_cfg(["reward.reward_model.enable=true"])) is True
        assert (
            reward_scoring_configured(compose_cfg(["reward.custom_reward_function.path=/tmp/reward_score.py"])) is True
        )


class TestTDMEngineWiring:
    def test_tdm_reuses_the_shared_diffusion_engine(self):
        from verl.workers.engine.base import EngineRegistry

        from verl_omni.workers.engine.fsdp import PPODiffusersFSDPEngine

        for backend in ("fsdp", "fsdp2"):
            entry = EngineRegistry._engines["diffusion_model"][backend].get("cuda")
            assert entry is PPODiffusersFSDPEngine
        assert "tdm_model" not in EngineRegistry._engines

    def test_tdm_adapter_owns_the_custom_update(self):
        from verl_omni.pipelines.model_base import DiffusionModelBase
        from verl_omni.pipelines.sd3_tdm.diffusers_training_adapter import StableDiffusion3TDM

        assert StableDiffusion3TDM.forward_backward_batch is not DiffusionModelBase.forward_backward_batch
        assert StableDiffusion3TDM.after_optimizer_step is not DiffusionModelBase.after_optimizer_step


class TestTeacherPoolRegistration:
    def _runner(self, overrides):
        from verl_omni.trainer.main_diffusion import TaskRunner

        cfg = compose_cfg(ENABLE + ["actor_rollout_ref.actor.diffusion_loss.loss_mode=distill_kl"] + overrides)
        runner = TaskRunner()
        actor_rollout_cls, _ = runner.add_actor_rollout_worker(cfg)
        runner.add_teacher_model_worker(cfg, actor_rollout_cls)
        return cfg, runner

    def test_standalone_registers_teacher_pool(self):
        from verl.trainer.ppo.utils import Role

        cfg, runner = self._runner(["distillation.n_gpus_per_node=2", "distillation.nnodes=1"])
        manager = runner.init_resource_pool_mgr(cfg)
        assert manager.resource_pool_spec["teacher_pool"] == [2]
        assert runner.mapping[Role.TeacherModel] == "teacher_pool"
        assert Role.TeacherModel in runner.role_worker_mapping

    def test_colocated_registers_nothing(self):
        from verl.trainer.ppo.utils import Role

        cfg, runner = self._runner([])
        manager = runner.init_resource_pool_mgr(cfg)
        assert "teacher_pool" not in manager.resource_pool_spec
        assert Role.TeacherModel not in runner.mapping
        assert Role.TeacherModel not in runner.role_worker_mapping

    def test_standalone_requires_gpus_per_node(self):
        cfg, runner = self._runner(["distillation.n_gpus_per_node=0", "distillation.nnodes=1"])
        with pytest.raises(ValueError, match="config.distillation.n_gpus_per_node must be greater than 0"):
            runner.init_resource_pool_mgr(cfg)


class TestWorkerGroupPortRanges:
    def test_default_has_no_port_range(self):
        assert compose_cfg([]).trainer.ray_master_port_range is None

    def test_null_range_gives_no_range_per_group(self):
        from verl_omni.utils.distributed.net_utils import worker_group_port_ranges

        assert worker_group_port_ranges(None, 3) == [None, None, None]

    def test_range_is_sliced_disjointly_per_group(self):
        from omegaconf import OmegaConf

        from verl_omni.utils.distributed.net_utils import worker_group_port_ranges

        ranges = worker_group_port_ranges(OmegaConf.create({"r": [20000, 20010]}).r, 3)
        assert len(ranges) == 3
        for lo, hi in ranges:
            assert isinstance(lo, int) and isinstance(hi, int)
            assert 20000 <= lo < hi <= 20010
        for (_, prev_hi), (lo, _) in zip(ranges, ranges[1:], strict=False):
            assert lo >= prev_hi

    def test_range_too_small_raises(self):
        from verl_omni.utils.distributed.net_utils import worker_group_port_ranges

        with pytest.raises(ValueError, match="ray_master_port_range"):
            worker_group_port_ranges([20000, 20002], 3)
