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
"""V1-by-default trainer selection and v0 deprecation warnings."""

import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import verl_omni
from verl_omni.trainer.diffusion.diffusion_algos import (
    DIFFUSION_ADV_ESTIMATOR_REGISTRY,
    DIFFUSION_LOSS_REGISTRY,
    ESTIMATOR_FIELDS_REGISTRY,
    FlowGRPOLoss,
    register_diffusion_adv_est,
    register_diffusion_loss,
)
from verl_omni.trainer.diffusion.ray_diffusion_trainer import PolicyGradientRayTrainer
from verl_omni.trainer.diffusion.v1 import get_diffusion_trainer_cls, resolve_diffusion_trainer_cls
from verl_omni.trainer.diffusion.v1.streaming_dataloader import (
    DiffusionStreamingDataloaderAsync,
    DiffusionStreamingDataloaderAsyncActor,
    create_diffusion_streaming_dataloader_actor_cls,
)
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync
from verl_omni.trainer.main_diffusion import _deprecate_v0_trainer, uses_v1_trainer
from verl_omni.utils.misc.config import validate_config, validate_seed_groups


def compose_diffusion_config(overrides=None):
    """Compose the diffusion trainer config the way the Hydra entrypoint does."""
    config_dir = Path(verl_omni.__file__).parent / "trainer" / "config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides or [])


def test_diffusion_config_defaults_to_v1():
    config = compose_diffusion_config()
    assert config.trainer.use_v1 is True
    assert config.trainer.v1.trainer_mode == "sync"


@pytest.mark.parametrize("mode", ["sync", "legacy", "colocate_async", "separate_async"])
def test_seed_group_mode(monkeypatch, mode):
    rollout = "actor_rollout_ref.rollout"
    config = compose_diffusion_config(
        [
            f"{rollout}.n=2",
            f"{rollout}.seed_group_size=2",
            f"{rollout}.algo.sde_window_seed=7",
            f"+{rollout}.pipeline.output_type=image",
            "trainer.v1.sampler.drop_incomplete_groups=true",
        ]
    )
    if mode == "sync":
        with pytest.raises(ValueError, match="flow_grpo does not support"):
            validate_config(config)
        monkeypatch.setattr(FlowGRPOLoss, "uses_seed_groups", True)
        validate_config(config)
        config.actor_rollout_ref.rollout.nnodes = 1
        config.actor_rollout_ref.rollout.checkpoint_engine.backend = "nccl"
        for name in ("colocate_async", "separate_async"):
            with pytest.raises(ValueError, match="seed_group_size.*V1 sync"):
                get_diffusion_trainer_cls(name)(config)
        return
    if mode == "legacy":
        with pytest.raises(ValueError, match="seed_group_size.*V1 sync"):
            PolicyGradientRayTrainer(config, None, {}, None)
        with pytest.warns(DeprecationWarning):
            _deprecate_v0_trainer(config)
    else:
        config.trainer.v1.trainer_mode = mode
    with pytest.raises(ValueError, match="seed_group_size.*V1 sync"):
        validate_config(config)


@pytest.mark.parametrize("size", [0, 1, 2, 3.0, 10])
def test_invalid_group_size(monkeypatch, size):
    config = compose_diffusion_config(
        ["actor_rollout_ref.rollout.n=9", "trainer.v1.sampler.drop_incomplete_groups=true"]
    )
    config.actor_rollout_ref.rollout.seed_group_size = size
    monkeypatch.setattr(FlowGRPOLoss, "uses_seed_groups", True)
    with pytest.raises(ValueError, match="seed_group_size must be"):
        validate_config(config)


@pytest.mark.parametrize(
    ("override", "field"),
    [
        ("actor_rollout_ref.model.algo.noise_level=0.4", "algo.noise_level"),
        ("actor_rollout_ref.model.algo.sde_window_range=[0,6]", "algo.sde_window_range"),
        ("actor_rollout_ref.model.pipeline.height=256", "pipeline.height"),
        ("actor_rollout_ref.model.pipeline.guidance_scale=3.0", "pipeline.guidance_scale"),
        ("~actor_rollout_ref.model.algo.noise_level", "algo.noise_level"),
        ("actor_rollout_ref.model.algo=null", "algo"),
        ("actor_rollout_ref.rollout.algo=null", "algo"),
        ("trainer.v1.sampler.drop_incomplete_groups=false", "drop_incomplete_groups"),
        ("actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent", "agent_loop"),
        ("+actor_rollout_ref.rollout.agent.agent_loop_manager_class=custom.Manager", "agent_loop"),
    ],
)
def test_group_settings(monkeypatch, override, field):
    config = compose_diffusion_config(
        ["actor_rollout_ref.rollout.n=9", "trainer.v1.sampler.drop_incomplete_groups=true", override]
    )
    validate_config(config)
    config.actor_rollout_ref.rollout.seed_group_size = 3
    monkeypatch.setattr(FlowGRPOLoss, "uses_seed_groups", True)
    for launch in (validate_config, get_diffusion_trainer_cls("sync")):
        with pytest.raises(ValueError, match=field):
            launch(config)


def test_external_loss(monkeypatch):
    class GroupLoss(FlowGRPOLoss):
        uses_seed_groups = True

    def register_loss(library):
        register_diffusion_loss(library)(GroupLoss)

    config = compose_diffusion_config(
        [
            "actor_rollout_ref.rollout.n=2",
            "trainer.v1.sampler.drop_incomplete_groups=true",
            "actor_rollout_ref.model.external_lib=flow_grpo",
        ]
    )
    monkeypatch.setattr("verl_omni.trainer.diffusion.v1.trainer_base.import_external_libs", register_loss)
    with patch.dict(DIFFUSION_LOSS_REGISTRY), pytest.raises(ValueError, match="requires rollout.seed_group_size"):
        get_diffusion_trainer_cls("sync")(config)
    monkeypatch.setattr("verl.utils.misc.import_utils.import_external_libs", register_loss)
    config.actor_rollout_ref.rollout.seed_group_size = 2
    for trainer_type in ("policy_gradient", "direct_preference"):
        config.algorithm.trainer_type = trainer_type
        with patch.dict(DIFFUSION_LOSS_REGISTRY):
            validate_seed_groups(config)


@patch.dict(DIFFUSION_ADV_ESTIMATOR_REGISTRY)
@patch.dict(ESTIMATOR_FIELDS_REGISTRY)
def test_external_estimator(monkeypatch):
    def register_estimator(library):
        field = {"groups": "initial_seed", "timesteps": "all_timesteps"}[library]
        register_diffusion_adv_est(f"{library}.estimator", trajectory_fields=("old_log_probs", field))(print)

    config = compose_diffusion_config(["actor_rollout_ref.model.external_lib=groups"])
    validate_config(config)
    config.algorithm.adv_estimator = "groups.estimator"
    for trainer_type in ("direct_preference", "distillation"):
        config.algorithm.trainer_type = trainer_type
        validate_seed_groups(config)
    monkeypatch.setattr("verl.utils.misc.import_utils.import_external_libs", register_estimator)
    checks = {"policy_gradient": validate_config, "composite_policy_gradient": validate_seed_groups}
    for trainer_type, validate in checks.items():
        config.algorithm.trainer_type = trainer_type
        with pytest.raises(ValueError, match="groups.estimator requires rollout.seed_group_size"):
            validate(config)
    config.actor_rollout_ref.model.external_lib = "timesteps"
    config.algorithm.adv_estimator = "timesteps.estimator"
    config.algorithm.trainer_type = "policy_gradient"
    config.trainer.reuse_proximal_anchor = True
    with pytest.raises(ValueError, match="requires an algorithm.adv_estimator that reads neither"):
        validate_config(config)
    config.algorithm.adv_estimator = "groups.estimator"
    config.algorithm.trainer_type = "distillation"
    validate_seed_groups(config)


def test_diffusion_rollout_standalone_budget_overrides_without_struct_error():
    # The standalone replicas' memory budget must be a listed key of the diffusion
    # tree (it lives in DiffusionRolloutConfig), not verl's rollout yaml: a plain
    # override reaches the separate-async trainer's budget lookup instead of
    # failing Hydra struct mode.
    config = compose_diffusion_config(["actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.85"])
    assert config.actor_rollout_ref.rollout.standalone_gpu_memory_utilization == 0.85

    default = compose_diffusion_config()
    assert default.actor_rollout_ref.rollout.standalone_gpu_memory_utilization == 0.5


@pytest.mark.parametrize(
    ("sample_source", "trainer_type", "expected"),
    [
        ("online", "policy_gradient", True),
        ("online", "direct_preference", True),
        ("offline", "policy_gradient", True),
        ("offline", "direct_preference", False),
    ],
)
def test_uses_v1_trainer_keeps_offline_dpo_on_v0(sample_source, trainer_type, expected):
    config = OmegaConf.create({"algorithm": {"sample_source": sample_source, "trainer_type": trainer_type}})
    assert uses_v1_trainer(config) is expected


def _v0_launch_config(sample_source="online", trainer_type="policy_gradient", use_v1=True):
    return OmegaConf.create(
        {
            "algorithm": {"sample_source": sample_source, "trainer_type": trainer_type},
            "trainer": {"use_v1": use_v1},
        }
    )


def test_v0_launch_warns_and_normalizes_use_v1():
    config = _v0_launch_config()
    with pytest.warns(DeprecationWarning, match="legacy \\(v0\\) diffusion trainer is deprecated"):
        _deprecate_v0_trainer(config)
    assert config.trainer.use_v1 is False


def test_offline_dpo_v0_launch_stays_silent():
    config = _v0_launch_config(sample_source="offline", trainer_type="direct_preference")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _deprecate_v0_trainer(config)
    assert config.trainer.use_v1 is False


def test_registered_trainer_uses_async_groups_and_exact_refill():
    trainer = get_diffusion_trainer_cls("colocate_async")(
        compose_diffusion_config(
            [
                "trainer.v1.trainer_mode=colocate_async",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                "+data.gen_batch_size=4",
            ]
        )
    )
    assert isinstance(trainer, PolicyGradientDiffusionTrainerV1ColocateAsync)
    assert trainer.streaming_dataloader is None
    assert create_diffusion_streaming_dataloader_actor_cls(trainer.config) is DiffusionStreamingDataloaderAsyncActor
    assert trainer.parameter_sync_step == 1
    actor = DiffusionStreamingDataloaderAsync.__new__(DiffusionStreamingDataloaderAsync)
    actor.config = trainer.config
    actor.trainer_mode = trainer.trainer_mode
    assert actor._generation_batch_size() == 1


def test_resident_step_batch_rejected_only_by_colocate_mode():
    overrides = ["actor_rollout_ref.rollout.free_cache_engine=false", "actor_rollout_ref.rollout.step_execution=true"]
    with pytest.raises(ValueError, match="resident colocate_async requires request-level execution"):
        validate_config(compose_diffusion_config([*overrides, "trainer.v1.trainer_mode=colocate_async"]))
    validate_config(compose_diffusion_config(overrides))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("actor_rollout_ref.rollout.nnodes=1", "colocated rollout"),
        ("actor_rollout_ref.rollout.checkpoint_engine.backend=nccl", "backend=naive"),
        ("trainer.v1.colocate_async.num_warmup_batches=-1", "nonnegative integer"),
        ("+trainer.v1.colocate_async.parameter_sync_step=2", "one parameter sync"),
        ("actor_rollout_ref.model.algorithm=diffusion_nft", "FlowGRPO"),
        ("data.train_batch_size=0", "positive integer"),
        ("data.train_batch_size=3", "divisible by ppo_mini_batch_size"),
    ],
)
def test_invalid_config_fails_before_workers_start(override, message):
    with pytest.raises(ValueError, match=message):
        validate_config(
            compose_diffusion_config(
                [
                    "trainer.v1.trainer_mode=colocate_async",
                    "data.train_batch_size=4",
                    "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                    override,
                ]
            )
        )


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS='8'"],
        [
            "+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS='8'",
            "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook="
            "verl_omni.tools.consistency_capture.install_trainer_capture",
            "+ray_kwargs.ray_init.runtime_env.env_vars.DIFFUSION_CAPTURE_DIR=/tmp/trainer-capture",
            "+ray_kwargs.ray_init.runtime_env.env_vars.DIFFUSION_CAPTURE_STEPS='1'",
        ],
    ],
    ids=["default", "user_env_vars", "capture_hook"],
)
def test_run_diffusion_v1_force_enables_transfer_queue_before_ray_init(monkeypatch, overrides):
    import verl_omni.trainer.main_diffusion_v1 as main_v1

    config = compose_diffusion_config(overrides)
    assert config.transfer_queue.enable is False

    captured = {}

    class FakeRunner:
        @staticmethod
        def options(**kwargs):
            return FakeRunner

        @staticmethod
        def remote():
            return FakeRunner

        class run:
            @staticmethod
            def remote(config):
                return None

    monkeypatch.setattr(main_v1.ray, "is_initialized", lambda: False)

    def fake_ray_init(**kwargs):
        captured["runtime_env"] = kwargs["runtime_env"]

    monkeypatch.setattr(main_v1.ray, "init", fake_ray_init)
    monkeypatch.setattr(main_v1.ray, "get", lambda handle: None)

    main_v1.run_diffusion_v1(config, task_runner_class=FakeRunner)

    assert config.transfer_queue.enable is True
    env_vars = captured["runtime_env"]["env_vars"]
    assert env_vars.get("TRANSFER_QUEUE_ENABLE") == "1"
    if overrides:
        assert env_vars.get("OMP_NUM_THREADS") == "8"

    if any("worker_process_setup_hook=" in value for value in overrides):
        assert captured["runtime_env"]["worker_process_setup_hook"] == (
            "verl_omni.tools.consistency_capture.install_trainer_capture"
        )
        assert env_vars["DIFFUSION_CAPTURE_DIR"] == "/tmp/trainer-capture"
        assert env_vars["DIFFUSION_CAPTURE_STEPS"] == "1"
    else:
        assert "worker_process_setup_hook" not in captured["runtime_env"]
        assert "DIFFUSION_CAPTURE_DIR" not in env_vars


def test_capture_hook_addition_rejects_an_existing_callback():
    from hydra.errors import ConfigCompositionException

    with pytest.raises(ConfigCompositionException, match="already|append"):
        compose_diffusion_config(
            [
                "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=existing_project.setup",
                "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook="
                "verl_omni.tools.consistency_capture.install_trainer_capture",
            ]
        )


def test_wandb_validation_logging_rejects_non_uint8_images():
    calls = []
    trainer = SimpleNamespace(
        config=OmegaConf.create(
            {
                "trainer": {
                    "log_val_generations": 1,
                    "logger": ["wandb"],
                    "video_fps": 24,
                    "validation_data_dir": None,
                    "default_local_dir": None,
                }
            }
        ),
        global_steps=1,
        validation_generations_logger=SimpleNamespace(log=lambda *args: calls.append(args)),
    )

    with pytest.raises(ValueError, match="uint8"):
        PolicyGradientDiffusionTrainerV1._maybe_log_val_generations(
            trainer,
            inputs=["prompt"],
            outputs=torch.zeros(1, 3, 8, 8),
            scores=[0.0],
            media_kinds=["image"],
        )
    assert calls == []


def test_shutdown_dataloaders_tolerates_a_trainer_without_a_validation_loader():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1ColocateAsync)

    trainer._shutdown_dataloaders()

    shutdowns = []
    trainer.val_dataloader = SimpleNamespace(_iterator=SimpleNamespace(_shutdown_workers=lambda: shutdowns.append(1)))
    trainer._shutdown_dataloaders()
    assert shutdowns == [1]
    assert trainer.val_dataloader._iterator is None


def test_v1_resolver_routes_composite_policy_gradient_to_sync():
    config = compose_diffusion_config(
        [
            "algorithm.trainer_type=composite_policy_gradient",
            "actor_rollout_ref.model.model_type=diffusion_composite_model",
            "actor_rollout_ref.model.train_ar=true",
            "trainer.v1.trainer_mode=sync",
        ]
    )
    validate_config(config)
    assert resolve_diffusion_trainer_cls(config) is get_diffusion_trainer_cls("sync")


def test_v1_resolver_rejects_composite_non_sync_mode():
    config = compose_diffusion_config(
        [
            "algorithm.trainer_type=composite_policy_gradient",
            "actor_rollout_ref.model.model_type=diffusion_composite_model",
            "actor_rollout_ref.model.train_ar=true",
            "trainer.v1.trainer_mode=separate_async",
        ]
    )
    with pytest.raises(NotImplementedError, match="trainer_mode='separate_async'"):
        resolve_diffusion_trainer_cls(config)
