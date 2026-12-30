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
"""Drive the shared trigger through Omni V1 trainer hooks without Ray workers."""

import json
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.profiler import DistProfiler, ProfilerConfig
from verl.utils.profiler.config import TorchProfilerToolConfig

from verl_omni.trainer import main_omni
from verl_omni.trainer.omni import trainer_base
from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync
from verl_omni.trainer.utils.perf_profiler_trigger import select_target_configs


def _config(*options: str, name: str = "omni_trainer") -> DictConfig:
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        return compose(config_name=name, overrides=list(options))


@pytest.mark.parametrize("name", ["omni_trainer", "omni_megatron_trainer"])
def test_disabled_by_default(name: str) -> None:
    config = _config(name=name)
    assert config.global_profiler.perf_profiler_trigger.enabled is False
    assert OmniPPOTrainerSync(config)._perf_profiler_controller is None


@pytest.mark.parametrize(
    "name, options, message",
    [
        ("omni_megatron_trainer", (), "requires trainer.v1.trainer_mode=omni_sync"),
        (
            "omni_trainer",
            ("algorithm.sample_source=offline", "algorithm.trainer_type=direct_preference"),
            "requires an Omni V1 trainer",
        ),
    ],
)
def test_run_omni_rejects_unsupported_trigger(name: str, options: tuple[str, ...], message: str) -> None:
    config = _config("global_profiler.perf_profiler_trigger.enabled=true", *options, name=name)
    with patch.object(main_omni, "enable_rl_insight") as insight, patch.object(main_omni.ray, "init") as ray_init:
        with pytest.raises(ValueError, match=message):
            main_omni.run_omni(config)
    insight.assert_not_called()
    ray_init.assert_not_called()


@pytest.mark.parametrize("mode", ["omni_separate_async", "omni_colocate_async"])
def test_trigger_rejects_async(mode: str) -> None:
    config = _config(f"trainer.v1.trainer_mode={mode}", "global_profiler.perf_profiler_trigger.enabled=true")
    with pytest.raises(ValueError, match="requires trainer.v1.trainer_mode=sync"):
        OmniPPOTrainerSync(config)


@pytest.mark.parametrize("hybrid, rank, standalone", [(True, 0, False), (False, 0, True), (False, 8, False)])
def test_role_profiler_ownership(hybrid: bool, rank: int, standalone: bool) -> None:
    config = _config(
        "global_profiler.tool=torch",
        "actor_rollout_ref.actor.use_kl_loss=true",
        "actor_rollout_ref.actor.profiler.enable=true",
        "actor_rollout_ref.ref.profiler.enable=true",
        "actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=true",
        f"actor_rollout_ref.model.lora_rank={rank}",
        "critic.enable=true",
        "critic.profiler.enable=true",
    )
    trainer = OmniPPOTrainerSync(config)
    trainer._enable_hybrid_replicas = hybrid
    targets = select_target_configs(trainer._profile_role_configs(), tool="torch")
    roles = config.actor_rollout_ref
    assert targets["train"] is roles.actor.profiler
    assert targets["ref"] is (roles.ref.profiler if standalone else roles.actor.profiler)
    assert targets["critic"] is config.critic.profiler
    assert targets["rollout"] is roles.rollout.profiler


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> OmniPPOTrainerSync:
    config = _config(
        "global_profiler.tool=torch",
        f"global_profiler.save_path={tmp_path}",
        "global_profiler.perf_profiler_trigger.enabled=true",
        "+global_profiler.perf_profiler_trigger.warmup_steps=0",
        "+global_profiler.perf_profiler_trigger.min_baseline_steps=2",
        "+global_profiler.perf_profiler_trigger.sustained_steps=2",
        "actor_rollout_ref.rollout.profiler.enable=true",
        "actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=true",
        "critic.enable=true",
        "critic.profiler.enable=true",
    )
    monkeypatch.setattr(PPOTrainer, "_compute_metrics", Mock())
    monkeypatch.setattr("verl_omni.trainer.utils.perf_profiler_trigger.ray.get", lambda value, **kwargs: value)
    trainer = OmniPPOTrainerSync(config)
    trainer.actor_rollout_wg, trainer.critic_wg = Mock(), Mock()
    trainer.llm_server_manager, trainer.checkpoint_manager = Mock(), Mock()
    trainer.total_training_steps = 6
    trainer.prev_step_profile = trainer.curr_step_profile = False
    trainer.on_train_begin()
    return trainer


def _step(
    trainer: OmniPPOTrainerSync, step: int, phase: str, maintenance: str = "", *, evicted_samples: int | None = None
) -> dict[str, float]:
    trainer.global_steps = step
    trainer._start_profiling()
    trainer.on_sample_end()
    trainer._stop_profiling()
    seconds = 2.0 if step <= 2 else 4.0
    metrics = {"timing_s/step": seconds, f"timing_s/{phase}": seconds - 1, "timing_s/update_weights": seconds / 4}
    if evicted_samples is not None:
        metrics["training/rollout_failure/evicted_samples"] = evicted_samples
    trainer._compute_metrics(None, {}, metrics, {maintenance: 0.0} if maintenance else {}, step, 1)
    return metrics


@pytest.mark.parametrize("phase", ["values", "update_critic", "self_teacher"])
def test_regression_captures_only_next_step(trainer: OmniPPOTrainerSync, phase: str, tmp_path: Path) -> None:
    rows = [_step(trainer, step, phase) for step in range(1, 7)]
    assert [row["perf_trigger/triggered"] for row in rows] == [0, 0, 0, 1, 0, 0]
    assert [row["perf_trigger/captured"] for row in rows] == [0, 0, 0, 0, 1, 0]
    assert rows[4]["perf_trigger/slowdown_ratio"] == pytest.approx(2.0)
    trainer.actor_rollout_wg.start_profile.assert_not_called()
    trainer.critic_wg.start_profile.assert_called_once_with(profile_step=5)
    trainer.critic_wg.stop_profile.assert_called_once_with(run_command=True)
    trainer.llm_server_manager.start_profile.remote.assert_called_once_with()
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    report = json.loads((tmp_path / "perf_trigger_step_5.json").read_text())
    assert report == trainer._perf_profiler_controller.last_report.to_dict()
    assert report["trace_scope"]["roles"] == ["critic", "rollout"]
    assert report["workload_fingerprint"] == {
        "train_batch_size": trainer.config.data.train_batch_size,
        "rollout_n": trainer.config.actor_rollout_ref.rollout.n,
        "max_prompt_length": trainer.config.data.max_prompt_length,
        "max_response_length": trainer.config.data.max_response_length,
        "parameter_sync_step": 1,
    }


@pytest.mark.parametrize("maintenance", ["save_checkpoint", "testing"])
def test_maintenance_interrupts_slowdown(trainer: OmniPPOTrainerSync, maintenance: str) -> None:
    for step in range(1, 4):
        _step(trainer, step, "values")
    assert _step(trainer, 4, "values", maintenance)["perf_trigger/triggered"] == 0
    assert not trainer.curr_step_profile


@pytest.mark.parametrize(("evicted_samples", "should_profile"), [(2, False), (0, True)])
def test_evicted_samples_interrupt_slowdown(
    trainer: OmniPPOTrainerSync, evicted_samples: int, should_profile: bool
) -> None:
    for step in range(1, 4):
        _step(trainer, step, "values")
    row = _step(trainer, 4, "values", evicted_samples=evicted_samples)
    assert row["perf_trigger/insufficient_evidence"] == int(not should_profile)
    assert row["perf_trigger/triggered"] == int(should_profile)
    assert trainer.curr_step_profile is should_profile
    assert _step(trainer, 5, "values")["perf_trigger/captured"] == int(should_profile)


@pytest.mark.parametrize(
    "slowdown_ratio, cooldown, before_end",
    [(3.0, 20, [False]), (1.25, 20, [False, True]), (1.25, 0, [False, False])],
)
def test_deferred_finish_command_at_train_end(
    trainer: OmniPPOTrainerSync, slowdown_ratio: float, cooldown: int, before_end: list[bool]
) -> None:
    trainer.config.global_profiler.steps = [1]
    trainer.curr_step_profile = True
    trainer.total_training_steps = 8
    trigger = trainer._perf_profiler_controller.trigger
    trigger.min_baseline_steps = 1
    trigger.min_slowdown_ratio = slowdown_ratio
    trigger.cooldown_steps = cooldown
    for step in range(1, 9):
        _step(trainer, step, "values", "save_checkpoint" if step == 7 else "")

    stop = trainer.critic_wg.stop_profile
    assert stop.call_args_list == [call(run_command=flag) for flag in before_end]
    trainer.on_train_end()
    assert stop.call_args_list == [call(run_command=False)] * before_end.count(False) + [call(run_command=True)]
    assert not trainer._pending_finish_targets


def test_unfinished_rollout_only_window_skips_deferred_finish_command(trainer: OmniPPOTrainerSync) -> None:
    trainer.config.global_profiler.steps = [1]
    trainer.curr_step_profile = True
    _step(trainer, 1, "values")
    assert trainer._pending_finish_targets

    trainer.curr_step_profile = True
    trainer._open_profile_window({"rollout"})
    trainer.on_sample_end()
    assert trainer._profile_window_active
    assert not trainer._has_active_profile_targets()

    trainer.on_train_end()
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=False)
    trainer.critic_wg.stop_profile.assert_called_once_with(run_command=False)
    assert not trainer._profile_window_active
    assert not trainer._pending_finish_targets


def test_dist_profiler_runs_finish_hook_on_deferred_stop(tmp_path: Path) -> None:
    marker = tmp_path / "finished"
    config = ProfilerConfig(
        tool="torch",
        enable=True,
        ranks=[0],
        save_path=str(tmp_path),
        finish_hook_cmd='echo done >> "$VERL_PROFILE_SAVE_PATH/finished"',
    )
    profiler = DistProfiler(rank=0, config=config, tool_config=TorchProfilerToolConfig(discrete=False))
    with patch("torch.profiler.profile") as profile:
        profiler.start(profile_step=1)
        profiler.stop(run_command=False)
        profile.return_value.stop.assert_called_once_with()
        assert not marker.exists()

        profiler.stop(run_command=True)
        profile.return_value.stop.assert_called_once_with()
        assert marker.read_text() == "done\n"


def test_failed_train_end_discards_deferred_finish_command(trainer: OmniPPOTrainerSync) -> None:
    trainer.config.global_profiler.steps = [1]
    trainer.curr_step_profile = True
    _step(trainer, 1, "values")
    with patch.object(PPOTrainer, "on_train_end", side_effect=RuntimeError("train end failed")):
        with pytest.raises(RuntimeError, match="train end failed"):
            trainer.on_train_end()
    trainer.critic_wg.stop_profile.assert_called_once_with(run_command=False)
    assert not trainer._pending_finish_targets


def test_train_end_cancels_unfinished_capture(trainer: OmniPPOTrainerSync) -> None:
    for step in range(1, 5):
        _step(trainer, step, "values")
    trainer.global_steps = 5
    trainer._start_profiling()
    trainer.on_train_end()
    trainer.critic_wg.stop_profile.assert_called_once_with(run_command=False)
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    controller = trainer._perf_profiler_controller
    assert controller.last_report is None and not controller.is_triggered_step(5)
    trainer.on_train_begin()
    assert controller.trigger.triggers_emitted == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("controller_nsight_options", "step-scoped Nsight controller capture"),
        ("gpu_metrics_nsight_options", "GPU metrics capture"),
    ],
)
def test_trigger_rejects_fixed_nsight_windows(options, message) -> None:
    config = _config(
        "global_profiler.tool=nsys",
        "global_profiler.steps=[1,2]",
        f"+global_profiler.global_tool_config.nsys.{options}.capture-range=cudaProfilerApi",
        "global_profiler.perf_profiler_trigger.enabled=true",
        "actor_rollout_ref.actor.profiler.enable=true",
    )
    with pytest.raises(ValueError, match=f"does not yet support {message}"):
        OmniPPOTrainerSync(config)


def test_setup_reserves_nsight_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(
        "global_profiler.tool=nsys",
        "global_profiler.steps=[1,2]",
        "global_profiler.perf_profiler_trigger.enabled=true",
        "actor_rollout_ref.actor.profiler.enable=true",
    )
    trainer = OmniPPOTrainerSync(config)
    for method in ("_init_tokenizer", "_init_dataloader", "_init_dump_executor", "_init_resource_pool_mgr"):
        monkeypatch.setattr(trainer, method, Mock())
    trainer.role_worker_mapping = {Role.ActorRollout: object}
    trainer.resource_pool_manager = Mock(resource_pool_dict={"actor": "pool"})
    trainer.resource_pool_manager.get_resource_pool.return_value = "pool"
    monkeypatch.setattr(trainer_base, "RayClassWithInitArgs", Mock())
    monkeypatch.setattr(trainer_base, "create_colocated_worker_cls", Mock())
    # The rollout manager is a Ray actor; creating it for real would initialize Ray in this process.
    monkeypatch.setattr(trainer_base, "LLMServerManager", Mock(HYBRID_POOL="hybrid"))
    monkeypatch.setattr(trainer, "_start_pools_before_trainer_init", Mock(return_value=[]))
    with patch.object(trainer_base, "RayWorkerGroup", side_effect=RuntimeError("worker launch")) as launch:
        with pytest.raises(RuntimeError, match="worker launch"):
            trainer._setup()
    assert launch.call_args.kwargs["worker_nsight_options"]["capture-range-end"] == "repeat-shutdown:30"
    assert config.global_profiler.global_tool_config.nsys.worker_nsight_options["capture-range-end"] is None
