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
"""Exercise profiling through the actual V1 fit loop with mocked compute/RPCs."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from omegaconf import OmegaConf

from verl_omni.trainer.diffusion.v1 import trainer_base, trainer_colocate_async, trainer_separate_async, trainer_sync
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync
from verl_omni.trainer.diffusion.v1.trainer_separate_async import PolicyGradientDiffusionTrainerV1SeparateAsync
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.trainer.utils.nsight import GpuMetricsProfiler


def make_trainer(
    monkeypatch,
    *,
    mode="sync",
    continuous=False,
    fail_at=None,
    resumed_step=0,
    val_only=False,
    controller=False,
    gpu_metrics=False,
):
    events = []
    cls = {
        "sync": PolicyGradientDiffusionTrainerV1Sync,
        "separate_async": PolicyGradientDiffusionTrainerV1SeparateAsync,
        "colocate_async": PolicyGradientDiffusionTrainerV1ColocateAsync,
    }[mode]
    trainer = object.__new__(cls)
    trainer.config = OmegaConf.create(
        {
            "global_profiler": {"steps": [1, 2, 4], "profile_continuous_steps": continuous},
            "actor_rollout_ref": {"actor": {"profiler": {"enable": True}}, "rollout": {"profiler": {"enable": True}}},
            "trainer": {
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
                "val_before_train": val_only,
                "val_only": val_only,
                "total_epochs": 1,
                "save_freq": -1,
                "test_freq": -1,
            },
        }
    )
    trainer.use_reference_policy = False
    trainer._is_composite = False
    if controller or gpu_metrics:
        profiler = trainer.config.global_profiler
        profiler.tool = "nsys"
        profiler.global_tool_config = {"nsys": {}}
        platform = SimpleNamespace(
            ray_noset_envvars=lambda: [],
            profiler_start=lambda: events.append(("controller", "start", trainer.global_steps)),
            profiler_stop=lambda: events.append(("controller", "stop", trainer.global_steps)),
        )
        monkeypatch.setattr("verl_omni.trainer.utils.nsight.get_platform", lambda: platform)
        if controller:
            profiler.global_tool_config.nsys.controller_nsight_options = {"capture-range": "cudaProfilerApi"}
        if gpu_metrics:
            mock_gpu_metrics_actor(monkeypatch, trainer, events)
            trainer._gpu_metrics_profiler = GpuMetricsProfiler.from_config(profiler)
    trainer._init_profile_state()
    trainer.use_teacher_policy = False
    trainer.ref_policy_wg = None
    trainer.reward_loop_manager = None
    trainer.sync_compatible = False
    trainer._training_watchdog = None
    trainer.global_steps = resumed_step
    trainer.steps_per_epoch = 4
    trainer.total_training_steps = 4
    trainer.hybrid_rollout_config = SimpleNamespace(enable_switch=False)
    trainer.profile_stop_calls = []

    def backend(role):
        def stop_profile(**kwargs):
            trainer.profile_stop_calls.append((role, kwargs))
            events.append((role, "stop"))

        return SimpleNamespace(
            start_profile=lambda **kwargs: events.append((role, "start", kwargs)),
            stop_profile=stop_profile,
        )

    trainer.actor_rollout_wg = backend("actor")
    rollout = backend("rollout")
    trainer.llm_server_manager = SimpleNamespace(
        start_profile=SimpleNamespace(remote=Mock(side_effect=rollout.start_profile)),
        stop_profile=SimpleNamespace(remote=Mock(side_effect=rollout.stop_profile)),
    )
    trainer.checkpoint_manager = SimpleNamespace(sleep_replicas=lambda: events.append(("sleep", trainer.global_steps)))
    trainer._resume_checkpoint_dir = None
    trainer.streaming_dataloader = SimpleNamespace(
        load_checkpoint=SimpleNamespace(remote=lambda *args: events.append(("reissue", trainer.global_steps)) or {})
    )
    trainer.on_train_begin = lambda: events.append(("warmup", trainer.global_steps))
    trainer.on_step_begin = lambda: None
    trainer.checkpoint_manager.update_weights = Mock(return_value={})
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        update_weights=Mock(return_value={}),
        wait_for_weight_update=lambda: trainer.lifecycle.append(("wait_weight_update", trainer.global_steps)),
    )
    trainer.on_validate_begin = lambda: None
    trainer.on_validate_end = lambda: None
    trainer._validate = lambda: {"validation": 1}
    trainer._compute_metrics = lambda *args: None
    trainer.lifecycle = []
    trainer._shutdown_dump_executor = lambda: trainer.lifecycle.append(("shutdown_dump", trainer.global_steps))
    trainer._shutdown_dataloaders = lambda: trainer.lifecycle.append(("shutdown_dataloaders", trainer.global_steps))

    def step(metrics, timing):
        events.append(("feed", trainer.global_steps))
        if trainer.global_steps == fail_at:
            raise RuntimeError("compute failed")
        if mode != "separate_async":
            trainer.on_sample_end()
        return SimpleNamespace(keys=[], partition_id="train")

    trainer.step = step
    monkeypatch.setattr(trainer_base, "SkipManager", Mock())
    monkeypatch.setattr(trainer_base, "init_skip_manager", Mock())
    monkeypatch.setattr(trainer_base, "Tracking", Mock())
    monkeypatch.setattr(trainer_base, "ValidationGenerationsLogger", Mock())
    monkeypatch.setattr(trainer_base, "tq", Mock())
    monkeypatch.setattr(trainer_base, "tqdm", Mock())
    monkeypatch.setattr(trainer_base, "marked_timer", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(trainer_base.ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(trainer_sync, "marked_timer", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(trainer_separate_async, "marked_timer", lambda *args, **kwargs: nullcontext())
    if mode == "colocate_async":
        manager = trainer.llm_server_manager
        manager.disable_pool = SimpleNamespace(remote=lambda _: events.append(("route_close", trainer.global_steps)))
        manager.enable_pool = SimpleNamespace(remote=lambda _: events.append(("route_open", trainer.global_steps)))
        trainer.checkpoint_manager.update_weights = lambda step: events.append(("sync_weights", step))
        trainer.checkpoint_manager.resume_generation_replicas = lambda: events.append(("resume", trainer.global_steps))
        monkeypatch.setattr(trainer_colocate_async, "marked_timer", lambda *args, **kwargs: nullcontext())
        monkeypatch.setattr(trainer_colocate_async.ray, "get", lambda value: value)
    return trainer, events


def mock_gpu_metrics_actor(monkeypatch, trainer, events):
    profiler = trainer.config.global_profiler
    profiler.save_path = "outputs/profile"
    profiler.relocate_results = True
    profiler.finish_hook_cmd = "upload-profiles"
    profiler.global_tool_config.nsys.gpu_metrics_nsight_options = {
        "capture-range": "cudaProfilerApi",
        "o": "metrics_%p",
    }

    def create_actor(*, config, **kwargs):
        assert config.relocate_results
        assert config.finish_hook_cmd is None
        events.append(("metrics", "create"))
        actor = Mock()
        actor.start.remote.side_effect = lambda: events.append(("metrics", "start", trainer.global_steps))
        actor.stop.remote.side_effect = lambda **kwargs: events.append(("metrics", "stop", trainer.global_steps))
        return actor

    remote = Mock()
    remote.return_value.options.return_value.remote.side_effect = create_actor
    monkeypatch.setattr(trainer_base.ray, "remote", remote)
    monkeypatch.setattr(trainer_base.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "a" * 56))


def assert_profile_windows(events, windows):
    profiling = [event for event in events if event[0] in ("controller", "actor", "metrics")]
    created = ("metrics", "create")
    assert events.index(created) < events.index(("warmup", 1))
    expected = [created]
    for start, end in windows:
        expected.extend(
            [
                ("controller", "start", start),
                ("actor", "start", {"role": "train", "profile_step": start}),
                ("metrics", "start", start),
                ("metrics", "stop", end),
                ("actor", "stop"),
                ("controller", "stop", end),
            ]
        )
    assert profiling == expected


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
def test_fit_selected_steps_and_mode_hooks(monkeypatch, mode):
    trainer, events = make_trainer(monkeypatch, mode=mode, controller=True, gpu_metrics=True)
    trainer.fit(trainer.streaming_dataloader)
    assert_profile_windows(events, [(1, 1), (2, 2), (4, 4)])
    role = "rollout"
    assert events.count((role, "start", {})) == 3
    assert events.count((role, "stop")) == 3
    assert events.index(("warmup", 1)) < events.index((role, "start", {}))
    if mode == "sync":
        for step in (1, 2, 4):
            assert events[events.index(("sleep", step)) + 1] == ("rollout", "stop")
    assert [kwargs["run_command"] for role, kwargs in trainer.profile_stop_calls if role == "actor"] == [
        False,
        False,
        True,
    ]


def test_colocate_profile_covers_weight_sync_and_routing_reopen(monkeypatch):
    trainer, events = make_trainer(monkeypatch, mode="colocate_async")
    trainer.config.global_profiler.steps = [2]
    trainer.fit(trainer.streaming_dataloader)

    start = events.index(("actor", "start", {"role": "train", "profile_step": 2}))
    # disable_pool closes routing, aborts and sleeps in one RPC before the actor owns the GPUs.
    assert events[start + 1 : events.index(("actor", "stop"))] == [
        ("rollout", "start", {}),
        ("feed", 2),
        ("route_close", 2),
        ("rollout", "stop"),
        ("sync_weights", 2),
        ("resume", 2),
        ("route_open", 2),
    ]


def test_fit_profiles_each_distinct_worker_group(monkeypatch):
    trainer, _ = make_trainer(monkeypatch)
    actor = trainer.actor_rollout_wg = Mock(wraps=trainer.actor_rollout_wg)
    ref = trainer.ref_policy_wg = Mock()
    teacher = Mock()
    trainer.use_reference_policy = True
    trainer.use_teacher_policy = True
    trainer.teacher_model_manager = SimpleNamespace(
        teacher_wg={"actor_alias": actor, "ref_alias": ref, "teacher1": teacher, "teacher2": teacher}
    )

    trainer.fit(trainer.streaming_dataloader)

    for worker, role in ((actor, "train"), (ref, "ref"), (teacher, "teacher")):
        assert worker.mock_calls == [
            call.start_profile(role=role, profile_step=1),
            call.stop_profile(run_command=False),
            call.start_profile(role=role, profile_step=2),
            call.stop_profile(run_command=False),
            call.start_profile(role=role, profile_step=4),
            call.stop_profile(run_command=True),
        ]


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
def test_fit_resumes_selected_step(monkeypatch, mode):
    trainer, events = make_trainer(monkeypatch, mode=mode, resumed_step=1)
    trainer.fit(trainer.streaming_dataloader)
    assert [e[2]["profile_step"] for e in events if e[:2] == ("actor", "start")] == [2, 4]


@pytest.mark.parametrize("val_before_train", [True, False])
def test_validation_only_does_not_start_profiler(monkeypatch, val_before_train):
    trainer, events = make_trainer(monkeypatch, val_only=True)
    trainer.config.trainer.val_before_train = val_before_train
    trainer._validate = Mock(return_value={"validation": 1})
    trainer.fit(trainer.streaming_dataloader)
    trainer._validate.assert_called_once_with()
    assert events == []
    assert trainer.lifecycle == [("shutdown_dump", 0), ("shutdown_dataloaders", 0)]


def test_async_profiles_the_one_rollout_manager(monkeypatch):
    trainer, events = make_trainer(monkeypatch, mode="separate_async")
    trainer.fit(trainer.streaming_dataloader)
    assert events.count(("rollout", "start", {})) == 3
    assert events.count(("rollout", "stop")) == 3


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
def test_continuous_profile_windows(monkeypatch, mode):
    """Check window scheduling independently of the mocked profiler backend."""
    trainer, events = make_trainer(monkeypatch, mode=mode, continuous=True, controller=True, gpu_metrics=True)
    trainer.fit(trainer.streaming_dataloader)
    assert_profile_windows(events, [(1, 2), (4, 4)])
    role = "rollout"
    assert events.count((role, "start", {})) == 2
    assert events.count((role, "stop")) == 2
    first_start = events.index((role, "start", {}))
    first_stop = events.index((role, "stop"))
    assert first_start < events.index(("feed", 1)) < events.index(("feed", 2)) < first_stop
    assert first_stop < events.index(("feed", 3))
    assert [kwargs["run_command"] for name, kwargs in trainer.profile_stop_calls if name == "actor"] == [False, True]


@pytest.mark.parametrize("continuous", [False, True])
def test_failed_step_closes_all_started_targets(monkeypatch, continuous):
    trainer, events = make_trainer(monkeypatch, continuous=continuous, fail_at=1)
    with pytest.raises(RuntimeError, match="compute failed"):
        trainer.fit(trainer.streaming_dataloader)
    assert events.count(("rollout", "start", {})) == events.count(("rollout", "stop")) == 1
    assert events.count(("actor", "stop")) == 1
    assert not trainer._active_profile_targets
    assert not trainer._active_rollout_profile_targets
    assert not trainer._profile_window_active


def test_cleanup_failure_preserves_training_error(monkeypatch):
    trainer, events = make_trainer(monkeypatch, continuous=True)
    training_error = ValueError("compute failed")
    trainer.step = Mock(side_effect=training_error)
    trainer.actor_rollout_wg.stop_profile = Mock(side_effect=RuntimeError("cleanup failed"))

    with pytest.raises(ValueError) as exc:
        trainer.fit(trainer.streaming_dataloader)

    assert exc.value is training_error
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=False)
    assert events.count(("rollout", "stop")) == 1


def assert_failed_profile_start_is_cleaned_up(trainer, events, error):
    trainer.use_reference_policy = True
    trainer.global_steps = 1
    trainer.prev_step_profile = False
    trainer.curr_step_profile = True

    with pytest.raises(RuntimeError) as exc:
        trainer._on_profiling_step_start()

    assert exc.value is error
    assert events[0] == ("controller", "start", 1)
    assert events[-1] == ("controller", "stop", 1)
    assert events.count(("actor", "stop")) == 1
    trainer.ref_policy_wg.stop_profile.assert_called_once_with(run_command=False)
    assert not trainer._active_profile_targets
    assert not trainer._active_rollout_profile_targets
    assert not trainer._profile_window_active


def test_ref_start_failure_cleans_up_before_rollout_starts(monkeypatch):
    trainer, events = make_trainer(monkeypatch, controller=True)
    trainer.ref_policy_wg = Mock()
    error = RuntimeError("ref start failed")
    trainer.ref_policy_wg.start_profile.side_effect = error

    assert_failed_profile_start_is_cleaned_up(trainer, events, error)
    trainer.llm_server_manager.start_profile.remote.assert_not_called()
    trainer.llm_server_manager.stop_profile.remote.assert_not_called()


def test_rollout_start_submission_failure_stops_rollout_and_workers(monkeypatch):
    trainer, events = make_trainer(monkeypatch, controller=True)
    trainer.ref_policy_wg = Mock()
    error = RuntimeError("rollout start submission failed")
    manager = trainer.llm_server_manager
    manager.start_profile.remote.side_effect = error

    assert_failed_profile_start_is_cleaned_up(trainer, events, error)
    manager.stop_profile.remote.assert_called_once_with()


def test_stop_failure_still_closes_remaining_targets(monkeypatch):
    trainer, events = make_trainer(monkeypatch, continuous=True, controller=True)
    trainer.config.global_profiler.steps = [1]
    trainer.use_reference_policy = True
    stop_error = RuntimeError("stop failed")
    trainer.ref_policy_wg = Mock()
    trainer.ref_policy_wg.stop_profile.side_effect = stop_error
    trainer.global_steps = 1
    trainer.prev_step_profile = False
    trainer.curr_step_profile = True
    trainer._on_profiling_step_start()

    with pytest.raises(RuntimeError) as exc:
        trainer._on_profiling_step_end()

    assert exc.value is stop_error
    trainer.ref_policy_wg.stop_profile.assert_called_once_with(run_command=True)
    assert events.count(("actor", "stop")) == 1
    assert events.count(("rollout", "stop")) == 1
    assert events[-1] == ("controller", "stop", 1)
    assert not trainer._active_profile_targets
    assert not trainer._active_rollout_profile_targets
    assert not trainer._profile_window_active


def test_failed_step_end_closes_continuous_window(monkeypatch):
    trainer, events = make_trainer(monkeypatch, continuous=True)
    trainer.on_step_end = Mock(side_effect=RuntimeError("weight sync failed"))
    with pytest.raises(RuntimeError, match="weight sync failed"):
        trainer.fit(trainer.streaming_dataloader)
    assert events.count(("rollout", "start", {})) == events.count(("rollout", "stop")) == 1
    assert events.count(("actor", "stop")) == 1
    assert not trainer._profile_window_active


@pytest.mark.parametrize("total_training_steps", [4, 100], ids=["step-limit", "epoch-limit"])
def test_finish_hook_runs_at_last_reachable_selected_step(monkeypatch, total_training_steps):
    trainer, _ = make_trainer(monkeypatch)
    trainer.config.global_profiler.steps = [1, 100]
    trainer.total_training_steps = total_training_steps
    trainer.fit(trainer.streaming_dataloader)
    assert [kwargs["run_command"] for name, kwargs in trainer.profile_stop_calls if name == "actor"] == [True]


@pytest.mark.parametrize("total_training_steps, expected_steps", [(2, 2), (100, 4)], ids=["step-limit", "epoch-limit"])
def test_training_limit_closes_continuous_window(monkeypatch, total_training_steps, expected_steps):
    trainer, events = make_trainer(monkeypatch, continuous=True)
    trainer.config.global_profiler.steps = [1, 2, 3, 4, 5]
    trainer.total_training_steps = total_training_steps

    trainer.fit(trainer.streaming_dataloader)

    assert [e[1] for e in events if e[0] == "feed"] == list(range(1, expected_steps + 1))
    assert [e[2]["profile_step"] for e in events if e[:2] == ("actor", "start")] == [1]
    assert [kwargs for name, kwargs in trainer.profile_stop_calls if name == "actor"] == [{"run_command": True}]
    assert events.count(("rollout", "start", {})) == events.count(("rollout", "stop")) == 1
    assert not trainer._profile_window_active
    assert trainer.total_training_steps == total_training_steps


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
@pytest.mark.parametrize("resumed_step", [0, 3])
def test_fit_ends_through_on_train_end(monkeypatch, mode, resumed_step):
    trainer, _ = make_trainer(monkeypatch, mode=mode, resumed_step=resumed_step)
    if mode == "sync":
        trainer.on_train_end = lambda: trainer.lifecycle.append(("train_end", trainer.global_steps))
    trainer.fit(trainer.streaming_dataloader)
    end_event = ("train_end", 5) if mode == "sync" else ("wait_weight_update", 5)
    assert trainer.lifecycle == [end_event, ("shutdown_dump", 5), ("shutdown_dataloaders", 5)]
