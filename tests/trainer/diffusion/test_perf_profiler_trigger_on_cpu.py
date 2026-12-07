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
"""Replay step-time evidence and exercise the synchronous diffusion V1 fit boundary."""

import json
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

import verl_omni
from verl_omni.trainer.diffusion.perf_profiler_trigger import PerfProfilerTrigger
from verl_omni.trainer.diffusion.v1 import trainer_base
from verl_omni.trainer.diffusion.v1.trainer_separate_async import PolicyGradientDiffusionTrainerV1SeparateAsync
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync


def test_ray_nsight_log_dir_without_nvtx(monkeypatch):
    monkeypatch.setitem(sys.modules, "nvtx", None)
    monkeypatch.delitem(sys.modules, "verl.utils.profiler.nvtx_profile", raising=False)

    assert trainer_base._ray_nsight_log_dir() == "/tmp/ray/session_latest/logs/nsight"


def test_ray_nsight_log_dir_propagates_other_missing_modules(monkeypatch):
    module_name = "verl.utils.profiler.nvtx_profile"
    monkeypatch.setitem(sys.modules, module_name, None)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        trainer_base._ray_nsight_log_dir()
    assert exc_info.value.name == module_name


def test_trainer_base_import_without_nvtx():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            'import sys\nsys.modules["nvtx"] = None\nimport verl_omni.trainer.diffusion.v1.trainer_base',
        ],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _trigger(**options):
    defaults = {"warmup_steps": 0, "baseline_window_size": 3, "min_baseline_steps": 2, "sustained_steps": 2}
    return PerfProfilerTrigger(**(defaults | options))


def _timings(seconds=2.0, *, gen=0.5, sync=0.25):
    return {"timing_s/step": seconds, "timing_s/gen": gen, "timing_s/update_weights": sync}


def _seed_baseline(trigger):
    for step in (1, 2):
        decision = trigger.observe(step, _timings(), {"num_images": 8})
        assert decision.reason == "collecting_baseline"


def test_warmup_and_minimum_samples_then_bounded_steady_baseline():
    trigger = _trigger(warmup_steps=2)
    for step in (51, 52):
        assert trigger.observe(step, _timings(9.0)).reason == "warmup"
    assert not trigger.baseline_window
    for step in (53, 54):
        assert trigger.observe(step, _timings()).reason == "collecting_baseline"
    for step, seconds in enumerate([1.9, 2.05, 2.15, 1.95, 2.1], 55):
        decision = trigger.observe(step, _timings(np.float64(seconds)))
        assert decision.status == "normal"
        assert not decision.should_profile
    assert [seconds for seconds, _ in trigger.baseline_window] == [2.15, 1.95, 2.1]


def test_single_slow_outlier_and_non_increasing_step():
    trigger = _trigger()
    _seed_baseline(trigger)
    original = list(trigger.baseline_window)
    assert trigger.observe(3, _timings(12.0), {"num_images": 8}).reason == "collecting_sustained_regression"
    assert list(trigger.baseline_window) == original
    assert trigger.observe(3, _timings(12.0), {"num_images": 8}).reason == "non_increasing_step"
    assert not trigger.observe(4, _timings(), {"num_images": 8}).should_profile
    assert not trigger.current_window
    assert trigger.triggers_emitted == 0


def test_fingerprint_is_allowlisted_and_restart_requires_fresh_baseline():
    trigger = _trigger()
    _seed_baseline(trigger)
    decision = trigger.observe(3, _timings(4.0), {"num_images": 8, "prompt": "ignored", "width": [512]})
    assert decision.reason == "collecting_sustained_regression"
    decision = trigger.observe(4, _timings(4.0), {"num_images": 16, "trainer_type": "ignored", "prompt": "omitted"})
    assert (decision.status, decision.reason) == ("insufficient_evidence", "workload_fingerprint_changed")
    assert decision.workload_fingerprint == {"num_images": 16}
    assert not trigger.baseline_window
    assert not trigger.current_window
    for step in (5, 6):
        assert trigger.observe(step, _timings(4.0), {"num_images": 16}).reason == "collecting_baseline"
    assert trigger.observe(7, _timings(4.0), {"num_images": 16}).status == "normal"


@pytest.mark.parametrize("maintenance", ["save_checkpoint", "testing"])
def test_maintenance_does_not_store_timing_or_reset_fingerprint(maintenance):
    trigger = _trigger()
    _seed_baseline(trigger)
    assert not trigger.observe(3, _timings(4.0), {"num_images": 8}).should_profile
    original = list(trigger.baseline_window)
    decision = trigger.observe(4, _timings(20.0) | {f"timing_s/{maintenance}": 15.0}, {"num_images": 20})
    assert (decision.status, decision.reason) == ("insufficient_evidence", "non_comparable_maintenance_step")
    assert list(trigger.baseline_window) == original
    assert not trigger.current_window
    assert trigger.observe(5, _timings(), {"num_images": 8}).status == "normal"


@pytest.mark.parametrize(
    ("maintenance", "timers"),
    [
        (False, {"timing_s/save_checkpoint": 0.0}),
        (False, {"timing_s/save_checkpoint": float("nan")}),
        (False, {"timing_s/save_checkpoint": float("inf")}),
        (True, {}),
    ],
)
def test_maintenance_without_positive_finite_timer_is_excluded(maintenance, timers):
    trigger = _trigger()
    decision = trigger.observe(1, _timings() | timers, maintenance=maintenance)
    assert decision.reason == "non_comparable_maintenance_step"
    assert not trigger.baseline_window
    assert not trigger.current_window


def test_rollout_failure_refill_is_excluded_from_comparison_windows():
    trigger = _trigger()
    refill_key = "training/rollout_failure/refill_rounds"
    refill = _timings(8.0, gen=4.0) | {refill_key: 1}
    decision = trigger.observe(1, refill)
    assert (decision.status, decision.reason) == ("insufficient_evidence", "rollout_failure_refill_step")
    assert not trigger.baseline_window

    for step in (2, 3):
        assert trigger.observe(step, _timings() | {refill_key: 0}).reason == "collecting_baseline"
    baseline = list(trigger.baseline_window)
    slow = _timings(4.0, gen=2.0)
    assert trigger.observe(4, slow).reason == "collecting_sustained_regression"
    decision = trigger.observe(5, refill)
    assert (decision.status, decision.reason) == ("insufficient_evidence", "rollout_failure_refill_step")
    assert not decision.should_profile
    assert not trigger.current_window
    assert list(trigger.baseline_window) == baseline
    assert trigger.observe(6, slow).reason == "collecting_sustained_regression"
    assert trigger.triggers_emitted == 0


@pytest.mark.parametrize("value", [None, "2", True, float("nan"), float("inf"), 0, -1])
def test_invalid_timing_clears_sustained_window(value):
    trigger = _trigger()
    _seed_baseline(trigger)
    trigger.observe(3, _timings(4.0), {"num_images": 8})
    metrics = {} if value is None else {"timing_s/step": value}
    decision = trigger.observe(4, metrics, {"num_images": 8})
    assert (decision.status, decision.reason) == ("insufficient_evidence", "missing_or_invalid_step_metric")
    assert not trigger.current_window
    assert len(trigger.baseline_window) == 2


@pytest.mark.parametrize("require_in_scope_phase", [True, False])
def test_update_weights_regression_scope(require_in_scope_phase):
    trigger = _trigger(require_in_scope_phase=require_in_scope_phase)
    _seed_baseline(trigger)
    for step in (3, 4):
        decision = trigger.observe(step, _timings(4.0, gen=0.75, sync=2.0), {"num_images": 8})
    assert decision.phase_deltas == {"timing_s/update_weights": 1.75, "timing_s/gen": 0.25}
    assert decision.should_profile is not require_in_scope_phase
    if require_in_scope_phase:
        assert (decision.status, decision.reason) == ("insufficient_evidence", "regression_outside_profiled_step_scope")


@pytest.mark.parametrize(
    ("require_in_scope_phase", "status", "reason", "target_step"),
    [
        (True, "insufficient_evidence", "regression_outside_profiled_step_scope", None),
        (False, "triggered", "sustained_step_time_regression", 5),
    ],
)
def test_measured_update_weights_is_outside_profile_scope(require_in_scope_phase, status, reason, target_step):
    trigger = _trigger(step_metric="timing_s/update_weights", require_in_scope_phase=require_in_scope_phase)
    _seed_baseline(trigger)
    for step in (3, 4):
        decision = trigger.observe(step, _timings(6.0, gen=3.0, sync=1.0), {"num_images": 8})

    assert decision.phase_deltas == {"timing_s/gen": 2.5, "timing_s/update_weights": 0.75}
    assert (decision.status, decision.reason, decision.target_step) == (status, reason, target_step)
    assert decision.should_profile is not require_in_scope_phase


@pytest.mark.parametrize(
    ("phase", "step_metric", "phase_delta", "sync_delta"),
    [
        ("update_actor", "timing_s/update_actor", 5.0, 1.0),
        ("wait_prev_teacher", "timing_s/step", 3.0, 0.1),
        ("feed", "timing_s/step", 3.0, 0.1),
    ],
)
def test_measured_in_step_phase_outweighs_weight_sync(phase, step_metric, phase_delta, sync_delta):
    trigger = _trigger(step_metric=step_metric)
    phase_key = f"timing_s/{phase}"
    baseline = _timings(sync=0.0) | {phase_key: 1.0}
    slow = _timings(5.0, sync=sync_delta) | {phase_key: 1.0 + phase_delta}
    for step in (1, 2):
        trigger.observe(step, baseline)
    assert trigger.observe(3, slow).reason == "collecting_sustained_regression"
    decision = trigger.observe(4, slow)
    assert decision.should_profile
    assert decision.phase_deltas == {phase_key: phase_delta, "timing_s/update_weights": sync_delta}
    assert decision.trace_scope["in_step_phases"].count(phase) == 1


def test_large_even_timing_windows_write_finite_report(tmp_path):
    trigger = _trigger(report_dir=str(tmp_path))
    for step, seconds in enumerate((5e307, 5e307, 1e308, 1e308), 1):
        decision = trigger.observe(step, _timings(seconds, gen=seconds))
    assert decision.should_profile
    trigger.observe(5, _timings(1e308), profiled=True)
    report = trigger.build_report(decision, _timings(1e308), None)
    path = trigger.write_report(report, None)
    assert path is not None
    assert json.loads(path.read_text()) == report.to_dict()
    assert decision.current_median_s == 1e308
    assert decision.slowdown_ratio == 2.0
    assert decision.phase_deltas == {"timing_s/gen": 5e307}


def test_overflowed_slowdown_ratio_does_not_emit_trigger():
    trigger = _trigger()
    for step in (1, 2):
        trigger.observe(step, _timings(0.1))
    for step in (3, 4):
        decision = trigger.observe(step, _timings(1e308))
    assert (decision.status, decision.reason) == ("insufficient_evidence", "non_finite_regression_ratio")
    assert decision.slowdown_ratio is None
    assert not decision.should_profile
    assert trigger.triggers_emitted == 0


def test_sustained_regression_triggers_one_capture_and_skips_its_overhead():
    trigger = _trigger()
    _seed_baseline(trigger)
    assert not trigger.observe(3, _timings(4, gen=2), {"num_images": 8}).should_profile
    decision = trigger.observe(4, _timings(5, gen=3, sync=0.75), {"num_images": 8})
    assert (decision.status, decision.should_profile, decision.target_step) == ("triggered", True, 5)
    assert (decision.baseline_median_s, decision.current_median_s) == (2.0, 4.5)
    assert (decision.slowdown_ratio, decision.slowdown_s) == (2.25, 2.5)
    assert list(decision.phase_deltas.items()) == [("timing_s/gen", 2.0), ("timing_s/update_weights", 0.25)]
    assert "gen" in decision.trace_scope["in_step_phases"]
    assert "update_weights" in decision.trace_scope["post_step_phases"]
    original = list(trigger.baseline_window)
    assert trigger.observe(5, _timings(500), {"num_images": 8}).reason == "profiled_step"
    assert list(trigger.baseline_window) == original
    assert not trigger.current_window
    assert not trigger.observe(6, _timings(4), {"num_images": 8}).should_profile


def test_cooldown_and_capture_budget():
    trigger = _trigger(cooldown_steps=4, max_triggers_per_run=2)
    _seed_baseline(trigger)
    reasons = [trigger.observe(step, _timings(4.0, gen=2.0), {"num_images": 8}).reason for step in range(3, 12)]
    assert reasons == [
        "collecting_sustained_regression",
        "sustained_step_time_regression",
        "profiled_step",
        "collecting_sustained_regression",
        "cooldown",
        "sustained_step_time_regression",
        "profiled_step",
        "collecting_sustained_regression",
        "max_triggers_per_run",
    ]
    assert trigger.earliest_next_capture_step(11) is None


def test_earliest_next_capture_accounts_for_warmup_baseline_and_cooldown():
    trigger = _trigger(warmup_steps=3, cooldown_steps=5)
    assert trigger.observe(1, _timings()).reason == "warmup"
    assert trigger.earliest_next_capture_step(2) == 8
    assert trigger.observe(2, _timings(), profiled=True).reason == "profiled_step"
    assert trigger.earliest_next_capture_step(2) == 8
    for step in (3, 4, 5):
        trigger.observe(step, _timings())
    slow = _timings(4.0)
    assert trigger.observe(6, slow).reason == "collecting_sustained_regression"
    assert trigger.earliest_next_capture_step(6, current_step_profiled=False) == 8
    assert trigger.earliest_next_capture_step(6) == 9
    assert trigger.observe(7, slow).target_step == 8
    assert trigger.earliest_next_capture_step(8) == 13


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("warmup_steps", True),
        ("baseline_window_size", 0),
        ("min_baseline_steps", 4),
        ("sustained_steps", 1),
        ("cooldown_steps", 2.0),
        ("max_triggers_per_run", -1),
        ("min_slowdown_ratio", 1),
        ("min_slowdown_ratio", float("inf")),
        ("min_slowdown_s", True),
        ("min_slowdown_s", float("nan")),
        ("step_metric", ""),
        ("require_in_scope_phase", "yes"),
        ("roles", "rollout"),
        ("roles", [[]]),
        ("roles", ["actor"]),
        ("ranks", [True]),
        ("ranks", [-1]),
        ("ranks", (0,)),
        ("report_dir", 3),
        ("trace_url_base", ""),
    ],
)
def test_strict_config(field, value):
    with pytest.raises(ValueError, match=field):
        _trigger(**{field: value})


def _trainer(monkeypatch, overrides=(), mode="sync"):
    config_dir = Path(verl_omni.__file__).parent / "trainer/config"
    cls = PolicyGradientDiffusionTrainerV1Sync if mode == "sync" else PolicyGradientDiffusionTrainerV1SeparateAsync
    mode_overrides = [f"trainer.v1.trainer_mode={mode}"]
    if mode == "separate_async":
        mode_overrides.extend(
            [
                "actor_rollout_ref.rollout.nnodes=1",
                "actor_rollout_ref.rollout.n_gpus_per_node=1",
                "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
            ]
        )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=[*mode_overrides, *overrides])
    monkeypatch.setattr(cls, "_build_replay_buffer", lambda self: None)
    return cls(config)


@pytest.mark.parametrize(
    ("mode", "override", "message"),
    [
        ("sync", 'trainer.v1.perf_profiler_trigger.enabled="yes"', "enabled must be a boolean"),
        ("separate_async", "global_profiler.tool=torch", "requires trainer.v1.trainer_mode=sync"),
        ("sync", "global_profiler.tool=precision_debugger", "supports global_profiler.tool="),
        ("sync", "global_profiler.tool=nsys", "nonempty global_profiler.steps"),
        ("sync", "global_profiler.steps=[]", "nonempty global_profiler.steps"),
    ],
)
def test_trainer_rejects_invalid_trigger_config(monkeypatch, mode, override, message):
    config = {"trainer.v1.perf_profiler_trigger.enabled": "true", "global_profiler.tool": "nsys"}
    key, value = override.split("=", 1)
    config[key] = value
    with pytest.raises(ValueError, match=message):
        _trainer(monkeypatch, [f"{key}={value}" for key, value in config.items()], mode=mode)


@pytest.mark.parametrize("tool", ["torch", "torch_memory", "npu", "nsys"])
def test_trainer_accepts_supported_tools(monkeypatch, tool):
    trainer = _trainer(
        monkeypatch,
        [
            "trainer.v1.perf_profiler_trigger.enabled=true",
            f"global_profiler.tool={tool}",
            "global_profiler.steps=[1]" if tool == "nsys" else "global_profiler.steps=null",
        ],
    )
    assert isinstance(trainer._perf_profiler_trigger, PerfProfilerTrigger)


def _fit_trainer(monkeypatch, save_path, *, enabled=None, static_steps=(), fail_at=None, overrides=()):
    prefix = "trainer.v1.perf_profiler_trigger"
    options = [
        f"{prefix}.warmup_steps=0",
        f"{prefix}.min_baseline_steps=2",
        f"{prefix}.sustained_steps=2",
        f"{prefix}.roles=[train]",
        f"{prefix}.trace_url_base=https://traces.example",
        "global_profiler.tool=torch",
        "global_profiler.profile_continuous_steps=true",
        f"global_profiler.save_path={save_path}",
        f"global_profiler.steps={list(static_steps)}",
        "actor_rollout_ref.actor.profiler.enable=true",
        "actor_rollout_ref.rollout.profiler.enable=true",
        "trainer.val_before_train=false",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.total_epochs=1",
    ]
    if enabled is not None:
        options.append(f"{prefix}.enabled={str(enabled).lower()}")
    trainer = _trainer(monkeypatch, [*options, *overrides])
    trainer.global_steps = 0
    trainer.steps_per_epoch = 9
    trainer.total_training_steps = 9
    trainer.llm_server_manager = Mock()
    trainer.actor_rollout_wg = Mock()

    torch.manual_seed(31)
    parameter = torch.nn.Parameter(torch.randn(3))
    optimizer = torch.optim.SGD([parameter], lr=0.1, momentum=0.9)
    rows, events = [], []
    trainer.actor_rollout_wg.start_profile.side_effect = lambda **kwargs: events.append(("start", trainer.global_steps))
    trainer.actor_rollout_wg.stop_profile.side_effect = lambda **kwargs: events.append(("stop", trainer.global_steps))
    trainer.checkpoint_manager = Mock()

    def step(metrics, timing):
        events.append(("update", trainer.global_steps))
        if trainer.global_steps == fail_at:
            raise RuntimeError("compute failed")
        trainer.on_sample_end()
        optimizer.zero_grad()
        loss = (parameter * torch.randn(3)).square().mean()
        loss.backward()
        optimizer.step()
        metrics["actor/loss"] = float(loss.detach())
        return SimpleNamespace(keys=["sample"], partition_id="train")

    def compute(batch, metrics, timing, step, epoch):
        seconds = 2.0 if step in (1, 2) else 4.0
        metrics.update(_timings(seconds, gen=seconds - 1) | {"perf/total_num_images": 8})

    monkeypatch.setattr(trainer, "step", step)
    monkeypatch.setattr(trainer, "_compute_metrics", compute)
    for name in (
        "on_train_begin",
        "on_step_begin",
        "on_step_end",
        "on_train_end",
        "_reissue_inflight_prompts",
        "_shutdown_dump_executor",
        "_shutdown_dataloaders",
    ):
        monkeypatch.setattr(trainer, name, lambda: None)
    monkeypatch.setattr(trainer_base, "Tracking", lambda **kw: SimpleNamespace(log=lambda **row: rows.append(row)))
    monkeypatch.setattr(trainer_base, "ValidationGenerationsLogger", Mock())
    monkeypatch.setattr(trainer_base, "tqdm", Mock())
    monkeypatch.setattr(trainer_base, "marked_timer", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(trainer_base.tq, "kv_clear", Mock())
    monkeypatch.setattr(trainer_base, "SkipManager", Mock())
    monkeypatch.setattr(trainer_base, "init_skip_manager", Mock())
    monkeypatch.setattr(trainer_base, "log_skip_summary", Mock())
    return trainer, parameter, optimizer, rows, events


def _run_fit(monkeypatch, save_path, **options):
    trainer, parameter, optimizer, rows, events = _fit_trainer(monkeypatch, save_path, **options)
    trainer.fit(None)
    return trainer, parameter.detach().clone(), deepcopy(optimizer.state_dict()), torch.get_rng_state(), rows, events


def _assert_training_parity(baseline, treatment):
    _, params, optim, rng, rows, _ = baseline
    _, other_params, other_optim, other_rng, other_rows, _ = treatment
    torch.testing.assert_close(params, other_params, rtol=0, atol=0)
    torch.testing.assert_close(rng, other_rng, rtol=0, atol=0)
    assert optim["param_groups"] == other_optim["param_groups"]
    assert optim["state"].keys() == other_optim["state"].keys()
    for key, state in optim["state"].items():
        assert state.keys() == other_optim["state"][key].keys()
        for name, tensor in state.items():
            torch.testing.assert_close(tensor, other_optim["state"][key][name], rtol=0, atol=0)
    assert rows == [
        {
            "step": row["step"],
            "data": {key: value for key, value in row["data"].items() if not key.startswith("perf_trigger/")},
        }
        for row in other_rows
    ]


def test_disabled_fit_matches_default_without_constructing_trigger(monkeypatch, tmp_path):
    monkeypatch.setattr(trainer_base, "PerfProfilerTrigger", Mock(side_effect=AssertionError("constructed")))
    default = _run_fit(monkeypatch, tmp_path, static_steps=(1, 2, 5))
    disabled = _run_fit(monkeypatch, tmp_path, enabled=False, static_steps=(1, 2, 5))
    _assert_training_parity(default, disabled)
    assert default[4:] == disabled[4:]
    assert default[0].actor_rollout_wg.mock_calls == disabled[0].actor_rollout_wg.mock_calls
    assert default[0].llm_server_manager.mock_calls == disabled[0].llm_server_manager.mock_calls
    assert disabled[0]._perf_profiler_trigger is None
    assert not list(tmp_path.iterdir())


def test_fit_captures_only_next_step_and_writes_report_with_training_parity(monkeypatch, tmp_path):
    baseline = _run_fit(monkeypatch, tmp_path / "trace files", enabled=False)
    treatment = _run_fit(monkeypatch, tmp_path / "trace files", enabled=True)
    _assert_training_parity(baseline, treatment)
    trainer, _, _, _, rows, events = treatment
    trainer.actor_rollout_wg.start_profile.assert_called_once_with(role="train", profile_step=5)
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=True)
    assert trainer.llm_server_manager.mock_calls == []
    assert events[events.index(("start", 5)) : events.index(("stop", 5)) + 1] == [
        ("start", 5),
        ("update", 5),
        ("stop", 5),
    ]
    assert [row["step"] for row in rows if row["data"]["perf_trigger/triggered"]] == [4]
    assert [row["step"] for row in rows if row["data"]["perf_trigger/captured"]] == [5]
    assert rows[4]["data"]["perf_trigger/capture_step_time_s"] == 4.0
    (report_file,) = (tmp_path / "trace files").iterdir()
    assert report_file.name == "perf_trigger_step_5.json"
    report = json.loads(report_file.read_text())
    assert report == trainer._last_perf_trigger_report.to_dict()
    assert report["capture_step_time_s"] == 4.0
    assert report["trace_artifact_path"] == str(tmp_path / "trace files")
    assert report["trace_artifact_url"] == "https://traces.example/trace%20files"
    assert report["trace_scope"]["roles"] == ["train"]
    assert report["trace_scope"]["ranks_by_role"] == {"train": [0]}
    assert report["baseline_window_s"] == [2.0, 2.0]
    assert report["current_window_s"] == [4.0, 4.0]
    assert report["phase_deltas"] == {"timing_s/gen": 2.0}


def test_fit_completes_when_report_directory_is_a_file(monkeypatch, tmp_path, caplog):
    report_dir = tmp_path / "report"
    report_dir.touch()
    trainer, _, _, rows, events = _fit_trainer(
        monkeypatch,
        tmp_path / "traces",
        enabled=True,
        overrides=(f"trainer.v1.perf_profiler_trigger.report_dir={report_dir}",),
    )
    clear_queue = trainer_base.tq.kv_clear

    def check_capture_state(*, keys, partition_id):
        assert (keys, partition_id) == (["sample"], "train")
        if trainer.global_steps == 5:
            assert trainer._last_perf_trigger_report.capture_step == 5
            assert trainer._triggered_profile_step is None
            assert trainer._active_triggered_profile_step is None
            assert trainer._pending_perf_trigger_report is None
            assert not trainer._active_profile_targets
            assert not trainer._profile_window_active

    clear_queue.side_effect = check_capture_state
    with caplog.at_level("WARNING", logger=trainer_base.__name__):
        trainer.fit(None)

    (warning,) = [record for record in caplog.records if record.msg == "Failed to write step-time profiler report: %s"]
    assert isinstance(warning.args[0], OSError)
    assert trainer._last_perf_trigger_report.capture_step == 5
    assert [step for action, step in events if action == "update"] == list(range(1, 10))
    assert [row["step"] for row in rows] == list(range(1, 10))
    assert [row["step"] for row in rows if row["data"]["perf_trigger/captured"]] == [5]
    capture_metrics = rows[4]["data"]
    assert capture_metrics["perf_trigger/capture_step_time_s"] == 4.0
    assert capture_metrics["perf_trigger/baseline_median_s"] == 2.0
    assert capture_metrics["perf_trigger/current_median_s"] == 4.0
    assert capture_metrics["perf_trigger/slowdown_ratio"] == 2.0
    assert capture_metrics["perf_trigger/slowdown_s"] == 2.0
    assert clear_queue.call_count == 9


def test_triggered_window_closes_before_adjacent_static_window(monkeypatch, tmp_path):
    trainer, _, _, _, _, events = _run_fit(monkeypatch, tmp_path, enabled=True, static_steps=(6, 7))
    assert [event for event in events if event[0] in ("start", "stop")] == [
        ("start", 5),
        ("stop", 5),
        ("start", 6),
        ("stop", 7),
    ]
    assert [call.kwargs["run_command"] for call in trainer.actor_rollout_wg.stop_profile.call_args_list] == [
        False,
        True,
    ]
    trainer.llm_server_manager.start_profile.assert_called_once_with()
    trainer.llm_server_manager.stop_profile.assert_called_once_with()


def test_trigger_does_not_split_static_capture_window(monkeypatch, tmp_path):
    trainer, _, _, _, rows, events = _run_fit(monkeypatch, tmp_path, enabled=True, static_steps=(5, 6))
    assert [event for event in events if event[0] in ("start", "stop")] == [
        ("start", 5),
        ("stop", 6),
        ("start", 9),
        ("stop", 9),
    ]
    assert [row["step"] for row in rows if row["data"]["perf_trigger/triggered"]] == [8]
    assert trainer._last_perf_trigger_report.capture_step == 9


@pytest.mark.parametrize(
    ("tool", "discrete", "live_manager"),
    [
        ("torch", False, True),
        ("torch", True, False),
        ("torch", True, True),
        ("torch_memory", None, True),
        ("npu", False, True),
        ("npu", True, True),
    ],
)
def test_rollout_only_trigger_requires_an_effective_target(monkeypatch, tmp_path, caplog, tool, discrete, live_manager):
    overrides = [
        "trainer.v1.perf_profiler_trigger.roles=[rollout]",
        f"global_profiler.tool={tool}",
        "global_profiler.profile_continuous_steps=false",
        f"actor_rollout_ref.rollout.profiler.tool={tool}",
    ]
    if discrete is not None:
        overrides.append(f"actor_rollout_ref.rollout.profiler.tool_config.{tool}.discrete={str(discrete).lower()}")
    trainer, _, _, rows, _ = _fit_trainer(
        monkeypatch,
        tmp_path,
        enabled=True,
        overrides=overrides,
    )
    manager = trainer.llm_server_manager
    if not live_manager:
        del trainer.llm_server_manager
    with caplog.at_level("DEBUG", logger=trainer_base.__name__):
        trainer.fit(None)

    trainer.actor_rollout_wg.start_profile.assert_not_called()
    captures = [row["step"] for row in rows if row["data"]["perf_trigger/captured"]]
    if discrete and live_manager:
        assert captures == [5]
        assert trainer._perf_profiler_trigger.triggers_emitted == 1
        assert manager.mock_calls == [call.start_profile(), call.stop_profile()]
        assert trainer._last_perf_trigger_report.decision.trace_scope["roles"] == ["rollout"]
        assert not trainer._profile_finish_command_ran
        assert (tmp_path / "perf_trigger_step_5.json").is_file()
    else:
        assert not captures
        assert trainer._perf_profiler_trigger.triggers_emitted == 0
        assert all(row["data"]["perf_trigger/triggers_emitted"] == 0 for row in rows)
        assert "step=4 status=insufficient_evidence reason=no_enabled_profiler_targets" in caplog.text
        assert manager.mock_calls == []
        assert not list(tmp_path.iterdir())


def test_rollout_only_closure_does_not_consume_finish_command(monkeypatch, tmp_path):
    trainer, _, _, _, _ = _fit_trainer(monkeypatch, tmp_path, enabled=True)
    trainer.global_steps = trainer.total_training_steps
    trainer._open_profile_window({"rollout"})

    assert trainer._should_run_profile_finish_command(is_last_step=True) is False
    assert not trainer._profile_finish_command_ran
    trainer._close_profile_window(run_command=False, close_rollout=True)


def test_finish_command_runs_once_on_final_capture(monkeypatch, tmp_path):
    trainer, _, _, _, rows, events = _run_fit(
        monkeypatch,
        tmp_path,
        enabled=True,
        static_steps=(1,),
        overrides=(
            "trainer.v1.perf_profiler_trigger.min_baseline_steps=1",
            "trainer.v1.perf_profiler_trigger.cooldown_steps=0",
            "trainer.v1.perf_profiler_trigger.max_triggers_per_run=2",
        ),
    )
    assert [row["step"] for row in rows if row["data"]["perf_trigger/captured"]] == [5, 8]
    assert [step for action, step in events if action == "stop"] == [1, 5, 8]
    assert trainer.actor_rollout_wg.stop_profile.call_args_list == [
        call(run_command=False),
        call(run_command=False),
        call(run_command=True),
    ]


@pytest.mark.parametrize(("range_end", "discrete"), [("repeat-shutdown:1", False), ("repeat:11", True)])
def test_nsys_static_window_consumes_explicit_capture_capacity(monkeypatch, tmp_path, caplog, range_end, discrete):
    with caplog.at_level("DEBUG", logger=trainer_base.__name__):
        trainer, _, _, _, rows, _ = _run_fit(
            monkeypatch,
            tmp_path,
            enabled=True,
            static_steps=(1,),
            overrides=(
                "global_profiler.tool=nsys",
                f"global_profiler.global_tool_config.nsys.discrete={str(discrete).lower()}",
                f"global_profiler.global_tool_config.nsys.worker_nsight_options.capture-range-end={range_end}",
                "actor_rollout_ref.actor.profiler.tool=nsys",
            ),
        )
    trainer.actor_rollout_wg.start_profile.assert_called_once_with(role="train", profile_step=1)
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=True)
    assert not any(row["data"]["perf_trigger/captured"] for row in rows)
    assert trainer._perf_profiler_trigger.triggers_emitted == 0
    assert "step=5 status=insufficient_evidence reason=nsys_capture_range_exhausted" in caplog.text


@pytest.mark.parametrize("frequency", ["save_freq", "test_freq"])
def test_fit_excludes_maintenance_without_timers(monkeypatch, tmp_path, caplog, frequency):
    trainer, _, _, _, _ = _fit_trainer(monkeypatch, tmp_path, enabled=True, overrides=(f"trainer.{frequency}=2",))
    monkeypatch.setattr(trainer, "_save_checkpoint", Mock())
    monkeypatch.setattr(trainer, "_validate", Mock(return_value={}))
    monkeypatch.setattr(trainer, "on_validate_begin", Mock())
    monkeypatch.setattr(trainer, "on_validate_end", Mock())
    with caplog.at_level("DEBUG", logger=trainer_base.__name__):
        trainer.fit(None)
    assert "step=2 status=insufficient_evidence reason=non_comparable_maintenance_step" in caplog.text
    assert "step=3 status=insufficient_evidence reason=collecting_baseline" in caplog.text
    assert trainer._perf_profiler_trigger.triggers_emitted == 0


def test_fit_resets_trigger_and_cleans_up_failed_capture(monkeypatch, tmp_path):
    trainer, _, _, _, events = _fit_trainer(monkeypatch, tmp_path, enabled=True, fail_at=5)
    trainer._perf_profiler_trigger.observe(100, _timings())
    with pytest.raises(RuntimeError, match="compute failed"):
        trainer.fit(None)

    trainer.actor_rollout_wg.start_profile.assert_called_once_with(role="train", profile_step=5)
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=False)
    assert events[-3:] == [("start", 5), ("update", 5), ("stop", 5)]
    assert trainer._triggered_profile_step is None
    assert trainer._active_triggered_profile_step is None
    assert trainer._pending_perf_trigger_report is None
    assert trainer._last_perf_trigger_report is None
    assert not trainer._active_profile_targets
    assert not trainer._profile_window_active
    assert not list(tmp_path.iterdir())
