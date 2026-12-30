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
"""Detect sustained step-time regressions and manage one-step captures for Diffusion V1 and Omni V1."""

import json
import logging
import math
import os
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import ray
from omegaconf import DictConfig, OmegaConf

from verl_omni.trainer.utils.nsight import (
    ControllerNsightProfiler,
    GpuMetricsProfiler,
    get_gpu_metrics_options,
    is_controller_capture_enabled,
)
from verl_omni.trainer.utils.training_watchdog import nonnegative_int

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_IN_STEP_PHASES = (
    "feed",
    "gen",
    "reward",
    "self_teacher",
    "old_log_prob",
    "rollout_corr",
    "ref",
    "wait_prev_teacher",
    "teacher",
    "values",
    "adv",
    "update_critic",
    "prepare_actor_batch",
    "update_actor",
)
_POST_STEP_PHASES = ("save_checkpoint", "update_weights", "testing")
_POST_STEP_METRICS = tuple(f"timing_s/{phase}" for phase in _POST_STEP_PHASES)
_ROLLOUT_REFILL_METRICS = (
    "training/rollout_failure/refill_rounds",
    "training/rollout_failure/evicted_samples",
)
_WORKLOAD_COUNTS = (
    "num_images",
    "train_batch_size",
    "rollout_n",
    "height",
    "width",
    "num_frames",
    "num_inference_steps",
    "max_prompt_length",
    "max_response_length",
    "parameter_sync_step",
)


@dataclass(frozen=True)
class PerfTriggerDecision:
    """Evidence and scheduling outcome for a completed step."""

    step: int
    status: str
    reason: str
    should_profile: bool = False
    target_step: int | None = None
    baseline_median_s: float | None = None
    current_median_s: float | None = None
    slowdown_ratio: float | None = None
    slowdown_s: float | None = None
    baseline_window_s: tuple[float, ...] = ()
    current_window_s: tuple[float, ...] = ()
    workload_fingerprint: dict[str, int | str] = field(default_factory=dict)
    phase_deltas: dict[str, float] = field(default_factory=dict)
    trace_scope: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PerfTriggerReport:
    """Regression evidence paired with the completed one-step capture."""

    decision: PerfTriggerDecision
    step_metric: str
    capture_step: int
    capture_step_time_s: float | None
    trace_artifact_path: str | None

    def to_dict(self) -> dict[str, object]:
        """Return a flat, JSON-serializable report."""
        report = asdict(self)
        decision = report.pop("decision")
        return {
            **decision,
            **report,
            "baseline_window_s": list(decision["baseline_window_s"]),
            "current_window_s": list(decision["current_window_s"]),
        }


def _finite_scalar(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _step_seconds(value: object) -> float | None:
    seconds = _finite_scalar(value)
    return seconds if seconds is not None and seconds > 0 else None


def _median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    hi = ordered[middle]
    if len(ordered) % 2:
        return hi
    lo = ordered[middle - 1]
    return lo + (hi - lo) / 2.0


def _workload_fingerprint(workload: Mapping[str, object]) -> dict[str, int | str]:
    fingerprint: dict[str, int | str] = {}
    for key in _WORKLOAD_COUNTS:
        value = workload.get(key)
        if not isinstance(value, bool) and isinstance(value, Integral):
            count = int(value)
            if 0 < count < 2**63:
                fingerprint[key] = count
    trainer_type = workload.get("trainer_type")
    if isinstance(trainer_type, str) and trainer_type in ("policy_gradient", "direct_preference"):
        fingerprint["trainer_type"] = trainer_type
    return fingerprint


class PerfProfilerTrigger:
    """Compare unprofiled steps from the same workload and request one capture at a time."""

    def __init__(
        self,
        *,
        warmup_steps: int = 5,
        baseline_window_size: int = 10,
        min_baseline_steps: int = 5,
        sustained_steps: int = 3,
        min_slowdown_ratio: float = 1.25,
        min_slowdown_s: float = 0.5,
        cooldown_steps: int = 20,
        max_triggers_per_run: int = 3,
        step_metric: str = "timing_s/step",
        require_in_scope_phase: bool = True,
    ) -> None:
        self.warmup_steps = nonnegative_int("warmup_steps", warmup_steps)
        self.baseline_window_size = nonnegative_int("baseline_window_size", baseline_window_size, positive=True)
        self.min_baseline_steps = nonnegative_int("min_baseline_steps", min_baseline_steps, positive=True)
        self.sustained_steps = nonnegative_int("sustained_steps", sustained_steps, positive=True)
        self.cooldown_steps = nonnegative_int("cooldown_steps", cooldown_steps)
        self.max_triggers_per_run = nonnegative_int("max_triggers_per_run", max_triggers_per_run, positive=True)
        if self.min_baseline_steps > self.baseline_window_size:
            raise ValueError("min_baseline_steps must not exceed baseline_window_size")
        if self.sustained_steps < 2:
            raise ValueError("sustained_steps must be at least two")
        ratio = _finite_scalar(min_slowdown_ratio)
        if ratio is None or ratio <= 1:
            raise ValueError("min_slowdown_ratio must be a finite real number greater than one")
        self.min_slowdown_ratio = ratio
        seconds = _finite_scalar(min_slowdown_s)
        if seconds is None or seconds < 0:
            raise ValueError("min_slowdown_s must be a finite nonnegative real number")
        self.min_slowdown_s = seconds
        if not isinstance(step_metric, str) or not step_metric.strip():
            raise ValueError("step_metric must be a nonempty string")
        if not isinstance(require_in_scope_phase, bool):
            raise ValueError("require_in_scope_phase must be a boolean")
        self.step_metric = step_metric
        self.require_in_scope_phase = require_in_scope_phase
        self.reset()

    def reset(self) -> None:
        """Reset all observation, warmup, and capture state for a new fit."""
        self.baseline_window: deque[tuple[float, dict[str, float]]] = deque(maxlen=self.baseline_window_size)
        self.current_window: deque[tuple[float, dict[str, float]]] = deque(maxlen=self.sustained_steps)
        self.triggers_emitted = 0
        self._last_step: int | None = None
        self._last_trigger_step: int | None = None
        self._pending_capture_step: int | None = None
        self._fingerprint: dict[str, int | str] | None = None
        self._observations = 0

    def earliest_next_capture_step(self, current_step: int, *, current_step_profiled: bool = True) -> int | None:
        """Return the earliest future capture assuming comparable steps from here on."""
        if self.triggers_emitted >= self.max_triggers_per_run:
            return None
        observations = self._observations + (self._last_step != current_step)
        warmup_remaining = max(0, self.warmup_steps - observations)
        baseline_remaining = max(0, self.min_baseline_steps - len(self.baseline_window))
        slow_samples = 0 if current_step_profiled else len(self.current_window)
        sustained_remaining = self.sustained_steps - slow_samples
        decision_step = current_step + max(1, warmup_remaining + baseline_remaining + sustained_remaining)
        if self._last_trigger_step is not None:
            decision_step = max(decision_step, self._last_trigger_step + self.cooldown_steps)
        return decision_step + 1

    def observe(
        self,
        step: int,
        metrics: Mapping[str, object],
        workload: Mapping[str, object] | None = None,
        *,
        profiled: bool = False,
        maintenance: bool = False,
        capture_blocked_reason: str | None = None,
    ) -> PerfTriggerDecision:
        """Observe one completed step and return its comparison or capture decision."""
        if isinstance(step, bool) or not isinstance(step, Integral):
            raise ValueError("step must be an integer")
        step = int(step)
        if self._last_step is not None and step <= self._last_step:
            return PerfTriggerDecision(step, "insufficient_evidence", "non_increasing_step")
        if self._last_step is not None and step > self._last_step + 1:
            self.current_window.clear()
        self._last_step = step
        self._observations += 1

        pending = self._pending_capture_step
        if pending is not None and step >= pending:
            self._pending_capture_step = None
        if any(
            (value := _finite_scalar(metrics.get(key))) is not None and value > 0 for key in _ROLLOUT_REFILL_METRICS
        ):
            self.current_window.clear()
            return PerfTriggerDecision(step, "insufficient_evidence", "rollout_failure_refill_step")
        maintenance_metrics = ("timing_s/save_checkpoint", "timing_s/testing")
        if maintenance or any(key in metrics and metrics[key] is not None for key in maintenance_metrics):
            self.current_window.clear()
            return PerfTriggerDecision(step, "insufficient_evidence", "non_comparable_maintenance_step")
        if profiled or step == pending:
            self.current_window.clear()
            return PerfTriggerDecision(step, "insufficient_evidence", "profiled_step")
        seconds = _step_seconds(metrics.get(self.step_metric))
        if seconds is None:
            self.current_window.clear()
            return PerfTriggerDecision(step, "insufficient_evidence", "missing_or_invalid_step_metric")

        fingerprint = _workload_fingerprint(workload if workload is not None else {})
        previous_fingerprint = self._fingerprint
        self._fingerprint = fingerprint
        if previous_fingerprint is not None and fingerprint != previous_fingerprint:
            self.baseline_window.clear()
            self.current_window.clear()
            return PerfTriggerDecision(
                step, "insufficient_evidence", "workload_fingerprint_changed", workload_fingerprint=fingerprint
            )
        if self._observations <= self.warmup_steps:
            return PerfTriggerDecision(step, "insufficient_evidence", "warmup")

        phase_times = {
            key: value
            for key, metric in metrics.items()
            if key.startswith("timing_s/")
            and key != "timing_s/step"
            and (value := _finite_scalar(metric)) is not None
            and value >= 0
        }
        sample = seconds, phase_times
        if len(self.baseline_window) < self.min_baseline_steps:
            self.baseline_window.append(sample)
            return PerfTriggerDecision(step, "insufficient_evidence", "collecting_baseline")
        baseline_s = _median(seconds for seconds, _ in self.baseline_window)
        if seconds / baseline_s < self.min_slowdown_ratio or seconds - baseline_s < self.min_slowdown_s:
            self.baseline_window.append(sample)
            self.current_window.clear()
            return PerfTriggerDecision(step, "normal", "within_baseline_thresholds")

        self.current_window.append(sample)
        if len(self.current_window) < self.sustained_steps:
            return PerfTriggerDecision(step, "insufficient_evidence", "collecting_sustained_regression")
        return self._decide(step, baseline_s, fingerprint, capture_blocked_reason)

    def _decide(
        self, step: int, baseline_s: float, fingerprint: dict[str, int | str], capture_blocked_reason: str | None
    ) -> PerfTriggerDecision:
        baseline_window_s = tuple(seconds for seconds, _ in self.baseline_window)
        current_window_s = tuple(seconds for seconds, _ in self.current_window)
        current_s = _median(current_window_s)
        slowdown_ratio = current_s / baseline_s
        slowdown_s = current_s - baseline_s
        if not (math.isfinite(slowdown_ratio) and math.isfinite(slowdown_s)):
            return PerfTriggerDecision(step, "insufficient_evidence", "non_finite_regression_ratio")
        deltas = self._phase_deltas()
        in_step = sum(deltas.get(f"timing_s/{phase}", 0.0) for phase in _IN_STEP_PHASES)
        post_step = sum(deltas.get(metric, 0.0) for metric in _POST_STEP_METRICS)
        reason: str | None
        if self.require_in_scope_phase and (self.step_metric in _POST_STEP_METRICS or post_step > in_step):
            reason = "regression_outside_profiled_step_scope"
        elif self._pending_capture_step is not None:
            reason = "capture_pending"
        elif self.triggers_emitted >= self.max_triggers_per_run:
            reason = "max_triggers_per_run"
        elif self._last_trigger_step is not None and step - self._last_trigger_step < self.cooldown_steps:
            reason = "cooldown"
        else:
            reason = capture_blocked_reason
        should_profile = reason is None
        if should_profile:
            self._last_trigger_step = step
            self._pending_capture_step = step + 1
            self.triggers_emitted += 1
        return PerfTriggerDecision(
            step=step,
            status="triggered" if should_profile else "insufficient_evidence",
            reason="sustained_step_time_regression" if reason is None else reason,
            should_profile=should_profile,
            target_step=self._pending_capture_step if should_profile else None,
            baseline_median_s=baseline_s,
            current_median_s=current_s,
            slowdown_ratio=slowdown_ratio,
            slowdown_s=slowdown_s,
            baseline_window_s=baseline_window_s,
            current_window_s=current_window_s,
            workload_fingerprint=dict(fingerprint),
            phase_deltas=dict(sorted(deltas.items(), key=lambda item: (-item[1], item[0]))[:5]),
            trace_scope={
                "boundary": "step()",
                "in_step_phases": list(_IN_STEP_PHASES),
                "post_step_phases": list(_POST_STEP_PHASES),
            },
        )

    def _phase_deltas(self) -> dict[str, float]:
        baseline: dict[str, list[float]] = {}
        current: dict[str, list[float]] = {}
        for window, phases in ((self.baseline_window, baseline), (self.current_window, current)):
            for _, phase_times in window:
                for phase, seconds in phase_times.items():
                    phases.setdefault(phase, []).append(seconds)
        return {
            phase: delta
            for phase in baseline.keys() & current.keys()
            if (delta := _median(current[phase]) - _median(baseline[phase])) > 0
        }

    def build_report(
        self,
        decision: PerfTriggerDecision,
        metrics: Mapping[str, object],
        trace_artifact_path: str | None,
    ) -> PerfTriggerReport:
        """Attach capture-step timing and the backend artifact directory to a trigger."""
        if decision.target_step is None or decision.target_step != self._last_step:
            raise ValueError("a report requires a completed trigger capture step")
        return PerfTriggerReport(
            decision,
            self.step_metric,
            decision.target_step,
            _step_seconds(metrics.get(self.step_metric)),
            trace_artifact_path,
        )

    @staticmethod
    def write_report(report: PerfTriggerReport, save_path: str | None) -> Path | None:
        """Write compact JSON when the global profiler has a save path."""
        if not save_path:
            return None
        path = Path(save_path) / f"perf_trigger_step_{report.capture_step}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
        return path


def _ray_nsight_log_dir() -> str:
    try:
        from verl.utils.profiler.nvtx_profile import RAY_NSIGHT_LOG_DIR
    except ModuleNotFoundError as exc:
        if exc.name != "nvtx":
            raise
        return "/tmp/ray/session_latest/logs/nsight"
    return RAY_NSIGHT_LOG_DIR


def select_target_configs(role_profilers: Mapping[str, DictConfig | None], *, tool: str) -> dict[str, DictConfig]:
    """Select enabled worker profilers and rollout backends that support discrete capture."""
    targets = {}
    for role, profiler in role_profilers.items():
        if profiler is None or not profiler.get("enable") or profiler.get("tool") != tool:
            continue
        if role == "rollout" and (
            tool not in ("torch", "npu") or OmegaConf.select(profiler, f"tool_config.{tool}.discrete") is not True
        ):
            continue
        targets[role] = profiler
    return targets


def _parse_trigger_config(config: DictConfig | Mapping[str, Any]) -> tuple[bool, dict[str, Any]]:
    if not isinstance(config, DictConfig):
        config = OmegaConf.create(dict(config))
    trigger_config = OmegaConf.select(config, "global_profiler.perf_profiler_trigger")
    if trigger_config is None:
        return False, {}
    if isinstance(trigger_config, bool):
        enabled, options = trigger_config, {}
    elif isinstance(trigger_config, DictConfig):
        options = dict(trigger_config)
        enabled = options.pop("enabled", False)
    else:
        raise ValueError("global_profiler.perf_profiler_trigger must be a boolean or a mapping")
    if not isinstance(enabled, bool):
        raise ValueError("global_profiler.perf_profiler_trigger.enabled must be a boolean")
    return enabled, options


def is_perf_profiler_trigger_enabled(config: DictConfig | Mapping[str, Any]) -> bool:
    """Check the trigger flag before dispatching to a trainer."""
    return _parse_trigger_config(config)[0]


def build_perf_profiler_controller(
    config: DictConfig | Mapping[str, Any],
    *,
    trainer_mode: str,
    role_profilers: Mapping[str, DictConfig | None],
) -> "PerfProfilerTriggerController | None":
    """Validate the optional trigger and bind it to the existing role profilers."""
    if not isinstance(config, DictConfig):
        config = OmegaConf.create(dict(config))
    enabled, options = _parse_trigger_config(config)
    if not enabled:
        return None
    if trainer_mode != "sync":
        raise ValueError("global_profiler.perf_profiler_trigger requires trainer.v1.trainer_mode=sync")

    profiler = config.global_profiler
    tool = profiler.get("tool")
    if tool not in ("torch", "torch_memory", "npu", "nsys"):
        raise ValueError("perf_profiler_trigger supports global_profiler.tool=torch, torch_memory, npu, or nsys")
    if tool == "nsys" and not profiler.get("steps"):
        raise ValueError("perf_profiler_trigger with nsys requires nonempty global_profiler.steps")
    if is_controller_capture_enabled(config):
        raise ValueError("perf_profiler_trigger does not yet support step-scoped Nsight controller capture")
    if get_gpu_metrics_options(profiler) is not None:
        raise ValueError("perf_profiler_trigger does not yet support GPU metrics capture")
    trigger = PerfProfilerTrigger(**options)
    targets = select_target_configs(role_profilers, tool=tool)
    if not targets:
        raise ValueError(
            "perf_profiler_trigger has no capturable target. Enable a worker profiler matching global_profiler.tool "
            "or a matching rollout profiler with torch or npu and discrete=true."
        )
    return PerfProfilerTriggerController(trigger, profiler, targets)


def _nsight_capture_limit(range_end: str | None) -> int | None:
    if range_end is None:
        return None
    if range_end in ("stop", "stop-shutdown"):
        return 1
    mode, _, options = range_end.partition(":")
    count, _, _ = options.partition(":")
    return int(count) if mode in ("repeat", "repeat-shutdown") and count.isdecimal() else None


def _remaining_static_windows(
    step: int,
    *,
    static_steps: Collection[int],
    step_limit: int,
    profile_continuous_steps: bool,
    continuing_static_window: bool,
) -> int:
    future_steps = {static_step for static_step in static_steps if step < static_step <= step_limit}
    if not profile_continuous_steps:
        return len(future_steps)
    first_possible_start = step + 2 if continuing_static_window else step + 1
    return sum(
        static_step >= first_possible_start and static_step - 1 not in future_steps for static_step in future_steps
    )


class PerfProfilerTriggerController:
    """Schedule single-step captures and pair completed windows with regression evidence."""

    def __init__(
        self,
        trigger: PerfProfilerTrigger,
        profiler: DictConfig,
        target_configs: Mapping[str, DictConfig],
    ) -> None:
        self.trigger = trigger
        self._profiler = profiler
        self._tool = profiler.tool
        self._target_configs = target_configs
        self._nsys_ranges_per_window = 6 if OmegaConf.select(profiler, "global_tool_config.nsys.discrete") else 1
        self._nsys_capture_limit = (
            _nsight_capture_limit(
                OmegaConf.select(profiler, "global_tool_config.nsys.worker_nsight_options.capture-range-end")
            )
            if self._tool == "nsys"
            else None
        )
        self._nsys_capture_ranges_used = 0
        self.reset()

    def reset(self) -> None:
        """Start a fit with fresh timing evidence and an unused finish hook."""
        self.trigger.reset()
        self._profile_finish_command_ran = False
        self._triggered_profile_step: int | None = None
        self._active_triggered_profile_step: int | None = None
        self._pending_report: PerfTriggerDecision | None = None
        self.last_report: PerfTriggerReport | None = None

    def configure_nsight_options(self, wg_kwargs: dict[str, Any]) -> None:
        """Reserve Nsight ranges for static and dynamic windows at worker launch."""
        options = wg_kwargs["worker_nsight_options"]
        if options.get("capture-range-end") is None:
            windows = len(wg_kwargs["profile_steps"]) + self.trigger.max_triggers_per_run
            options["capture-range-end"] = f"repeat-shutdown:{6 * windows}"
        self._nsys_capture_limit = _nsight_capture_limit(options["capture-range-end"])
        self._nsys_capture_ranges_used = 0

    def effective_target_configs(
        self, worker_roles: Collection[str], *, has_rollout_managers: bool
    ) -> dict[str, DictConfig]:
        """Resolve configured targets against workers and servers in the current fit."""
        return {
            role: profiler
            for role, profiler in self._target_configs.items()
            if (has_rollout_managers if role == "rollout" else role in worker_roles)
        }

    def _has_nsys_capture_capacity(
        self,
        step: int,
        *,
        static_steps: Collection[int],
        step_limit: int,
        profile_continuous_steps: bool,
        continuing_static_window: bool = False,
    ) -> bool:
        if self._nsys_capture_limit is None:
            return True
        remaining_static_windows = _remaining_static_windows(
            step,
            static_steps=static_steps,
            step_limit=step_limit,
            profile_continuous_steps=profile_continuous_steps,
            continuing_static_window=continuing_static_window,
        )
        ranges_needed = (remaining_static_windows + 1) * self._nsys_ranges_per_window
        return self._nsys_capture_ranges_used + ranges_needed <= self._nsys_capture_limit

    def on_window_opened(self, has_active_worker_targets: bool) -> None:
        """Account for worker ranges used by either kind of profiling window."""
        if has_active_worker_targets and self._tool == "nsys":
            self._nsys_capture_ranges_used += self._nsys_ranges_per_window

    def open_step_window(
        self,
        step: int,
        *,
        open_window: Callable[[set[str]], None],
        has_active_targets: Callable[[], bool],
        worker_roles: Collection[str],
        has_rollout_managers: bool,
    ) -> bool:
        """Handle a scheduled dynamic window and tell the trainer to skip static opening."""
        if not self.is_triggered_step(step):
            return False
        targets = self.effective_target_configs(worker_roles, has_rollout_managers=has_rollout_managers)
        open_window(set(targets))
        if has_active_targets():
            self._active_triggered_profile_step = step
        else:
            self.on_cleanup()
        return True

    def is_triggered_step(self, step: int) -> bool:
        """Identify a step reserved for dynamic capture."""
        return step == self._triggered_profile_step

    def should_run_finish_command(
        self,
        step: int,
        *,
        is_last_step: bool,
        step_limit: int,
        static_steps: Collection[int],
        has_active_worker_targets: bool,
        worker_roles: Collection[str],
        has_rollout_managers: bool,
    ) -> bool:
        """Consume the worker finish hook at most once, after the last feasible capture."""
        if not has_active_worker_targets or self._profile_finish_command_ran:
            return False
        if any(step < static_step <= step_limit for static_step in static_steps):
            return False
        next_trigger_step = self.trigger.earliest_next_capture_step(step)
        can_trigger_later = (
            not is_last_step
            and next_trigger_step is not None
            and next_trigger_step <= step_limit
            and self._has_nsys_capture_capacity(
                step,
                static_steps=static_steps,
                step_limit=step_limit,
                profile_continuous_steps=bool(self._profiler.get("profile_continuous_steps", False)),
            )
            and bool(self.effective_target_configs(worker_roles, has_rollout_managers=has_rollout_managers))
        )
        self._profile_finish_command_ran = not can_trigger_later
        return self._profile_finish_command_ran

    def on_step_end(
        self,
        step: int,
        *,
        this_step_profile: bool,
        next_step_profile: bool,
        is_last_step: bool,
        step_limit: int,
        static_steps: Collection[int],
        profile_continuous_steps: bool,
        has_active_worker_targets: bool,
        worker_roles: Collection[str],
        has_rollout_managers: bool,
        close_window: Callable[..., None],
    ) -> bool:
        """Close the due window and indicate whether the step belonged to a static range."""
        triggered = this_step_profile and self._active_triggered_profile_step == step
        if triggered:
            self._triggered_profile_step = None
        if this_step_profile and (triggered or not profile_continuous_steps or not next_step_profile or is_last_step):
            run_command = self.should_run_finish_command(
                step,
                is_last_step=is_last_step,
                step_limit=step_limit,
                static_steps=static_steps,
                has_active_worker_targets=has_active_worker_targets,
                worker_roles=worker_roles,
                has_rollout_managers=has_rollout_managers,
            )
            close_window(run_command=run_command, close_rollout=triggered)
        return this_step_profile and not triggered

    def on_step_metrics(
        self,
        step: int,
        metrics: dict[str, Any],
        *,
        workload: Mapping[str, object],
        prev_step_profile: bool,
        next_step_profile: bool,
        step_limit: int,
        maintenance: bool,
        worker_roles: Collection[str],
        has_rollout_managers: bool,
    ) -> bool:
        """Observe timings, publish completed evidence, and indicate whether to capture next."""
        capture_completed = self._active_triggered_profile_step == step
        targets = self.effective_target_configs(worker_roles, has_rollout_managers=has_rollout_managers)
        blocked_reason = None
        if step >= step_limit:
            blocked_reason = "no_remaining_training_step"
        elif next_step_profile:
            blocked_reason = "next_step_statically_profiled"
        elif not targets:
            blocked_reason = "no_enabled_profiler_targets"
        elif not self._has_nsys_capture_capacity(
            step,
            static_steps=self._profiler.get("steps") or [],
            step_limit=step_limit,
            profile_continuous_steps=bool(self._profiler.get("profile_continuous_steps", False)),
            continuing_static_window=prev_step_profile,
        ):
            blocked_reason = "nsys_capture_range_exhausted"
        decision = self.trigger.observe(
            step,
            metrics,
            workload,
            profiled=prev_step_profile or capture_completed,
            maintenance=maintenance,
            capture_blocked_reason=blocked_reason,
        )
        metrics["perf_trigger/triggered"] = float(decision.should_profile)
        metrics["perf_trigger/captured"] = float(capture_completed)
        metrics["perf_trigger/insufficient_evidence"] = float(decision.status == "insufficient_evidence")
        metrics["perf_trigger/triggers_emitted"] = float(self.trigger.triggers_emitted)
        logger.debug("Step-time profiler step=%d status=%s reason=%s", step, decision.status, decision.reason)
        if capture_completed:
            self._report_capture(metrics, targets)
        elif decision.should_profile:
            self._pending_report = decision
            self._triggered_profile_step = decision.target_step
        return decision.should_profile

    def _report_capture(self, metrics: dict[str, Any], targets: Mapping[str, DictConfig]) -> None:
        pending = self._pending_report
        assert pending is not None
        artifact_paths = {role: self._artifact_path(config) for role, config in targets.items()}
        scope = {
            **pending.trace_scope,
            "tool": self._tool,
            "roles": list(targets),
            "ranks_by_role": {
                role: "all" if config.get("all_ranks") else list(config.get("ranks") or [0])
                for role, config in targets.items()
            },
            "artifact_paths": artifact_paths,
        }
        pending = replace(pending, trace_scope=scope)
        artifact_path = next((path for path in artifact_paths.values() if path), None)
        report = self.trigger.build_report(pending, metrics, artifact_path)
        self.last_report = report
        self.on_cleanup()
        if report.capture_step_time_s is not None:
            metrics["perf_trigger/capture_step_time_s"] = report.capture_step_time_s
        metrics["perf_trigger/baseline_median_s"] = pending.baseline_median_s
        metrics["perf_trigger/current_median_s"] = pending.current_median_s
        metrics["perf_trigger/slowdown_ratio"] = pending.slowdown_ratio
        metrics["perf_trigger/slowdown_s"] = pending.slowdown_s
        path = None
        try:
            path = self.trigger.write_report(report, self._profiler.get("save_path"))
        except OSError as exc:
            logger.warning("Failed to write step-time profiler report: %s", exc)
        logger.info("Step-time profiler capture report_path=%s report=%s", path, report.to_dict())

    def _artifact_path(self, config: DictConfig) -> str | None:
        save_path = config.get("save_path")
        if self._tool == "nsys" and not (config.get("relocate_results") and save_path):
            return _ray_nsight_log_dir()
        return save_path

    def on_train_end(self, *, has_pending_worker_targets: bool, flush_finish_command: Callable[[], None]) -> bool:
        """Run a deferred worker finish command once after successful training."""
        if not has_pending_worker_targets or self._profile_finish_command_ran:
            return False
        self._profile_finish_command_ran = True
        flush_finish_command()
        return True

    def on_cleanup(self) -> None:
        """Discard a scheduled or unfinished capture without publishing evidence."""
        self._triggered_profile_step = None
        self._active_triggered_profile_step = None
        self._pending_report = None


class ProfileWindowMixin:
    """Track V1 worker and rollout targets from partial startup through window cleanup."""

    _controller_profiler: ControllerNsightProfiler
    _gpu_metrics_profiler: GpuMetricsProfiler | None = None

    def _init_profile_state(self) -> None:
        """Initialize state for worker and rollout profiling targets."""
        self._controller_profiler = ControllerNsightProfiler(self.config)
        self._profile_window_active = False
        self._step_aborted = False
        self._active_profile_targets: list[Any] = []
        self._active_rollout_profile_targets: list[Any] = []
        self._pending_finish_targets: list[Any] = []

    def _has_active_profile_targets(self) -> bool:
        return bool(self._active_profile_targets or self._active_rollout_profile_targets)

    def _start_profile_target(self, target: Any, **kwargs: Any) -> None:
        """Track a target before starting so a partial start can be cleaned up."""
        self._active_profile_targets.append(target)
        target.start_profile(**kwargs)

    @staticmethod
    def _stop_profile_targets(*groups: tuple[list[Any], Callable[[Any], None]]) -> None:
        """Drain each group in reverse startup order and propagate the first stop failure."""
        first_error = None
        for targets, stop in groups:
            while targets:
                target = targets.pop()
                try:
                    stop(target)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    else:
                        logger.exception("Additional failure stopping profiler on %s", type(target).__name__)
        if first_error is not None:
            raise first_error

    @staticmethod
    def _stop_rollout_manager(manager: Any) -> None:
        ray.get(manager.stop_profile.remote())

    def _start_rollout_profiling(self) -> None:
        """Start and track the rollout replicas selected by the trainer mode."""
        for manager in self._rollout_server_managers():
            self._active_rollout_profile_targets.append(manager)
            ray.get(manager.start_profile.remote())

    def _stop_rollout_profiling(self) -> None:
        """Close the rollout phase unless it belongs to a continuous window."""
        if not self.config.global_profiler.profile_continuous_steps:
            self._stop_profile_targets((self._active_rollout_profile_targets, self._stop_rollout_manager))

    def _open_profile_window(self, roles: set[str] | None = None) -> None:
        """Open one worker profiling window."""
        if not hasattr(self, "_active_profile_targets"):
            self._init_profile_state()
        if self._profile_window_active:
            raise RuntimeError("Profiling window is already active")

        try:
            self._controller_profiler.start()
            for *_, worker_group, kwargs in self._profile_worker_groups(roles):
                self._start_profile_target(worker_group, **kwargs)

            if roles is None or "rollout" in roles:
                self._start_rollout_profiling()

            if self._gpu_metrics_profiler is not None:
                self._start_profile_target(self._gpu_metrics_profiler)

            self._profile_window_active = roles is None or self._has_active_profile_targets()
            if self._perf_profiler_controller is not None:
                self._perf_profiler_controller.on_window_opened(bool(self._active_profile_targets))
        except BaseException:
            self._cleanup_active_profiling()
            raise

    def _close_profile_window(
        self, *, run_command: bool, close_rollout: bool = False, record_pending_finish: bool = True
    ) -> None:
        """Close all targets opened for the current profiling window."""
        worker_targets = list(self._active_profile_targets)
        groups: list[tuple[list[Any], Callable[[Any], None]]] = [
            (self._active_profile_targets, lambda worker: worker.stop_profile(run_command=run_command))
        ]
        if close_rollout or self.config.global_profiler.profile_continuous_steps:
            groups.append((self._active_rollout_profile_targets, self._stop_rollout_manager))
        groups.append(([self._controller_profiler], lambda controller: controller.stop()))
        try:
            self._stop_profile_targets(*groups)
            if (
                not run_command
                and record_pending_finish
                and self._perf_profiler_controller is not None
                and worker_targets
            ):
                if not hasattr(self, "_pending_finish_targets"):
                    self._pending_finish_targets = []
                seen = {id(target) for target in self._pending_finish_targets}
                for target in worker_targets:
                    if id(target) not in seen:
                        self._pending_finish_targets.append(target)
                        seen.add(id(target))
        finally:
            self._profile_window_active = False
            if run_command:
                self._pending_finish_targets = []

    def _on_profiling_train_end(self) -> None:
        controller = self._perf_profiler_controller
        if controller is None or self._profile_window_active or self._has_active_profile_targets():
            return
        pending = getattr(self, "_pending_finish_targets", [])
        controller.on_train_end(
            has_pending_worker_targets=bool(pending),
            flush_finish_command=lambda: self._stop_profile_targets(
                (pending, lambda worker: worker.stop_profile(run_command=True))
            ),
        )

    def _cleanup_active_profiling(self) -> None:
        """Best-effort cleanup of profiling targets still active when training exits."""
        try:
            self._close_profile_window(run_command=False, close_rollout=True, record_pending_finish=False)
        except BaseException:
            logger.exception("Failed to stop profiling during cleanup")
        finally:
            self._pending_finish_targets = []
            if self._perf_profiler_controller is not None:
                self._perf_profiler_controller.on_cleanup()

    def _on_profiling_step_start(self) -> None:
        """Open a profiling window if this step starts a configured range."""
        if not self.curr_step_profile:
            return
        controller = self._perf_profiler_controller
        if controller is not None and controller.open_step_window(
            self.global_steps,
            open_window=self._open_profile_window,
            has_active_targets=self._has_active_profile_targets,
            worker_roles=self._profile_worker_roles(),
            has_rollout_managers=bool(self._rollout_server_managers()),
        ):
            self.curr_step_profile = self._has_active_profile_targets()
            return
        if not self.config.global_profiler.profile_continuous_steps or not self.prev_step_profile:
            self._open_profile_window()
