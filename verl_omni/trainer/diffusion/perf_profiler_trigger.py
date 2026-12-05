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
"""Detect sustained step-time regressions from bounded diffusion V1 timing windows."""

import json
import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from urllib.parse import quote

from verl_omni.trainer.diffusion.training_watchdog import _nonnegative_int

_IN_STEP_PHASES = (
    "feed",
    "gen",
    "reward",
    "old_log_prob",
    "rollout_corr",
    "ref",
    "wait_prev_teacher",
    "teacher",
    "adv",
    "prepare_actor_batch",
    "update_actor",
)
_POST_STEP_PHASES = ("save_checkpoint", "update_weights", "testing")
_POST_STEP_METRICS = tuple(f"timing_s/{phase}" for phase in _POST_STEP_PHASES)
_MAINTENANCE_METRICS = ("timing_s/save_checkpoint", "timing_s/testing")
_ROLES = ("train", "ref", "teacher", "rollout")
_WORKLOAD_COUNTS = (
    "num_images",
    "train_batch_size",
    "rollout_n",
    "height",
    "width",
    "num_frames",
    "num_inference_steps",
)
_TRAINER_TYPES = ("policy_gradient", "direct_preference")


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
    trace_artifact_url: str | None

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
    if isinstance(trainer_type, str) and trainer_type in _TRAINER_TYPES:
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
        roles: list[str] | tuple[str, ...] | None = None,
        ranks: list[int] | None = None,
        report_dir: str | None = None,
        trace_url_base: str | None = None,
    ) -> None:
        self.warmup_steps = _nonnegative_int("warmup_steps", warmup_steps)
        self.baseline_window_size = _nonnegative_int("baseline_window_size", baseline_window_size, positive=True)
        self.min_baseline_steps = _nonnegative_int("min_baseline_steps", min_baseline_steps, positive=True)
        self.sustained_steps = _nonnegative_int("sustained_steps", sustained_steps, positive=True)
        self.cooldown_steps = _nonnegative_int("cooldown_steps", cooldown_steps)
        self.max_triggers_per_run = _nonnegative_int("max_triggers_per_run", max_triggers_per_run, positive=True)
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
        if roles is not None and (
            not isinstance(roles, list | tuple)
            or any(not isinstance(role, str) or role not in _ROLES for role in roles)
        ):
            raise ValueError(f"roles must be a list or tuple containing only {', '.join(_ROLES)}")
        if ranks is not None and not isinstance(ranks, list):
            raise ValueError("ranks must be a list of nonnegative integers")
        for name, value in (("report_dir", report_dir), ("trace_url_base", trace_url_base)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string or null")
        self.step_metric = step_metric
        self.require_in_scope_phase = require_in_scope_phase
        self.roles = None if roles is None else tuple(dict.fromkeys(roles))
        self.ranks = None if ranks is None else tuple(dict.fromkeys(_nonnegative_int("ranks", rank) for rank in ranks))
        self.report_dir = report_dir
        self.trace_url_base = trace_url_base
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
        refill_rounds = _finite_scalar(metrics.get("training/rollout_failure/refill_rounds"))
        if refill_rounds is not None and refill_rounds > 0:
            self.current_window.clear()
            return PerfTriggerDecision(step, "insufficient_evidence", "rollout_failure_refill_step")
        if maintenance or any(key in metrics and metrics[key] is not None for key in _MAINTENANCE_METRICS):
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
        artifact_url = None
        if self.trace_url_base is not None and trace_artifact_path is not None:
            artifact_url = f"{self.trace_url_base.rstrip('/')}/{quote(Path(trace_artifact_path).name)}"
        return PerfTriggerReport(
            decision,
            self.step_metric,
            decision.target_step,
            _step_seconds(metrics.get(self.step_metric)),
            trace_artifact_path,
            artifact_url,
        )

    def write_report(self, report: PerfTriggerReport, save_path: str | None) -> Path | None:
        """Write compact JSON under report_dir or the global profiler save path."""
        directory = self.report_dir if self.report_dir is not None else save_path
        if not directory:
            return None
        path = Path(directory) / f"perf_trigger_step_{report.capture_step}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report.to_dict(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
        return path
