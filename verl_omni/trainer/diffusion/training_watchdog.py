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
"""Bounded, reporting-only checks for reduced diffusion training metrics.

One trainer owns one instance and resets it for each fit. Only accepted,
increasing steps advance observation time; no state is persisted in checkpoints.
"""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType


@dataclass(frozen=True)
class WatchdogAlert:
    """A single warning episode with a snapshot of its triggering evidence."""

    rule: str
    step: int
    first_step: int
    last_step: int
    observations: int
    evidence: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence", MappingProxyType(dict(self.evidence)))


def _nonnegative_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative real number")
    return result


def _nonnegative_int(name: str, value: int, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < int(positive):
        kind = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be a {kind} integer")
    return int(value)


def _scalar(metrics: Mapping[str, object], name: str, *, allow_nonfinite: bool = False) -> float | None:
    value = metrics.get(name)
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    if math.isfinite(result) or allow_nonfinite:
        return result
    return None


class TrainingWatchdog:
    """Observe reduced scalar metrics without affecting the training path.

    Windows hold only consecutive faulty observations. A known healthy value
    ends an episode; missing or invalid prerequisites break the window but do
    not prove recovery. Cooldown is measured in accepted observations.
    """

    _RULES = ("nonfinite_grad", "reward_zero_grad", "ratio_out_of_bounds", "trajectory_staleness")

    def __init__(
        self,
        loss_mode: str,
        window_size: int = 3,
        warmup_steps: int = 5,
        cooldown_steps: int = 20,
        reward_std_max: float = 1e-8,
        grad_norm_max: float = 1e-12,
        ratio_lower: float = 0.5,
        ratio_upper: float = 2.0,
        max_staleness: float | None = None,
    ) -> None:
        if not isinstance(loss_mode, str):
            raise ValueError("loss_mode must be a string")
        self.loss_mode = loss_mode
        self.window_size = _nonnegative_int("window_size", window_size, positive=True)
        self.warmup_steps = _nonnegative_int("warmup_steps", warmup_steps)
        self.cooldown_steps = _nonnegative_int("cooldown_steps", cooldown_steps)
        self.reward_std_max = _nonnegative_finite("reward_std_max", reward_std_max)
        self.grad_norm_max = _nonnegative_finite("grad_norm_max", grad_norm_max)
        self.ratio_lower = _nonnegative_finite("ratio_lower", ratio_lower)
        self.ratio_upper = _nonnegative_finite("ratio_upper", ratio_upper)
        if not 0 < self.ratio_lower < 1 < self.ratio_upper:
            raise ValueError("ratio bounds must satisfy 0 < ratio_lower < 1 < ratio_upper")
        self.max_staleness = None if max_staleness is None else _nonnegative_finite("max_staleness", max_staleness)
        self.reset()

    def reset(self) -> None:
        """Discard episode and warmup state, including on a resumed fit."""
        self._last_step: int | None = None
        self._observations = 0
        self._windows: dict[str, deque[tuple[int, dict[str, float]]]] = {
            rule: deque(maxlen=self.window_size) for rule in self._RULES if rule != "nonfinite_grad"
        }
        self._active = dict.fromkeys(self._RULES, False)
        self._last_alert_observation: dict[str, int | None] = dict.fromkeys(self._RULES)

    def _emit(self, rule: str, step: int, window: list[tuple[int, dict[str, float]]]) -> WatchdogAlert:
        self._active[rule] = True
        self._last_alert_observation[rule] = self._observations
        evidence: dict[str, float] = {}
        for _, scalars in window:
            for key, value in scalars.items():
                evidence[key] = value
        if len(window) > 1:
            for key in window[0][1]:
                values = [scalars[key] for _, scalars in window]
                evidence[f"{key}/window_min"] = min(values)
                evidence[f"{key}/window_max"] = max(values)
        return WatchdogAlert(rule, step, window[0][0], window[-1][0], len(window), evidence)

    def _ready(self, rule: str) -> bool:
        last_alert = self._last_alert_observation[rule]
        return last_alert is None or self._observations - last_alert >= self.cooldown_steps

    def _window_rule(
        self, rule: str, step: int, evidence: dict[str, float] | None, faulty: bool | None
    ) -> WatchdogAlert | None:
        window = self._windows[rule]
        if evidence is None:
            window.clear()
            return None
        if not faulty:
            window.clear()
            self._active[rule] = False
            return None
        window.append((step, evidence))
        if len(window) == self.window_size and not self._active[rule] and self._ready(rule):
            return self._emit(rule, step, list(window))
        return None

    def observe(self, step: int, metrics: Mapping[str, object]) -> tuple[list[WatchdogAlert], dict[str, float]]:
        """Return new alerts and numeric logger metrics for one accepted step."""
        if isinstance(step, bool) or not isinstance(step, Integral):
            raise ValueError("step must be an integer")
        if self._last_step is not None and step <= self._last_step:
            return [], {
                "watchdog/alerts": 0.0,
                "watchdog/ignored_step": 1.0,
                "watchdog/warmup_remaining": float(max(0, self.warmup_steps - self._observations)),
                **{f"watchdog/coverage/{rule}": 0.0 for rule in self._RULES},
            }
        if self._last_step is not None and step > self._last_step + 1:
            for window in self._windows.values():
                window.clear()
        self._last_step = int(step)
        self._observations += 1
        warmup = self._observations <= self.warmup_steps
        coverage = dict.fromkeys(self._RULES, 0.0)
        alerts: list[WatchdogAlert] = []

        ratio_loss_modes = frozenset({"flow_grpo", "dance_grpo", "flow_dppo", "grpo_guard"})
        grad_key = "actor/grad_norm"
        ratio_key = "actor/ratio_mean"
        zero_std_key = "critic/rewards/zero_std_ratio"
        std_mean_key = "critic/rewards/std_mean"
        group_size_key = "critic/rewards/group_size"
        staleness_key = "training/off_policy/trajectory_staleness_worst/max"

        grad = _scalar(metrics, grad_key, allow_nonfinite=True)
        if grad is not None:
            coverage["nonfinite_grad"] = 1.0
            if math.isfinite(grad):
                self._active["nonfinite_grad"] = False
            elif not self._active["nonfinite_grad"] and self._ready("nonfinite_grad"):
                alerts.append(self._emit("nonfinite_grad", int(step), [(int(step), {grad_key: grad})]))

        if self.loss_mode in ratio_loss_modes:
            zero_std = _scalar(metrics, zero_std_key)
            std_mean = _scalar(metrics, std_mean_key)
            group_size = _scalar(metrics, group_size_key)
            if (
                zero_std is not None
                and 0 <= zero_std <= 1
                and std_mean is not None
                and std_mean >= 0
                and group_size is not None
                and group_size >= 1
                and grad is not None
                and math.isfinite(grad)
                and grad >= 0
            ):
                coverage["reward_zero_grad"] = 1.0
                evidence = {zero_std_key: zero_std, std_mean_key: std_mean, group_size_key: group_size, grad_key: grad}
                faulty = (
                    zero_std == 1.0
                    and group_size > 1
                    and std_mean <= self.reward_std_max
                    and grad <= self.grad_norm_max
                )
            else:
                evidence, faulty = None, None
            alert = self._window_rule("reward_zero_grad", int(step), None if warmup else evidence, faulty)
            if alert is not None:
                alerts.append(alert)

            ratio = _scalar(metrics, ratio_key)
            if ratio is not None and ratio >= 0:
                coverage["ratio_out_of_bounds"] = 1.0
                ratio_evidence = {ratio_key: ratio}
                ratio_faulty = ratio < self.ratio_lower or ratio > self.ratio_upper
            else:
                ratio_evidence, ratio_faulty = None, None
            alert = self._window_rule(
                "ratio_out_of_bounds", int(step), None if warmup else ratio_evidence, ratio_faulty
            )
            if alert is not None:
                alerts.append(alert)

        staleness = _scalar(metrics, staleness_key)
        if self.max_staleness is not None and staleness is not None:
            coverage["trajectory_staleness"] = 1.0
            stale_evidence = {staleness_key: staleness}
            stale_faulty = staleness > self.max_staleness
        else:
            stale_evidence, stale_faulty = None, None
        alert = self._window_rule("trajectory_staleness", int(step), None if warmup else stale_evidence, stale_faulty)
        if alert is not None:
            alerts.append(alert)

        result = {
            "watchdog/alerts": float(len(alerts)),
            "watchdog/ignored_step": 0.0,
            "watchdog/warmup_remaining": float(max(0, self.warmup_steps - self._observations)),
        }
        result.update({f"watchdog/coverage/{rule}": value for rule, value in coverage.items()})
        return alerts, result
