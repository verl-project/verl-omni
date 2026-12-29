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
"""Validate the current attempt's L4 report on a separate CPU runner."""

import argparse
import json
import math
from pathlib import Path


def verify_report(path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise ValueError("L4 report did not pass")
    thresholds = report["thresholds"]
    if thresholds != {
        "skip_steps": 2,
        "min_train_steps": 100,
        "rollout_prob_diff_mean_max": 1e-4,
        "val_reward_min": 0.8,
    }:
        raise ValueError("L4 CI thresholds do not match the 100-step contract")
    gates = report["gates"]
    required_gates = {
        "min_train_steps",
        "compared_steps",
        "missing/rollout_prob_diff_mean",
        "rollout_prob_diff_mean",
        "actor/grad_norm",
        "val_reward",
    }
    if not required_gates.issubset(gates) or any(gate.get("failed") is not False for gate in gates.values()):
        raise ValueError("L4 report has missing or failed gates")
    steps = report["steps"]
    if report["num_actor_steps"] < 100 or not set(range(3, 101)).issubset(steps):
        raise ValueError("L4 report is missing required training steps")
    if report["num_train_steps_compared"] != len(steps) or gates["compared_steps"]["current"] != len(steps):
        raise ValueError("L4 compared-step counts disagree")
    diff = gates["rollout_prob_diff_mean"]["summary"]
    grad = gates["actor/grad_norm"]["summary"]
    if (
        diff["finite_count"] != len(steps)
        or diff["non_finite_count"] != 0
        or not math.isfinite(diff["max"])
        or diff["max"] > 1e-4
    ):
        raise ValueError("L4 train-infer gap evidence is missing or exceeds the cap")
    if grad["finite_count"] <= 0 or grad["non_finite_count"] != 0:
        raise ValueError("L4 gradient norm evidence is missing or non-finite")
    val = gates["val_reward"]
    if (
        val["step"] != 100
        or not val["values"]
        or any(not math.isfinite(value) or value < 0.8 for value in val["values"].values())
    ):
        raise ValueError("L4 final validation reward did not pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        verify_report(args.report)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SystemExit(f"[L4] Invalid convergence report {args.report}: {exc}") from exc
    print(f"[L4] Verified convergence report: {args.report}")
