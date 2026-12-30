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
"""Exercise the independent L4 artifact gate without GPUs or NPUs."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "tests/convergence/run_l4_convergence.sh"
CASE = "sd35_medium_ocr_lora_v1"


def _passing_report() -> dict:
    return {
        "passed": True,
        "thresholds": {
            "skip_steps": 2,
            "min_train_steps": 100,
            "rollout_prob_diff_mean_max": 1e-4,
            "val_reward_min": 0.8,
        },
        "num_actor_steps": 100,
        "num_train_steps_compared": 98,
        "steps": list(range(3, 101)),
        "gates": {
            "min_train_steps": {"failed": False},
            "compared_steps": {"failed": False, "current": 98},
            "missing/rollout_prob_diff_mean": {"failed": False},
            "rollout_prob_diff_mean": {
                "failed": False,
                "summary": {"finite_count": 98, "non_finite_count": 0, "max": 1e-5},
            },
            "actor/grad_norm": {"failed": False, "summary": {"finite_count": 98, "non_finite_count": 0}},
            "val_reward": {"failed": False, "step": 100, "values": {"val-core/ocr/reward/mean@1": 0.85}},
        },
    }


def _write_report(root: Path, report: dict, device: str = "npu") -> None:
    path = root / (CASE + ("_npu" if device == "npu" else "")) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def _verify(root: Path, device: str = "npu") -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(LAUNCHER), "--verify-reports", "--device", device, "--all"],
        env={**os.environ, "OUTPUT_ROOT": str(root)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("device", ["gpu", "npu"])
def test_valid_report_passes(tmp_path, device):
    _write_report(tmp_path, _passing_report(), device)
    assert _verify(tmp_path, device).returncode == 0


def test_missing_report_fails_even_with_console_log(tmp_path):
    log = tmp_path / "logs" / "case.log"
    log.parent.mkdir()
    log.write_text("NPU out of memory", encoding="utf-8")
    assert _verify(tmp_path).returncode != 0


def test_passing_report_from_previous_attempt_not_accepted(tmp_path):
    _write_report(tmp_path / "previous-attempt", _passing_report())
    assert _verify(tmp_path / "current-attempt").returncode != 0


@pytest.mark.parametrize("corruption", ["passed", "steps", "thresholds", "gate", "reward", "diff"])
def test_invalid_report_fails(tmp_path, corruption):
    report = _passing_report()
    if corruption == "passed":
        report["passed"] = False
    elif corruption == "steps":
        report["steps"].remove(100)
    elif corruption == "thresholds":
        report["thresholds"]["min_train_steps"] = 10
    elif corruption == "gate":
        del report["gates"]["actor/grad_norm"]
    elif corruption == "reward":
        report["gates"]["val_reward"]["values"]["val-core/ocr/reward/mean@1"] = 0.79
    elif corruption == "diff":
        report["gates"]["rollout_prob_diff_mean"]["summary"]["max"] = 0.01
    _write_report(tmp_path, report)
    assert _verify(tmp_path).returncode != 0


def test_report_generated_by_collector_passes(tmp_path):
    root = tmp_path / CASE
    root.mkdir()
    metrics = root / "metrics.jsonl"
    rows = []
    for step in range(1, 101):
        data = {"actor/grad_norm": 1.0, "training/rollout_probs_diff_mean": 1e-5}
        if step == 100:
            data["val-core/ocr/reward/mean@1"] = 0.85
        rows.append(json.dumps({"step": step, "data": data}))
    metrics.write_text("\n".join(rows), encoding="utf-8")
    collector = LAUNCHER.parent / CASE / "collect_report.py"
    result = subprocess.run(
        ["python3", str(collector), "--metrics-jsonl", str(metrics), "--output", str(root / "report.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert _verify(tmp_path, "gpu").returncode == 0
