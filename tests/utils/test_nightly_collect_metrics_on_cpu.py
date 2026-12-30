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

"""The nightly PERF comparison judges each metric by its best quartile (p25/p75)."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COLLECT_METRICS = _REPO_ROOT / "tests" / "nightly" / "collect_metrics.py"
UPDATE_WEIGHTS = "timing_s/update_weights"
CONTENDED_STEPS = [1.17] * 12 + [0.30] * 8


def _load_collect_metrics():
    spec = importlib.util.spec_from_file_location("nightly_collect_metrics_under_test", _COLLECT_METRICS)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _summary(module, key: str, values: list[float]) -> dict:
    records = [{"step": step, "data": {key: value}} for step, value in enumerate(values, start=1)]
    return module._summarize(records)


def test_contended_steps_do_not_fail_a_lower_is_better_metric():
    module = _load_collect_metrics()
    baseline = _summary(module, UPDATE_WEIGHTS, [0.30, 0.31, 0.32])
    current = _summary(module, UPDATE_WEIGHTS, CONTENDED_STEPS)

    passed, report = module._compare_summary(current, baseline, threshold=0.15)

    row = report[UPDATE_WEIGHTS]
    assert passed
    assert row["statistic"] == "p25"
    assert row["current_value"] == pytest.approx(0.30)
    assert row["current_mean"] > row["current_value"]


def test_single_fast_baseline_outlier_does_not_fail_lower_is_better_metric():
    module = _load_collect_metrics()
    baseline = _summary(module, "timing_s/gen", [1.35] + [1.52] * 17)
    current = _summary(module, "timing_s/gen", [1.62] * 18)

    passed, report = module._compare_summary(current, baseline, threshold=0.15)

    row = report["timing_s/gen"]
    assert passed
    assert row["statistic"] == "p25"
    assert row["baseline_value"] == pytest.approx(1.52)


def test_a_uniform_slowdown_still_fails():
    module = _load_collect_metrics()
    baseline = _summary(module, UPDATE_WEIGHTS, [0.30] * 20)
    current = _summary(module, UPDATE_WEIGHTS, [0.40] * 20)

    passed, report = module._compare_summary(current, baseline, threshold=0.15)

    assert not passed
    assert report[UPDATE_WEIGHTS]["relative_delta"] == pytest.approx(1 / 3)


def test_higher_is_better_metrics_compare_their_upper_quartile():
    module = _load_collect_metrics()
    baseline = _summary(module, "perf/throughput", [10.0] * 20)
    contended = _summary(module, "perf/throughput", [6.0] * 12 + [10.0] * 8)
    regressed = _summary(module, "perf/throughput", [8.0] * 20)

    assert module._compare_summary(contended, baseline, threshold=0.15)[0]

    row = module._compare_summary(regressed, baseline, threshold=0.15)[1]["perf/throughput"]
    assert row["statistic"] == "p75"
    assert row["failed"]


def test_legacy_baseline_without_quartiles_recomputes_from_metrics_for_compare(tmp_path: Path):
    module = _load_collect_metrics()
    baseline_steps = [{"step": step, "data": {"timing_s/gen": 1.35 if step == 3 else 1.52}} for step in range(3, 21)]
    legacy_baseline = {
        "metrics_for_compare": baseline_steps,
        "summary_for_compare": {
            "timing_s/gen": {
                "count": 18.0,
                "min": 1.35,
                "max": 1.52,
                "mean": sum(r["data"]["timing_s/gen"] for r in baseline_steps) / 18,
            }
        },
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(legacy_baseline), encoding="utf-8")

    current_jsonl = tmp_path / "current.jsonl"
    current_jsonl.write_text(
        "\n".join(json.dumps({"step": step, "data": {"timing_s/gen": 1.62}}) for step in range(1, 21)),
        encoding="utf-8",
    )

    args = argparse.Namespace(
        metrics_jsonl=current_jsonl,
        log_file=None,
        baseline=baseline_path,
        output=tmp_path / "out.json",
        model="qwen-image",
        algorithm="online-dpo",
        perf_skip_steps=2,
        threshold=0.15,
        bootstrap_missing=False,
    )
    passed, output = module.collect(args)
    row = output["baseline_compare"]["timing_s/gen"]
    assert passed
    assert row["statistic"] == "p25"
    assert row["baseline_value"] == pytest.approx(1.52)


def test_missing_comparison_statistic_raises_instead_of_skipping():
    module = _load_collect_metrics()
    baseline = {"timing_s/gen": {"count": 18.0, "min": 1.35, "max": 1.52, "mean": 1.51}}
    current = _summary(module, "timing_s/gen", [1.62] * 18)

    with pytest.raises(ValueError, match="Missing 'p25' statistic"):
        module._compare_summary(current, baseline, threshold=0.15)


def test_conclusion_prints_when_a_baseline_key_is_missing_from_current(capsys):
    module = _load_collect_metrics()
    baseline = {
        **_summary(module, "perf/throughput", [10.0] * 20),
        **_summary(module, "timing_s/gen", [1.0] * 20),
    }
    current = _summary(module, "timing_s/gen", [1.0] * 20)

    passed, compare = module._compare_summary(current, baseline, threshold=0.15)

    module._print_conclusion(passed, {"threshold": 0.15, "baseline_compare": compare}, Path("report.json"))
    out = capsys.readouterr().out
    assert "[PERF] PERFORMANCE COMPARISON: FAIL" in out
    assert "[PERF] Failed metrics: 1" in out
    assert "[PERF] perf/throughput: missing in current, status=FAIL" in out


def test_conclusion_prints_quartile_statistic_for_compared_rows(capsys):
    module = _load_collect_metrics()
    baseline = _summary(module, UPDATE_WEIGHTS, [0.30] * 20)
    current = _summary(module, UPDATE_WEIGHTS, CONTENDED_STEPS)

    passed, compare = module._compare_summary(current, baseline, threshold=0.15)

    module._print_conclusion(passed, {"threshold": 0.15, "baseline_compare": compare}, Path("report.json"))
    out = capsys.readouterr().out
    assert "[PERF] PERFORMANCE COMPARISON: PASS" in out
    assert f"[PERF] {UPDATE_WEIGHTS} (p25): baseline=0.3, current=0.3," in out
