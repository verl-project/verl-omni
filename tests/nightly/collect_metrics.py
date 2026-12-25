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
"""Collect and compare performance metrics for a nightly run."""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NUMERIC_VALUE_RE = re.compile(
    r"^\s*(?:np\.\w+\()?("
    r"nan|[-+]?inf|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    r")\)?"
)
_LOWER_IS_BETTER_KEYS = {
    "perf/time_per_step",
    "timing_s/gen",
    "timing_s/old_log_prob",
    "timing_s/prepare_actor_batch",
    "timing_s/ref",
    "timing_s/reward",
    "timing_s/update_actor",
    "timing_s/update_weights",
}
_HIGHER_IS_BETTER_KEYS = {
    "perf/mfu/actor",
    "perf/mfu/actor_infer",
    "perf/throughput",
}
_PER_KEY_THRESHOLDS = {
    "timing_s/update_weights": 0.20,
}
# Best quartile resists shared-runner slow bursts and single-step lucky baselines.
_COMPARISON_STATISTIC = {"lower": "p25", "higher": "p75"}
_SUPPORTED_MFU_CONFIGS = {
    ("qwen-image", "flowgrpo"),
    ("qwen-image", "diffusion-nft"),
    ("qwen-image", "online-dpo"),
}


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int | float)) and math.isfinite(float(value)):
        return float(value)
    if hasattr(value, "item"):
        try:
            return _as_float(value.item())
        except Exception:
            return None
    return None


def _parse_console_value(value: str) -> float | None:
    match = _NUMERIC_VALUE_RE.match(value.strip())
    if not match:
        return None
    raw = match.group(1).lower()
    if raw == "nan":
        return None
    if raw in {"inf", "+inf", "-inf"}:
        return None
    return _as_float(float(raw))


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    if not path or not path.exists():
        return records
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _read_console_log(path: Path) -> list[dict]:
    """Best-effort fallback for console logs when DEBUG_METRICS_JSONL is unavailable."""
    records = []
    if not path or not path.exists():
        return records
    step_pattern = re.compile(r"(?:step|global_step)['\"]?\s*[:=]\s*(\d+)")
    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            if "training/global_step" not in line:
                continue
            try:
                payload = ast.literal_eval(line[line.index("{") : line.rindex("}") + 1])
            except Exception:
                clean_line = _ANSI_RE.sub("", line)
                match = step_pattern.search(clean_line)
                if not match:
                    continue
                payload = {}
                for item in clean_line.split(" - "):
                    if ":" not in item:
                        continue
                    key, value = item.split(":", 1)
                    key = key.strip().split()[-1]
                    number = _parse_console_value(value)
                    if number is not None:
                        payload[key] = number
                if not payload:
                    continue
                step = int(match.group(1))
                records.append({"step": step, "data": payload})
                continue
            match = step_pattern.search(line)
            step = int(match.group(1)) if match else int(payload.get("training/global_step", -1))
            records.append({"step": step, "data": payload})
    return records


def _numeric_metrics(record: dict) -> dict[str, float]:
    data = record.get("data", {})
    numeric = {}
    for key, value in data.items():
        number = _as_float(value)
        if number is not None:
            numeric[key] = number
    return numeric


def _percentile(ordered: list[float], quantile: float) -> float:
    if not ordered:
        raise ValueError("Cannot compute percentile of an empty series")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"Quantile must be in [0, 1], got {quantile}")
    pos = (len(ordered) - 1) * quantile
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower)


def _summarize(records: list[dict]) -> dict[str, dict[str, float]]:
    values: dict[str, list[float]] = {}
    for record in records:
        for key, value in _numeric_metrics(record).items():
            values.setdefault(key, []).append(value)
    summary = {}
    for key, items in sorted(values.items()):
        if not items:
            continue
        ordered = sorted(items)
        summary[key] = {
            "count": float(len(ordered)),
            "min": ordered[0],
            "p25": _percentile(ordered, 0.25),
            "p75": _percentile(ordered, 0.75),
            "max": ordered[-1],
            "mean": sum(ordered) / len(ordered),
        }
    return summary


def _load_records(metrics_jsonl: Path | None, log_file: Path | None) -> list[dict]:
    records = _read_jsonl(metrics_jsonl) if metrics_jsonl else []
    if not records and log_file:
        records = _read_console_log(log_file)
    return sorted(records, key=lambda item: int(item["step"]))


def _compare_direction(key: str) -> str | None:
    if key in _LOWER_IS_BETTER_KEYS:
        return "lower"
    if key in _HIGHER_IS_BETTER_KEYS:
        return "higher"
    return None


def _threshold_for_key(key: str, default_threshold: float) -> float:
    """Return the relative-change threshold for a comparable metric.

    Weight sync is sensitive to vLLM-Omni, LoRA, IPC, free-cache, and layered
    summon implementation details. It is usually a small part of total step
    time, so give it a wider tolerance than end-to-end and major stage metrics
    to avoid noisy failures while still catching material regressions.
    """
    return _PER_KEY_THRESHOLDS.get(key, default_threshold)


def _compare_summary(current: dict, baseline: dict, threshold: float) -> tuple[bool, dict]:
    passed = True
    report = {}
    for key, baseline_stats in baseline.items():
        direction = _compare_direction(key)
        if direction is None:
            continue
        if key not in current:
            report[key] = {"missing_in_current": True}
            passed = False
            continue
        current_stats = current[key]
        statistic = _COMPARISON_STATISTIC[direction]
        baseline_value = baseline_stats.get(statistic)
        current_value = current_stats.get(statistic)
        if baseline_value is None or current_value is None:
            raise ValueError(
                f"Missing '{statistic}' statistic for '{key}'; pass metrics_for_compare or refresh the baseline."
            )
        if abs(baseline_value) < 1e-12:
            rel_delta = 0.0 if abs(current_value) < 1e-12 else float("inf")
        else:
            rel_delta = (current_value - baseline_value) / abs(baseline_value)
        effective_threshold = _threshold_for_key(key, threshold)
        if direction == "lower":
            failed = rel_delta > effective_threshold
        elif direction == "higher":
            failed = rel_delta < -effective_threshold
        else:
            failed = abs(rel_delta) > effective_threshold
        if failed:
            passed = False
        report[key] = {
            "statistic": statistic,
            "baseline_value": baseline_value,
            "current_value": current_value,
            "baseline_mean": baseline_stats.get("mean"),
            "current_mean": current_stats.get("mean"),
            "direction": direction,
            "relative_delta": rel_delta,
            "threshold": effective_threshold,
            "failed": failed,
        }
    return passed, report


def _format_delta(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value * 100:+.2f}%"


def _normalize_name(value: str | None) -> str:
    return (value or "unknown").strip().lower().replace("_", "-")


def _collect_warnings(summary: dict[str, dict[str, float]], model: str | None, algorithm: str | None) -> list[str]:
    warnings = []
    has_mfu = any(key.startswith("perf/mfu/") for key in summary)
    mfu_config = (_normalize_name(model), _normalize_name(algorithm))
    if has_mfu and mfu_config not in _SUPPORTED_MFU_CONFIGS:
        supported = ", ".join(f"{model} + {algorithm}" for model, algorithm in sorted(_SUPPORTED_MFU_CONFIGS))
        warnings.append(
            f"MFU metrics are only supported and validated for {supported}; "
            f"current model/algorithm is {mfu_config[0]} + {mfu_config[1]},"
            " so interpret perf/mfu/* values with caution."
        )
    return warnings


def _print_conclusion(passed: bool, output: dict, report_path: Path) -> None:
    if "bootstrapped_baseline" in output:
        print("=" * 80)
        print("[PERF] BASELINE BOOTSTRAPPED")
        print(f"[PERF] Baseline: {output['bootstrapped_baseline']}")
        print(f"[PERF] Report:   {report_path}")
        for warning in output.get("warnings", []):
            print(f"[PERF][WARN] {warning}")
        print("=" * 80)
        return

    compare = output.get("baseline_compare")
    if not compare:
        print("=" * 80)
        print("[PERF] METRICS COLLECTED")
        print(f"[PERF] Report: {report_path}")
        for warning in output.get("warnings", []):
            print(f"[PERF][WARN] {warning}")
        print("=" * 80)
        return

    failed_items = [
        (key, stats) for key, stats in compare.items() if stats.get("failed") or stats.get("missing_in_current")
    ]
    print("=" * 80)
    print(f"[PERF] PERFORMANCE COMPARISON: {'PASS' if passed else 'FAIL'}")
    print(f"[PERF] Default threshold: {output['threshold']:.2%}")
    print(f"[PERF] Compared metrics: {len(compare)}")
    print(f"[PERF] Failed metrics: {len(failed_items)}")
    print(f"[PERF] Report: {report_path}")
    for warning in output.get("warnings", []):
        print(f"[PERF][WARN] {warning}")

    rows = failed_items
    if not rows:
        preferred_keys = (
            "perf/throughput",
            "perf/time_per_step",
            "timing_s/gen",
            "timing_s/update_actor",
            "timing_s/update_weights",
        )
        rows = [(key, compare[key]) for key in preferred_keys if key in compare and "statistic" in compare[key]]

    if rows:
        print("[PERF] Key comparison rows:")
        for key, stats in rows[:10]:
            if stats.get("missing_in_current"):
                print(f"[PERF] {key}: missing in current, status=FAIL")
                continue
            print(
                "[PERF] "
                f"{key} ({stats['statistic']}): baseline={stats['baseline_value']:.6g}, "
                f"current={stats['current_value']:.6g}, "
                f"delta={_format_delta(stats['relative_delta'])}, "
                f"threshold={stats['threshold']:.2%}, "
                f"direction={stats['direction']}, "
                f"status={'FAIL' if stats.get('failed') else 'PASS'}"
            )
        if len(rows) > 10:
            print(f"[PERF] ... {len(rows) - 10} more failed metrics in report")
    print("=" * 80)


def collect(args: argparse.Namespace) -> tuple[bool, dict]:
    records = _load_records(args.metrics_jsonl, args.log_file)
    if not records:
        raise RuntimeError("No training metrics found in metrics JSONL or console log")

    metrics_all_steps = [{"step": int(record["step"]), "data": _numeric_metrics(record)} for record in records]
    metrics_for_compare = [record for record in metrics_all_steps if int(record["step"]) > args.perf_skip_steps]
    summary = _summarize(metrics_for_compare)

    output = {
        "algorithm": args.algorithm,
        "model": args.model,
        "perf_skip_steps": args.perf_skip_steps,
        "metrics_all_steps": metrics_all_steps,
        "metrics_for_compare": metrics_for_compare,
        "summary_for_compare": summary,
        "threshold": args.threshold,
    }
    warnings = _collect_warnings(summary, args.model, args.algorithm)
    if warnings:
        output["warnings"] = warnings

    passed = True
    baseline = args.baseline.expanduser().resolve() if args.baseline else None
    if baseline and baseline.exists():
        with baseline.open("r", encoding="utf-8") as file:
            baseline_payload = json.load(file)
        baseline_summary = baseline_payload.get("summary_for_compare", {})
        baseline_records = baseline_payload.get("metrics_for_compare")
        if baseline_records:
            recomputed = _summarize(baseline_records)
            baseline_summary = {key: {**recomputed.get(key, {}), **stats} for key, stats in baseline_summary.items()}
        passed, compare_report = _compare_summary(
            summary,
            baseline_summary,
            args.threshold,
        )
        output["baseline_compare"] = compare_report
    elif baseline and args.bootstrap_missing:
        baseline.parent.mkdir(parents=True, exist_ok=True)
        with baseline.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2, sort_keys=True)
        output["bootstrapped_baseline"] = str(baseline)
    elif baseline:
        raise FileNotFoundError(f"Performance baseline does not exist: {baseline}")

    return passed, output


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Qwen-Image L3 nightly metrics")
    parser.add_argument("--metrics-jsonl", type=Path)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="unknown")
    parser.add_argument("--algorithm", default="unknown")
    parser.add_argument("--perf-skip-steps", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--bootstrap-missing", action="store_true")
    args = parser.parse_args()

    passed, output = collect(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, sort_keys=True)

    if args.baseline and not args.baseline.exists() and args.bootstrap_missing:
        shutil.copy2(args.output, args.baseline)
    _print_conclusion(passed, output, args.output)
    if not passed:
        raise SystemExit(f"Performance comparison failed. See {args.output}")


if __name__ == "__main__":
    main()
