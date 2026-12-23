#!/usr/bin/env python3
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
"""Select PR CI workflow stages from live PR labels, base branch, and changed files."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

import yaml

__all__ = [
    "GPU_LABELS",
    "NPU_LABELS",
    "PR_CI_LABELS",
    "build_plan",
    "load_workflow_push_filters",
    "main",
    "matches_branch",
    "matches_paths",
    "parse_args",
]

GPU_LABELS: tuple[str, ...] = ("ready-for-ci", "ci-core", "ci-e2e-omni", "ci-e2e-diffusion")
NPU_LABELS: tuple[str, ...] = ("ready-for-ci", "ci-npu", "ci-npu-core", "ci-npu-e2e")
PR_CI_LABELS: tuple[str, ...] = tuple(dict.fromkeys((*GPU_LABELS, *NPU_LABELS)))


def matches_paths(changed_files: Iterable[str], patterns: Sequence[str]) -> bool:
    """Return True when any changed file matches GitHub Actions ordered path filters."""
    rules = _compile_filter_rules(patterns, label="paths")
    for raw_file in changed_files:
        cleaned = raw_file.strip().replace("\\", "/")
        if not cleaned:
            continue
        path = str(PurePosixPath(cleaned))
        included = False
        for negated, regex in rules:
            if regex.match(path):
                included = not negated
        if included:
            return True
    return False


def matches_branch(base_ref: str, branches: Sequence[str]) -> bool:
    """Return True when ``base_ref`` matches GitHub Actions ordered branch filters."""
    ref = base_ref.strip()
    if not ref:
        raise ValueError("base_ref must be non-empty")
    rules = _compile_filter_rules(branches, label="branches")
    included = False
    for negated, regex in rules:
        if regex.match(ref):
            included = not negated
    return included


def load_workflow_push_filters(workflow_path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Load ``on.push.branches`` and ``on.push.paths`` from a workflow YAML file."""
    doc = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    if not isinstance(doc, dict):
        raise ValueError(f"{workflow_path}: expected YAML mapping at root")
    push = doc.get("on", {}).get("push") if isinstance(doc.get("on"), dict) else None
    if not isinstance(push, dict):
        raise ValueError(f"{workflow_path}: missing on.push mapping")
    branches = push.get("branches")
    paths = push.get("paths")
    if not isinstance(branches, list) or not branches or not all(isinstance(item, str) for item in branches):
        raise ValueError(f"{workflow_path}: missing or invalid on.push.branches")
    if not isinstance(paths, list) or not paths or not all(isinstance(item, str) for item in paths):
        raise ValueError(f"{workflow_path}: missing or invalid on.push.paths")
    return tuple(branches), tuple(paths)


def build_plan(
    *,
    labels: Iterable[str],
    base_ref: str,
    repo_owner: str,
    workflows_dir: Path,
    changed_files: Iterable[str] = (),
    fail_open: bool = False,
) -> dict[str, bool]:
    """Compute which PR CI stages run for the given PR metadata and diff."""
    label_set = {label.strip().lower() for label in labels if label.strip()}
    is_upstream = repo_owner.strip().lower() == "verl-project"
    files = list(changed_files)

    cpu_branches, cpu_paths = load_workflow_push_filters(workflows_dir / "cpu_unit_tests.yml")
    gpu_branches, gpu_paths = load_workflow_push_filters(workflows_dir / "gpu_smoke.yml")
    npu_branches, npu_paths = load_workflow_push_filters(workflows_dir / "npu_smoke.yml")

    cpu_match = matches_branch(base_ref, cpu_branches) and (fail_open or matches_paths(files, cpu_paths))
    gpu_match = matches_branch(base_ref, gpu_branches) and (fail_open or matches_paths(files, gpu_paths))
    npu_match = matches_branch(base_ref, npu_branches) and (fail_open or matches_paths(files, npu_paths))

    run_gpu = is_upstream and gpu_match and bool(label_set.intersection(GPU_LABELS))
    run_npu = is_upstream and npu_match and bool(label_set.intersection(NPU_LABELS))
    run_cpu = cpu_match and bool(label_set.intersection(PR_CI_LABELS))
    run_lint = ("ready-for-ci" in label_set) or run_gpu or run_npu
    return {
        "run_lint": run_lint,
        "run_cpu": run_cpu,
        "run_gpu": run_gpu,
        "run_npu": run_npu,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for PR CI stage selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    diff_source = parser.add_mutually_exclusive_group(required=True)
    diff_source.add_argument("--changed-files-file", type=Path, help="newline-delimited changed paths file")
    diff_source.add_argument("--fail-open", action="store_true", help="treat path filters as matched")
    parser.add_argument("--labels-json", required=True, help="JSON array of live PR label names")
    parser.add_argument("--base-ref", required=True, help="PR base branch name")
    parser.add_argument("--repo-owner", required=True, help="repository owner name")
    parser.add_argument(
        "--workflows-dir",
        type=Path,
        default=Path(".github/workflows"),
        help="directory containing leaf workflow YAML files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point writing compact JSON stage flags to stdout."""
    args = parse_args(argv)
    try:
        raw_labels = json.loads(args.labels_json)
    except json.JSONDecodeError as error:
        print(f"invalid --labels-json: {error}", file=sys.stderr)
        return 1
    if not isinstance(raw_labels, list) or not all(isinstance(item, str) for item in raw_labels):
        print("--labels-json must decode to a JSON array of strings", file=sys.stderr)
        return 1

    try:
        changed_files: list[str] = []
        if args.changed_files_file is not None:
            changed_files = [
                line.strip()
                for line in args.changed_files_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        plan = build_plan(
            labels=raw_labels,
            base_ref=args.base_ref,
            repo_owner=args.repo_owner,
            workflows_dir=args.workflows_dir,
            changed_files=changed_files,
            fail_open=args.fail_open,
        )
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1

    print(json.dumps(plan, separators=(",", ":")))
    return 0


def _compile_glob(pattern: str) -> re.Pattern[str]:
    parts: list[str] = [r"\A"]
    idx = 0
    length = len(pattern)
    while idx < length:
        if pattern.startswith("**/", idx):
            parts.append("(?:.+/)?")
            idx += 3
        elif pattern.startswith("**", idx):
            parts.append(".*")
            idx += 2
        elif pattern[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif pattern[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(pattern[idx]))
            idx += 1
    parts.append(r"\Z")
    return re.compile("".join(parts))


def _compile_filter_rules(patterns: Sequence[str], *, label: str) -> list[tuple[bool, re.Pattern[str]]]:
    if not patterns:
        raise ValueError(f"{label} filter list must be non-empty")
    rules: list[tuple[bool, re.Pattern[str]]] = []
    for raw in patterns:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"invalid {label} pattern: {raw!r}")
        negated = raw.startswith("!")
        body = raw[1:] if negated else raw
        if not body.strip():
            raise ValueError(f"empty {label} pattern: {raw!r}")
        rules.append((negated, _compile_glob(body)))
    return rules


if __name__ == "__main__":
    raise SystemExit(main())
