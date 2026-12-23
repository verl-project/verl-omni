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

"""Unit tests for tests/special_sanity/select_pr_ci_plan.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from select_pr_ci_plan import (
    build_plan,
    load_workflow_push_filters,
    main,
    matches_branch,
    matches_paths,
)

WORKFLOWS_DIR = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.mark.parametrize(
    ("files", "patterns", "expected"),
    [
        (["tests/test_root_on_cpu.py"], ["tests/**/*_on_cpu.py"], True),
        (["tests/workers/test_leaf_on_cpu.py"], ["tests/**/*_on_cpu.py"], True),
        (["tests/a/b/test_deep_on_cpu.py"], ["tests/**/*_on_cpu.py"], True),
        (["other/tests/test_leaf_on_cpu.py"], ["tests/**/*_on_cpu.py"], False),
        (["verl_omni/trainer/foo.py"], ["verl_omni/**"], True),
        (["verl_omni_extra/foo.py"], ["verl_omni/**"], False),
        (["tests/utils/test_a_on_cpu.py"], ["tests/utils/**", "!tests/**/*_on_cpu.py"], False),
        (
            ["tests/utils/test_a_on_cpu.py", "tests/utils/helper.py"],
            ["tests/utils/**", "!tests/**/*_on_cpu.py"],
            True,
        ),
        ([], ["verl_omni/**"], False),
        (["docs/index.md"], ["verl_omni/**", "pyproject.toml"], False),
        (["pyproject.toml"], ["verl_omni/**", "pyproject.toml"], True),
    ],
)
def test_matches_paths_follows_ordered_github_glob_rules(files: list[str], patterns: list[str], expected: bool) -> None:
    assert matches_paths(files, patterns) is expected


@pytest.mark.parametrize(
    ("base_ref", "branches", "expected"),
    [
        ("main", ["main", "v0.*"], True),
        ("v0.1", ["main", "v0.*"], True),
        ("v0.12.3", ["main", "v0.*"], True),
        ("v0.1/extra", ["main", "v0.*"], False),
        ("dashboard", ["main", "v0.*"], False),
        ("v0.1-wip", ["v0.*", "!v0.*-wip"], False),
    ],
)
def test_matches_branch_follows_ordered_github_glob_rules(base_ref: str, branches: list[str], expected: bool) -> None:
    assert matches_branch(base_ref, branches) is expected


def test_load_workflow_push_filters_reads_real_leaf_workflows_and_fails_closed(tmp_path: Path) -> None:
    for name in ("cpu_unit_tests.yml", "gpu_smoke.yml", "npu_smoke.yml"):
        branches, paths = load_workflow_push_filters(WORKFLOWS_DIR / name)
        assert "main" in branches
        assert "verl_omni/**" in paths

    bad_workflow = tmp_path / "broken.yml"
    bad_workflow.write_text("on:\n  workflow_call:\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing on.push"):
        load_workflow_push_filters(bad_workflow)


@pytest.mark.parametrize(
    ("labels", "base_ref", "repo_owner", "files", "fail_open", "expected"),
    [
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": True, "run_npu": True},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            ["docs/index.md"],
            False,
            {"run_lint": True, "run_cpu": False, "run_gpu": False, "run_npu": False},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            ["tests/workers/test_example_on_cpu.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": False, "run_npu": False},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            ["tests/utils/test_a_on_cpu.py", "tests/utils/helper.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": True, "run_npu": True},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            ["tests/gpu_smoke/run_gpu_smoke_core.sh"],
            False,
            {"run_lint": True, "run_cpu": False, "run_gpu": True, "run_npu": False},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            [],
            False,
            {"run_lint": True, "run_cpu": False, "run_gpu": False, "run_npu": False},
        ),
        (
            ["ready-for-ci"],
            "main",
            "verl-project",
            [],
            True,
            {"run_lint": True, "run_cpu": True, "run_gpu": True, "run_npu": True},
        ),
        (
            ["ci-core"],
            "main",
            "verl-project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": True, "run_npu": False},
        ),
        (
            ["ci-npu-e2e"],
            "main",
            "verl-project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": False, "run_npu": True},
        ),
        (
            ["ci-core"],
            "main",
            "verl-project",
            ["docs/index.md"],
            False,
            {"run_lint": False, "run_cpu": False, "run_gpu": False, "run_npu": False},
        ),
        (
            ["L3-nightly-ci", "ci-doc", "L4-npu-ci", "bug"],
            "main",
            "verl-project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": False, "run_cpu": False, "run_gpu": False, "run_npu": False},
        ),
        (
            ["READY-FOR-CI"],
            "v0.2",
            "VERL-Project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": True, "run_npu": True},
        ),
        (
            ["ready-for-ci"],
            "main",
            "contrib",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": True, "run_gpu": False, "run_npu": False},
        ),
        (
            ["ready-for-ci"],
            "dashboard",
            "verl-project",
            ["verl_omni/foo.py"],
            False,
            {"run_lint": True, "run_cpu": False, "run_gpu": False, "run_npu": False},
        ),
    ],
)
def test_build_plan_against_real_workflows(
    labels: list[str],
    base_ref: str,
    repo_owner: str,
    files: list[str],
    fail_open: bool,
    expected: dict[str, bool],
) -> None:
    plan = build_plan(
        labels=labels,
        base_ref=base_ref,
        repo_owner=repo_owner,
        workflows_dir=WORKFLOWS_DIR,
        changed_files=files,
        fail_open=fail_open,
    )
    assert plan == expected


def test_cli_outputs_compact_json_and_fails_closed_on_bad_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    changed_file = tmp_path / "changed.txt"
    changed_file.write_text("verl_omni/foo.py\n", encoding="utf-8")

    rc = main(
        [
            "--changed-files-file",
            str(changed_file),
            "--labels-json",
            '["ci-core"]',
            "--base-ref",
            "main",
            "--repo-owner",
            "verl-project",
            "--workflows-dir",
            str(WORKFLOWS_DIR),
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == {
        "run_lint": True,
        "run_cpu": True,
        "run_gpu": True,
        "run_npu": False,
    }

    fail_open_rc = main(
        [
            "--fail-open",
            "--labels-json",
            '["ready-for-ci"]',
            "--base-ref",
            "main",
            "--repo-owner",
            "verl-project",
            "--workflows-dir",
            str(WORKFLOWS_DIR),
        ]
    )
    assert fail_open_rc == 0
    assert json.loads(capsys.readouterr().out) == {
        "run_lint": True,
        "run_cpu": True,
        "run_gpu": True,
        "run_npu": True,
    }

    bad_rc = main(
        [
            "--fail-open",
            "--labels-json",
            '{"not": "a list"}',
            "--base-ref",
            "main",
            "--repo-owner",
            "verl-project",
            "--workflows-dir",
            str(WORKFLOWS_DIR),
        ]
    )
    assert bad_rc == 1
    assert "JSON array of strings" in capsys.readouterr().err

    missing_rc = main(
        [
            "--changed-files-file",
            str(tmp_path / "does-not-exist.txt"),
            "--labels-json",
            '["ready-for-ci"]',
            "--base-ref",
            "main",
            "--repo-owner",
            "verl-project",
            "--workflows-dir",
            str(WORKFLOWS_DIR),
        ]
    )
    assert missing_rc == 1
    assert "does-not-exist.txt" in capsys.readouterr().err

    with pytest.raises(ValueError, match="empty paths pattern"):
        matches_paths(["verl_omni/foo.py"], ["!   "])
