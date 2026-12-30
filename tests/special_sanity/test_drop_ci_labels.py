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

"""Exercise drop-ci-labels.yml shell steps with a stub gh CLI and real jq."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "drop-ci-labels.yml"
_REPO = "verl-project/verl-omni"
_HEAD_REPO = "contrib/verl-omni"
_HEAD_BRANCH = "feat/demo-branch"
_PR_NUMBER = 42
_RUN_ID = 9001

_STUB_GH_SOURCE = """#!{python}
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

state = json.loads(Path(os.environ["STUB_STATE"]).read_text(encoding="utf-8"))
log_path = Path(os.environ["STUB_LOG"])

args = sys.argv[1:]
if not args or args[0] != "api":
    sys.stderr.write(f"unsupported gh command: {{args}}\\n")
    sys.exit(2)
args = args[1:]

method = "GET"
include_headers = False
paginate = False
jq_expr = None
fields = {{}}
endpoint = None

idx = 0
while idx < len(args):
    arg = args[idx]
    if arg == "--method":
        method = args[idx + 1]
        idx += 2
    elif arg == "-f":
        key, sep, value = args[idx + 1].partition("=")
        if not sep:
            sys.stderr.write(f"invalid -f field: {{args[idx + 1]}}\\n")
            sys.exit(2)
        fields[key] = value
        idx += 2
    elif arg == "-i":
        include_headers = True
        idx += 1
    elif arg == "--paginate":
        paginate = True
        idx += 1
    elif arg == "--jq":
        jq_expr = args[idx + 1]
        idx += 2
    elif arg.startswith("-"):
        sys.stderr.write(f"unsupported flag: {{arg}}\\n")
        sys.exit(2)
    else:
        endpoint = arg
        idx += 1

assert endpoint is not None
normalized = endpoint.lstrip("/")
prior_calls = [
    json.loads(line)
    for line in log_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
] if log_path.exists() else []
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(
        json.dumps(
            {{"method": method, "endpoint": normalized, "include_headers": include_headers, "fields": fields}}
        )
        + "\\n"
    )

def emit_json(payloads):
    if jq_expr is not None:
        raw = "\\n".join(json.dumps(p) for p in payloads)
        proc = subprocess.run(["jq", "-r", jq_expr], input=raw, text=True, capture_output=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    if include_headers:
        headers = state.get("pr_headers", ["Date: Tue, 22 Dec 2026 14:00:10 GMT"])
        sys.stdout.write("HTTP/2.0 200 OK\\n")
        for header in headers:
            sys.stdout.write(header + "\\r\\n")
        sys.stdout.write("\\r\\n")
    for p in payloads:
        sys.stdout.write(json.dumps(p) + "\\n")
    sys.exit(0)

parts = urlsplit(normalized)
path = parts.path
query = parse_qs(parts.query)

if method == "GET" and path == f"repos/{{state['repo']}}/pulls/{{state['pr_number']}}":
    if state.get("pr_error"):
        sys.stderr.write(state["pr_error"] + "\\n")
        sys.exit(1)
    pr_responses = state.get("pr_responses")
    if pr_responses:
        prior_pr_gets = sum(
            1 for call in prior_calls if call["method"] == "GET" and call["endpoint"] == normalized
        )
        payload = pr_responses[min(prior_pr_gets, len(pr_responses) - 1)]
    else:
        payload = state["pr"]
    emit_json([payload])

if method == "GET" and path == f"repos/{{state['repo']}}/issues/{{state['pr_number']}}/labels":
    emit_json([state.get("issue_labels", [])])

if method == "DELETE" and path.startswith(f"repos/{{state['repo']}}/issues/{{state['pr_number']}}/labels/"):
    label_key = path.rsplit("/", 1)[-1]
    error = state.get("delete_label_errors", {{}}).get(label_key)
    if error:
        sys.stderr.write(error + "\\n")
        sys.exit(1)
    sys.exit(0)

if method == "GET" and path == f"repos/{{state['repo']}}/actions/runs/{{state['run_id']}}":
    emit_json([state.get("self_run", {{"created_at": "2026-12-22T14:00:00Z"}})])

if method == "GET" and path == f"repos/{{state['repo']}}/pulls":
    pages = state.get("open_pulls_pages", [[]])
    emit_json(pages if paginate else pages[:1])

if method == "GET" and path == f"repos/{{state['repo']}}/actions/runs":
    status = query.get("status", [""])[0]
    pages = state.get("runs_by_status", {{}}).get(status, [{{"workflow_runs": []}}])
    emit_json(pages if paginate else pages[:1])

if method == "POST" and path.startswith(f"repos/{{state['repo']}}/actions/runs/") and path.endswith("/cancel"):
    run_id = path.split("/")[-2]
    error = state.get("cancel_errors", {{}}).get(run_id)
    if error:
        sys.stderr.write(error + "\\n")
        sys.exit(1)
    sys.exit(0)

if method == "POST" and path.startswith(f"repos/{{state['repo']}}/statuses/"):
    if state.get("status_error"):
        sys.stderr.write(state["status_error"] + "\\n")
        sys.exit(1)
    emit_json([{{"state": fields.get("state"), "context": fields.get("context")}}])

if method == "GET" and path.startswith(f"repos/{{state['repo']}}/actions/runs/"):
    run_id = path.rsplit("/", 1)[-1]
    status = state.get("run_statuses", {{}}).get(run_id, "queued")
    emit_json([{{"status": status}}])

sys.stderr.write(f"unexpected request: {{method}} {{normalized}}\\n")
sys.exit(1)
"""


def _workflow_steps(job_name: str = "drop_label") -> list[dict[str, Any]]:
    doc = yaml.load(_WORKFLOW_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    return doc["jobs"][job_name]["steps"]


@pytest.fixture
def shell_tools_available() -> None:
    assert shutil.which("jq") is not None, "drop-ci-labels.yml needs jq on PATH"
    # GNU date parses an HTTP date with -d; BSD date rejects the flag.
    probe = subprocess.run(
        ["date", "-u", "-d", "Thu, 01 Jan 1970 00:00:00 GMT", "+%Y-%m-%dT%H:%M:%SZ"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0 and probe.stdout.strip() == "1970-01-01T00:00:00Z", (
        "drop-ci-labels.yml needs GNU coreutils date on PATH (BSD date rejects -d)"
    )


def _run_step(
    tmp_path: Path,
    step_index: int,
    state: dict[str, Any],
    env_overrides: dict[str, str],
    *,
    job_name: str = "drop_label",
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    gh_path = bin_dir / "gh"
    gh_path.write_text(_STUB_GH_SOURCE.format(python=sys.executable), encoding="utf-8")
    gh_path.chmod(gh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    state_file = tmp_path / "state.json"
    log_file = tmp_path / "calls.jsonl"
    full_state = {"repo": _REPO, "pr_number": _PR_NUMBER, "run_id": _RUN_ID, **state}
    state_file.write_text(json.dumps(full_state), encoding="utf-8")
    log_file.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "STUB_STATE": str(state_file),
            "STUB_LOG": str(log_file),
            "GITHUB_REPOSITORY": _REPO,
            "GITHUB_RUN_ID": str(_RUN_ID),
            "PR_NUMBER": str(_PR_NUMBER),
            "HEAD_SHA": "sha-new",
            "HEAD_REPO": _HEAD_REPO,
            "HEAD_BRANCH": _HEAD_BRANCH,
            "TARGET_URL": f"https://github.com/{_REPO}/blob/main/docs/contributing/ci_cd.md#test-ci-starts-only-after-a-maintainer-opts-in",
            **env_overrides,
        }
    )
    script = _workflow_steps(job_name)[step_index]["run"]
    proc = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return proc, calls


def _make_run(
    run_id: int,
    *,
    path: str = ".github/workflows/gpu_smoke.yml",
    head_sha: str = "sha-old",
    head_repo: str = _HEAD_REPO,
    created_at: str = "2026-12-22T13:55:00Z",
    pull_requests: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    return {
        "id": run_id,
        "path": path,
        "head_sha": head_sha,
        "head_repository": {"full_name": head_repo},
        "created_at": created_at,
        "pull_requests": [] if pull_requests is None else pull_requests,
    }


def _cancelled_ids(calls: list[dict[str, Any]]) -> list[int]:
    return [
        int(call["endpoint"].split("/")[-2])
        for call in calls
        if call["method"] == "POST" and call["endpoint"].endswith("/cancel")
    ]


def _deleted_labels(calls: list[dict[str, Any]]) -> list[str]:
    return [
        call["endpoint"].rsplit("/", 1)[-1]
        for call in calls
        if call["method"] == "DELETE" and "/labels/" in call["endpoint"]
    ]


def test_step1_removes_ci_labels_and_handles_stale_head_and_errors(tmp_path: Path, shell_tools_available: None) -> None:
    stale_proc, stale_calls = _run_step(
        tmp_path / "stale",
        0,
        {
            "pr": {"state": "open", "head": {"sha": "sha-newer"}, "labels": []},
            "issue_labels": [{"name": "ready-for-ci"}],
        },
        {"HEAD_SHA": "sha-new"},
    )
    assert stale_proc.returncode == 0, stale_proc.stderr
    assert _deleted_labels(stale_calls) == []

    ok_proc, ok_calls = _run_step(
        tmp_path / "ok",
        0,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "issue_labels": [
                {"name": "ready-for-ci"},
                {"name": "ci-core"},
                {"name": "documentation"},
                {"name": "bug"},
            ],
            "delete_label_errors": {"ci-core": "gh: Label does not exist (HTTP 404)"},
        },
        {"HEAD_SHA": "sha-new"},
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert _deleted_labels(ok_calls) == ["ready-for-ci", "ci-core"]

    err_proc, _ = _run_step(
        tmp_path / "err",
        0,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "issue_labels": [{"name": "ready-for-ci"}],
            "delete_label_errors": {"ready-for-ci": "gh: Forbidden (HTTP 403)"},
        },
        {"HEAD_SHA": "sha-new"},
    )
    assert err_proc.returncode == 1
    assert "::error::Failed to remove label ready-for-ci" in err_proc.stdout


def test_step2_synchronize_and_reopened_cancel_only_superseded_runs(
    tmp_path: Path, shell_tools_available: None
) -> None:
    runs = [
        _make_run(101, head_sha="sha-old", created_at="2026-12-22T13:55:00Z", pull_requests=[]),
        _make_run(102, head_sha="sha-old", created_at="2026-12-22T14:00:00Z", pull_requests=[{"number": _PR_NUMBER}]),
        _make_run(103, head_sha="sha-new", created_at="2026-12-22T13:59:00Z", pull_requests=[]),
        _make_run(104, head_sha="sha-old", created_at="2026-12-22T14:00:05Z", pull_requests=[]),
        _make_run(105, head_sha="sha-old", head_repo="other/verl-omni", pull_requests=[]),
        _make_run(106, head_sha="sha-old", pull_requests=[{"number": 999}]),
    ]
    for action in ("synchronize", "reopened"):
        proc, calls = _run_step(
            tmp_path / action,
            1,
            {
                "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
                "self_run": {"created_at": "2026-12-22T14:00:00Z"},
                "runs_by_status": {"queued": [{"workflow_runs": runs}]},
                "cancel_errors": {"102": "gh: Cannot cancel (HTTP 409)"},
                "run_statuses": {"102": "completed"},
            },
            {"EVENT_ACTION": action},
        )
        assert proc.returncode == 0, proc.stderr
        assert _cancelled_ids(calls) == [101, 102]

    closed_proc, closed_calls = _run_step(
        tmp_path / "sync-closed",
        1,
        {
            "pr": {"state": "closed", "head": {"sha": "sha-new"}, "labels": []},
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "synchronize"},
    )
    assert closed_proc.returncode == 0
    assert _cancelled_ids(closed_calls) == []

    fail_proc, _ = _run_step(
        tmp_path / "cancel-fail",
        1,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "self_run": {"created_at": "2026-12-22T14:00:00Z"},
            "runs_by_status": {"in_progress": [{"workflow_runs": [_make_run(201)]}]},
            "cancel_errors": {"201": "gh: Forbidden (HTTP 403)"},
            "run_statuses": {"201": "in_progress"},
        },
        {"EVENT_ACTION": "synchronize"},
    )
    assert fail_proc.returncode == 1
    assert "::error::Failed to cancel run 201" in fail_proc.stdout

    missing_meta_proc, missing_meta_calls = _run_step(
        tmp_path / "missing-meta",
        1,
        {"pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []}},
        {"EVENT_ACTION": "synchronize", "HEAD_REPO": "", "HEAD_BRANCH": ""},
    )
    assert missing_meta_proc.returncode == 0
    assert missing_meta_calls == []


def test_step2_closed_cancels_all_pr_runs_and_protects_open_siblings(
    tmp_path: Path, shell_tools_available: None
) -> None:
    runs = [
        _make_run(301, path=".github/workflows/gpu_smoke.yml", head_sha="sha-new", created_at="2026-12-22T14:00:08Z"),
        _make_run(302, path=".github/workflows/pr-lint.yml", head_sha="sha-old", created_at="2026-12-22T13:55:00Z"),
        _make_run(303, head_sha="sha-new", created_at="2026-12-22T14:00:15Z"),
        _make_run(304, head_sha="sha-sibling-p2", created_at="2026-12-22T13:59:00Z", pull_requests=[]),
        _make_run(
            305,
            head_sha="sha-new",
            created_at="2026-12-22T13:59:00Z",
            pull_requests=[{"number": _PR_NUMBER}, {"number": 88}],
        ),
        _make_run(
            306,
            head_sha="sha-other-fork-sibling",
            created_at="2026-12-22T13:59:00Z",
            pull_requests=[],
        ),
    ]
    open_pulls_pages = [
        [
            {"number": _PR_NUMBER, "head": {"sha": "sha-new", "repo": {"full_name": _HEAD_REPO}}},
            {"number": 88, "head": {"sha": "sha-sibling-p1", "repo": {"full_name": _HEAD_REPO}}},
            {"number": 77, "head": {"sha": "sha-other-fork-sibling", "repo": {"full_name": "other/verl-omni"}}},
        ],
        [
            {"number": 99, "head": {"sha": "sha-sibling-p2", "repo": {"full_name": _HEAD_REPO}}},
        ],
    ]
    proc, calls = _run_step(
        tmp_path / "closed",
        1,
        {
            "pr": {"state": "closed", "head": {"sha": "sha-new"}, "labels": [{"name": "ready-for-ci"}]},
            "pr_headers": ["Date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "open_pulls_pages": open_pulls_pages,
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "closed"},
    )
    assert proc.returncode == 0, proc.stderr
    assert _cancelled_ids(calls) == [301, 302, 306]

    reopened_proc, reopened_calls = _run_step(
        tmp_path / "already-reopened",
        1,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "pr_headers": ["Date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "closed"},
    )
    assert reopened_proc.returncode == 0
    assert _cancelled_ids(reopened_calls) == []


@pytest.mark.parametrize(
    ("live_labels", "expected_cancelled", "expect_runs_queried"),
    [
        (["documentation", "bug"], [401, 402, 403, 404], True),
        (["L3-nightly-ci"], [401, 404], True),
        (["ci-doc"], [401, 402, 404], True),
        (["ready-for-ci"], [402, 404], True),
        (["ci-core"], [402, 404], True),
        (["ci-core", "ci-npu-e2e"], [402, 404], True),
        (["ready-for-ci", "L3-nightly-ci"], [404], True),
        (["L4-npu-ci"], [401, 402], True),
        (["ready-for-ci", "L4-npu-ci"], [402], True),
        (["ready-for-ci", "L3-nightly-ci", "L4-npu-ci"], [], False),
    ],
)
def test_step2_unlabeled_converges_from_live_labels(
    tmp_path: Path,
    shell_tools_available: None,
    live_labels: list[str],
    expected_cancelled: list[int],
    expect_runs_queried: bool,
) -> None:
    runs = [
        _make_run(401, path=".github/workflows/pr-ci.yml", head_sha="sha-new", created_at="2026-12-22T14:00:09Z"),
        _make_run(402, path=".github/workflows/l3_nightly.yml", head_sha="sha-new", created_at="2026-12-22T14:00:07Z"),
        _make_run(403, path=".github/workflows/sanity.yml", head_sha="sha-new", created_at="2026-12-22T14:00:06Z"),
        _make_run(
            404, path=".github/workflows/l4_convergence.yml", head_sha="sha-new", created_at="2026-12-22T14:00:08Z"
        ),
        _make_run(406, path=".github/workflows/pr-ci.yml", head_sha="sha-new", created_at="2026-12-22T14:00:15Z"),
        _make_run(407, path=".github/workflows/pr-ci.yml", head_sha="sha-sib", created_at="2026-12-22T14:00:05Z"),
    ]
    proc, calls = _run_step(
        tmp_path / "case",
        1,
        {
            "pr": {
                "state": "open",
                "head": {"sha": "sha-new"},
                "labels": [{"name": name} for name in live_labels],
            },
            "pr_headers": ["Date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "open_pulls_pages": [[{"number": 88, "head": {"sha": "sha-sib", "repo": {"full_name": _HEAD_REPO}}}]],
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "unlabeled"},
    )
    assert proc.returncode == 0, proc.stderr
    assert _cancelled_ids(calls) == expected_cancelled
    runs_queried = any("/actions/runs?" in call["endpoint"] for call in calls)
    assert runs_queried is expect_runs_queried


@pytest.mark.parametrize(
    ("name", "event_action", "first_pr", "second_pr", "expected_cancelled"),
    [
        (
            "unlabeled-restored-all",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {
                "state": "open",
                "head": {"sha": "sha-new"},
                "labels": [{"name": "ready-for-ci"}, {"name": "L3-nightly-ci"}, {"name": "L4-npu-ci"}],
            },
            [],
        ),
        (
            "unlabeled-restored-pr-ci",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "open", "head": {"sha": "sha-new"}, "labels": [{"name": "ci-core"}]},
            [412, 414],
        ),
        (
            "unlabeled-restored-l3-only",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "open", "head": {"sha": "sha-new"}, "labels": [{"name": "L3-nightly-ci"}]},
            [411, 414],
        ),
        (
            "unlabeled-restored-l4-only",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "open", "head": {"sha": "sha-new"}, "labels": [{"name": "L4-npu-ci"}]},
            [411, 412],
        ),
        (
            "unlabeled-head-moved",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "open", "head": {"sha": "sha-newer"}, "labels": []},
            [],
        ),
        (
            "unlabeled-closed-midflight",
            "unlabeled",
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "closed", "head": {"sha": "sha-new"}, "labels": []},
            [],
        ),
        (
            "closed-reopened-midflight",
            "closed",
            {"state": "closed", "head": {"sha": "sha-new"}, "labels": []},
            {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            [],
        ),
    ],
)
def test_step2_pre_cancel_live_recheck_prevents_stale_cancellation(
    tmp_path: Path,
    shell_tools_available: None,
    name: str,
    event_action: str,
    first_pr: dict[str, Any],
    second_pr: dict[str, Any],
    expected_cancelled: list[int],
) -> None:
    runs = [
        _make_run(411, path=".github/workflows/pr-ci.yml", head_sha="sha-new", created_at="2026-12-22T14:00:10Z"),
        _make_run(412, path=".github/workflows/l3_nightly.yml", head_sha="sha-new", created_at="2026-12-22T14:00:10Z"),
        _make_run(413, path=".github/workflows/sanity.yml", head_sha="sha-new", created_at="2026-12-22T14:00:10Z"),
        _make_run(
            414, path=".github/workflows/l4_convergence.yml", head_sha="sha-new", created_at="2026-12-22T14:00:10Z"
        ),
    ]
    proc, calls = _run_step(
        tmp_path / name,
        1,
        {
            "pr_responses": [first_pr, second_pr],
            "pr_headers": ["Date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": event_action},
    )
    assert proc.returncode == 0, proc.stderr
    assert _cancelled_ids(calls) == expected_cancelled


@pytest.mark.parametrize(
    ("name", "live_state", "live_head"),
    [("moved", "open", "sha-newer"), ("closed", "closed", "sha-new")],
)
def test_step2_unlabeled_skips_when_pr_moved_or_closed(
    tmp_path: Path,
    shell_tools_available: None,
    name: str,
    live_state: str,
    live_head: str,
) -> None:
    runs = [
        _make_run(451, path=".github/workflows/gpu_smoke.yml", head_sha="sha-new", created_at="2026-12-22T14:00:05Z")
    ]
    proc, calls = _run_step(
        tmp_path / name,
        1,
        {
            "pr": {"state": live_state, "head": {"sha": live_head}, "labels": []},
            "pr_headers": ["Date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "unlabeled"},
    )
    assert proc.returncode == 0, proc.stderr
    assert _cancelled_ids(calls) == []


def test_step2_http_date_parsing_and_fail_closed_guards(tmp_path: Path, shell_tools_available: None) -> None:
    runs = [_make_run(501, head_sha="sha-new", created_at="2026-12-22T14:00:05Z")]

    lowercase_proc, lowercase_calls = _run_step(
        tmp_path / "lowercase-date",
        1,
        {
            "pr": {
                "state": "closed",
                "head": {"sha": "sha-new"},
                "body": "Date: Mon, 01 Jan 2024 00:00:00 GMT",
                "labels": [],
            },
            "pr_headers": ["x-test: 1", "date: Tue, 22 Dec 2026 14:00:10 GMT"],
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "closed"},
    )
    assert lowercase_proc.returncode == 0, lowercase_proc.stderr
    assert _cancelled_ids(lowercase_calls) == [501]

    for name, headers in (
        ("missing-date", ["x-test: 1"]),
        ("empty-date", ["Date:   "]),
        ("malformed-date", ["Date: not-a-real-date"]),
    ):
        bad_proc, bad_calls = _run_step(
            tmp_path / name,
            1,
            {
                "pr": {"state": "closed", "head": {"sha": "sha-new"}, "labels": []},
                "pr_headers": headers,
                "runs_by_status": {"queued": [{"workflow_runs": runs}]},
            },
            {"EVENT_ACTION": "closed"},
        )
        assert bad_proc.returncode == 1
        assert _cancelled_ids(bad_calls) == []

    unknown_proc, unknown_calls = _run_step(
        tmp_path / "unknown-action",
        1,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "runs_by_status": {"queued": [{"workflow_runs": runs}]},
        },
        {"EVENT_ACTION": "edited"},
    )
    assert unknown_proc.returncode == 1
    assert "Unsupported pull_request_target action: edited" in unknown_proc.stdout
    assert _cancelled_ids(unknown_calls) == []


def _posted_statuses(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"endpoint": call["endpoint"], **call["fields"]}
        for call in calls
        if call["method"] == "POST" and "/statuses/" in call["endpoint"]
    ]


@pytest.mark.parametrize(
    ("live_labels", "expected_state", "expected_description"),
    [
        ([], "pending", "Waiting for a maintainer to add ready-for-ci or a CI label"),
        (["bug", "documentation"], "pending", "Waiting for a maintainer to add ready-for-ci or a CI label"),
        (["L3-nightly-ci"], "pending", "Waiting for a maintainer to add ready-for-ci or a CI label"),
        (["L4-npu-ci"], "pending", "Waiting for a maintainer to add ready-for-ci or a CI label"),
        (["L3-nightly-ci", "L4-npu-ci"], "pending", "Waiting for a maintainer to add ready-for-ci or a CI label"),
        (["ready-for-ci"], "success", "CI opt-in label applied (ready-for-ci)"),
        (["READY-FOR-CI"], "success", "CI opt-in label applied (ready-for-ci)"),
        (["ci-core"], "success", "CI opt-in label applied (ci-core)"),
        (["ci-e2e-omni"], "success", "CI opt-in label applied (ci-e2e-omni)"),
        (["ci-e2e-diffusion"], "success", "CI opt-in label applied (ci-e2e-diffusion)"),
        (["ci-npu"], "success", "CI opt-in label applied (ci-npu)"),
        (["ci-npu-core"], "success", "CI opt-in label applied (ci-npu-core)"),
        (["ci-npu-e2e"], "success", "CI opt-in label applied (ci-npu-e2e)"),
        (["ci-doc"], "success", "CI opt-in label applied (ci-doc)"),
        (["CI-DOC"], "success", "CI opt-in label applied (ci-doc)"),
        (["ci-doc", "ready-for-ci"], "success", "CI opt-in label applied (ready-for-ci)"),
        (["L3-nightly-ci", "ci-core"], "success", "CI opt-in label applied (ci-core)"),
    ],
)
def test_sync_ci_status_posts_expected_state_for_live_labels(
    tmp_path: Path,
    shell_tools_available: None,
    live_labels: list[str],
    expected_state: str,
    expected_description: str,
) -> None:
    proc, calls = _run_step(
        tmp_path / "sync",
        0,
        {
            "pr": {
                "state": "open",
                "head": {"sha": "sha-new"},
                "labels": [{"name": name} for name in live_labels],
            }
        },
        {},
        job_name="sync_ci_status",
    )
    assert proc.returncode == 0, proc.stderr
    statuses = _posted_statuses(calls)
    assert statuses == [
        {
            "endpoint": f"repos/{_REPO}/statuses/sha-new",
            "state": expected_state,
            "context": "ci/label-gate",
            "description": expected_description,
            "target_url": f"https://github.com/{_REPO}/blob/main/docs/contributing/ci_cd.md#test-ci-starts-only-after-a-maintainer-opts-in",
        }
    ]
    assert len(statuses[0]["description"]) <= 140


@pytest.mark.parametrize(
    ("name", "live_state", "live_head"),
    [("stale-head", "open", "sha-newer"), ("closed-pr", "closed", "sha-new")],
)
def test_sync_ci_status_skips_closed_or_stale_pr(
    tmp_path: Path,
    shell_tools_available: None,
    name: str,
    live_state: str,
    live_head: str,
) -> None:
    proc, calls = _run_step(
        tmp_path / name,
        0,
        {"pr": {"state": live_state, "head": {"sha": live_head}, "labels": []}},
        {},
        job_name="sync_ci_status",
    )
    assert proc.returncode == 0, proc.stderr
    assert _posted_statuses(calls) == []


def test_sync_ci_status_fails_fast_on_missing_sha_or_api_errors(tmp_path: Path, shell_tools_available: None) -> None:
    missing_sha_proc, missing_sha_calls = _run_step(
        tmp_path / "missing-sha",
        0,
        {"pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []}},
        {"HEAD_SHA": ""},
        job_name="sync_ci_status",
    )
    assert missing_sha_proc.returncode == 1
    assert "::error::Missing pull request head SHA" in missing_sha_proc.stdout
    assert missing_sha_calls == []

    pr_err_proc, pr_err_calls = _run_step(
        tmp_path / "pr-err",
        0,
        {"pr_error": "gh: Internal Server Error (HTTP 500)"},
        {},
        job_name="sync_ci_status",
    )
    assert pr_err_proc.returncode == 1
    assert "::error::Failed to fetch pull request #42 state." in pr_err_proc.stdout
    assert _posted_statuses(pr_err_calls) == []

    status_err_proc, _ = _run_step(
        tmp_path / "status-err",
        0,
        {
            "pr": {"state": "open", "head": {"sha": "sha-new"}, "labels": []},
            "status_error": "gh: Resource not accessible by integration (HTTP 403)",
        },
        {},
        job_name="sync_ci_status",
    )
    assert status_err_proc.returncode == 1
    assert "::error::Failed to post ci/label-gate status (pending) on sha-new" in status_err_proc.stdout
