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

"""Exercise PR lint and accelerator workflow policies."""

import re
from fnmatch import fnmatch
from pathlib import Path
from shlex import split

import pytest
import yaml

SANITY_DIR = Path(__file__).resolve().parent
ROOT = SANITY_DIR.parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
LINT_WORKFLOW = "pr-lint.yml"
AUTO_LINT_LABEL = "auto-lint"
READY_FOR_CI_LABEL = "ready-for-ci"

_GHA_TOKEN_RE = re.compile(r"\s*(?:(\|\||&&|==|!=|[(),!])|'([^']*)'|([A-Za-z_][A-Za-z0-9_.*-]*))")


def _tokenize_gha_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        match = _GHA_TOKEN_RE.match(expr, pos)
        if not match:
            raise AssertionError(f"Unsupported GitHub Actions expression syntax near {expr[pos:]!r}")
        op, string, ident = match.groups()
        if op is not None:
            tokens.append(("OP", op))
        elif string is not None:
            tokens.append(("STR", string))
        else:
            tokens.append(("IDENT", ident))
        pos = match.end()
    return tokens


def _gha_equals(left: object, right: object) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.lower() == right.lower()
    return left == right


def _eval_gha_if(
    expr: str,
    *,
    action: str,
    labels: tuple[str, ...],
    event_label: str = "",
    bypass_label_gate: bool | None = None,
) -> bool:
    tokens = _tokenize_gha_expr(expr)
    env: dict[str, object] = {
        "true": True,
        "false": False,
        "inputs.bypass_label_gate": bypass_label_gate,
        "github.event.action": action,
        "github.event.label.name": event_label,
        "github.event.pull_request.labels.*.name": list(labels),
    }
    pos = 0

    def peek() -> tuple[str, str] | None:
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected: str | None = None) -> tuple[str, str]:
        nonlocal pos
        if pos >= len(tokens):
            raise AssertionError(f"Unexpected end of expression in {expr!r}")
        token = tokens[pos]
        if expected is not None and token[1] != expected:
            raise AssertionError(f"Expected {expected!r}, got {token!r} in {expr!r}")
        pos += 1
        return token

    def parse_or() -> object:
        val = parse_and()
        while peek() == ("OP", "||"):
            consume("||")
            rhs = parse_and()
            val = bool(val) or bool(rhs)
        return val

    def parse_and() -> object:
        val = parse_eq()
        while peek() == ("OP", "&&"):
            consume("&&")
            rhs = parse_eq()
            val = bool(val) and bool(rhs)
        return val

    def parse_eq() -> object:
        val = parse_unary()
        while peek() in {("OP", "=="), ("OP", "!=")}:
            op = consume()[1]
            rhs = parse_unary()
            eq = _gha_equals(val, rhs)
            val = eq if op == "==" else not eq
        return val

    def parse_unary() -> object:
        if peek() == ("OP", "!"):
            consume("!")
            return not bool(parse_unary())
        return parse_primary()

    def parse_primary() -> object:
        kind, value = consume()
        if kind == "OP" and value == "(":
            inner = parse_or()
            consume(")")
            return inner
        if kind == "STR":
            return value
        if kind == "IDENT":
            if peek() == ("OP", "("):
                return parse_call(value)
            if value not in env:
                raise AssertionError(f"Unknown context key {value!r} in {expr!r}")
            return env[value]
        raise AssertionError(f"Unexpected token {(kind, value)!r} in {expr!r}")

    def parse_call(name: str) -> object:
        consume("(")
        args = [parse_or()]
        while peek() == ("OP", ","):
            consume(",")
            args.append(parse_or())
        consume(")")
        if name == "contains" and len(args) == 2:
            haystack, needle = args
            if isinstance(haystack, list):
                return any(_gha_equals(item, needle) for item in haystack)
            if isinstance(haystack, str) and isinstance(needle, str):
                return needle.lower() in haystack.lower()
            raise AssertionError(f"Unsupported contains() args {args!r}")
        if name == "join" and len(args) == 2:
            items, sep = args
            if isinstance(items, list) and isinstance(sep, str):
                return sep.join(str(item) for item in items)
            raise AssertionError(f"Unsupported join() args {args!r}")
        raise AssertionError(f"Unsupported function call {name}({len(args)} args) in {expr!r}")

    result = parse_or()
    if pos != len(tokens):
        raise AssertionError(f"Trailing tokens {tokens[pos:]!r} in {expr!r}")
    return bool(result)


def _workflow(name: str) -> dict:
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_lint_uses_persistent_auto_lint_label() -> None:
    lint = _workflow(LINT_WORKFLOW)
    assert set(lint["on"]["pull_request"]["types"]) == {"opened", "labeled", "synchronize", "reopened"}
    bypass_input = lint["on"]["workflow_call"]["inputs"]["bypass_label_gate"]
    assert bypass_input["type"] == "boolean"
    assert bypass_input["default"] == "false"
    assert "concurrency" not in lint

    lint_job = lint["jobs"]["lint"]
    assert "concurrency" in lint_job
    lint_if = lint_job["if"]
    lint_cases = [
        ("labeled", ("ci-core",), "ci-core", True, True),
        ("labeled", (), "", True, True),
        ("labeled", (AUTO_LINT_LABEL,), AUTO_LINT_LABEL, None, True),
        ("labeled", (READY_FOR_CI_LABEL,), READY_FOR_CI_LABEL, None, True),
        ("labeled", (AUTO_LINT_LABEL, "bug"), "bug", None, False),
        ("labeled", (READY_FOR_CI_LABEL, "bug"), "bug", None, False),
        ("labeled", ("ci-core",), "ci-core", None, False),
        ("synchronize", (AUTO_LINT_LABEL,), "", None, True),
        ("synchronize", (AUTO_LINT_LABEL, READY_FOR_CI_LABEL), "", None, True),
        ("synchronize", (READY_FOR_CI_LABEL,), "", None, False),
        ("reopened", (AUTO_LINT_LABEL,), "", None, True),
        ("reopened", (READY_FOR_CI_LABEL,), "", None, False),
        ("opened", (AUTO_LINT_LABEL,), "", None, True),
        ("opened", (READY_FOR_CI_LABEL,), "", None, False),
        ("opened", (), "", None, False),
    ]
    for action, labels, event_label, bypass, expected in lint_cases:
        assert (
            _eval_gha_if(
                lint_if,
                action=action,
                labels=labels,
                event_label=event_label,
                bypass_label_gate=bypass,
            )
            is expected
        ), (action, labels, event_label, bypass)

    drop_labels = _workflow("drop-ci-labels.yml")
    drop_run = drop_labels["jobs"]["drop_label"]["steps"][0]["run"]
    assert 'select(contains("ci"))' in drop_run
    assert "ci" not in AUTO_LINT_LABEL
    assert "ci" in READY_FOR_CI_LABEL


def test_lint_workflow_collects_every_checker_regression_module() -> None:
    steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    regression = next(step["run"] for step in steps if step.get("name") == "Exercise checker regressions")
    patterns = [argument for argument in split(regression) if argument.startswith("tests/")]
    suites = {
        SANITY_DIR / name
        for name in (
            "test_ci_policy.py",
            "test_pr_lint.py",
            "test_ast_rules.py",
            "test_comments.py",
            "test_example_recipes.py",
        )
    }
    for suite in suites:
        assert suite.is_file(), suite
        relative = suite.relative_to(ROOT).as_posix()
        assert any(fnmatch(relative, pattern) for pattern in patterns), relative


def test_pr_lint_checker_is_wired_into_local_hook_and_lint_workflow() -> None:
    config = yaml.load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    hook = next(hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "check-pr-lint")
    entry = split(hook["entry"])
    assert entry == ["python", "tests/special_sanity/check_pr_lint.py"]
    assert (ROOT / entry[-1]).is_file()
    lint_steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    lint_step = next(step for step in lint_steps if step.get("name") == "Run pre-commit lint hooks")
    lint_run = split(lint_step["run"])
    assert hook["id"] in lint_run
    assert set(lint_step["env"]) == {"BASE_SHA", "HEAD_SHA"}


@pytest.mark.parametrize(
    ("workflow", "accelerator_job"), [("gpu_smoke.yml", "setup_runner"), ("npu_smoke.yml", "npu_smoke")]
)
def test_accelerator_jobs_wait_for_lint(workflow: str, accelerator_job: str) -> None:
    jobs = _workflow(workflow)["jobs"]
    assert jobs["pr_lint"]["uses"] == f"./.github/workflows/{LINT_WORKFLOW}"
    assert jobs["pr_lint"]["with"]["bypass_label_gate"] == "true"
    assert "pr_lint" in jobs[accelerator_job]["needs"]
    assert "needs.pr_lint.result == 'success'" in jobs[accelerator_job]["if"]


def test_lint_workflow_runs_fast_native_sanity_hooks() -> None:
    steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    lint_run = next(step["run"] for step in steps if step.get("name") == "Run pre-commit lint hooks")
    for hook in (
        "check-pr-lint",
        "ruff",
        "ruff-format",
        "check-license",
        "validate-structure",
        "check-device-api-usage",
        "check-dataproto-usage",
        "check-naming-conventions",
        "compileall",
    ):
        assert hook in lint_run


def test_ci_workflow_safety_and_coverage_guards() -> None:
    lint = _workflow(LINT_WORKFLOW)
    lint_hooks = next(
        step["run"] for step in lint["jobs"]["lint"]["steps"] if step.get("name") == "Run pre-commit lint hooks"
    )
    assert "status=0" in lint_hooks
    assert 'exit "$status"' in lint_hooks

    gpu_smoke = _workflow("gpu_smoke.yml")
    gpu_pr_lint_if = gpu_smoke["jobs"]["pr_lint"]["if"]
    for label in ("ready-for-ci", "ci-core", "ci-e2e-omni", "ci-e2e-diffusion"):
        assert label in gpu_pr_lint_if

    sanity = _workflow("sanity.yml")
    sanity_install = next(
        step["run"]
        for step in sanity["jobs"]["sanity"]["steps"]
        if step.get("name") == "Install the current repository"
    )
    assert "ruff==0.12.2" in sanity_install

    cpu_tests = _workflow("cpu_unit_tests.yml")
    for event_name in ("push", "pull_request"):
        assert "tests/special_e2e/check_diffusion_numerical_health.py" in cpu_tests["on"][event_name]["paths"]


@pytest.mark.parametrize(
    ("workflow", "auth_job", "runner_job"),
    [
        ("gpu_smoke.yml", "authorize", "gpu_smoke"),
        ("l3_nightly.yml", "setup", "l3_nightly_tests"),
    ],
)
def test_gpu_workflows_gate_pr_triggers_on_approver_allowlist(
    workflow: str, auth_job: str, runner_job: str
) -> None:
    wf = _workflow(workflow)
    assert "pull_request_target" in wf["on"]
    assert "pull_request" not in wf["on"]
    assert wf["on"]["pull_request_target"]["types"] == ["labeled"]

    for perm_value in wf["permissions"].values():
        assert perm_value == "read"

    first_step = wf["jobs"][auth_job]["steps"][0]
    assert first_step["name"] == "Authorize GPU CI trigger"
    assert first_step["env"]["ACTOR"] == "${{ github.actor }}"
    assert first_step["env"]["APPROVERS"] == "${{ vars.GPU_CI_APPROVERS }}"

    checkout_step = wf["jobs"][runner_job]["steps"][0]
    assert checkout_step["uses"].startswith("actions/checkout@")
    assert "github.event.pull_request.head.repo.full_name" in checkout_step["with"]["repository"]
    assert "github.event.pull_request.head.sha" in checkout_step["with"]["ref"]

    if workflow == "gpu_smoke.yml":
        auth_steps = wf["jobs"]["authorize"]["steps"]
        assert all(not step.get("uses", "").startswith("actions/checkout@") for step in auth_steps)
        assert "authorize" in wf["jobs"]["pr_lint"]["needs"]
        assert "needs.authorize.result == 'success'" in wf["jobs"]["pr_lint"]["if"]
        assert "authorize" in wf["jobs"]["setup_runner"]["needs"]
        assert "needs.authorize.result == 'success'" in wf["jobs"]["setup_runner"]["if"]
        assert "github.event.pull_request.number" in wf["concurrency"]["group"]
