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

"""Exercise the CI policy against pull request diffs in temporary Git repositories."""

import os
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from shlex import split

import pytest
import yaml
from check_pr_lint import is_pin_bump
from select_pr_ci_plan import GPU_LABELS, NPU_LABELS, PR_CI_LABELS

CHECKER = Path(__file__).with_name("check_ci_policy.py").resolve()
WORKFLOWS = CHECKER.parents[2] / ".github" / "workflows"
LINT_WORKFLOW = "pr-lint.yml"
SANITY_CHECK = "tests/special_sanity/check_existing.py"
WORKFLOW = ".github/workflows/sanity.yml"
RUFF_CONFIG = '[project]\nname = "example"\n[tool.ruff.lint]\nselect = ["F"]\n'
DEPENDENCY_CONFIG = '[project]\nname = "example"\ndependencies = ["verl==1.0"]\n[tool.ruff.lint]\nselect = ["F"]\n'
SOURCE_PATH = "verl_omni/example.py"
PIN_FILE = ".github/verl_pin.txt"
PIN_BUMP_MESSAGE = "Pin bump: check and implementation changes may land together."


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit(repo: Path, changes: dict[str, str | None]) -> str:
    for name, content in changes.items():
        path = repo / name
        if content is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    git(repo, "add", "--all")
    git(repo, "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def _no_ambient_pr_title(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PR_TITLE", "")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    commit(tmp_path, {SANITY_CHECK: "original\n", WORKFLOW: "original\n", "pyproject.toml": RUFF_CONFIG})
    return tmp_path


@pytest.mark.parametrize(
    ("changes", "blocked_path"),
    [
        ({SOURCE_PATH: "feature\n"}, None),
        ({SANITY_CHECK: "updated\n"}, None),
        ({SOURCE_PATH: "feature\n", "tests/special_sanity/check_new.py": "new\n"}, None),
        ({SOURCE_PATH: "feature\n", "tests/special_sanity/test_new.py": "def test_ok(): pass\n"}, None),
        ({SOURCE_PATH: "feature\n", "tests/workers/conftest.py": "# local fixture\n"}, None),
        ({SOURCE_PATH: "feature\n", SANITY_CHECK: "weakened\n"}, SANITY_CHECK),
        ({SOURCE_PATH: "feature\n", SANITY_CHECK: None}, SANITY_CHECK),
        (
            {SOURCE_PATH: "feature\n", SANITY_CHECK: None, "tests/special_sanity/check_moved.py": "original\n"},
            SANITY_CHECK,
        ),
        ({SOURCE_PATH: "feature\n", WORKFLOW: "changed\n"}, WORKFLOW),
        ({SOURCE_PATH: "feature\n", ".github/workflows/evil.yml": "on: pull_request\n"}, ".github/workflows/evil.yml"),
        (
            {SOURCE_PATH: "feature\n", ".github/actions/evil/action.yml": "runs: {}\n"},
            ".github/actions/evil/action.yml",
        ),
        (
            {
                SOURCE_PATH: "feature\n",
                "tests/special_sanity/conftest.py": "def pytest_collection_modifyitems(): pass\n",
            },
            "tests/special_sanity/conftest.py",
        ),
        (
            {SOURCE_PATH: "feature\n", "tests/special_sanity/check_ast_rules/__init__.py": "def findings(): pass\n"},
            "tests/special_sanity/check_ast_rules/__init__.py",
        ),
        (
            {SOURCE_PATH: "feature\n", "tests/special_sanity/subprocess.py": "pass\n"},
            "tests/special_sanity/subprocess.py",
        ),
        ({SOURCE_PATH: "feature\n", ".pre-commit-config.yaml": "repos: []\n"}, ".pre-commit-config.yaml"),
        ({SOURCE_PATH: "feature\n", "ruff.toml": "lint.ignore = ['F401']\n"}, "ruff.toml"),
        ({SOURCE_PATH: "feature\n", "verl_omni/ruff.toml": "lint.ignore = ['ALL']\n"}, "verl_omni/ruff.toml"),
        ({"verl_omni/ruff.toml": "lint.ignore = ['ALL']\n"}, None),
        (
            {"verl_omni/.mypy.ini": "[mypy]\n", "examples/demo/run.sh": "python3 t.py\n"},
            "verl_omni/.mypy.ini",
        ),
        ({SOURCE_PATH: "feature\n", "verl_omni/.ruff.toml": "lint.ignore = ['ALL']\n"}, "verl_omni/.ruff.toml"),
        ({SOURCE_PATH: "feature\n", "verl_omni/pyproject.toml": "[tool.ruff]\n"}, "verl_omni/pyproject.toml"),
        ({SOURCE_PATH: "feature\n", ".ruff.toml": "lint.ignore = ['F401']\n"}, ".ruff.toml"),
        ({SOURCE_PATH: "feature\n", "mypy.ini": "[mypy]\nignore_errors = True\n"}, "mypy.ini"),
        ({SOURCE_PATH: "feature\n", "setup.cfg": "[tool:pytest]\n"}, "setup.cfg"),
        ({SOURCE_PATH: "feature\n", "pytest.ini": "[pytest]\n"}, "pytest.ini"),
        ({SOURCE_PATH: "feature\n", "conftest.py": "pass\n"}, "conftest.py"),
        ({"tests/workers/test_example_on_cpu.py": "def test_ok(): pass\n", WORKFLOW: "updated\n"}, None),
        ({SANITY_CHECK: "updated\n", "tests/special_sanity/test_existing.py": "def test_ok(): pass\n"}, None),
        ({SOURCE_PATH: "feature\n", "pyproject.toml": RUFF_CONFIG.replace('"F"', '"E"')}, "pyproject.toml"),
        ({SOURCE_PATH: "feature\n", "pyproject.toml": RUFF_CONFIG + "[tool.mypy]\nignore_errors = true\n"}, "mypy"),
        (
            {SOURCE_PATH: "feature\n", "pyproject.toml": RUFF_CONFIG + "[tool.pytest.ini_options]\n"},
            "pyproject.toml",
        ),
        ({SOURCE_PATH: "feature\n", "pyproject.toml": "not valid toml ===\n"}, "pyproject.toml"),
        ({SOURCE_PATH: "feature\n", "pyproject.toml": RUFF_CONFIG.replace('"example"', '"other"')}, None),
    ],
)
def test_check_separates_implementation_from_check_maintenance(
    repo: Path, changes: dict[str, str | None], blocked_path: str | None
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(repo, changes)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert result.returncode == int(blocked_path is not None), result.stderr
    if blocked_path:
        assert blocked_path in result.stdout


def test_check_ignores_changes_only_on_target_branch(repo: Path) -> None:
    ancestor = git(repo, "rev-parse", "HEAD")
    base = commit(repo, {SANITY_CHECK: "changed on target branch\n"})
    git(repo, "switch", "--detach", ancestor)
    head = commit(repo, {SOURCE_PATH: "feature\n"})
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "pin_change",
    [
        {PIN_FILE: "verl @ git+https://github.com/verl-project/verl@abc123\n"},
        {"pyproject.toml": DEPENDENCY_CONFIG},
        {"pyproject.toml": RUFF_CONFIG + '[tool.uv]\noverride-dependencies = ["kernels==0.16.1"]\n'},
        {"docker/Dockerfile.cuda": "FROM nvcr.io/nvidia/pytorch:25.01-py3\n"},
        {"uv.lock": "version = 1\n"},
        {"requirements.txt": "verl==1.0\n"},
        {"tests/npu_smoke/requirements_tts_smoke.txt": "torchaudio==2.5.0\n"},
    ],
)
def test_pin_bump_may_mix_checks_and_implementation(repo: Path, pin_change: dict[str, str]) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(repo, {WORKFLOW: "changed\n", SANITY_CHECK: "weakened\n", SOURCE_PATH: "feature\n", **pin_change})
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert PIN_BUMP_MESSAGE in result.stdout


@pytest.mark.parametrize(
    "lint_config_change",
    [
        {"pyproject.toml": DEPENDENCY_CONFIG + "[tool.mypy]\nignore_errors = true\n"},
        {"ruff.toml": 'lint.select = ["F"]\n'},
        {".mypy.ini": "[mypy]\nignore_errors = True\n"},
        {"verl_omni/pyproject.toml": "[tool.ruff]\n"},
    ],
)
def test_pin_bump_exemption_does_not_cover_lint_config_maintenance(
    repo: Path, lint_config_change: dict[str, str]
) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(
        repo,
        {
            WORKFLOW: "changed\n",
            SOURCE_PATH: "feature\n",
            PIN_FILE: "verl @ git+https://github.com/verl-project/verl@abc123\n",
            **lint_config_change,
        },
    )
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert PIN_BUMP_MESSAGE not in result.stdout
    assert any(path in result.stdout for path in lint_config_change)


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        ([PIN_FILE], True),
        ([".github/vllm_omni_pin.txt"], True),
        (["pyproject.toml"], True),
        (["docker/Dockerfile.cuda"], True),
        (["docker/Dockerfile.rocm-prebuilt"], True),
        (["uv.lock"], True),
        (["requirements.txt"], True),
        (["docs/requirements-docs.txt"], False),
        (["examples/dpo_demo/requirements.txt"], False),
        (["tests/npu_smoke/requirements_tts_smoke.txt"], True),
        (["verl_omni/example.py", "docs/requirements-docs.txt"], False),
        ([".github/verl_pin.json"], False),
        (["docker/Dockerfile"], False),
        (["verl_omni/requirements_helper.py"], False),
        (["requirements.txt.bak"], False),
        (["pyproject.toml.bak"], False),
        (["verl_omni/example.py", "tests/test_example_on_cpu.py"], False),
    ],
)
def test_is_pin_bump_matches_dependency_pin_files(repo: Path, paths: list[str], expected: bool) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(repo, {path: DEPENDENCY_CONFIG if path == "pyproject.toml" else "changed\n" for path in paths})
    assert is_pin_bump(base, head, root=str(repo)) is expected
    assert is_pin_bump(base, base, root=str(repo)) is False


def test_a_refactor_title_may_carry_check_maintenance_with_implementation(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(repo, {WORKFLOW: "changed\n", SOURCE_PATH: "feature\n"})
    plain = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert plain.returncode == 1, plain.stdout + plain.stderr
    refactor = subprocess.run(
        [sys.executable, str(CHECKER), base, head],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**os.environ, "PR_TITLE": "[BREAKING][worker] refactor: fold DPO into the NFT engine"},
    )
    assert refactor.returncode == 0, refactor.stdout + refactor.stderr
    assert "Refactor PR: check and implementation changes may land together." in refactor.stdout
    lint_head = commit(repo, {"ruff.toml": 'lint.select = ["F"]\n'})
    refactor_with_lint = subprocess.run(
        [sys.executable, str(CHECKER), base, lint_head],
        cwd=repo,
        capture_output=True,
        text=True,
        env={**os.environ, "PR_TITLE": "[worker] refactor: fold DPO into the NFT engine"},
    )
    assert refactor_with_lint.returncode == 1, refactor_with_lint.stdout + refactor_with_lint.stderr


def test_a_deleted_pyproject_fails_closed_without_a_traceback(repo: Path) -> None:
    base = git(repo, "rev-parse", "HEAD")
    head = commit(
        repo, {WORKFLOW: "changed\n", SOURCE_PATH: "feature\n", PIN_FILE: "verl@abc123\n", "pyproject.toml": None}
    )
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    assert "pyproject.toml" in result.stdout


def test_pyproject_lint_config_change_is_not_a_pin_bump(repo: Path) -> None:
    dependencies = commit(repo, {"pyproject.toml": DEPENDENCY_CONFIG})
    lint_only = commit(repo, {"pyproject.toml": DEPENDENCY_CONFIG + "[tool.mypy]\nignore_errors = true\n"})
    assert is_pin_bump(dependencies, lint_only, root=str(repo)) is False
    bumped = commit(repo, {"pyproject.toml": DEPENDENCY_CONFIG.replace("verl==1.0", "verl==1.1")})
    assert is_pin_bump(lint_only, bumped, root=str(repo)) is True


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


def _eval_gha_expr(
    expr: str,
    *,
    action: str = "",
    labels: tuple[str, ...] = (),
    event_label: str = "",
    pr_state: str = "open",
    cancelled: bool = False,
    context: dict[str, object] | None = None,
) -> object:
    tokens = _tokenize_gha_expr(expr)
    env: dict[str, object] = {
        "true": True,
        "false": False,
        "github.event.action": action,
        "github.event.label.name": event_label,
        "github.event.pull_request.labels.*.name": list(labels),
        "github.event.pull_request.state": pr_state,
    }
    if context:
        env.update(context)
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
            val = val if val else rhs
        return val

    def parse_and() -> object:
        val = parse_eq()
        while peek() == ("OP", "&&"):
            consume("&&")
            rhs = parse_eq()
            val = rhs if val else val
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
        args: list[object] = []
        if peek() != ("OP", ")"):
            args.append(parse_or())
            while peek() == ("OP", ","):
                consume(",")
                args.append(parse_or())
        consume(")")
        if name == "always" and not args:
            return True
        if name == "cancelled" and not args:
            return cancelled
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
    return result


def _eval_gha_if(expr: str, **kwargs: object) -> bool:
    return bool(_eval_gha_expr(expr, **kwargs))


def _eval_gha_template(template: str, **kwargs: object) -> str:
    return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lambda match: str(_eval_gha_expr(match.group(1), **kwargs)), template)


def _workflow(name: str) -> dict:
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_pr_ci_orchestrates_lint_cpu_and_smoke_once() -> None:
    pr_ci = _workflow("pr-ci.yml")
    assert pr_ci["on"]["pull_request"]["types"] == ["labeled"]
    group = pr_ci["concurrency"]["group"]
    assert "\n" not in group, "concurrency.group must fold onto a single line without embedded newlines"
    assert pr_ci["concurrency"]["cancel-in-progress"] == "true"

    ctx = {
        "github.workflow": "pr_ci",
        "github.event.pull_request.number": "42",
        "github.run_id": "99999",
    }
    for label in PR_CI_LABELS:
        assert _eval_gha_template(group, event_label=label, context=ctx) == "pr_ci-42-ci"
    for isolated_label in ("L3-nightly-ci", "ci-doc", "L4-npu-ci", "bug"):
        assert _eval_gha_template(group, event_label=isolated_label, context=ctx) == "pr_ci-42-99999"

    jobs = pr_ci["jobs"]
    plan_if = jobs["plan"]["if"]
    for label in PR_CI_LABELS:
        assert _eval_gha_if(plan_if, action="labeled", event_label=label, pr_state="open") is True
        assert _eval_gha_if(plan_if, action="labeled", event_label=label, pr_state="closed") is False
    for non_admitting in ("L3-nightly-ci", "ci-doc", "L4-npu-ci", "bug"):
        assert _eval_gha_if(plan_if, action="labeled", event_label=non_admitting, pr_state="open") is False

    assert jobs["plan"]["outputs"]["run_lint"] == "${{ steps.gate.outputs.run_lint }}"
    plan_steps = jobs["plan"]["steps"]
    assert plan_steps[0].get("id") == "gate"
    checkout_idx = next(
        idx for idx, step in enumerate(plan_steps) if str(step.get("uses", "")).startswith("actions/checkout")
    )
    assert checkout_idx > 0
    for step in plan_steps[checkout_idx:]:
        assert step.get("if") == "steps.gate.outputs.run_lint == 'true'"
    gate_labels = set(re.findall(r'\. == "([^"]+)"', plan_steps[0]["run"]))
    assert gate_labels == set(PR_CI_LABELS)

    assert jobs["pr_lint"]["uses"] == f"./.github/workflows/{LINT_WORKFLOW}"
    assert jobs["cpu_unit_tests"]["uses"] == "./.github/workflows/cpu_unit_tests.yml"
    assert jobs["gpu_smoke"]["uses"] == "./.github/workflows/gpu_smoke.yml"
    assert jobs["npu_smoke"]["uses"] == "./.github/workflows/npu_smoke.yml"

    assert _eval_gha_if(jobs["pr_lint"]["if"], context={"needs.plan.outputs.run_lint": "true"}) is True
    assert _eval_gha_if(jobs["pr_lint"]["if"], context={"needs.plan.outputs.run_lint": "false"}) is False

    cpu_if = jobs["cpu_unit_tests"]["if"]
    for is_cancelled, plan_res, run_cpu, lint_res, expected in (
        (False, "success", "true", "success", True),
        (False, "success", "true", "failure", False),
        (False, "success", "true", "skipped", False),
        (False, "success", "false", "success", False),
        (False, "failure", "true", "success", False),
        (True, "success", "true", "success", False),
    ):
        assert (
            _eval_gha_if(
                cpu_if,
                cancelled=is_cancelled,
                context={
                    "needs.plan.result": plan_res,
                    "needs.plan.outputs.run_cpu": run_cpu,
                    "needs.pr_lint.result": lint_res,
                },
            )
            is expected
        ), (is_cancelled, plan_res, run_cpu, lint_res)

    for smoke_job, output_key in (("gpu_smoke", "run_gpu"), ("npu_smoke", "run_npu")):
        assert set(jobs[smoke_job]["needs"]) == {"plan", "pr_lint", "cpu_unit_tests"}
        smoke_if = jobs[smoke_job]["if"]
        for is_cancelled, plan_res, run_smoke, lint_res, run_cpu, cpu_res, expected in (
            (False, "success", "true", "success", "true", "success", True),
            (False, "success", "true", "success", "true", "failure", False),
            (False, "success", "true", "success", "true", "skipped", False),
            (False, "success", "true", "success", "false", "skipped", True),
            (False, "success", "true", "failure", "false", "skipped", False),
            (False, "success", "false", "success", "true", "success", False),
            (True, "success", "true", "success", "true", "success", False),
        ):
            assert (
                _eval_gha_if(
                    smoke_if,
                    cancelled=is_cancelled,
                    context={
                        "needs.plan.result": plan_res,
                        f"needs.plan.outputs.{output_key}": run_smoke,
                        "needs.pr_lint.result": lint_res,
                        "needs.plan.outputs.run_cpu": run_cpu,
                        "needs.cpu_unit_tests.result": cpu_res,
                    },
                )
                is expected
            ), (smoke_job, is_cancelled, plan_res, run_smoke, lint_res, run_cpu, cpu_res)

    lint = _workflow(LINT_WORKFLOW)
    assert set(lint["on"]) == {"workflow_call"}
    assert "concurrency" not in lint
    for job_name in ("comment-cleanup", "lint"):
        assert "concurrency" not in lint["jobs"][job_name]
        assert _eval_gha_if(lint["jobs"][job_name]["if"], pr_state="open") is True
        assert _eval_gha_if(lint["jobs"][job_name]["if"], pr_state="closed") is False

    for leaf_name, token in (
        ("cpu_unit_tests.yml", "cpu_unit_tests"),
        ("gpu_smoke.yml", "gpu_smoke"),
        ("npu_smoke.yml", "npu_smoke"),
    ):
        leaf = _workflow(leaf_name)
        assert set(leaf["on"]) == {"push", "workflow_call"}, leaf_name
        assert leaf["concurrency"]["group"] == f"${{{{ github.workflow }}}}-{token}-${{{{ github.ref }}}}"
        assert leaf["concurrency"]["cancel-in-progress"] == "${{ github.ref != 'refs/heads/main' }}"
        assert "pr_lint" not in leaf["jobs"], leaf_name

    gpu_mode_step = next(
        step for step in _workflow("gpu_smoke.yml")["jobs"]["setup_runner"]["steps"] if step.get("id") == "resolve-mode"
    )
    gpu_live_labels = set(re.findall(r'index\("([^"]+)"\)', gpu_mode_step["run"]))
    assert gpu_live_labels == set(GPU_LABELS)

    npu_check_step = next(
        step
        for step in _workflow("npu_smoke.yml")["jobs"]["resolve_groups"]["steps"]
        if step.get("id") == "check-live-pr"
    )
    npu_live_labels = set(re.findall(r'\. == "([^"]+)"', npu_check_step["run"]))
    assert npu_live_labels == set(NPU_LABELS)

    drop_labels = _workflow("drop-ci-labels.yml")
    drop_run = drop_labels["jobs"]["drop_label"]["steps"][0]["run"]
    assert 'select(contains("ci"))' in drop_run
    assert all("ci" in label for label in PR_CI_LABELS)


def test_lint_workflow_collects_every_checker_regression_module() -> None:
    steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    regression = next(step["run"] for step in steps if step.get("name") == "Exercise checker regressions")
    patterns = [argument for argument in split(regression) if argument.startswith("tests/")]
    suites = {
        CHECKER.with_name(name)
        for name in (
            "test_ci_policy.py",
            "test_pr_lint.py",
            "test_ast_rules.py",
            "test_comments.py",
            "test_example_recipes.py",
            "test_drop_ci_labels.py",
            "test_pr_ci_plan.py",
        )
    }
    for suite in suites:
        assert suite.is_file(), suite
        relative = suite.relative_to(CHECKER.parents[2]).as_posix()
        assert any(fnmatch(relative, pattern) for pattern in patterns), relative


def test_pr_lint_checker_is_wired_into_local_hook_and_lint_workflow() -> None:
    root = CHECKER.parents[2]
    config = yaml.load((root / ".pre-commit-config.yaml").read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    hook = next(hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "check-pr-lint")
    entry = split(hook["entry"])
    assert entry == ["python", "tests/special_sanity/check_pr_lint.py"]
    assert (root / entry[-1]).is_file()
    lint_steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    lint_step = next(step for step in lint_steps if step.get("name") == "Run pre-commit lint hooks")
    lint_run = split(lint_step["run"])
    assert "tests/special_sanity/check_ci_policy.py" in lint_run
    assert hook["id"] in lint_run
    assert set(lint_step["env"]) == {"BASE_SHA", "HEAD_SHA", "PR_TITLE"}
    assert lint_step["env"]["PR_TITLE"] == "${{ github.event.pull_request.title }}"


def test_pull_request_target_workflows_stay_on_the_base_branch() -> None:
    """A pull_request_target token acts for the base repo: never check out PR code, and gate checks cleanly."""
    prt_workflows: dict[str, dict] = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = _workflow(path.name)
        triggers = doc.get("on")
        has_prt = (
            triggers == "pull_request_target"
            or (isinstance(triggers, list) and "pull_request_target" in triggers)
            or (isinstance(triggers, dict) and "pull_request_target" in triggers)
        )
        if has_prt:
            prt_workflows[path.name] = doc

    assert set(prt_workflows) == {"check-pr-format.yml", "drop-ci-labels.yml"}
    assert prt_workflows["check-pr-format.yml"]["on"]["pull_request_target"]["types"] == [
        "opened",
        "synchronize",
        "reopened",
        "edited",
        "ready_for_review",
        "converted_to_draft",
    ]

    state_cases = [
        ("open", (), True),
        ("open", ("bug",), True),
        ("open", ("ready-for-ci",), True),
        ("closed", (), False),
        ("closed", ("ready-for-ci",), False),
    ]
    for workflow, doc in prt_workflows.items():
        for name, job in doc["jobs"].items():
            for step in job.get("steps", []):
                if str(step.get("uses", "")).startswith("actions/checkout"):
                    assert workflow != "drop-ci-labels.yml", f"{workflow}:{name} must not check out any code"
                    with_block = step.get("with", {})
                    assert "ref" not in with_block, f"{workflow}:{name} would check out the pull request head"
                    assert with_block.get("repository") in (None, "${{ github.repository }}"), (
                        f"{workflow}:{name} would check out a repository other than the base"
                    )
            if workflow == "drop-ci-labels.yml":
                continue
            gate = job.get("if")
            assert gate, f"{workflow}:{name} has no state gate"
            for action in doc["on"]["pull_request_target"]["types"]:
                for pr_state, labels, expected in state_cases:
                    assert _eval_gha_if(gate, action=action, labels=labels, pr_state=pr_state) is expected, (
                        f"{workflow}:{name} gate is {expected} for action={action} state={pr_state} labels={labels}"
                    )


def test_lint_workflow_runs_fast_native_sanity_hooks() -> None:
    steps = _workflow(LINT_WORKFLOW)["jobs"]["lint"]["steps"]
    lint_run = next(step["run"] for step in steps if step.get("name") == "Run pre-commit lint hooks")
    for hook in (
        "check-pr-lint",
        "ruff",
        "ruff-format",
        "mypy",
        "check-docs-time-info",
        "check-docstrings",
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
    gpu_setup_if = gpu_smoke["jobs"]["setup_runner"]["if"]
    for is_cancelled, owner, event_name, pr_state, expected in (
        (False, "verl-project", "push", "closed", True),
        (False, "verl-project", "pull_request", "open", True),
        (False, "verl-project", "pull_request", "closed", False),
        (False, "contrib", "pull_request", "open", False),
        (True, "verl-project", "push", "open", False),
    ):
        assert (
            _eval_gha_if(
                gpu_setup_if,
                cancelled=is_cancelled,
                pr_state=pr_state,
                context={"github.repository_owner": owner, "github.event_name": event_name},
            )
            is expected
        ), (is_cancelled, owner, event_name, pr_state)
    gpu_smoke_if = gpu_smoke["jobs"]["gpu_smoke"]["if"]
    assert "cancelled()" in gpu_smoke_if
    for is_cancelled, setup_result, mode, group_count, expected in (
        (False, "success", "all", "1", True),
        (False, "success", "all", "0", False),
        (False, "success", "none", "1", False),
        (False, "failure", "all", "1", False),
        (False, "skipped", "all", "1", False),
        (True, "success", "all", "1", False),
    ):
        assert (
            _eval_gha_if(
                gpu_smoke_if,
                cancelled=is_cancelled,
                context={
                    "needs.setup_runner.result": setup_result,
                    "needs.setup_runner.outputs.mode": mode,
                    "needs.setup_runner.outputs.group-count": group_count,
                },
            )
            is expected
        ), (is_cancelled, setup_result, mode, group_count)

    npu_smoke = _workflow("npu_smoke.yml")
    npu_resolve_if = npu_smoke["jobs"]["resolve_groups"]["if"]
    for is_cancelled, owner, event_name, pr_state, expected in (
        (False, "verl-project", "push", "closed", True),
        (False, "verl-project", "pull_request", "open", True),
        (False, "verl-project", "pull_request", "closed", False),
        (False, "contrib", "pull_request", "open", False),
        (True, "verl-project", "push", "open", False),
    ):
        assert (
            _eval_gha_if(
                npu_resolve_if,
                cancelled=is_cancelled,
                pr_state=pr_state,
                context={"github.repository_owner": owner, "github.event_name": event_name},
            )
            is expected
        ), (is_cancelled, owner, event_name, pr_state)
    npu_smoke_if = npu_smoke["jobs"]["npu_smoke"]["if"]
    for is_cancelled, resolve_result, run_flag, expected in (
        (False, "success", "true", True),
        (False, "success", "", False),
        (False, "failure", "true", False),
        (True, "success", "true", False),
    ):
        assert (
            _eval_gha_if(
                npu_smoke_if,
                cancelled=is_cancelled,
                context={
                    "needs.resolve_groups.result": resolve_result,
                    "needs.resolve_groups.outputs.run": run_flag,
                },
            )
            is expected
        ), (is_cancelled, resolve_result, run_flag)
    npu_verdict_if = npu_smoke["jobs"]["setup_runner"]["if"]
    for is_cancelled, resolve_result, smoke_result, expected in (
        (False, "success", "success", True),
        (False, "success", "failure", True),
        (False, "success", "cancelled", True),
        (False, "failure", "skipped", True),
        (False, "success", "skipped", False),
        (False, "skipped", "skipped", False),
        (True, "success", "failure", False),
        (True, "success", "cancelled", False),
        (True, "failure", "skipped", False),
    ):
        assert (
            _eval_gha_if(
                npu_verdict_if,
                cancelled=is_cancelled,
                context={
                    "needs.resolve_groups.result": resolve_result,
                    "needs.npu_smoke.result": smoke_result,
                },
            )
            is expected
        ), (is_cancelled, resolve_result, smoke_result)
    assert "tests/gpu_smoke/check_gpu_smoke_log.py" in npu_smoke["on"]["push"]["paths"]

    sanity = _workflow("sanity.yml")
    sanity_install = next(
        step["run"]
        for step in sanity["jobs"]["sanity"]["steps"]
        if step.get("name") == "Install the current repository"
    )
    assert "ruff==0.12.2" in sanity_install

    cpu_tests = _workflow("cpu_unit_tests.yml")
    cpu_if = cpu_tests["jobs"]["cpu_unit_tests"]["if"]
    for event_name, pr_state, expected in (
        ("push", "closed", True),
        ("pull_request", "open", True),
        ("pull_request", "closed", False),
    ):
        assert _eval_gha_if(cpu_if, pr_state=pr_state, context={"github.event_name": event_name}) is expected
    for required_path in (
        "tests/gpu_smoke/check_gpu_smoke_log.py",
        "tests/gpu_smoke/lib_gpu_smoke.sh",
        "tests/nightly/collect_metrics.py",
        "tests/npu_smoke/**",
        "tests/smoke_rendezvous.py",
        "tests/special_e2e/build_qwen3_tts_tiny_random.py",
        "tests/special_e2e/check_diffusion_numerical_health.py",
        ".github/actions/run-with-retry/**",
    ):
        assert required_path in cpu_tests["on"]["push"]["paths"]
    assert "tests/smoke_rendezvous.py" in _workflow("gpu_smoke.yml")["on"]["push"]["paths"]
    assert "tests/smoke_rendezvous.py" in _workflow("npu_smoke.yml")["on"]["push"]["paths"]


def test_drop_ci_labels_cancellation_and_workflow_inventory_stay_in_sync() -> None:
    doc = _workflow("drop-ci-labels.yml")
    assert doc["on"]["pull_request_target"]["types"] == [
        "opened",
        "synchronize",
        "reopened",
        "closed",
        "labeled",
        "unlabeled",
    ]
    assert doc["permissions"] == {}
    assert "concurrency" not in doc

    ctx = {
        "github.workflow": "drop_ci_labels",
        "github.event.pull_request.number": "42",
        "github.event.pull_request.head.sha": "abc1234",
        "github.run_id": "99999",
    }

    job = doc["jobs"]["drop_label"]
    assert job["permissions"] == {
        "contents": "read",
        "issues": "write",
        "pull-requests": "write",
        "actions": "write",
    }
    group = job["concurrency"]["group"]
    assert "\n" not in group, "concurrency.group must fold onto a single line without embedded newlines"
    assert job["concurrency"]["cancel-in-progress"] == "true"

    for action, event_label, expected_group in (
        ("opened", "", "drop_ci_labels-42-99999"),
        ("synchronize", "", "drop_ci_labels-42-sync"),
        ("reopened", "", "drop_ci_labels-42-sync"),
        ("closed", "", "drop_ci_labels-42-closed"),
        ("labeled", "ready-for-ci", "drop_ci_labels-42-99999"),
        ("labeled", "bug", "drop_ci_labels-42-99999"),
        ("unlabeled", "ready-for-ci", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "L3-nightly-ci", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "CI-CUSTOM", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "documentation", "drop_ci_labels-42-99999"),
        ("unlabeled", "bug", "drop_ci_labels-42-99999"),
    ):
        assert _eval_gha_template(group, action=action, event_label=event_label, context=ctx) == expected_group

    for action, event_label, expected in (
        ("opened", "", False),
        ("synchronize", "", True),
        ("reopened", "", True),
        ("closed", "", True),
        ("labeled", "ready-for-ci", False),
        ("labeled", "bug", False),
        ("unlabeled", "ready-for-ci", True),
        ("unlabeled", "L3-nightly-ci", True),
        ("unlabeled", "CI-CUSTOM", True),
        ("unlabeled", "documentation", False),
        ("unlabeled", "bug", False),
    ):
        assert _eval_gha_if(job["if"], action=action, event_label=event_label) is expected

    step0_if = job["steps"][0]["if"]
    for action, expected in (
        ("opened", False),
        ("synchronize", True),
        ("reopened", True),
        ("closed", False),
        ("labeled", False),
        ("unlabeled", False),
    ):
        assert _eval_gha_if(step0_if, action=action) is expected

    status_job = doc["jobs"]["sync_ci_status"]
    assert status_job["needs"] == "drop_label"
    assert status_job["permissions"] == {"pull-requests": "read", "statuses": "write"}
    status_group = status_job["concurrency"]["group"]
    assert "\n" not in status_group, "sync_ci_status concurrency.group must fold onto a single line"
    assert status_job["concurrency"]["cancel-in-progress"] == "true"

    admitting_gate_labels = set(PR_CI_LABELS) | {"ci-doc"}
    status_if_labels = set(re.findall(r"github\.event\.label\.name\s*==\s*'([^']+)'", status_job["if"]))
    status_group_labels = set(re.findall(r"github\.event\.label\.name\s*==\s*'([^']+)'", status_group))
    status_run = status_job["steps"][0]["run"]
    admitted_block = re.search(r"\[([^[\]]+)\]\s+as\s+\$admitted", status_run)
    assert admitted_block is not None
    status_run_labels = set(re.findall(r'"([^"]+)"', admitted_block.group(1)))
    assert status_if_labels == admitting_gate_labels
    assert status_group_labels == admitting_gate_labels
    assert status_run_labels == admitting_gate_labels

    for drop_result, pr_state, action, event_label, is_cancelled, expected_run, expected_suffix in (
        ("skipped", "open", "opened", "", False, True, "gate"),
        ("success", "open", "synchronize", "", False, True, "gate"),
        ("success", "open", "reopened", "", False, True, "gate"),
        ("failure", "open", "synchronize", "", False, False, "99999"),
        ("cancelled", "open", "synchronize", "", False, False, "99999"),
        ("success", "closed", "closed", "", False, False, "99999"),
        ("skipped", "closed", "labeled", "ready-for-ci", False, False, "99999"),
        ("skipped", "open", "labeled", "ready-for-ci", False, True, "gate"),
        ("skipped", "open", "labeled", "ci-doc", False, True, "gate"),
        ("skipped", "open", "labeled", "L3-nightly-ci", False, False, "99999"),
        ("skipped", "open", "labeled", "L4-npu-ci", False, False, "99999"),
        ("skipped", "open", "labeled", "bug", False, False, "99999"),
        ("success", "open", "unlabeled", "ready-for-ci", False, True, "gate"),
        ("success", "open", "unlabeled", "ci-doc", False, True, "gate"),
        ("success", "open", "unlabeled", "L3-nightly-ci", False, True, "gate"),
        ("success", "open", "unlabeled", "L4-npu-ci", False, True, "gate"),
        ("success", "open", "unlabeled", "CI-CUSTOM", False, True, "gate"),
        ("cancelled", "open", "unlabeled", "ready-for-ci", False, False, "99999"),
        ("failure", "open", "unlabeled", "L3-nightly-ci", False, False, "99999"),
        ("skipped", "open", "unlabeled", "bug", False, False, "99999"),
        ("skipped", "open", "opened", "", True, False, "gate"),
    ):
        eval_ctx = {**ctx, "needs.drop_label.result": drop_result}
        assert (
            _eval_gha_if(
                status_job["if"],
                action=action,
                event_label=event_label,
                pr_state=pr_state,
                cancelled=is_cancelled,
                context=eval_ctx,
            )
            is expected_run
        ), (drop_result, pr_state, action, event_label, is_cancelled)
        assert (
            _eval_gha_template(
                status_group,
                action=action,
                event_label=event_label,
                pr_state=pr_state,
                context=eval_ctx,
            )
            == f"drop_ci_labels-label-gate-42-abc1234-{expected_suffix}"
        ), (drop_result, pr_state, action, event_label)

    stale_group = _eval_gha_template(
        status_group,
        action="unlabeled",
        event_label="ready-for-ci",
        pr_state="open",
        context={**ctx, "github.event.pull_request.head.sha": "oldsha1", "needs.drop_label.result": "success"},
    )
    current_group = _eval_gha_template(
        status_group,
        action="synchronize",
        event_label="",
        pr_state="open",
        context={**ctx, "github.event.pull_request.head.sha": "newsha2", "needs.drop_label.result": "success"},
    )
    assert stale_group == "drop_ci_labels-label-gate-42-oldsha1-gate"
    assert current_group == "drop_ci_labels-label-gate-42-newsha2-gate"
    assert stale_group != current_group

    step1_run = job["steps"][1]["run"]
    non_labeled_pr: set[str] = set()
    specialized_labeled_pr: set[str] = set()
    generic_gate = "contains(join(github.event.pull_request.labels.*.name, ','), 'ci')"
    for path in sorted(WORKFLOWS.glob("*.yml")):
        wf = _workflow(path.name)
        on_cfg = wf.get("on")
        if on_cfg == "pull_request" or (isinstance(on_cfg, list) and "pull_request" in on_cfg):
            non_labeled_pr.add(path.name)
            continue
        if not isinstance(on_cfg, dict) or "pull_request" not in on_cfg:
            continue
        pr_cfg = on_cfg["pull_request"] or {}
        types = pr_cfg.get("types") if isinstance(pr_cfg, dict) else None
        if types != ["labeled"]:
            non_labeled_pr.add(path.name)
            continue
        if not any(generic_gate in str(j.get("if", "")) for j in wf["jobs"].values()):
            specialized_labeled_pr.add(path.name)

    assert non_labeled_pr == set()
    assert specialized_labeled_pr == {"pr-ci.yml", "l3_nightly.yml", "l4_convergence.yml"}

    pr_ci_labels = set(
        re.findall(
            r"github\.event\.label\.name\s*==\s*'([^']+)'",
            _workflow("pr-ci.yml")["jobs"]["plan"]["if"],
        )
    )
    assert pr_ci_labels == set(PR_CI_LABELS)
    l3_labels = set(
        re.findall(
            r"github\.event\.label\.name\s*==\s*'([^']+)'",
            _workflow("l3_nightly.yml")["jobs"]["setup"]["if"],
        )
    )
    l4_labels = set(
        re.findall(
            r"github\.event\.label\.name\s*==\s*'([^']+)'",
            _workflow("l4_convergence.yml")["jobs"]["check_npu_request"]["if"],
        )
    )
    assert l4_labels == {"L4-npu-ci"}
    assert pr_ci_labels and l3_labels
    for wf_path, expected_labels in (
        (".github/workflows/pr-ci.yml", pr_ci_labels),
        (".github/workflows/l3_nightly.yml", l3_labels),
        (".github/workflows/l4_convergence.yml", l4_labels),
    ):
        line = next(row for row in step1_run.splitlines() if wf_path in row)
        actual_labels = set(re.findall(r'\. == (?:\("([^"]+)" \| ascii_downcase\)|"([^"]+)")', line))
        flattened = {first or second for first, second in actual_labels}
        assert flattened == expected_labels, (wf_path, flattened, expected_labels)


def test_dynamic_runner_cleanup_jobs_skip_when_no_runner_was_created() -> None:
    expected_setup = {
        "gpu_smoke.yml": "setup_runner",
        "gpu_smoke_verl_latest.yml": "setup",
        "l3_nightly.yml": "setup",
        "l4_convergence.yml": "setup_runner",
    }
    found: set[str] = set()
    for path in sorted(WORKFLOWS.glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        if "volcengine/vemlp-github-runner" not in text:
            continue
        found.add(path.name)
        setup_job = expected_setup[path.name]
        cleanup = _workflow(path.name)["jobs"]["cleanup"]
        cleanup_if = cleanup["if"]
        assert "always()" in cleanup_if
        key = f"needs.{setup_job}.outputs.mlp-task-id"
        for is_cancelled in (False, True):
            assert _eval_gha_if(cleanup_if, cancelled=is_cancelled, context={key: ""}) is False
            assert _eval_gha_if(cleanup_if, cancelled=is_cancelled, context={key: "t-123"}) is True
    assert found == set(expected_setup)


def test_l4_convergence_gpu_setup_runs_only_on_workflow_dispatch() -> None:
    l4 = _workflow("l4_convergence.yml")
    setup_if = l4["jobs"]["setup_runner"]["if"]
    for owner, event_name, expected in (
        ("verl-project", "workflow_dispatch", True),
        ("verl-project", "pull_request", False),
        ("contrib", "workflow_dispatch", False),
    ):
        assert (
            _eval_gha_if(
                setup_if,
                event_label="ready-for-ci",
                context={"github.repository_owner": owner, "github.event_name": event_name},
            )
            is expected
        ), (owner, event_name)

    gpu_if = l4["jobs"]["l4_convergence"]["if"]
    assert "cancelled()" in gpu_if
    for is_cancelled, setup_result, mode, expected in (
        (False, "success", "dispatch", True),
        (False, "skipped", "", False),
        (False, "success", "none", False),
        (False, "failure", "dispatch", False),
        (True, "success", "dispatch", False),
    ):
        assert (
            _eval_gha_if(
                gpu_if,
                cancelled=is_cancelled,
                context={
                    "needs.setup_runner.result": setup_result,
                    "needs.setup_runner.outputs.mode": mode,
                },
            )
            is expected
        ), (is_cancelled, setup_result, mode)


def test_dynamic_runner_setup_and_cleanup_retry_transient_failures() -> None:
    expected_setup = {
        "gpu_smoke.yml": ("setup_runner", True),
        "gpu_smoke_verl_latest.yml": ("setup", False),
        "l3_nightly.yml": ("setup", False),
        "l4_convergence.yml": ("setup_runner", True),
    }
    for name, (setup_job_name, has_mode_gate) in expected_setup.items():
        wf = _workflow(name)
        setup_job = wf["jobs"][setup_job_name]
        assert int(setup_job["timeout-minutes"]) >= 10, name
        setup_steps = {step["id"]: step for step in setup_job["steps"] if "id" in step}
        assert setup_steps["create-runner"].get("continue-on-error") == "true", name
        assert setup_steps["create-runner-retry"].get("continue-on-error") is None, name
        create_wait = next(
            step for step in setup_job["steps"] if step.get("name") == "Wait before retrying runner creation"
        )
        retry_if = setup_steps["create-runner-retry"]["if"]
        assert create_wait["if"] == retry_if, name
        for mode, outcome, expected in (
            ("all", "failure", True),
            ("all", "success", False),
            ("all", "skipped", False),
            ("all", "cancelled", False),
            ("none", "failure", not has_mode_gate),
        ):
            ctx = {"steps.create-runner.outcome": outcome}
            if has_mode_gate:
                ctx["steps.resolve-mode.outputs.mode"] = mode
            if "group-count" in retry_if:
                ctx["steps.resolve-groups.outputs.group-count"] = "1"
            assert _eval_gha_if(retry_if, context=ctx) is expected, (name, mode, outcome)
        if name == "gpu_smoke.yml":
            assert "group-count" in retry_if, name
            zero_count_ctx = {
                "steps.resolve-mode.outputs.mode": "all",
                "steps.resolve-groups.outputs.group-count": "0",
                "steps.create-runner.outcome": "failure",
            }
            assert _eval_gha_if(retry_if, context=zero_count_ctx) is False, name
            assert _eval_gha_if(setup_steps["create-runner"]["if"], context=zero_count_ctx) is False, name

        for output_key, primary_val, retry_val in (
            ("runner-label", "uv_cu130", "uv_cu130_retry"),
            ("mlp-task-id", "t-1", "t-2"),
        ):
            template = setup_job["outputs"][output_key]
            assert (
                _eval_gha_template(
                    template,
                    context={
                        f"steps.create-runner.outputs.{output_key}": primary_val,
                        f"steps.create-runner-retry.outputs.{output_key}": "",
                    },
                )
                == primary_val
            ), (name, output_key)
            assert (
                _eval_gha_template(
                    template,
                    context={
                        f"steps.create-runner.outputs.{output_key}": "",
                        f"steps.create-runner-retry.outputs.{output_key}": retry_val,
                    },
                )
                == retry_val
            ), (name, output_key)

        cleanup = wf["jobs"]["cleanup"]
        assert int(cleanup["timeout-minutes"]) >= 10, name
        cleanup_steps = {step["id"]: step for step in cleanup["steps"] if "id" in step}
        assert cleanup_steps["destroy-runner"].get("continue-on-error") == "true", name
        assert cleanup_steps["destroy-runner-retry"].get("continue-on-error") == "true", name
        destroy_wait = next(
            step for step in cleanup["steps"] if step.get("name") == "Wait before retrying runner cleanup"
        )
        destroy_retry_if = cleanup_steps["destroy-runner-retry"]["if"]
        assert destroy_wait["if"] == destroy_retry_if, name
        for outcome, expected in (("failure", True), ("success", False), ("skipped", False), ("cancelled", False)):
            assert _eval_gha_if(destroy_retry_if, context={"steps.destroy-runner.outcome": outcome}) is expected, (
                name,
                outcome,
            )
        warn_step = next(step for step in cleanup["steps"] if step.get("name") == "Warn if runner cleanup failed")
        assert "::warning::" in warn_step["run"], name
        for outcome, expected in (("failure", True), ("success", False), ("skipped", False)):
            assert _eval_gha_if(warn_step["if"], context={"steps.destroy-runner-retry.outcome": outcome}) is expected, (
                name,
                outcome,
            )


def _write_fake_uv(bin_dir: Path, state_file: Path, fail_count: int) -> None:
    uv_bin = bin_dir / "uv"
    uv_bin.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'state="{state_file}"\n'
        "count=0\n"
        'if [[ -f "${state}" ]]; then count="$(cat "${state}")"; fi\n'
        "count=$((count + 1))\n"
        'printf "%s" "${count}" > "${state}"\n'
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [[ "${prev}" == "--override" ]]; then\n'
        '    test -s "${arg}" || { echo "missing override file" >&2; exit 9; }\n'
        "  fi\n"
        '  prev="${arg}"\n'
        "done\n"
        f"if (( count <= {fail_count} )); then exit 2; fi\n",
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)


def test_gpu_install_steps_retry_transient_uv_failures(tmp_path: Path) -> None:
    retry_helper = WORKFLOWS.parent / "actions" / "run-with-retry" / "run_with_retry.sh"
    assert retry_helper.is_file()

    prepare_action = yaml.load(
        (WORKFLOWS.parent / "actions" / "gpu-smoke-prepare" / "action.yml").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    prepare_step = prepare_action["runs"]["steps"][0]
    assert int(prepare_step["env"]["UV_HTTP_RETRIES"]) >= 5

    l3_install_step = next(
        step
        for step in _workflow("l3_nightly.yml")["jobs"]["l3_nightly_tests"]["steps"]
        if step.get("name") == "Install dependencies"
    )
    assert int(l3_install_step["env"]["UV_HTTP_RETRIES"]) >= 5

    latest_install_step = next(
        step
        for step in _workflow("gpu_smoke_verl_latest.yml")["jobs"]["gpu_smoke_tests"]["steps"]
        if step.get("name") == "Install dependencies (verl latest main)"
    )
    assert int(latest_install_step["env"]["UV_HTTP_RETRIES"]) >= 5

    for wf_name, trigger_key in (
        ("gpu_smoke.yml", "push"),
        ("l4_convergence.yml", "pull_request"),
        ("l3_nightly.yml", "pull_request"),
    ):
        assert ".github/actions/run-with-retry/**" in _workflow(wf_name)["on"][trigger_key]["paths"], wf_name

    work_dir = tmp_path / "repo"
    (work_dir / ".github" / "actions" / "run-with-retry").mkdir(parents=True)
    helper_copy = work_dir / ".github" / "actions" / "run-with-retry" / "run_with_retry.sh"
    helper_copy.write_text(retry_helper.read_text(encoding="utf-8"), encoding="utf-8")
    helper_copy.chmod(0o755)
    (work_dir / ".github" / "qwen_tts_pin.txt").write_text("abc123\n", encoding="utf-8")
    (work_dir / ".github" / "boogu_image_pin.txt").write_text("def456\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python3"
    fake_python.write_text("#!/usr/bin/env bash\necho '5.0.0'\n", encoding="utf-8")
    fake_python.chmod(0o755)
    (bin_dir / "python").symlink_to(fake_python)

    step_tmpdir = tmp_path / "tmp"
    step_tmpdir.mkdir()
    (tmp_path / "home").mkdir()
    base_env = {
        **{k: v for k, v in os.environ.items() if k not in {"RETRY_MAX_ATTEMPTS", "RETRY_DELAY_SECONDS"}},
        "HOME": str(tmp_path / "home"),
        "GIT_CONFIG_GLOBAL": str(tmp_path / "home" / ".gitconfig"),
        "XDG_CONFIG_HOME": str(tmp_path / "home" / ".config"),
        "TMPDIR": str(step_tmpdir),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RETRY_DELAY_SECONDS": "0",
        "GITHUB_ENV": str(tmp_path / "github_env"),
    }

    transient_state = tmp_path / "prepare_transient.count"
    _write_fake_uv(bin_dir, transient_state, fail_count=1)
    transient_res = subprocess.run(
        ["bash", "-c", prepare_step["run"]],
        cwd=work_dir,
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert transient_res.returncode == 0, transient_res.stderr
    assert "::warning::" in transient_res.stderr
    assert int(transient_state.read_text(encoding="utf-8")) == 4

    persistent_state = tmp_path / "prepare_persistent.count"
    _write_fake_uv(bin_dir, persistent_state, fail_count=99)
    persistent_res = subprocess.run(
        ["bash", "-c", prepare_step["run"]],
        cwd=work_dir,
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert persistent_res.returncode == 2
    assert int(persistent_state.read_text(encoding="utf-8")) == 3

    l3_override_retry_state = tmp_path / "l3_transient.count"
    _write_fake_uv(bin_dir, l3_override_retry_state, fail_count=1)
    l3_res = subprocess.run(
        ["bash", "-c", l3_install_step["run"]],
        cwd=work_dir,
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert l3_res.returncode == 0, l3_res.stderr
    assert "::warning::" in l3_res.stderr
    assert int(l3_override_retry_state.read_text(encoding="utf-8")) == 3
    assert list(step_tmpdir.iterdir()) == []

    latest_state = tmp_path / "latest_transient.count"
    _write_fake_uv(bin_dir, latest_state, fail_count=1)
    latest_res = subprocess.run(
        ["bash", "-c", latest_install_step["run"]],
        cwd=work_dir,
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert latest_res.returncode == 0, latest_res.stderr
    assert int(latest_state.read_text(encoding="utf-8")) == 4

    for bad_key, bad_val in (("RETRY_MAX_ATTEMPTS", "0"), ("RETRY_DELAY_SECONDS", "08")):
        invalid_res = subprocess.run(
            ["bash", str(helper_copy), "true"],
            cwd=work_dir,
            env={**base_env, bad_key: bad_val},
            capture_output=True,
            text=True,
        )
        assert invalid_res.returncode == 2
        assert bad_key in invalid_res.stderr


def test_remaining_workflows_and_npu_sync_retry_transient_network_failures(tmp_path: Path) -> None:
    retry_cmd = ".github/actions/run-with-retry/run_with_retry.sh"
    retry_helper = WORKFLOWS.parent / "actions" / "run-with-retry" / "run_with_retry.sh"

    for wf_name, trigger_key in (
        ("doc.yml", "pull_request"),
        ("cpu_unit_tests.yml", "push"),
        ("type-coverage-check.yml", "push"),
        ("type-coverage-check.yml", "pull_request"),
        ("npu_smoke.yml", "push"),
    ):
        assert ".github/actions/run-with-retry/**" in _workflow(wf_name)["on"][trigger_key]["paths"], (
            wf_name,
            trigger_key,
        )

    assert int(_workflow("pr-lint.yml")["jobs"]["lint"]["env"]["UV_HTTP_RETRIES"]) >= 5
    pr_ci_plan = next(step for step in _workflow("pr-ci.yml")["jobs"]["plan"]["steps"] if step.get("id") == "plan")
    assert int(pr_ci_plan["env"]["UV_HTTP_RETRIES"]) >= 5
    gpu_resolve = next(
        step
        for step in _workflow("gpu_smoke.yml")["jobs"]["setup_runner"]["steps"]
        if step.get("id") == "resolve-groups"
    )
    assert int(gpu_resolve["env"]["UV_HTTP_RETRIES"]) >= 5

    for wf_name, job_name, step_name in (
        ("doc.yml", "doc", "Install dependencies"),
        ("cpu_unit_tests.yml", "cpu_unit_tests", "Install dependencies"),
        ("cpu_unit_tests.yml", "cpu_unit_tests", "Verify the documented install resolves"),
        ("sanity.yml", "sanity", "Install the current repository"),
        ("type-coverage-check.yml", "type_coverage_check", "Install dependencies"),
    ):
        step = next(s for s in _workflow(wf_name)["jobs"][job_name]["steps"] if s.get("name") == step_name)
        assert int(step["env"]["UV_HTTP_RETRIES"]) >= 5, (wf_name, step_name)
        assert retry_cmd in step["run"], (wf_name, step_name)

    sanity_steps = {s.get("name"): s["run"] for s in _workflow("sanity.yml")["jobs"]["sanity"]["steps"] if "run" in s}
    assert retry_cmd in sanity_steps["Lint workflow files with actionlint"]
    assert retry_cmd in sanity_steps["Verify vLLM-Ascend pin"]

    precommit_install = next(
        s["run"]
        for s in _workflow("pre-commit.yml")["jobs"]["pre-commit"]["steps"]
        if s.get("name") == "Install the current repository"
    )
    assert precommit_install.count(retry_cmd) == 5

    npu_steps = {
        s.get("name"): s["run"] for s in _workflow("npu_smoke.yml")["jobs"]["npu_smoke"]["steps"] if "run" in s
    }
    assert retry_cmd in npu_steps["Install the pinned verl over the image's stack"]
    assert retry_cmd in npu_steps["Prepare NPU image-edit dependency"]
    assert retry_cmd in npu_steps["Ensure Qwen3-TTS prerequisites"]
    assert (
        "apt-get update && apt-get install -y --no-install-recommends sox"
        in npu_steps["Ensure Qwen3-TTS prerequisites"]
    )

    l4_npu_install = next(
        s["run"]
        for s in _workflow("l4_convergence.yml")["jobs"]["l4_convergence_npu"]["steps"]
        if s.get("name") == "Install pinned verl and TransferQueue"
    )
    assert l4_npu_install.count(retry_cmd) == 2

    work_dir = tmp_path / "repo"
    (work_dir / ".github" / "actions" / "run-with-retry").mkdir(parents=True)
    helper_copy = work_dir / ".github" / "actions" / "run-with-retry" / "run_with_retry.sh"
    helper_copy.write_text(retry_helper.read_text(encoding="utf-8"), encoding="utf-8")
    helper_copy.chmod(0o755)
    (work_dir / ".github" / "install_vllm_cpu.py").write_text("pass\n", encoding="utf-8")
    (work_dir / ".github" / "qwen_tts_pin.txt").write_text("abc123\n", encoding="utf-8")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_python.chmod(0o755)
    fake_pip = bin_dir / "pip"
    fake_pip.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    fake_pip.chmod(0o755)

    step_tmpdir = tmp_path / "tmp"
    step_tmpdir.mkdir()
    base_env = {
        **{k: v for k, v in os.environ.items() if k not in {"RETRY_MAX_ATTEMPTS", "RETRY_DELAY_SECONDS"}},
        "TMPDIR": str(step_tmpdir),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "RETRY_DELAY_SECONDS": "0",
    }

    for wf_name, job_name in (
        ("cpu_unit_tests.yml", "cpu_unit_tests"),
        ("type-coverage-check.yml", "type_coverage_check"),
    ):
        install_step = next(
            s for s in _workflow(wf_name)["jobs"][job_name]["steps"] if s.get("name") == "Install dependencies"
        )
        uv_state = tmp_path / f"{job_name}_uv.count"
        _write_fake_uv(bin_dir, uv_state, fail_count=1)
        res = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", install_step["run"]],
            cwd=work_dir,
            env=base_env,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, res.stderr
        assert "::warning::" in res.stderr
        assert int(uv_state.read_text(encoding="utf-8")) == 2
        assert list(step_tmpdir.iterdir()) == []

    sync_script = (WORKFLOWS.parents[1] / "tests" / "npu_smoke" / "sync_npu_stack.sh").read_text(encoding="utf-8")
    match = re.search(r"git_clone_fresh\(\)\s*\{.*?\n\}", sync_script, re.DOTALL)
    assert match is not None
    clone_fn = match.group(0)

    git_state = tmp_path / "git.count"
    fake_git = bin_dir / "git"
    fake_git.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'state="{git_state}"\n'
        "count=0\n"
        'if [[ -f "${state}" ]]; then count="$(cat "${state}")"; fi\n'
        "count=$((count + 1))\n"
        'printf "%s" "${count}" > "${state}"\n'
        'dest="${@: -1}"\n'
        'if [[ -e "${dest}" ]]; then echo "destination path already exists" >&2; exit 128; fi\n'
        'mkdir -p "${dest}"\n'
        'if (( count == 1 )); then touch "${dest}/partial"; exit 1; fi\n'
        'mkdir -p "${dest}/.git"\n',
        encoding="utf-8",
    )
    fake_git.chmod(0o755)

    src_root = tmp_path / "src"
    src_root.mkdir()
    clone_harness = (
        f'set -euo pipefail\nSRC_ROOT="{src_root}"\nRETRY_HELPER="{helper_copy}"\n{clone_fn}\n'
        f'git_clone_fresh "{src_root}/vllm" --depth 1 https://example.invalid/vllm.git "{src_root}/vllm"\n'
    )
    clone_res = subprocess.run(["bash", "-c", clone_harness], env=base_env, capture_output=True, text=True)
    assert clone_res.returncode == 0, clone_res.stderr
    assert int(git_state.read_text(encoding="utf-8")) == 2
    assert (src_root / "vllm" / ".git").is_dir()
    assert not (src_root / "vllm" / "partial").exists()

    outside = tmp_path / "outside"
    outside.mkdir()
    for bad_dest in (str(outside), f"{src_root}/../outside", f"{src_root}/", f"{src_root}/."):
        unsafe_harness = (
            f'set -euo pipefail\nSRC_ROOT="{src_root}"\nRETRY_HELPER="{helper_copy}"\n{clone_fn}\n'
            f'git_clone_fresh "{bad_dest}" https://example.invalid/vllm.git "{bad_dest}"\n'
        )
        unsafe_res = subprocess.run(["bash", "-c", unsafe_harness], env=base_env, capture_output=True, text=True)
        assert unsafe_res.returncode == 2
        assert "Refusing to clean unsafe clone destination" in unsafe_res.stderr
        assert outside.is_dir()

    worktree_dir = src_root / "verl"
    worktree_dir.mkdir()
    (worktree_dir / ".git").write_text("gitdir: /tmp/worktree\n", encoding="utf-8")
    existing_file = src_root / "existing_file"
    existing_file.write_text("keep\n", encoding="utf-8")
    newline_dir = src_root / "newline_dir"
    newline_dir.mkdir()
    (newline_dir / "\n").write_text("keep\n", encoding="utf-8")
    for existing_dest in (worktree_dir, existing_file, newline_dir):
        existing_harness = (
            f'set -euo pipefail\nSRC_ROOT="{src_root}"\nRETRY_HELPER="{helper_copy}"\n{clone_fn}\n'
            f'git_clone_fresh "{existing_dest}" https://example.invalid/verl.git "{existing_dest}"\n'
        )
        existing_res = subprocess.run(["bash", "-c", existing_harness], env=base_env, capture_output=True, text=True)
        assert existing_res.returncode == 2
        assert "Refusing to replace existing clone destination" in existing_res.stderr
    assert (worktree_dir / ".git").read_text(encoding="utf-8") == "gitdir: /tmp/worktree\n"
    assert existing_file.read_text(encoding="utf-8") == "keep\n"
    assert (newline_dir / "\n").read_text(encoding="utf-8") == "keep\n"

    fail_find_bin = tmp_path / "fail_find_bin"
    fail_find_bin.mkdir()
    fake_find = fail_find_bin / "find"
    fake_find.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    fake_find.chmod(0o755)
    unreadable_dir = src_root / "unreadable_dir"
    unreadable_dir.mkdir()
    fail_find_harness = (
        f'set -euo pipefail\nSRC_ROOT="{src_root}"\nRETRY_HELPER="{helper_copy}"\n{clone_fn}\n'
        f'git_clone_fresh "{unreadable_dir}" https://example.invalid/verl.git "{unreadable_dir}"\n'
    )
    fail_find_res = subprocess.run(
        ["bash", "-c", fail_find_harness],
        env={**base_env, "PATH": f"{fail_find_bin}:{base_env['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert fail_find_res.returncode == 2
    assert "Refusing to replace existing clone destination" in fail_find_res.stderr
    assert unreadable_dir.is_dir()
