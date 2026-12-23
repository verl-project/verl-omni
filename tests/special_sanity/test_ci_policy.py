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

CHECKER = Path(__file__).with_name("check_ci_policy.py").resolve()
WORKFLOWS = CHECKER.parents[2] / ".github" / "workflows"
LINT_WORKFLOW = "pr-lint.yml"
AUTO_LINT_LABEL = "auto-lint"
READY_FOR_CI_LABEL = "ready-for-ci"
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
    bypass_label_gate: bool | None = None,
    pr_state: str = "open",
    cancelled: bool = False,
    context: dict[str, object] | None = None,
) -> object:
    tokens = _tokenize_gha_expr(expr)
    env: dict[str, object] = {
        "true": True,
        "false": False,
        "inputs.bypass_label_gate": bypass_label_gate,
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


def test_lint_uses_persistent_auto_lint_label() -> None:
    lint = _workflow(LINT_WORKFLOW)
    assert set(lint["on"]["pull_request"]["types"]) == {"opened", "labeled", "synchronize", "reopened", "edited"}
    bypass_input = lint["on"]["workflow_call"]["inputs"]["bypass_label_gate"]
    assert bypass_input["type"] == "boolean"
    assert bypass_input["default"] == "false"
    assert "concurrency" not in lint

    comment_cleanup_if = lint["jobs"]["comment-cleanup"]["if"]
    assert _eval_gha_if(comment_cleanup_if, action="synchronize", labels=(), pr_state="open") is True
    assert _eval_gha_if(comment_cleanup_if, action="edited", labels=(), pr_state="closed") is False

    lint_job = lint["jobs"]["lint"]
    assert "concurrency" not in lint_job
    lint_if = lint_job["if"]
    lint_cases = [
        ("labeled", ("ci-core",), "ci-core", True, "open", True),
        ("labeled", (), "", True, "open", True),
        ("labeled", (AUTO_LINT_LABEL,), AUTO_LINT_LABEL, None, "open", True),
        ("labeled", (READY_FOR_CI_LABEL,), READY_FOR_CI_LABEL, None, "open", True),
        ("labeled", (AUTO_LINT_LABEL, "bug"), "bug", None, "open", False),
        ("labeled", (READY_FOR_CI_LABEL, "bug"), "bug", None, "open", False),
        ("labeled", ("ci-core",), "ci-core", None, "open", False),
        ("synchronize", (AUTO_LINT_LABEL,), "", None, "open", True),
        ("synchronize", (AUTO_LINT_LABEL, READY_FOR_CI_LABEL), "", None, "open", True),
        ("synchronize", (READY_FOR_CI_LABEL,), "", None, "open", False),
        ("reopened", (AUTO_LINT_LABEL,), "", None, "open", True),
        ("reopened", (READY_FOR_CI_LABEL,), "", None, "open", False),
        ("opened", (AUTO_LINT_LABEL,), "", None, "open", True),
        ("opened", (READY_FOR_CI_LABEL,), "", None, "open", False),
        ("opened", (), "", None, "open", False),
        ("edited", (AUTO_LINT_LABEL,), "", None, "open", True),
        ("edited", (READY_FOR_CI_LABEL,), "", None, "open", True),
        ("edited", (), "", None, "open", True),
        ("edited", (), "", None, "closed", False),
        ("labeled", (READY_FOR_CI_LABEL,), READY_FOR_CI_LABEL, None, "closed", False),
        ("synchronize", (AUTO_LINT_LABEL,), "", None, "closed", False),
        ("labeled", (), "", True, "closed", False),
    ]
    for action, labels, event_label, bypass, pr_state, expected in lint_cases:
        assert (
            _eval_gha_if(
                lint_if,
                action=action,
                labels=labels,
                event_label=event_label,
                bypass_label_gate=bypass,
                pr_state=pr_state,
            )
            is expected
        ), (action, labels, event_label, bypass, pr_state)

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
        CHECKER.with_name(name)
        for name in (
            "test_ci_policy.py",
            "test_pr_lint.py",
            "test_ast_rules.py",
            "test_comments.py",
            "test_example_recipes.py",
            "test_drop_ci_labels.py",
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


@pytest.mark.parametrize(
    ("workflow", "accelerator_job"), [("gpu_smoke.yml", "setup_runner"), ("npu_smoke.yml", "npu_smoke")]
)
def test_accelerator_jobs_wait_for_lint(workflow: str, accelerator_job: str) -> None:
    jobs = _workflow(workflow)["jobs"]
    assert jobs["pr_lint"]["uses"] == f"./.github/workflows/{LINT_WORKFLOW}"
    assert jobs["pr_lint"]["with"]["bypass_label_gate"] == "true"
    assert "pr_lint" in jobs[accelerator_job]["needs"]
    assert "needs.pr_lint.result == 'success'" in jobs[accelerator_job]["if"]


def test_pull_request_target_workflows_stay_on_the_base_branch() -> None:
    """A pull_request_target token acts for the base repo: never check out PR code, and gate checks on labels."""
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

    label_cases = [
        ("open", (), False),
        ("open", ("bug",), False),
        ("open", ("auto-lint",), True),
        ("open", ("ready-for-ci",), True),
        ("open", ("ci-core", "bug"), True),
        ("open", ("L3-nightly-ci",), True),
        ("closed", ("auto-lint",), False),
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
            assert gate, f"{workflow}:{name} has no label gate"
            for action in doc["on"]["pull_request_target"]["types"]:
                for pr_state, labels, expected in label_cases:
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
    gpu_pr_lint_if = gpu_smoke["jobs"]["pr_lint"]["if"]
    for label in ("ready-for-ci", "ci-core", "ci-e2e-omni", "ci-e2e-diffusion"):
        assert label in gpu_pr_lint_if
    gpu_smoke_if = gpu_smoke["jobs"]["gpu_smoke"]["if"]
    assert "cancelled()" in gpu_smoke_if
    for is_cancelled, setup_result, mode, expected in (
        (False, "success", "all", True),
        (False, "success", "none", False),
        (False, "failure", "all", False),
        (False, "skipped", "all", False),
        (True, "success", "all", False),
    ):
        assert (
            _eval_gha_if(
                gpu_smoke_if,
                cancelled=is_cancelled,
                context={
                    "needs.setup_runner.result": setup_result,
                    "needs.setup_runner.outputs.mode": mode,
                },
            )
            is expected
        ), (is_cancelled, setup_result, mode)

    npu_smoke = _workflow("npu_smoke.yml")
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
    for event_name in ("push", "pull_request"):
        assert "tests/gpu_smoke/check_gpu_smoke_log.py" in npu_smoke["on"][event_name]["paths"]

    sanity = _workflow("sanity.yml")
    sanity_install = next(
        step["run"]
        for step in sanity["jobs"]["sanity"]["steps"]
        if step.get("name") == "Install the current repository"
    )
    assert "ruff==0.12.2" in sanity_install

    cpu_tests = _workflow("cpu_unit_tests.yml")
    for event_name in ("push", "pull_request"):
        for required_path in (
            "tests/gpu_smoke/check_gpu_smoke_log.py",
            "tests/gpu_smoke/lib_gpu_smoke.sh",
            "tests/nightly/collect_metrics.py",
            "tests/npu_smoke/**",
            "tests/special_e2e/check_diffusion_numerical_health.py",
        ):
            assert required_path in cpu_tests["on"][event_name]["paths"]


def test_drop_ci_labels_cancellation_and_workflow_inventory_stay_in_sync() -> None:
    doc = _workflow("drop-ci-labels.yml")
    assert doc["on"]["pull_request_target"]["types"] == ["synchronize", "reopened", "closed", "unlabeled"]

    group = doc["concurrency"]["group"]
    assert "\n" not in group, "concurrency.group must fold onto a single line without embedded newlines"
    assert doc["concurrency"]["cancel-in-progress"] == "true"

    ctx = {
        "github.workflow": "drop_ci_labels",
        "github.event.pull_request.number": "42",
        "github.run_id": "99999",
    }
    for action, event_label, expected_group in (
        ("synchronize", "", "drop_ci_labels-42-sync"),
        ("reopened", "", "drop_ci_labels-42-sync"),
        ("closed", "", "drop_ci_labels-42-closed"),
        ("unlabeled", "ready-for-ci", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "L3-nightly-ci", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "CI-CUSTOM", "drop_ci_labels-42-unlabeled"),
        ("unlabeled", "auto-lint", "drop_ci_labels-42-99999"),
        ("unlabeled", "bug", "drop_ci_labels-42-99999"),
    ):
        assert _eval_gha_template(group, action=action, event_label=event_label, context=ctx) == expected_group

    job = doc["jobs"]["drop_label"]
    for action, event_label, expected in (
        ("synchronize", "", True),
        ("reopened", "", True),
        ("closed", "", True),
        ("unlabeled", "ready-for-ci", True),
        ("unlabeled", "L3-nightly-ci", True),
        ("unlabeled", "CI-CUSTOM", True),
        ("unlabeled", "auto-lint", False),
        ("unlabeled", "bug", False),
    ):
        assert _eval_gha_if(job["if"], action=action, event_label=event_label) is expected

    step0_if = job["steps"][0]["if"]
    for action, expected in (("synchronize", True), ("reopened", True), ("closed", False), ("unlabeled", False)):
        assert _eval_gha_if(step0_if, action=action) is expected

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

    assert non_labeled_pr == {"pr-lint.yml"}
    assert specialized_labeled_pr == {"gpu_smoke.yml", "npu_smoke.yml", "l3_nightly.yml"}

    gpu_labels = set(
        re.findall(
            r"contains\(github\.event\.pull_request\.labels\.\*\.name,\s*'([^']+)'\)",
            _workflow("gpu_smoke.yml")["jobs"]["pr_lint"]["if"],
        )
    )
    npu_labels = set(
        re.findall(
            r"contains\(github\.event\.pull_request\.labels\.\*\.name,\s*'([^']+)'\)",
            _workflow("npu_smoke.yml")["jobs"]["resolve_groups"]["if"],
        )
    )
    l3_labels = set(
        re.findall(
            r"github\.event\.label\.name\s*==\s*'([^']+)'",
            _workflow("l3_nightly.yml")["jobs"]["setup"]["if"],
        )
    )
    assert gpu_labels and npu_labels and l3_labels
    for wf_path, expected_labels in (
        (".github/workflows/gpu_smoke.yml", gpu_labels),
        (".github/workflows/npu_smoke.yml", npu_labels),
        (".github/workflows/l3_nightly.yml", l3_labels),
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
