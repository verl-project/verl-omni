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

"""Hold the CPU unit job to a reviewed budget: collected tests, CI-test files, CI-test placement, and skipped tests."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from collections.abc import Iterator, Sequence
from pathlib import Path

__all__ = [
    "MAX_CI_TEST_FILES",
    "MAX_COLLECTED_TESTS",
    "MAX_SKIPPED_TESTS",
    "collect_test_count",
    "count_ci_test_files",
    "count_skipped",
    "main",
    "misplaced_ci_imports",
    "parse_collected_count",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
SANITY_DIRECTORY = Path("tests/special_sanity")
CI_TEST_FILE_GLOB = "test_*_on_cpu.py"
# Raising a ceiling is a deliberate, reviewed change: bump the constant in a checks-only PR and quote
# the observed number printed by `python tests/special_sanity/check_test_budget.py` in its description.
MAX_COLLECTED_TESTS = 9_030
MAX_CI_TEST_FILES = 16
# Skipped tests are not allowed in CI; the ceiling only ratchets down, to zero.
MAX_SKIPPED_TESTS = 36
MISPLACEMENT_MESSAGE = "CI tests live under tests/special_sanity/"
MISPLACED_IMPORT_PACKAGES = ("tests.gpu_smoke", "tests.npu_smoke")
EXIT_PASS = 0
EXIT_BUDGET = 1
EXIT_ERROR = 2

_COLLECTED_RE = re.compile(r"^(\d+) tests? collected", re.MULTILINE)
_PYTEST_INI = "[pytest]\npython_files = *_on_cpu.py\n"


def parse_collected_count(output: str) -> int | None:
    """Return the collected-test count from the trailing ``N tests collected`` line, or None."""
    matches = _COLLECTED_RE.findall(output)
    return int(matches[-1]) if matches else None


def collect_test_count(root: Path = REPO_ROOT) -> tuple[int | None, str]:
    """Collect the CPU unit job's tests and return ``(count, failure detail)``.

    The temporary ``pytest.ini`` mirrors the workflow-generated one; the collect
    must ignore ``tests/special_sanity`` exactly like the unit job does.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ini = Path(tmp) / "pytest.ini"
        ini.write_text(_PYTEST_INI, encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "--collect-only",
                "-q",
                "-p",
                "no:cacheprovider",
                "-c",
                str(ini),
                "--ignore",
                str(SANITY_DIRECTORY),
                "tests/",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return None, detail[-1] if detail else "pytest --collect-only failed"
    count = parse_collected_count(result.stdout)
    if count is None:
        return None, "no collected-test count in pytest output"
    return count, ""


def count_ci_test_files(root: Path = REPO_ROOT) -> int:
    """Count the CI-test-tier files under ``tests/special_sanity``."""
    return len(sorted((root / SANITY_DIRECTORY).glob(CI_TEST_FILE_GLOB)))


def _names_within(name: str) -> bool:
    return any(name == package or name.startswith(f"{package}.") for package in MISPLACED_IMPORT_PACKAGES)


def _imports_ci_package(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_names_within(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _names_within(node.module):
            return True
    return False


def misplaced_ci_imports(root: Path = REPO_ROOT) -> Iterator[Path]:
    """Yield test files outside ``tests/special_sanity`` that import ``tests.gpu_smoke`` or ``tests.npu_smoke``."""
    sanity_root = root / SANITY_DIRECTORY
    for path in sorted((root / "tests").rglob("test_*.py")):
        if sanity_root in path.parents:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        if _imports_ci_package(tree):
            yield path


def count_skipped(junit_paths: Sequence[Path]) -> list[str]:
    """Return ``classname::name: message`` for every skipped test case across the junit reports."""
    skipped: list[str] = []
    for path in junit_paths:
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError as error:
            raise ValueError(f"{path}: not a junit report ({error})") from error
        for case in root.iter("testcase"):
            for child in case:
                if child.tag == "skipped":
                    skipped.append(f"{case.get('classname', '')}::{case.get('name', '')}: {child.get('message', '')}")
    return skipped


def main(argv: Sequence[str] | None = None) -> int:
    """Check the collected-test, CI-test-file and skipped-test budgets."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root to check")
    parser.add_argument(
        "--junitxml",
        type=Path,
        nargs="*",
        default=[],
        help="pytest junit reports whose skipped tests are counted against MAX_SKIPPED_TESTS",
    )
    args = parser.parse_args(argv)
    root = args.root

    count, failure = collect_test_count(root)
    if count is None:
        print(f"Could not measure the collected-test budget: {failure}")
        return EXIT_ERROR
    for report in args.junitxml:
        if not report.is_file():
            print(f"Could not read the junit report {report}: no such file")
            return EXIT_ERROR
    try:
        skipped = count_skipped(args.junitxml)
    except ValueError as error:
        print(f"Could not read the junit reports: {error}")
        return EXIT_ERROR
    files = count_ci_test_files(root)
    findings = []
    if count > MAX_COLLECTED_TESTS:
        findings.append(
            f"pytest collects {count} tests, over the {MAX_COLLECTED_TESTS} budget: raise MAX_COLLECTED_TESTS "
            "in tests/special_sanity/check_test_budget.py with a reviewed checks-only change."
        )
    if files > MAX_CI_TEST_FILES:
        findings.append(
            f"tests/special_sanity holds {files} CI test files, over the {MAX_CI_TEST_FILES} budget: raise "
            "MAX_CI_TEST_FILES in tests/special_sanity/check_test_budget.py with a reviewed checks-only change."
        )
    findings.extend(f"{path.relative_to(root)}: {MISPLACEMENT_MESSAGE}" for path in misplaced_ci_imports(root))
    if len(skipped) > MAX_SKIPPED_TESTS:
        findings.append(
            f"{len(skipped)} tests were skipped, over the {MAX_SKIPPED_TESTS} ceiling: skipped tests are not "
            "allowed in CI; install or declare the missing dependency, or make the test unconditional."
        )
    for entry in skipped:
        print(f"skipped: {entry}")
    for finding in findings:
        print(finding)
    if findings:
        return EXIT_BUDGET
    print(
        f"Collected {count} tests (budget {MAX_COLLECTED_TESTS}); {files} CI test files under "
        f"{SANITY_DIRECTORY} (budget {MAX_CI_TEST_FILES}); {len(skipped)} skipped (ceiling {MAX_SKIPPED_TESTS})."
    )
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
