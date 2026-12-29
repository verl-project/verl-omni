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

"""Hold the CPU unit job to a reviewed budget: CI-test placement and skipped tests."""

from __future__ import annotations

import ast
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from collections.abc import Iterator, Sequence
from pathlib import Path

__all__ = [
    "MAX_SKIPPED_TESTS",
    "count_skipped",
    "main",
    "misplaced_ci_imports",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
SANITY_DIRECTORY = Path("tests/special_sanity")
# Skipped tests are not allowed in CI; the ceiling only ratchets down, to zero. Raising it is a deliberate,
# reviewed change: bump the constant in a checks-only PR and quote the observed number in its description.
MAX_SKIPPED_TESTS = 36
MISPLACEMENT_MESSAGE = "CI tests live under tests/special_sanity/"
MISPLACED_IMPORT_PACKAGES = ("tests.gpu_smoke", "tests.npu_smoke")
EXIT_PASS = 0
EXIT_BUDGET = 1
EXIT_ERROR = 2


def _names_within(name: str) -> bool:
    return any(name == package or name.startswith(f"{package}.") for package in MISPLACED_IMPORT_PACKAGES)


def _imports_ci_package(tree: ast.AST, package: Sequence[str]) -> bool:
    """Return True when ``tree`` imports a CI package, with relative imports resolved against ``package``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(_names_within(alias.name) for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            up = node.level - 1 if node.level else 0
            if node.level and up >= len(package):
                continue
            # An absolute import does not extend the file's package; a relative one starts from it.
            base = package[: len(package) - up] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            if _names_within(module) or any(_names_within(f"{module}.{alias.name}") for alias in node.names):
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
        package = path.relative_to(root).with_suffix("").parts[:-1]
        if _imports_ci_package(tree, package):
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
    """Check the skipped-test ceiling and the CI-test placement rule."""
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

    for report in args.junitxml:
        if not report.is_file():
            print(f"Could not read the junit report {report}: no such file")
            return EXIT_ERROR
    try:
        skipped = count_skipped(args.junitxml)
    except ValueError as error:
        print(f"Could not read the junit reports: {error}")
        return EXIT_ERROR
    findings = []
    if len(skipped) > MAX_SKIPPED_TESTS:
        findings.append(
            f"{len(skipped)} tests were skipped, over the {MAX_SKIPPED_TESTS} ceiling: skipped tests are not "
            "allowed in CI; install or declare the missing dependency, or make the test unconditional."
        )
    findings.extend(f"{path.relative_to(root)}: {MISPLACEMENT_MESSAGE}" for path in misplaced_ci_imports(root))
    for entry in skipped:
        print(f"skipped: {entry}")
    for finding in findings:
        print(finding)
    if findings:
        return EXIT_BUDGET
    print(f"{len(skipped)} skipped (ceiling {MAX_SKIPPED_TESTS}); CI tests placed under {SANITY_DIRECTORY}.")
    return EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
