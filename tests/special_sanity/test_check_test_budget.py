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

"""Unit tests for the CI-test-file and skipped-test budget checker."""

from __future__ import annotations

from pathlib import Path

import check_test_budget
import pytest
from check_test_budget import (
    EXIT_BUDGET,
    EXIT_ERROR,
    EXIT_PASS,
    count_ci_test_files,
    count_skipped,
    main,
    misplaced_ci_imports,
)

_JUNIT_CASE = '<testcase classname="tests.utils.test_a_on_cpu" name="{name}">{child}</testcase>'
_JUNIT_SKIPPED = '<skipped type="pytest.skip" message="No module named boogu">file:12: No module named boogu</skipped>'


def _write_junit(path: Path, *cases: str) -> None:
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<testsuite tests="'
        + str(len(cases))
        + '">\n'
        + "\n".join(cases)
        + "\n</testsuite>\n",
        encoding="utf-8",
    )


def test_count_ci_test_files(tmp_path: Path) -> None:
    sanity = tmp_path / "tests" / "special_sanity"
    sanity.mkdir(parents=True)
    for name in ("test_a_on_cpu.py", "test_b_on_cpu.py", "check_c_on_cpu.py", "test_d.py"):
        (sanity / name).touch()
    # The sanity job collects nested files, so the tier counts them too.
    (sanity / "nested").mkdir()
    (sanity / "nested" / "test_e_on_cpu.py").touch()
    assert count_ci_test_files(tmp_path) == 3


def test_misplaced_ci_imports(tmp_path: Path) -> None:
    utils = tmp_path / "tests" / "utils"
    sanity = tmp_path / "tests" / "special_sanity"
    utils.mkdir(parents=True)
    sanity.mkdir(parents=True)
    (utils / "test_misplaced_on_cpu.py").write_text("from tests.gpu_smoke.select_gpu_smoke_groups import main\n")
    (utils / "test_also_misplaced_on_cpu.py").write_text("import tests.npu_smoke\n")
    (utils / "test_parent_import_on_cpu.py").write_text("from tests import gpu_smoke\n")
    (utils / "test_parent_import_npu_on_cpu.py").write_text("from tests import npu_smoke\n")
    # A comment mentioning the import is not an import; tests.special_e2e builders are fixtures.
    (utils / "test_clean_on_cpu.py").write_text(
        "# from tests.gpu_smoke import x\nfrom tests.special_e2e.build_tiny import build\n"
    )
    # The CI-test tier itself may import the smoke helpers it checks.
    (sanity / "test_selector_on_cpu.py").write_text("import tests.gpu_smoke\n")
    misplaced = list(misplaced_ci_imports(tmp_path))
    assert [path.name for path in misplaced] == [
        "test_also_misplaced_on_cpu.py",
        "test_misplaced_on_cpu.py",
        "test_parent_import_npu_on_cpu.py",
        "test_parent_import_on_cpu.py",
    ]


def test_main_passes_under_the_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--root", str(tmp_path)]) == EXIT_PASS
    assert "0 CI test files under tests/special_sanity (budget 16); 0 skipped (ceiling 36)" in capsys.readouterr().out


def test_main_fails_over_the_file_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check_test_budget, "MAX_CI_TEST_FILES", 1)
    sanity = tmp_path / "tests" / "special_sanity"
    sanity.mkdir(parents=True)
    (sanity / "test_a_on_cpu.py").touch()
    (sanity / "test_b_on_cpu.py").touch()
    assert main(["--root", str(tmp_path)]) == EXIT_BUDGET
    assert "2 CI test files, over the 1 budget" in capsys.readouterr().out


def test_main_fails_on_misplaced_ci_tests(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    utils = tmp_path / "tests" / "utils"
    utils.mkdir(parents=True)
    (utils / "test_misplaced_on_cpu.py").write_text("import tests.gpu_smoke\n")
    assert main(["--root", str(tmp_path)]) == EXIT_BUDGET
    assert "CI tests live under tests/special_sanity/" in capsys.readouterr().out


def test_count_skipped_reads_every_report(tmp_path: Path) -> None:
    first = tmp_path / "unit.xml"
    second = tmp_path / "ray.xml"
    _write_junit(
        first,
        _JUNIT_CASE.format(name="test_passes", child=""),
        _JUNIT_CASE.format(name="test_skipped", child=_JUNIT_SKIPPED),
        _JUNIT_CASE.format(name="test_fails", child='<failure message="x">x</failure>'),
    )
    _write_junit(second, _JUNIT_CASE.format(name="test_xfail", child='<skipped type="pytest.xfail" message="xfail"/>'))
    assert count_skipped([first, second]) == [
        "tests.utils.test_a_on_cpu::test_skipped: No module named boogu",
        "tests.utils.test_a_on_cpu::test_xfail: xfail",
    ]
    assert count_skipped([]) == []


def test_main_fails_over_the_skip_ceiling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check_test_budget, "MAX_SKIPPED_TESTS", 1)
    report = tmp_path / "unit.xml"
    _write_junit(
        report,
        _JUNIT_CASE.format(name="test_a", child=_JUNIT_SKIPPED),
        _JUNIT_CASE.format(name="test_b", child=_JUNIT_SKIPPED),
    )
    assert main(["--root", str(tmp_path), "--junitxml", str(report)]) == EXIT_BUDGET
    out = capsys.readouterr().out
    assert "2 tests were skipped, over the 1 ceiling" in out
    assert "skipped: tests.utils.test_a_on_cpu::test_a" in out


def test_main_reports_skips_under_the_ceiling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = tmp_path / "unit.xml"
    _write_junit(report, _JUNIT_CASE.format(name="test_a", child=_JUNIT_SKIPPED))
    assert main(["--root", str(tmp_path), "--junitxml", str(report)]) == EXIT_PASS
    assert "1 skipped (ceiling 36)" in capsys.readouterr().out


def test_main_errors_on_a_missing_report(tmp_path: Path) -> None:
    assert main(["--root", str(tmp_path), "--junitxml", str(tmp_path / "absent.xml")]) == EXIT_ERROR


def test_main_errors_on_a_malformed_report(tmp_path: Path) -> None:
    report = tmp_path / "unit.xml"
    report.write_text("<testsuite><testcase>", encoding="utf-8")
    assert main(["--root", str(tmp_path), "--junitxml", str(report)]) == EXIT_ERROR
