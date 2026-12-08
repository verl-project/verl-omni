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

"""Exercise the comment cleanup declaration check against Git history."""

import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).with_name("check_comment_cleanup.py").resolve()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path, message: str) -> str:
    _git(
        repo,
        "-c",
        "user.name=CI Test",
        "-c",
        "user.email=ci@example.invalid",
        "commit",
        "--allow-empty",
        "-qm",
        message,
    )
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("change\n\nComment-Cleanup: done", 0),
        ("change\n\ncomment-cleanup: done\nSigned-off-by: Test <test@example.invalid>", 0),
        ("change", 1),
        ("change\n\nComment-Cleanup: pending", 1),
        ("change\n\nComment-Cleanup: done\nComment-Cleanup: pending", 1),
        pytest.param("change\n\nComment-Cleanup: done\nComment-Cleanup:", 1, id="empty-trailer-last"),
        pytest.param("change\n\nComment-Cleanup:\nComment-Cleanup: done", 1, id="empty-trailer-first"),
        ("change\n\nComment-Cleanup: done\nThis is body text.", 1),
    ],
)
def test_pr_commit_declaration(tmp_path: Path, message: str, expected: int) -> None:
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, "base\n\nComment-Cleanup: done")
    head = _commit(tmp_path, message)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == expected, result.stdout + result.stderr


@pytest.mark.parametrize("marked", [(True, True), (True, False), (False, True), (False, False)])
def test_each_pr_commit_requires_its_own_declaration(tmp_path: Path, marked: tuple[bool, bool]) -> None:
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, "base\n\nComment-Cleanup: done")
    missing = []
    for subject, has_trailer in zip(("first change", "follow-up"), marked, strict=True):
        head = _commit(tmp_path, f"{subject}\n\nComment-Cleanup: done" if has_trailer else subject)
        if not has_trailer:
            missing.append(_git(tmp_path, "rev-parse", "--short", head))
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == int(bool(missing)), result.stdout + result.stderr
    for sha in missing:
        assert sha in result.stdout
