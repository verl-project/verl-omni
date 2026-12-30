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

"""The type-coverage gate must measure the base...HEAD range; a wrong argument order once made it score 0/0."""

import os
import subprocess
from pathlib import Path

import pytest
from type_coverage_check import get_changed_files, get_changed_lines

_IDENTITY = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env={**os.environ, **_IDENTITY}
    )
    return result.stdout.strip()


@pytest.fixture
def two_commit_repo(tmp_path: Path) -> tuple[Path, str]:
    _git(tmp_path, "init", "-q")
    (tmp_path / "mod.py").write_text("def keep():\n    pass\n")
    _git(tmp_path, "add", "mod.py")
    _git(tmp_path, "commit", "-qm", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "mod.py").write_text("def keep():\n    pass\n\n\ndef added(x, y):\n    pass\n")
    _git(tmp_path, "commit", "-qam", "change")
    return tmp_path, base


def test_changed_lines_come_from_the_base_range(
    two_commit_repo: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = two_commit_repo
    monkeypatch.chdir(repo)
    assert get_changed_files(base) == [Path("mod.py")]
    changed = get_changed_lines(Path("mod.py"), base)
    assert {5, 6} <= changed and not changed & {1, 2}


def test_unresolvable_base_exits_naming_the_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _git(tmp_path, "init", "-q")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no-such-ref"):
        get_changed_files("no-such-ref")
