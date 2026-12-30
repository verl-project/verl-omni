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

"""Platform dispatch of the merger's atomic no-replace publish, driven through a fake libc."""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path

import pytest

from verl_omni.model_merger import utils as merger_utils

RENAME_NOREPLACE = 1
RENAME_EXCL = 0x4


class _FakeLibc:
    """Expose a chosen subset of the rename symbols and record how each was called."""

    def __init__(self, symbols: set[str]) -> None:
        for symbol in symbols:
            setattr(self, symbol, _FakeRename(symbol))


class _FakeRename:
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.calls: list[tuple] = []
        self.fail_with: int | None = None
        self.argtypes: list | None = None
        self.restype: type | None = None

    def __call__(self, *args: object) -> int:
        self.calls.append(args)
        if self.fail_with is not None:
            ctypes.set_errno(self.fail_with)
            return -1
        if self.symbol == "renameat2":
            _, src, _, dst, _ = args
        else:
            src, dst, _ = args
        os.rename(os.fsdecode(src), os.fsdecode(dst))  # type: ignore[arg-type]
        return 0


def _install(monkeypatch: pytest.MonkeyPatch, symbols: set[str]) -> _FakeLibc:
    libc = _FakeLibc(symbols)
    monkeypatch.setattr(merger_utils.ctypes, "CDLL", lambda *_args, **_kwargs: libc)
    return libc


def test_linux_publishes_through_renameat2_with_noreplace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    libc = _install(monkeypatch, {"renameat2"})
    target = tmp_path / "out"
    with merger_utils.publication_directory(target) as staging:
        (Path(staging) / "weights.bin").write_bytes(b"w")
    assert (target / "weights.bin").read_bytes() == b"w"
    assert len(libc.renameat2.calls) == 1  # type: ignore[attr-defined]
    call = libc.renameat2.calls[0]  # type: ignore[attr-defined]
    at_fdcwd, src, at_fdcwd_again, dst, flags = call  # type: ignore[misc]
    assert (at_fdcwd, at_fdcwd_again, flags) == (-100, -100, RENAME_NOREPLACE)
    assert os.fsdecode(src).startswith(str(tmp_path)) and os.fsdecode(dst) == str(target)  # type: ignore[arg-type]


def test_darwin_publishes_through_renamex_np_with_excl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    libc = _install(monkeypatch, {"renamex_np"})
    target = tmp_path / "out"
    with merger_utils.publication_directory(target) as staging:
        (Path(staging) / "weights.bin").write_bytes(b"w")
    assert (target / "weights.bin").read_bytes() == b"w"
    ((src, dst, flags),) = libc.renamex_np.calls  # type: ignore[attr-defined]
    assert os.fsdecode(src).startswith(str(tmp_path)) and os.fsdecode(dst) == str(target)  # type: ignore[arg-type]
    assert flags == RENAME_EXCL


def test_missing_symbols_fail_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, set())
    with pytest.raises(RuntimeError, match="renameat2.*renamex_np"):
        with merger_utils.publication_directory(tmp_path / "out"):
            pass


def test_existing_target_is_never_replaced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install(monkeypatch, {"renamex_np"})
    target = tmp_path / "out"
    target.mkdir()
    (target / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        with merger_utils.publication_directory(target):
            pass
    assert (target / "keep").read_text() == "original"
    assert not (tmp_path / ".out.merge.lock").exists()


def test_syscall_failure_raises_oserror_with_errno(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    libc = _install(monkeypatch, {"renameat2"})
    libc.renameat2.fail_with = errno.ENOSPC  # type: ignore[attr-defined]
    with pytest.raises(OSError, match="No space left") as info:
        with merger_utils.publication_directory(tmp_path / "out"):
            pass
    assert info.value.errno == errno.ENOSPC
    assert not (tmp_path / ".out.merge.lock").exists()


def test_cleanup_failure_still_releases_lock(monkeypatch, tmp_path):
    _install(monkeypatch, {"renameat2"})
    target = tmp_path / "out"

    def busy(path):
        raise OSError(errno.EBUSY, "busy", str(path))

    monkeypatch.setattr(merger_utils.shutil, "rmtree", busy)
    with pytest.raises(OSError, match="busy"):
        with merger_utils.publication_directory(target):
            raise ValueError("export failed")
    assert not (tmp_path / ".out.merge.lock").exists()
