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
"""Cross-writer serialization for one trajectory artifact folder."""

from __future__ import annotations

import contextlib
import getpass
import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

try:  # POSIX-only cross-process guard for the ``meta.json`` read-modify-write.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX keeps the intra-process lock
    fcntl = None

__all__ = ["meta_lock_path", "traj_dir_exclusive", "write_json_atomic"]


class _DirLockEntry:
    """Reference-counted reentrant lock state for one resolved directory."""

    __slots__ = ("rlock", "waiters", "flock_depth")

    def __init__(self) -> None:
        self.rlock = threading.RLock()
        self.waiters = 0
        self.flock_depth = 0


class _DirLockRegistry:
    def __init__(self) -> None:
        self.entries: dict[str, _DirLockEntry] = {}
        self.guard = threading.Lock()

    @contextlib.contextmanager
    def hold(self, key: str) -> Iterator[_DirLockEntry]:
        with self.guard:
            entry = self.entries.get(key)
            if entry is None:
                entry = self.entries[key] = _DirLockEntry()
            entry.waiters += 1
        try:
            with entry.rlock:
                yield entry
        finally:
            with self.guard:
                entry.waiters -= 1
                if entry.waiters == 0:
                    del self.entries[key]


_traj_dir_locks = _DirLockRegistry()


def _lock_root_dir() -> Path:
    if hasattr(os, "getuid"):
        suffix = str(os.getuid())
    else:
        raw_user = getpass.getuser() or "user"
        suffix = re.sub(r"[^\w.-]+", "_", raw_user)
    base = Path(tempfile.gettempdir()) / f"verlomni_meta_locks_{suffix}"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    return base


def meta_lock_path(traj_dir: Path) -> Path:
    """Return the user-scoped cross-process lock file guarding one trajectory folder.

    Args:
        traj_dir: Folder holding ``meta.json``.

    Returns:
        Path under a user-scoped temp directory keyed by the resolved folder path.
    """
    digest = hashlib.sha256(str(Path(traj_dir).resolve()).encode("utf-8")).hexdigest()[:24]
    return _lock_root_dir() / f"{digest}.lock"


@contextlib.contextmanager
def traj_dir_exclusive(traj_dir: Path) -> Iterator[None]:
    """Serialize ``image_NN`` allocation and ``meta.json`` writes for one folder.

    Safe for same-thread re-entry: the POSIX ``flock`` is acquired only on the
    outermost entry for that thread and released on the matching outermost exit,
    avoiding self-deadlock on a second file descriptor. Idle lock entries are
    evicted once no thread holds or waits on them.

    Args:
        traj_dir: Folder holding ``image_NN_*.png`` and ``meta.json``.

    Yields:
        None. The folder is locked for the duration of the ``with`` block.
    """
    resolved = Path(traj_dir).resolve()
    with _traj_dir_locks.hold(str(resolved)) as entry:
        if fcntl is not None and entry.flock_depth == 0:
            with open(meta_lock_path(resolved), "a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                entry.flock_depth += 1
                try:
                    yield
                finally:
                    entry.flock_depth -= 1
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        else:
            entry.flock_depth += 1
            try:
                yield
            finally:
                entry.flock_depth -= 1


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Publish ``payload`` as UTF-8 JSON via ``os.replace`` without leaving partial files.

    Args:
        path: Destination ``*.json`` path.
        payload: JSON-serializable object.
        indent: Pretty-print indent.

    Returns:
        None.
    """
    path = Path(path)
    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        mode = 0o600
    fd, name = tempfile.mkstemp(dir=path.parent)
    tmp_path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=indent, ensure_ascii=False)
            stream.write("\n")
            os.fchmod(stream.fileno(), mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
