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
"""Stage tiny-random checkpoints on the target filesystem and publish atomically."""

from __future__ import annotations

import errno
import json
import os
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

__all__ = ["is_json_object_file", "publish_checkpoint_atomically", "publish_staged_files"]


def is_json_object_file(path: Path) -> bool:
    """Return whether ``path`` is a regular file containing a valid JSON object.

    Args:
        path: Candidate JSON file path.

    Returns:
        True when ``path`` is a readable file whose UTF-8 JSON decodes to a ``dict``.
    """
    if not path.is_file():
        return False
    try:
        return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
    except (OSError, ValueError):
        return False


def publish_staged_files(
    staging_path: Path,
    target_path: Path,
    *,
    publish_last: Iterable[str] = (),
) -> None:
    """Atomically replace staged files into ``target_path``, publishing markers last.

    Args:
        staging_path: Populated staging directory on the same filesystem as ``target_path``.
        target_path: Existing destination directory whose files are replaced via ``os.replace``.
        publish_last: Relative POSIX paths replaced last, in the given order.

    Raises:
        OSError: If directory creation or ``os.replace`` fails.
    """
    last_order = {Path(rel).as_posix(): index for index, rel in enumerate(publish_last)}
    regular_files: list[tuple[Path, Path]] = []
    deferred_files: list[tuple[int, Path, Path]] = []
    for root, _, filenames in os.walk(staging_path):
        rel_root = Path(root).relative_to(staging_path)
        dest_dir = target_path / rel_root
        dest_dir.mkdir(parents=True, exist_ok=True)
        for name in sorted(filenames):
            src = Path(root) / name
            rel_posix = (rel_root / name).as_posix()
            dst = dest_dir / name
            if rel_posix in last_order:
                deferred_files.append((last_order[rel_posix], src, dst))
            else:
                regular_files.append((src, dst))
    for src, dst in regular_files:
        os.replace(src, dst)
    for _, src, dst in sorted(deferred_files, key=lambda item: item[0]):
        os.replace(src, dst)


def publish_checkpoint_atomically(
    output_dir: str | Path,
    populate: Callable[[Path], None],
    *,
    is_complete: Callable[[Path], bool] | None = None,
    force: bool = False,
    allow_in_place_update: bool | Callable[[], bool] = True,
    publish_last: Iterable[str] = (),
) -> Path:
    """Stage a checkpoint on the target's filesystem and publish without clobbering readers.

    Args:
        output_dir: Destination checkpoint directory (``~`` is expanded).
        populate: Callback receiving a fresh staging directory on the same
            filesystem as the resolved destination.
        is_complete: Optional completeness predicate consulted if a concurrent
            builder wins the atomic directory rename while ``force`` is False.
        force: When True, atomically replace files in an existing non-empty
            directory even if ``is_complete`` already reports it complete.
        allow_in_place_update: When False, refuse to overwrite an existing
            non-empty directory that does not satisfy ``is_complete`` and
            re-raise the rename ``OSError``. A callable is consulted after
        ``populate`` has run, so it can decide on the destination's state
        at publication time.
        publish_last: Relative POSIX paths (such as ``model_index.json`` or
            metadata markers) replaced last during in-place updates, in order.

    Returns:
        The expanded ``output_dir`` as a ``Path``.

    Raises:
        NotADirectoryError: If the resolved destination exists and is not a directory.
        OSError: If staging or publishing fails, or when ``allow_in_place_update`` is
            False and a non-empty destination does not satisfy ``is_complete``.
    """
    target = Path(output_dir).expanduser()
    resolved_target = target.resolve()
    if resolved_target.exists() and not resolved_target.is_dir():
        raise NotADirectoryError(f"Checkpoint output path exists and is not a directory: {target}")
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    staged_name = resolved_target.name or "checkpoint"
    # Stage on the target's resolved filesystem so rename/replace is atomic.
    with tempfile.TemporaryDirectory(
        dir=resolved_target.parent,
        prefix=f".{staged_name}.tmp-",
    ) as tmp_root:
        staged_dir = Path(tmp_root) / staged_name
        staged_dir.mkdir()
        populate(staged_dir)
        try:
            os.replace(staged_dir, resolved_target)
            return target
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST, errno.EISDIR) or not resolved_target.is_dir():
                raise
            if not force and is_complete is not None and is_complete(resolved_target):
                return target
            allowed = allow_in_place_update() if callable(allow_in_place_update) else allow_in_place_update
            if not allowed:
                raise
            publish_staged_files(staged_dir, resolved_target, publish_last=publish_last)
            return target
