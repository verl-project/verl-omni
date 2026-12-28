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
"""CPU regression tests for atomic tiny-random checkpoint publication."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.special_e2e.checkpoint_publish import (
    is_json_object_file,
    publish_checkpoint_atomically,
    publish_staged_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("precreate_empty", [False, True])
def test_publish_checkpoint_atomically_creates_cold_and_empty_targets(tmp_path, precreate_empty):
    """Cold-cache publish succeeds via atomic directory rename, including under a symlinked parent."""
    real_cache = tmp_path / "mounted_cache"
    real_cache.mkdir()
    linked_cache = tmp_path / "home_cache"
    linked_cache.symlink_to(real_cache, target_is_directory=True)
    target = linked_cache / "nested" / "tiny-ckpt"
    if precreate_empty:
        target.mkdir(parents=True)

    def _populate(staging_dir: Path) -> None:
        (staging_dir / "sub").mkdir()
        (staging_dir / "sub" / "weights.bin").write_bytes(b"weights")
        (staging_dir / "model_index.json").write_text('{"ok": true}', encoding="utf-8")

    result = publish_checkpoint_atomically(target, _populate, publish_last=("model_index.json",))

    assert result == target
    assert (target / "sub" / "weights.bin").read_bytes() == b"weights"
    assert is_json_object_file(target / "model_index.json")
    assert not any(path.name.startswith(".tiny-ckpt.tmp-") for path in (real_cache / "nested").iterdir())


def test_publish_checkpoint_atomically_reuses_peer_publish_without_overwriting(tmp_path):
    """If a concurrent peer publishes a complete checkpoint first, non-forced publish preserves its inodes."""
    target = tmp_path / "shared-ckpt"

    def _populate(staging_dir: Path) -> None:
        # Simulate a concurrent peer completing before our rename runs.
        target.mkdir()
        (target / "config.json").write_text('{"winner": "peer"}', encoding="utf-8")
        (staging_dir / "config.json").write_text('{"winner": "late"}', encoding="utf-8")

    publish_checkpoint_atomically(
        target,
        _populate,
        is_complete=lambda path: is_json_object_file(path / "config.json"),
        force=False,
        allow_in_place_update=False,
    )

    assert json.loads((target / "config.json").read_text(encoding="utf-8")) == {"winner": "peer"}


def test_publish_checkpoint_atomically_force_replaces_inodes_and_orders_markers_last(tmp_path, monkeypatch):
    """Forced updates replace files via new inodes, keep open readers intact, and publish markers last."""
    target = tmp_path / "ckpt"
    target.mkdir()
    unrelated = target / "keep.txt"
    unrelated.write_text("preserve", encoding="utf-8")
    config = target / "config.json"
    config.write_text('{"version": 1}', encoding="utf-8")
    old_inode = config.stat().st_ino

    replaced_names: list[str] = []
    real_replace = os.replace

    def _recording_replace(src, dst):
        if Path(src).is_file():
            replaced_names.append(Path(dst).relative_to(target.resolve()).as_posix())
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _recording_replace)

    def _populate(staging_dir: Path) -> None:
        (staging_dir / "sub").mkdir()
        (staging_dir / "sub" / "weights.bin").write_bytes(b"new-weights")
        (staging_dir / "config.json").write_text('{"version": 2}', encoding="utf-8")
        (staging_dir / "model_index.json").write_text('{"index": true}', encoding="utf-8")
        (staging_dir / "tiny_checkpoint_metadata.json").write_text('{"format_version": 1}', encoding="utf-8")

    with config.open("r", encoding="utf-8") as open_old:
        publish_checkpoint_atomically(
            target,
            _populate,
            force=True,
            publish_last=("model_index.json", "tiny_checkpoint_metadata.json"),
        )
        assert json.loads(open_old.read()) == {"version": 1}

    assert config.stat().st_ino != old_inode
    assert json.loads(config.read_text(encoding="utf-8")) == {"version": 2}
    assert unrelated.read_text(encoding="utf-8") == "preserve"
    assert replaced_names[-2:] == ["model_index.json", "tiny_checkpoint_metadata.json"]


def test_publish_checkpoint_atomically_rejects_unowned_dir_when_in_place_disabled(tmp_path):
    """Strict ownership mode refuses to overwrite an incomplete directory created mid-race."""
    target = tmp_path / "strict-ckpt"

    def _populate(staging_dir: Path) -> None:
        target.mkdir()
        (target / "foreign.bin").write_bytes(b"unowned")
        (staging_dir / "config.json").write_text('{"ok": true}', encoding="utf-8")

    with pytest.raises(OSError):
        publish_checkpoint_atomically(
            target,
            _populate,
            is_complete=lambda path: is_json_object_file(path / "config.json"),
            force=False,
            allow_in_place_update=False,
        )

    assert (target / "foreign.bin").read_bytes() == b"unowned"
    assert not (target / "config.json").exists()


def test_publish_checkpoint_atomically_rejects_existing_regular_file(tmp_path):
    """Fail fast before running populate when the destination path is a regular file."""
    target = tmp_path / "not-a-dir"
    target.write_text("user data", encoding="utf-8")
    called = False

    def _populate(_staging_dir: Path) -> None:
        nonlocal called
        called = True

    with pytest.raises(NotADirectoryError):
        publish_checkpoint_atomically(target, _populate)

    assert not called
    assert target.read_text(encoding="utf-8") == "user data"


def test_publish_staged_files_preserves_nested_files_and_marker_order(tmp_path):
    """Direct staged file replacement creates missing subdirs and replaces deferred markers last."""
    staging = tmp_path / "staging"
    (staging / "nested").mkdir(parents=True)
    (staging / "nested" / "weights.bin").write_bytes(b"v2")
    (staging / "marker.json").write_text('{"ok": true}', encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()

    publish_staged_files(staging, target, publish_last=("marker.json",))

    assert (target / "nested" / "weights.bin").read_bytes() == b"v2"
    assert is_json_object_file(target / "marker.json")


def test_is_json_object_file_rejects_missing_corrupt_and_non_dict_files(tmp_path):
    assert not is_json_object_file(tmp_path / "missing.json")
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text('{"a": 1}\nextra', encoding="utf-8")
    assert not is_json_object_file(corrupt)
    array = tmp_path / "array.json"
    array.write_text("[]", encoding="utf-8")
    assert not is_json_object_file(array)
    valid = tmp_path / "valid.json"
    valid.write_text('{"a": 1}', encoding="utf-8")
    assert is_json_object_file(valid)


def test_every_tiny_random_builder_uses_atomic_publish_without_rmtree_on_output():
    """All tiny-random checkpoint builders share atomic publication and avoid live rmtree."""
    builders = sorted(REPO_ROOT.glob("tests/**/build_*_tiny_random.py"))
    assert len(builders) >= 13
    for path in builders:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        called_names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called_names.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called_names.add(node.func.attr)
        assert "publish_checkpoint_atomically" in called_names, f"{path} does not use publish_checkpoint_atomically"
        if path.name != "build_minimax_h3_tiny_random.py":
            assert "rmtree" not in called_names, f"{path} still calls shutil.rmtree"


def test_pickscore_builder_cli_runs_without_pythonpath_and_forces_atomically(tmp_path):
    """Standalone CLI execution resolves checkpoint_publish and atomically swaps files on --force."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")

    script = REPO_ROOT / "tests/special_e2e/build_pickscore_tiny_random.py"
    output = tmp_path / "pickscore-ckpt"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}

    first = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(output)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    config = output / "config.json"
    assert is_json_object_file(config)
    old_inode = config.stat().st_ino
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    second = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(output), "--force"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert config.stat().st_ino != old_inode
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_multimodal_qwen3_omni_validator_handles_truncated_config_json(tmp_path):
    """Corrupted config.json returns False instead of raising JSONDecodeError."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")

    from tests.special_e2e.build_qwen3_omni_multimodal_tiny_random import _checkpoint_has_required_mm_token_ids

    ckpt = tmp_path / "mm-ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text('{"thinker_config": {}\nextra', encoding="utf-8")
    assert _checkpoint_has_required_mm_token_ids(ckpt) is False


def test_publish_checkpoint_atomically_consults_in_place_permission_after_populate(tmp_path):
    target = tmp_path / "ckpt"
    target.mkdir()
    (target / "stale.bin").write_text("stale")
    seen = []

    def populate(staging: Path) -> None:
        (staging / "fresh.bin").write_text("fresh")
        seen.append("populate")
        (target / "foreign.bin").write_text("foreign")  # the destination changes while staging runs

    def allow() -> bool:
        seen.append("check")
        return not (target / "foreign.bin").exists()

    with pytest.raises(OSError):
        publish_checkpoint_atomically(target, populate, is_complete=lambda _path: False, allow_in_place_update=allow)

    assert seen == ["populate", "check"]
    assert (target / "stale.bin").read_text() == "stale"
    assert (target / "foreign.bin").read_text() == "foreign"
    assert not (target / "fresh.bin").exists()
