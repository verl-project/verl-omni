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

"""Check the public step-preflight command without importing training code."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "v1_tq_checkpoint" / "check_tq_checkpoint_step.py"


@pytest.mark.parametrize(
    ("manifest", "has_queue", "expected_status", "expected_exit", "expected_queue_step"),
    [
        pytest.param('{"user_metadata":{"global_steps":7}}', True, "match", 0, 7, id="same-step"),
        pytest.param('{"user_metadata":{"global_steps":6}}', True, "mismatch", 2, 6, id="different-step"),
        pytest.param('{"user_metadata":{}}', True, "unverified", 3, None, id="legacy"),
        pytest.param(None, False, "unverified", 3, None, id="no-queue"),
        pytest.param(None, True, "invalid", 2, None, id="missing-manifest"),
        pytest.param("{", True, "invalid", 2, None, id="malformed-manifest"),
        pytest.param('{"user_metadata":{"global_steps":true}}', True, "invalid", 2, None, id="boolean-step"),
    ],
)
def test_preflight_status_and_no_writes(
    tmp_path, manifest, has_queue, expected_status, expected_exit, expected_queue_step
):
    checkpoint = tmp_path / "global_step_7"
    checkpoint.mkdir()
    queue = checkpoint / "transfer_queue"
    if has_queue:
        queue.mkdir()
    if manifest is not None:
        (queue / "metadata.json").write_text(manifest, encoding="utf-8")
    data = checkpoint / "data.pt"
    data.write_bytes(b"opaque state; the checker only reads JSON")

    before = {p.relative_to(checkpoint): p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()}
    outcome = subprocess.run([sys.executable, "-B", str(SCRIPT), str(checkpoint)], capture_output=True, text=True)
    after = {p.relative_to(checkpoint): p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()}

    assert not outcome.stderr
    assert outcome.returncode == expected_exit
    report = json.loads(outcome.stdout)
    assert report["status"] == expected_status
    assert report["checkpoint_step"] == 7
    assert report["queue_step"] == expected_queue_step
    assert before == after


def test_invalid_checkpoint_directory_name(tmp_path):
    outcome = subprocess.run([sys.executable, "-B", str(SCRIPT), str(tmp_path)], capture_output=True, text=True)

    assert not outcome.stderr
    assert outcome.returncode == 2
    report = json.loads(outcome.stdout)
    assert report["status"] == "invalid"
    assert report["checkpoint_step"] is None


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("fifo", marks=pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFOs")),
        "directory",
    ],
)
def test_non_regular_manifest_returns_invalid(tmp_path, kind):
    checkpoint = tmp_path / "global_step_7"
    queue = checkpoint / "transfer_queue"
    queue.mkdir(parents=True)
    manifest = queue / "metadata.json"
    if kind == "fifo":
        os.mkfifo(manifest)
    else:
        manifest.mkdir()

    outcome = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(checkpoint)], capture_output=True, text=True, timeout=5
    )

    assert not outcome.stderr
    assert outcome.returncode == 2
    report = json.loads(outcome.stdout)
    assert report["status"] == "invalid"
    assert report["reason"] == "expected metadata.json to be a regular file"
    assert report["checkpoint_step"] == 7
    assert report["queue_step"] is None


def test_manifest_decoder_recursion_error(tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "global_step_7"
    queue = checkpoint / "transfer_queue"
    queue.mkdir(parents=True)
    (queue / "metadata.json").write_text("[" * 2_000 + "0" + "]" * 2_000, encoding="utf-8")
    main = runpy.run_path(str(SCRIPT))["main"]

    def hit_decoder_limit(_manifest):
        raise RecursionError("manifest nesting limit")

    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [str(SCRIPT), str(checkpoint)])
        scoped.setattr(json, "loads", hit_decoder_limit)
        assert main() == 2

    captured = capsys.readouterr()
    assert not captured.err
    report = json.loads(captured.out)
    assert report["status"] == "invalid"
    assert report["checkpoint_step"] == 7
    assert report["queue_step"] is None
    assert report["reason"] == "cannot read metadata.json: manifest nesting limit"


def test_step_with_too_many_digits(tmp_path):
    checkpoint = tmp_path / ("global_step_" + "1" * 4_301)
    outcome = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(checkpoint)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONINTMAXSTRDIGITS": "4300"},
    )

    assert not outcome.stderr
    assert outcome.returncode == 2
    report = json.loads(outcome.stdout)
    assert report["status"] == "invalid"
    assert report["checkpoint_step"] is None


@pytest.mark.parametrize(
    ("parent_name", "output_encoding"),
    [
        pytest.param("模型", "ascii:strict", id="non-ascii-path"),
        pytest.param("checkpoint_\udcff", "utf-8:strict", id="surrogateescaped-path"),
    ],
)
def test_report_handles_restricted_stdout(tmp_path, parent_name, output_encoding):
    checkpoint = tmp_path / parent_name / "global_step_7"
    queue = checkpoint / "transfer_queue"
    queue.mkdir(parents=True)
    (queue / "metadata.json").write_text('{"user_metadata":{"global_steps":7}}', encoding="utf-8")

    outcome = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), str(checkpoint)],
        capture_output=True,
        encoding="ascii",
        env={**os.environ, "PYTHONIOENCODING": output_encoding},
    )

    assert not outcome.stderr
    assert outcome.returncode == 0
    report = json.loads(outcome.stdout)
    assert report["status"] == "match"
    assert report["checkpoint"] == str(checkpoint)
    assert report["checkpoint_step"] == report["queue_step"] == 7


@pytest.mark.parametrize("broken_path", ["checkpoint", "transfer_queue"])
def test_invalid_checkpoint_path_stat(tmp_path, broken_path):
    checkpoint = tmp_path / "global_step_7"
    if broken_path == "checkpoint":
        target = checkpoint
    else:
        checkpoint.mkdir()
        target = checkpoint / "transfer_queue"
    target.symlink_to(target.name)

    outcome = subprocess.run([sys.executable, "-B", str(SCRIPT), str(checkpoint)], capture_output=True, text=True)

    assert not outcome.stderr
    assert outcome.returncode == 2
    report = json.loads(outcome.stdout)
    assert report["status"] == "invalid"
    assert report["checkpoint_step"] == 7
    assert report["queue_step"] is None
