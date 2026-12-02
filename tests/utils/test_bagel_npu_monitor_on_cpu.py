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
"""Regression tests for Bagel's Ascend device-process monitor."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.special_e2e.monitor_bagel_npu import check_processes, lane_chips

_MAPPING = """NPU ID       Chip ID     Chip Logic ID  Chip Name
2             0           3              Ascend910
2             1           4              Ascend910
7             0           5              910B2
7             1           -              Mcu
"""
_HEADER = "| NPU    Chip | Process id | Process name | Process memory(MB) | Process id in container |"


def test_bagel_checks_only_the_assigned_chips_and_reads_container_pids(tmp_path):
    """The driver can report the same truncated name for a trainer and an HTTP server."""
    selected = lane_chips(_MAPPING, "4,5")
    assert selected == {(2, 1), (7, 0)}
    for pid, title in [("111", b"ray::vLLMOmniHttpServer.run"), ("222", b"ray::WorkerDict")]:
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "cmdline").write_bytes(title + b"\0")
    report = "\n".join(
        [
            _HEADER,
            "| 2 0 | 7001 | ray::vLLMOmni | 42 | 111 |",
            "| 2 1 | 7002 | python | 16 | 222 |",
            "| No running processes found in NPU 7 |",
        ]
    )
    check_processes(report, selected, tmp_path)
    with pytest.raises(RuntimeError, match="PID 111 on NPU 2, chip 1"):
        check_processes(
            report.replace("7002 | python | 16 | 222", "7002 | ray::vLLMOmni | 16 | 111"), selected, tmp_path
        )


@pytest.mark.parametrize(
    "report",
    [
        "driver error",
        _HEADER,
        _HEADER + "\n| 2 1 | 7002 | python | 16 | - |",
        _HEADER + "\n| 2 1 | 7002 | python | 16 | |",
        _HEADER + "\n| 2 1 | 7002 | python | 16 |",
    ],
)
def test_bagel_monitor_rejects_inconclusive_process_query(report, tmp_path):
    with pytest.raises(ValueError):
        check_processes(report, {(2, 1)}, tmp_path)


def test_bagel_monitor_supports_legacy_ci_process_table(tmp_path):
    header = _HEADER.removesuffix(" Process id in container |")
    check_processes(header + "\n| No running processes found in NPU 2 |", {(2, 1)}, tmp_path)
    (tmp_path / "self").mkdir()
    status = tmp_path / "self/status"
    status.write_text("CapBnd:\t00000000\n")
    (tmp_path / "222").mkdir()
    title = tmp_path / "222/cmdline"
    title.write_bytes(b"ray::WorkerDict\0")
    report = header + "\n| 2 1 | 222 | ray::vLLMOmni | 16 |"
    check_processes(report, {(2, 1)}, tmp_path)
    title.write_bytes(b"ray::vLLMOmniHttpServer.generate\0")
    with pytest.raises(RuntimeError, match="PID 222"):
        check_processes(report, {(2, 1)}, tmp_path)

    # A host PID from a privileged container may collide with an unrelated local PID.
    title.write_bytes(b"unrelated\0")
    status.write_text("CapBnd:\t00200000\n")
    pid_ns = tmp_path / "1/ns/pid"
    pid_ns.parent.mkdir(parents=True)
    pid_ns.symlink_to("pid:[111]")
    with pytest.raises(ValueError, match="host PIDs"):
        check_processes(report, {(2, 1)}, tmp_path)
    pid_ns.unlink()
    pid_ns.symlink_to("pid:[4026531836]")
    check_processes(report, {(2, 1)}, tmp_path)


@pytest.mark.parametrize("mapping", ["driver error", _MAPPING])
def test_bagel_monitor_rejects_unmapped_device(mapping):
    with pytest.raises(ValueError):
        lane_chips(mapping, "6")


@pytest.mark.parametrize("driver_rc,trainer_rc,success", [(0, 0, True), (17, 0, False), (0, 23, False)])
def test_bagel_launcher_propagates_monitor_and_trainer_failures(tmp_path, driver_rc, trainer_rc, success):
    # Delegate the real monitor; stub the model builders, trainer and device command.
    smi = tmp_path / "npu-smi"
    smi.write_text('#!/bin/sh\nif [ "$2" = "-m" ]; then cat "$MAPPING"; else cat "$REPORT"; exit "$DRIVER_RC"; fi\n')
    smi.chmod(0o755)
    mapping = tmp_path / "mapping"
    mapping.write_text(_MAPPING)
    report = tmp_path / "report"
    report.write_text(_HEADER + "\n| No running processes found in NPU 2 |\n")
    bash_env = tmp_path / "bash_env"
    bash_env.write_text(
        """python3() {
    case "$1" in
      *monitor_bagel_npu.py) exec "$TEST_PYTHON" "$@" ;;
      -m) return "$TRAINER_RC" ;;
    esac
}
"""
    )
    launcher = Path(__file__).resolve().parents[1] / "special_e2e/run_flowgrpo_bagel_pickscore.sh"
    result = subprocess.run(
        ["bash", str(launcher)],
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            BASH_ENV=str(bash_env),
            TEST_PYTHON=sys.executable,
            MAPPING=str(mapping),
            REPORT=str(report),
            DRIVER_RC=str(driver_rc),
            TRAINER_RC=str(trainer_rc),
            ATTN_BACKEND="native",
            ROLLOUT_ATTN_BACKEND="TORCH_SDPA",
            ASCEND_RT_VISIBLE_DEVICES="4",
            DEVICE_NAME="npu",
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    if trainer_rc:
        assert result.returncode == trainer_rc
    else:
        assert (result.returncode == 0) == success, result.stderr
    assert ("training completed successfully" in result.stdout) == success
