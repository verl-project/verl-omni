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
"""Check that the Bagel Ray HTTP server never acquires an NPU in this smoke lane."""

import os
import re
import subprocess
import sys
import time
from pathlib import Path

_CAP_SYS_ADMIN = 1 << 21
_INITIAL_PID_NAMESPACE = Path("pid:[4026531836]")  # Linux PID_NS_INIT_INO.


def lane_chips(mapping: str, visible: str) -> set[tuple[int, int]]:
    """Map the lane's Ascend runtime IDs to the board/chip pairs used in the process table."""
    if not re.search(r"^\s*NPU ID\s+Chip ID\s+Chip Logic ID\b", mapping, re.MULTILINE):
        raise ValueError("Unrecognized npu-smi info -m header")
    chips = {}
    for line in mapping.splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(field.isdecimal() for field in fields[:3]):
            board, chip, logic = map(int, fields[:3])
            chips[logic] = (board, chip)
    selected = {int(device) for device in visible.split(",")}
    if missing := selected.difference(chips):
        raise ValueError(f"npu-smi info -m omitted runtime device IDs {sorted(missing)}")
    return {chips[device] for device in selected}


def check_processes(report: str, chips: set[tuple[int, int]], proc: Path = Path("/proc")) -> None:
    """Inspect the container's full process titles for the selected chips."""
    rows = (line.strip()[1:-1].split("|") for line in report.splitlines() if line.strip().startswith("|"))
    header = ["NPU Chip", "Process id", "Process name", "Process memory(MB)"]
    for row in rows:
        columns = [" ".join(field.split()) for field in row]
        if columns == header or columns == [*header, "Process id in container"]:
            break
    else:
        raise ValueError("npu-smi info did not return its process table")

    container_pid = len(columns) == 5
    verify_namespace = not container_pid
    reported_boards = set()
    for row in rows:
        if len(row) == 1 and (empty := re.fullmatch(r"No running processes found in NPU (\d+)", row[0].strip())):
            reported_boards.add(int(empty[1]))
            continue
        board, chip = map(int, row[0].split())
        reported_boards.add(board)
        if (board, chip) not in chips:
            continue
        if len(row) != len(columns):
            raise ValueError(f"Incomplete process row on NPU {board}, chip {chip}: {row}")
        pid = row[4 if container_pid else 1].strip()
        name = row[2].strip()
        if "vLLMOmniHttpServer" in name:
            raise RuntimeError(f"Unexpected vLLMOmniHttpServer PID {pid} on NPU {board}, chip {chip}")
        if not pid.isdecimal() or int(pid) <= 0:
            raise ValueError(f"Cannot identify PID for {name!r} on NPU {board}, chip {chip}")
        if verify_namespace:
            # Older drivers report host PIDs in privileged containers, and local PIDs in ordinary containers.
            caps = re.search(r"^CapBnd:\s*([0-9a-fA-F]+)$", (proc / "self/status").read_text(), re.MULTILINE)
            if not caps:
                raise ValueError("Cannot determine the PID namespace for the legacy npu-smi process table")
            if int(caps[1], 16) & _CAP_SYS_ADMIN and (proc / "1/ns/pid").readlink() != _INITIAL_PID_NAMESPACE:
                raise ValueError("Legacy npu-smi may report host PIDs in a privileged container with private procfs")
            verify_namespace = False
        title = (proc / pid / "cmdline").read_bytes().split(b"\0", 1)[0]
        if not title:
            raise ProcessLookupError(f"Cannot read the title of NPU process {pid}")
        if b"vLLMOmniHttpServer" in title:
            raise RuntimeError(f"Unexpected vLLMOmniHttpServer PID {pid} on NPU {board}, chip {chip}")
    if not all(board in reported_boards for board, _ in chips):
        raise ValueError("npu-smi info omitted a board assigned to the smoke lane")


def main(stop: Path) -> None:
    """Poll until training completes; propagate both driver and inspection errors."""
    mapping = subprocess.check_output(["npu-smi", "info", "-m"], text=True, timeout=20)
    chips = lane_chips(mapping, os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    while True:
        for attempt in range(2):
            report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=20)
            try:
                check_processes(report, chips)
                break
            except (FileNotFoundError, ProcessLookupError):
                # A worker may exit between the snapshot and procfs read. Check a fresh snapshot once.
                if attempt:
                    raise
        if stop.exists():
            return
        time.sleep(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
