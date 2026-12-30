#!/usr/bin/env python3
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
"""Fail a GPU or NPU smoke test whose log holds a rollout error the trainer swallowed.

The TransferQueue agent loops (verl_omni ``DiffusionAgentLoopWorkerTQ`` and verl
``AgentLoopWorkerTQ``) catch every session exception, log it, tag the prompt group
``failure`` and let the replay buffer pad or refill it, so the run still exits 0.
Aborted requests are retried inside the LLM client and never raise there.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Sequence

__all__ = ["SWALLOWED_ERROR_PATTERNS", "find_swallowed_errors", "main"]

SWALLOWED_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    # verl_omni DiffusionAgentLoopWorkerTQ, one line per failed session.
    re.compile(r"Session failed for uid="),
    # Both loops' outer handlers, plus each failed session of verl AgentLoopWorkerTQ.
    re.compile(r"Error in _run_prompt"),
)


def find_swallowed_errors(lines: Iterable[str]) -> list[str]:
    """Return the log lines that report an agent-loop error the trainer absorbed."""
    return [line for line in lines if any(pattern.search(line) for pattern in SWALLOWED_ERROR_PATTERNS)]


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 1 when ``--log`` holds a swallowed agent-loop error, 2 when it cannot be read, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="Test log written by run_test.")
    args = parser.parse_args(argv)
    try:
        with args.log.open(encoding="utf-8", errors="replace") as log:
            matches = find_swallowed_errors(log)
    except OSError as exc:
        print(f"FAIL: cannot read {args.log}: {exc}")
        return 2
    for line in matches:
        print(f"{args.log}:{line.rstrip()}")
    if matches:
        print(
            f"FAIL: {len(matches)} agent-loop error line(s) in {args.log} were absorbed by the replay buffer, "
            "so the exit status above does not reflect them. See the tracebacks following these lines."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
