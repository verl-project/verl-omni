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

"""Install the CPU build of the project's pinned vLLM release."""

import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

_POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
_NON_NEGATIVE_INT_RE = re.compile(r"^(0|[1-9][0-9]*)$")


def _parse_int_env(name: str, default: str, pattern: re.Pattern[str], expected: str) -> int:
    raw = os.environ.get(name) or default
    if not pattern.fullmatch(raw):
        raise SystemExit(f"Invalid {name}={raw} (expected {expected})")
    return int(raw)


def _run_with_retry(cmd: list[str]) -> None:
    max_attempts = _parse_int_env("RETRY_MAX_ATTEMPTS", "3", _POSITIVE_INT_RE, "positive integer")
    delay = _parse_int_env("RETRY_DELAY_SECONDS", "15", _NON_NEGATIVE_INT_RE, "non-negative decimal integer")
    for attempt in range(1, max_attempts + 1):
        try:
            subprocess.run(cmd, check=True)
            return
        except subprocess.CalledProcessError as exc:
            if attempt >= max_attempts:
                raise
            print(
                f"::warning::Command failed (exit {exc.returncode}, attempt {attempt}/{max_attempts}); "
                f"retrying in {delay}s...",
                file=sys.stderr,
            )
            time.sleep(delay)
            delay *= 2


if __name__ == "__main__":
    with Path("pyproject.toml").open("rb") as project:
        dependencies = tomllib.load(project)["project"]["dependencies"]
    (version,) = [dep.removeprefix("vllm==") for dep in dependencies if dep.startswith("vllm==")]
    _run_with_retry(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "--find-links",
            f"https://wheels.vllm.ai/{version}/cpu/vllm/",
            f"vllm=={version}+cpu",
        ]
    )
