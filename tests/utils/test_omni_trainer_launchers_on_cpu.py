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
"""Sweep every omni trainer launcher for config keys the pinned verl no longer declares.

Hydra rejects an undeclared key in strict mode, so a launcher that still passes one
fails before the first step.
"""

from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_LAUNCHER_DIRS = (_REPO / "examples", _REPO / "tests")
_OMNI_ENTRYPOINT = "verl_omni.trainer.main_omni"
# Replaced by ``trainer.v1.{colocate_async,separate_async}.watermark_batches``.
_REMOVED_KEYS = ("num_warmup_batches",)


def _active_lines(script: Path) -> list[tuple[int, str]]:
    return [
        (number, line)
        for number, line in enumerate(script.read_text().splitlines(), start=1)
        if not line.lstrip().startswith("#")
    ]


def test_no_omni_launcher_passes_a_removed_trainer_key():
    scripts = sorted({script for directory in _LAUNCHER_DIRS for script in directory.rglob("*.sh")})
    launchers = [(script, _active_lines(script)) for script in scripts]
    launchers = [(script, lines) for script, lines in launchers if any(_OMNI_ENTRYPOINT in line for _, line in lines)]
    assert launchers, "no omni launchers found under the swept directories"

    offenders = [
        f"{script.relative_to(_REPO)}:{number}: {line.strip()}"
        for script, lines in launchers
        for number, line in lines
        if any(key in line for key in _REMOVED_KEYS)
    ]
    assert not offenders, "omni launchers still pass removed trainer config keys:\n" + "\n".join(offenders)
