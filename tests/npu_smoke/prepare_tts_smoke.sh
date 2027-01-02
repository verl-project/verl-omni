#!/usr/bin/env bash
# Check optional audio prerequisites for Qwen3-TTS smoke tests offline.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
case "${1:-}" in
    ''|--check-only) ;;
    *) echo "Usage: $0 [--check-only]" >&2; exit 2 ;;
esac

command -v sox >/dev/null
python3 - <<'PY'
import tomllib
from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

project = tomllib.loads(Path("pyproject.toml").read_text())["project"]
declared = project["dependencies"] + [
    requirement for extra in project["optional-dependencies"].values() for requirement in extra
]
for line in Path("tests/npu_smoke/requirements_tts_smoke.txt").read_text().splitlines():
    if not line.strip() or line.lstrip().startswith("#"):
        continue
    pinned = Requirement(line)
    specs = list(pinned.specifier)
    if len(specs) != 1 or specs[0].operator != "==" or "*" in specs[0].version:
        raise SystemExit(f"Expected an exact audio smoke pin: {line}")
    installed = version(pinned.name)
    if installed not in pinned.specifier:
        raise SystemExit(f"Expected {pinned}, found {installed}")
    for requirement in map(Requirement, declared):
        if canonicalize_name(requirement.name) != canonicalize_name(pinned.name):
            continue
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        if specs[0].version not in requirement.specifier:
            raise SystemExit(f"Audio smoke pin {pinned} conflicts with pyproject.toml: {requirement}")

import librosa
import onnxruntime
import soundfile
import sox
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
PY
