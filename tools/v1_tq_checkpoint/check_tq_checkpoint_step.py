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

"""Read only the TransferQueue manifest step before a V1 diffusion resume."""

from __future__ import annotations

import argparse
import json
import re
import stat
from pathlib import Path

EXIT_CODES = {"match": 0, "mismatch": 2, "invalid": 2, "unverified": 3}


def inspect_step(checkpoint: Path) -> dict[str, str | int | None]:
    """Compare the saved queue step with the named training checkpoint directory."""
    match = re.fullmatch(r"global_step_([0-9]+)", checkpoint.name)
    result: dict[str, str | int | None] = {
        "checkpoint": str(checkpoint),
        "checkpoint_step": None,
        "queue_step": None,
    }
    if match:
        try:
            result["checkpoint_step"] = int(match.group(1))
        except ValueError:
            return {**result, "status": "invalid", "reason": "checkpoint step exceeds the integer conversion limit"}
    try:
        is_checkpoint_directory = match is not None and stat.S_ISDIR(checkpoint.stat().st_mode)
    except OSError:
        is_checkpoint_directory = False
    if not is_checkpoint_directory:
        return {**result, "status": "invalid", "reason": "expected an existing global_step_<n> directory"}

    queue = checkpoint / "transfer_queue"
    try:
        queue.stat()
    except FileNotFoundError:
        return {**result, "status": "unverified", "reason": "no TransferQueue snapshot"}
    except OSError as exc:
        return {**result, "status": "invalid", "reason": f"cannot inspect {queue.name}: {exc}"}

    manifest = queue / "metadata.json"
    try:
        if not stat.S_ISREG(manifest.stat().st_mode):
            return {**result, "status": "invalid", "reason": f"expected {manifest.name} to be a regular file"}
        meta = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        return {**result, "status": "invalid", "reason": f"cannot read {manifest.name}: {exc}"}
    if not isinstance(meta, dict):
        return {**result, "status": "invalid", "reason": "metadata root is not an object"}

    metadata = meta.get("user_metadata", {})
    if not isinstance(metadata, dict):
        return {**result, "status": "invalid", "reason": "user_metadata is not an object"}
    if "global_steps" not in metadata:
        return {**result, "status": "unverified", "reason": "snapshot has no global_steps metadata"}

    step = metadata["global_steps"]
    if type(step) is not int or step < 0:
        return {**result, "status": "invalid", "reason": "global_steps must be a non-negative integer"}
    if step != result["checkpoint_step"]:
        return {**result, "queue_step": step, "status": "mismatch", "reason": "checkpoint and queue steps differ"}
    return {**result, "queue_step": step, "status": "match", "reason": "checkpoint and queue steps agree"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="path to one global_step_<n> directory")
    result = inspect_step(parser.parse_args().checkpoint)
    print(json.dumps(result, sort_keys=True))
    return EXIT_CODES[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
