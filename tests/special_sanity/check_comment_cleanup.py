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

"""Require a comment cleanup declaration in each PR commit."""

import argparse
import subprocess


def main() -> int:
    """Check commits reachable from the PR head but not its base."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    args = parser.parse_args()
    history = subprocess.check_output(
        [
            "git",
            "log",
            "-z",
            "--no-show-signature",
            "--format=%h%x00%(trailers:key=Comment-Cleanup,unfold)",
            "--end-of-options",
            f"{args.base}..{args.head}",
            "--",
        ],
        text=True,
    )
    fields = history.split("\0")[:-1]
    missing = [
        sha
        for sha, trailers in zip(fields[::2], fields[1::2], strict=True)
        if trailers.strip().lower().splitlines() != ["comment-cleanup: done"]
    ]
    if missing:
        print(f"Commits missing a single valid Comment-Cleanup trailer: {', '.join(missing)}")
        print("Run the code-quality skill for each listed commit and add the trailer: Comment-Cleanup: done")
        return 1
    print("Every PR commit has a comment cleanup declaration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
