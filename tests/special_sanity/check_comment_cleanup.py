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

"""Require a comment cleanup declaration in each PR commit.

A conflict-free merge of the PR base is exempt. That commit only joins
upstream history and has no change of its own to review.
"""

import argparse
import subprocess


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], check=False, capture_output=True, text=True)


def _declares_cleanup(trailers: str) -> bool:
    return trailers.strip().lower().splitlines() == ["comment-cleanup: done"]


def _is_clean_base_merge(sha: str, base: str) -> bool:
    """True when ``sha`` only merges ``base`` and adds no resolved content."""
    parents = _git("rev-parse", f"{sha}^@")
    parent_ids = parents.stdout.split()
    if parents.returncode != 0 or len(parent_ids) != 2:
        return False
    branch_parent, merged_parent = parent_ids
    if _git("merge-base", "--is-ancestor", merged_parent, base).returncode != 0:
        return False
    if _git("merge-base", "--is-ancestor", branch_parent, base).returncode == 0:
        return False
    merged_tree = _git("merge-tree", "--write-tree", branch_parent, merged_parent)
    commit_tree = _git("rev-parse", "--verify", f"{sha}^{{tree}}")
    if merged_tree.returncode != 0 or commit_tree.returncode != 0:
        return False
    return merged_tree.stdout.strip() == commit_tree.stdout.strip()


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
            "--format=%H%x00%h%x00%(trailers:key=Comment-Cleanup,unfold)",
            "--end-of-options",
            f"{args.base}..{args.head}",
            "--",
        ],
        text=True,
    )
    fields = history.split("\0")[:-1]
    if len(fields) % 3 != 0:
        print("Could not read PR commit messages.")
        return 1
    missing = [
        short
        for full, short, trailers in zip(fields[::3], fields[1::3], fields[2::3], strict=True)
        if not _declares_cleanup(trailers) and not _is_clean_base_merge(full, args.base)
    ]
    if missing:
        print(f"Commits missing a single valid Comment-Cleanup trailer: {', '.join(missing)}")
        print("Run the code-quality skill for each listed commit and add the trailer: Comment-Cleanup: done")
        return 1
    print("Every PR commit has a comment cleanup declaration or is a clean merge of the base.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
