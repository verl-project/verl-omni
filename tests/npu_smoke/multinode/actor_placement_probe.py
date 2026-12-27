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
"""Sample Ray's actor table while a trainer runs and report how many distinct nodes host its actors.

Ray de-duplicates worker log lines across pods, so the actor table is the only stable evidence that a
``trainer.nnodes`` run really placed worker actors on more than one node. The probe polls until
``--stop-file`` exists, then exits non-zero when fewer than ``--min-nodes`` distinct nodes hosted an
``--actor-class`` actor that was alive and created after the probe started. Only actors created after
the start count, so actors left over from an earlier run never satisfy the minimum.

verl wraps its colocated workers in ``create_colocated_worker_cls.<locals>.WorkerDict``, so
``--actor-class WorkerDict`` (the last qualname component of the GCS ``ActorClassName``) selects the
actor worker group; the full class name is accepted as well.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import ray

CLOCK_SKEW_TOLERANCE_S = 60.0


def class_matches(actor_class_name: str, wanted: str) -> bool:
    """True when ``actor_class_name`` is ``wanted`` or ends with it as its last ``.``-separated component."""
    return actor_class_name == wanted or actor_class_name.rsplit(".", 1)[-1] == wanted


def alive_actor_nodes(actor_class: str, not_before_s: float) -> set[str]:
    """Node ids of matching alive actors created at or after ``not_before_s``."""
    nodes: set[str] = set()
    for info in ray._private.state.actors().values():
        if not class_matches(info.get("ActorClassName", ""), actor_class) or info.get("State") != "ALIVE":
            continue
        if info.get("StartTime", 0) / 1000 < not_before_s:
            continue
        node_id = info.get("Address", {}).get("NodeID")
        if node_id:
            nodes.add(node_id)
    return nodes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--actor-class", required=True, help="Ray actor class name to track, e.g. WorkerDict or its full qualname"
    )
    parser.add_argument("--min-nodes", type=int, required=True, help="distinct nodes the actors must have spanned")
    parser.add_argument("--stop-file", required=True, help="file whose existence ends the sampling")
    parser.add_argument("--interval", type=float, default=10.0, help="seconds between actor-table samples")
    parser.add_argument(
        "--timeout",
        type=float,
        default=14400.0,
        help="give up if the stop file does not appear within this many seconds",
    )
    args = parser.parse_args()

    ray.init(address="auto")
    not_before_s = time.time() - CLOCK_SKEW_TOLERANCE_S
    deadline = time.monotonic() + args.timeout
    seen: set[str] = set()
    while not Path(args.stop_file).exists():
        seen |= alive_actor_nodes(args.actor_class, not_before_s)
        if time.monotonic() > deadline:
            report = {
                "actor_class": args.actor_class,
                "distinct_nodes": len(seen),
                "error": f"{args.stop_file} never appeared",
            }
            print(json.dumps(report), flush=True)
            return 1
        time.sleep(args.interval)
    seen |= alive_actor_nodes(args.actor_class, not_before_s)
    report = {
        "actor_class": args.actor_class,
        "min_nodes": args.min_nodes,
        "distinct_nodes": len(seen),
        "node_ids": sorted(seen),
    }
    print(json.dumps(report), flush=True)
    return 0 if len(seen) >= args.min_nodes else 1


if __name__ == "__main__":
    sys.exit(main())
