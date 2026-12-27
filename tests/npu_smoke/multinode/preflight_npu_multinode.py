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
"""Fail fast when the RayJob topology or pod environment cannot host a multi-node NPU smoke run.

The trainer driver runs on the RayJob head pod, which has no NPUs, so device and environment
checks run as Ray tasks pinned to each worker node. Checked before any training starts:

- the driver detects the NPU platform, so verl keeps ``trainer.device=npu``;
- exactly ``--nodes`` alive Ray nodes expose CPUs, each with ``--npus-per-node`` NPUs total and free;
- on every such node ``torch_npu`` sees ``--npus-per-node`` devices, ``verl_omni`` imports from
  ``--work-repo``, the marker file under the shared ``--run-root`` is readable, and every
  ``--expect-env KEY=VALUE`` is set in the worker environment.

Every failure is reported; the process exits non-zero when any check failed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

MARKER_NAME = "shared_fs.marker"
WORKER_CHECK_TIMEOUT_S = 600.0


@ray.remote(num_cpus=1)
def check_node(npus_per_node: int, work_repo: str, run_root: str, expect_env: dict[str, str]) -> dict[str, str]:
    """Return one verdict per check; any value other than ``"ok"`` is the failure message."""
    results: dict[str, str] = {}
    try:
        import torch
        import torch_npu  # noqa: F401

        count = torch.npu.device_count()
        results["devices"] = "ok" if count == npus_per_node else f"expected {npus_per_node} visible NPUs, found {count}"
    except Exception as error:  # noqa: BLE001 - the message is the verdict; main() fails the process
        results["devices"] = f"torch_npu unusable: {error!r}"
    try:
        import verl_omni

        package_root = Path(verl_omni.__file__).resolve().parent
        expected_root = Path(work_repo).resolve()
        results["verl_omni"] = (
            "ok" if package_root.is_relative_to(expected_root) else f"imports from {package_root}, not {expected_root}"
        )
    except Exception as error:  # noqa: BLE001 - the message is the verdict; main() fails the process
        results["verl_omni"] = f"import failed: {error!r}"
    marker = Path(run_root) / MARKER_NAME
    results["shared_fs"] = "ok" if marker.is_file() else f"{marker} is not visible from this node"
    observed = {key: os.environ.get(key) for key in expect_env}
    mismatches = {key: value for key, value in observed.items() if value != expect_env[key]}
    results["env"] = "ok" if not mismatches else f"expected {expect_env}, observed {observed}"
    return results


def driver_platform_failures() -> list[str]:
    """verl rewrites ``trainer.device`` to the detected platform, so the head pod must detect NPU."""
    from verl.plugin.platform import get_platform

    detected = get_platform().device_name
    if detected == "npu":
        return []
    return [
        f"driver detected platform {detected!r} instead of 'npu': torch_npu is not importable on the head pod, "
        f"and verl would rewrite trainer.device to {detected!r}"
    ]


def select_worker_nodes(expected: int, npus_per_node: int) -> list[dict]:
    """Return the alive CPU-bearing nodes, each holding ``npus_per_node`` NPUs total and free."""
    workers = [node for node in ray.nodes() if node.get("Alive") and node.get("Resources", {}).get("CPU", 0) > 0]
    if len(workers) != expected:
        raise SystemExit(
            f"expected {expected} Ray worker nodes (alive, CPU > 0), found {len(workers)}: "
            f"{[node.get('NodeManagerAddress') for node in workers]}"
        )
    free = ray._private.state.available_resources_per_node()
    for node in workers:
        total = node["Resources"].get("NPU", 0)
        available = free.get(node["NodeID"], {}).get("NPU", 0)
        if total != npus_per_node or available != npus_per_node:
            raise SystemExit(
                f"node {node.get('NodeManagerAddress')} exposes NPU total={total} free={available}, "
                f"expected {npus_per_node} of each (the RayJob worker template must request that many)"
            )
    return workers


def parse_expect_env_pair(pair: str) -> tuple[str, str]:
    key, separator, value = pair.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"--expect-env expects KEY=VALUE, got {pair!r}")
    return key, value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", type=int, required=True, help="number of Ray worker nodes the run needs")
    parser.add_argument(
        "--npus-per-node", type=int, required=True, help="NPUs every worker node must hold, total and free"
    )
    parser.add_argument(
        "--run-root", required=True, help="shared directory holding the marker file written by the driver"
    )
    parser.add_argument("--work-repo", required=True, help="per-pod checkout directory verl_omni must import from")
    parser.add_argument(
        "--expect-env",
        action="append",
        default=[],
        type=parse_expect_env_pair,
        metavar="KEY=VALUE",
        help="variable every worker process must carry",
    )
    args = parser.parse_args()
    expect_env = dict(args.expect_env)

    failures = driver_platform_failures()
    ray.init(address="auto")
    workers = select_worker_nodes(args.nodes, args.npus_per_node)
    tasks = [
        check_node.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
        ).remote(args.npus_per_node, args.work_repo, args.run_root, expect_env)
        for node in workers
    ]
    reports = ray.get(tasks, timeout=WORKER_CHECK_TIMEOUT_S)
    for node, report in zip(workers, reports, strict=True):
        for check, verdict in report.items():
            if verdict != "ok":
                failures.append(f"node {node.get('NodeManagerAddress')} {check}: {verdict}")
    print(
        json.dumps({"workers": [node.get("NodeManagerAddress") for node in workers], "failures": failures}), flush=True
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
