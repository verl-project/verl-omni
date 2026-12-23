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

"""Optional NUMA placement for CPU-offloaded optimizers in Ray workers."""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def _cpus(cpulist: str) -> set[int]:
    cpus = set()
    for item in cpulist.strip().split(","):
        low, _, high = item.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def _domain(nodes: list[set[int]], allowed: set[int], rank: int, workers: int, threads: int) -> set[int] | None:
    groups = [node & allowed for node in nodes if node & allowed]
    if len(groups) < 2 or workers <= 0 or workers % len(groups) or rank < 0:
        return None
    if any(len(group) < threads * (workers // len(groups)) for group in groups):
        return None
    return groups[rank % len(groups)]


def spread_optimizer_workers(config, registry, rank: int, threads: int) -> bool:
    """Bind the calling thread before optimizer threads inherit its CPU mask."""
    if os.getenv("VERL_OMNI_SPREAD_CPU_OPTIMIZER") != "1" or not hasattr(os, "sched_setaffinity"):
        return False
    overrides = getattr(config.optimizer_config, "override_optimizer_config", None)
    if not overrides or not overrides.get("optimizer_cpu_offload") or config.engine_config is None:
        return False
    engine = registry.get_engine_cls(config.model_type, config.engine_config.strategy)
    if not getattr(engine, "supports_cpu_optimizer_affinity", False):
        return False

    try:
        workers = int(os.environ.get("RAY_LOCAL_WORLD_SIZE", "0"))
        paths = sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist"))
        nodes = [_cpus(path.read_text()) for path in paths]
        target = _domain(nodes, os.sched_getaffinity(0), rank, workers, threads)
        if target is None:
            return False
        os.sched_setaffinity(0, target)
    except (OSError, ValueError) as exc:
        logger.warning("Could not spread CPU optimizer workers across NUMA nodes: %s", exc)
        return False
    logger.info("CPU optimizer rank %d bound to logical CPUs %s", rank, sorted(target))
    return True
