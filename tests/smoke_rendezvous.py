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
"""Ray worker setup and rendezvous port-range helpers for single-host smoke tests."""

import os
import random
import re

# Keep strictly stdlib: configure_gloo_file_store runs as Ray's worker_process_setup_hook,
# where importing verl_omni would eagerly load torch/diffusers/vllm_omni before worker init.
__all__ = ["configure_gloo_file_store", "resolve_ray_master_port_range"]


def configure_gloo_file_store() -> None:
    group = os.environ.get("WG_PREFIX", "")
    if re.fullmatch(r"rollout_(?:reward_)?standalone_[0-9]+", group):
        # Each replica has its own rank zero and needs a separate rendezvous.
        root = os.environ["VERL_SMOKE_FILESTORE_DIR"]
        os.environ.setdefault("DIST_INIT_METHOD", f"file://{root}/{group}")


def resolve_ray_master_port_range() -> list[int]:
    """Return a non-ephemeral half-open ``[lo, hi)`` port range for ``RayWorkerGroup``.

    Reads ``RAY_MASTER_PORT_RANGE`` (``"<lo>,<hi>"``) when set, otherwise picks a random
    64-port window between ``8317`` and the host's ephemeral port floor.

    Raises:
        ValueError: If ``RAY_MASTER_PORT_RANGE`` is malformed or outside ``[1024, 65536]``.
        RuntimeError: If the host's ephemeral port floor leaves fewer than 64 ports above ``8317``.
    """
    port_min = 1024
    port_max_exclusive = 65536
    raw = os.environ.get("RAY_MASTER_PORT_RANGE", "").strip()
    if raw:
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 2 or not all(re.fullmatch(r"[0-9]+", part) for part in parts):
            raise ValueError(f"Invalid RAY_MASTER_PORT_RANGE={raw!r} (expected '<lo>,<hi>')")
        lo, hi = int(parts[0]), int(parts[1])
        if not (port_min <= lo < hi <= port_max_exclusive):
            raise ValueError(
                f"Invalid RAY_MASTER_PORT_RANGE={raw!r} (expected {port_min} <= lo < hi <= {port_max_exclusive})"
            )
        return [lo, hi]

    ray_dashboard_port_stop = 8317
    fallback_port_window = 64
    ephemeral_lo = _ephemeral_port_start()
    if ephemeral_lo - ray_dashboard_port_stop < fallback_port_window:
        raise RuntimeError(
            f"Ephemeral port range starts at {ephemeral_lo}; "
            f"need at least {fallback_port_window} ports above {ray_dashboard_port_stop}."
        )
    lo = random.SystemRandom().randrange(ray_dashboard_port_stop, ephemeral_lo - fallback_port_window + 1)
    return [lo, lo + fallback_port_window]


def _ephemeral_port_start() -> int:
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range", encoding="utf-8") as handle:
            return int(handle.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768
