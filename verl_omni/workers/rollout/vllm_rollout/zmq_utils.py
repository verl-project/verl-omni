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

import os

#: ``sockaddr_un.sun_path`` excluding the terminating NUL. Linux allows 108.
_SUN_PATH_MAX = 107


def colocate_zmq_handle(job_id: str, replica_rank: int | str, local_rank: int | str, *, uid: int | None = None) -> str:
    """IPC path for one colocated weight-sync socket.

    Ray mints the same job id for the first job of every session, so the path
    is also namespaced by uid. Two users on one host otherwise bind, and
    unlink, the same socket.

    Args:
        job_id: The Ray job id the trainer and the rollout worker share.
        replica_rank: Replica index on this node.
        local_rank: Node-local rank inside the replica.
        uid: Override for tests. Defaults to the current user.

    Returns:
        An ``ipc://`` path.

    Raises:
        ValueError: When the path does not fit in ``sockaddr_un.sun_path``.
    """
    user = os.getuid() if uid is None else int(uid)
    handle = f"ipc:///tmp/rl-colocate-zmq-u{user}-{job_id}-replica-{replica_rank}-rank-{local_rank}.sock"
    _check_sun_path(handle)
    return handle


def make_update_zmq_id(global_steps: int | None, update_seq: int) -> str:
    """Return an id that is unique for each weight update in a worker lifetime."""
    step = "none" if global_steps is None else str(global_steps)
    return f"step-{step}-seq-{update_seq}"


def make_update_zmq_handle(base_handle: str, update_id: str) -> str:
    """Append a per-update id while preserving the job/rank-specific base handle."""
    if not base_handle.startswith("ipc://"):
        return base_handle

    path = base_handle.removeprefix("ipc://")
    if path.endswith(".sock"):
        path = path[: -len(".sock")]
    handle = f"ipc://{path}-update-{update_id}.sock"
    _check_sun_path(handle)
    return handle


def _check_sun_path(handle: str) -> None:
    path = handle.removeprefix("ipc://")
    nbytes = len(path.encode())
    if nbytes > _SUN_PATH_MAX:
        raise ValueError(f"ZMQ ipc path is {nbytes} bytes, above the {_SUN_PATH_MAX}-byte sockaddr_un limit: {path}")
