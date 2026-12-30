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
"""Adapt legacy and named reward handles to the agent loop's async scoring path."""

import asyncio
import random
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass

import numpy as np
import ray
from ray.actor import ActorHandle
from ray.exceptions import RayActorError
from verl.protocol import DataProto

from verl_omni.pipelines.rollout_media import ARTIFACT_PREFIX, ROLLOUT_MEDIA_METADATA_KEYS, ArtifactContractError
from verl_omni.utils.misc.asyncio_utils import await_owned
from verl_omni.workers.config.reward import StreamingRewardConfig

from .replica_dispatch import dispatch_reward_groups

__all__ = ["AsyncRewardClient", "create_async_reward_client", "merge_reward_outputs"]


@dataclass
class _RewardReplica:
    worker: ActorHandle
    is_local: bool | None = None
    pending: int = 0

    async def discover_locality(self, source_node: str) -> bool:
        """Return whether the probe timed out."""
        try:
            async with asyncio.timeout(1.0):
                self.is_local = await self.worker.get_score_node_id.remote() == source_node
        except TimeoutError:
            return True
        except RayActorError:
            pass
        return False

    def priority(self) -> tuple[int, bool]:
        return self.pending, not self.is_local


class _LocalRewardRouter:
    """Prefer local replicas among workers with the same outstanding work from this agent."""

    def __init__(self, handles: dict[str, tuple[ActorHandle, ...]]):
        self._groups = {name: [_RewardReplica(worker) for worker in workers] for name, workers in handles.items()}
        self._discovery: asyncio.Task[None] | None = None
        self._retry: asyncio.Future | None = None

    async def wait_for_discovery(self) -> None:
        if self._discovery is None:
            self._discovery = asyncio.create_task(self._discover())
        # A cancelled sample must leave discovery available to its peers.
        await asyncio.shield(self._discovery)

    async def _discover(self) -> None:
        source_node = ray.get_runtime_context().get_node_id()
        replicas = [replica for group in self._groups.values() if len(group) > 1 for replica in group]
        timed_out = await asyncio.gather(*(replica.discover_locality(source_node) for replica in replicas))
        retries = [
            replica.discover_locality(source_node)
            for replica, expired in zip(replicas, timed_out, strict=True)
            if expired
        ]
        if retries:
            self._retry = asyncio.gather(*retries, return_exceptions=True)

    def cancel_discovery(self) -> list[asyncio.Future]:
        pending = [task for task in (self._discovery, self._retry) if task is not None]
        for task in pending:
            task.cancel()
        return pending

    @contextmanager
    def reserve(self):
        selected = {}
        for name, replicas in self._groups.items():
            best = min(replica.priority() for replica in replicas)
            selected[name] = random.choice([replica for replica in replicas if replica.priority() == best])
        for replica in selected.values():
            replica.pending += 1
        try:
            yield {name: (replica.worker,) for name, replica in selected.items()}
        finally:
            for replica in selected.values():
                replica.pending -= 1


def merge_reward_outputs(outputs: list[dict]) -> dict:
    """Sum weighted group scores and merge their metadata."""
    total = 0.0
    info = {}
    for output in outputs:
        total += float(output["reward_score"])
        for key, value in output.get("reward_extra_info", {}).items():
            if key == "reward/combined":
                continue
            if key in info:
                raise ValueError(f"Duplicate reward extra-info key {key!r} across worker groups")
            info[key] = value
    info["reward/combined"] = total
    return {"reward_score": total, "reward_extra_info": info}


def create_async_reward_client(
    handles: list | dict | None, config: StreamingRewardConfig
) -> "AsyncRewardClient | None":
    """Route a sample to one legacy worker or one replica per named group."""
    if handles is None:
        return None
    if isinstance(handles, list):
        return AsyncRewardClient(lambda data: random.choice(handles).compute_score.remote(data))

    router = _LocalRewardRouter(handles) if config.prefer_local_workers else None
    retained = None
    if config.extra_fields is not None:
        retained = {*config.extra_fields, *ROLLOUT_MEDIA_METADATA_KEYS, "audio", "img_shapes"}

    async def score(data):
        if len(data) != 1:
            raise ValueError(f"Streaming rewards require one sample, got {len(data)}")
        if retained is not None and "tool_extra_fields" in data.non_tensor_batch:
            fields = data.non_tensor_batch["tool_extra_fields"][0]
            projected = {k: v for k, v in fields.items() if k in retained or k.startswith(ARTIFACT_PREFIX)}
            data = DataProto(
                batch=data.batch,
                non_tensor_batch={**data.non_tensor_batch, "tool_extra_fields": np.array([projected], dtype=object)},
                meta_info=data.meta_info,
            )
        selection = (
            nullcontext({name: (random.choice(workers),) for name, workers in handles.items()})
            if router is None
            else router.reserve()
        )
        with selection as selected:
            outputs = await dispatch_reward_groups(data, selected, {})
        return merge_reward_outputs([values[0] for values in outputs.values()])

    return AsyncRewardClient(score, config, locality_router=router)


class AsyncRewardClient:
    """Track in-flight scores for one agent worker."""

    def __init__(
        self,
        score: Callable[[DataProto], Awaitable[dict]],
        config: StreamingRewardConfig | None = None,
        *,
        locality_router: _LocalRewardRouter | None = None,
    ):
        self._score = score
        self._locality_router = locality_router
        self._timeout = config.timeout if config is not None else None
        self._slots = asyncio.Semaphore(config.max_inflight) if config is not None else None
        self._pending = set()
        self._closed = False

    @property
    def requires_drain(self) -> bool:
        """Whether the caller must drain sibling sample tasks on failure."""
        return self._slots is not None

    @asynccontextmanager
    async def sample_slot(self):
        """Hold one slot from generation through score completion."""
        if self._slots is None:
            yield
        else:
            async with self._slots:
                if self._closed:
                    raise RuntimeError("Streaming reward admission is closed")
                yield

    async def compute_score(self, data: DataProto) -> dict:
        """Score a sample within the caller's sample_slot()."""
        if self._slots is None:
            return await self._score(data)
        if self._closed:
            raise RuntimeError("Streaming reward admission is closed")
        if self._locality_router is not None:
            await self._locality_router.wait_for_discovery()
            if self._closed:
                raise RuntimeError("Streaming reward admission is closed")
        async with asyncio.timeout(self._timeout):
            task = asyncio.create_task(self._score(data))
            self._pending.add(task)
            try:
                return await await_owned(task, propagate=ArtifactContractError)
            finally:
                self._pending.remove(task)

    async def close(self) -> None:
        """Stop accepting samples and wait for pending scores."""
        self._closed = True
        pending = list(self._pending)
        if self._locality_router is not None:
            pending.extend(self._locality_router.cancel_discovery())
        await await_owned(asyncio.gather(*pending, return_exceptions=True))
