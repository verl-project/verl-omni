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
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager

import numpy as np
from verl.protocol import DataProto

from verl_omni.pipelines.rollout_media import ARTIFACT_PREFIX, ROLLOUT_MEDIA_METADATA_KEYS, ArtifactContractError
from verl_omni.utils.asyncio_utils import await_owned
from verl_omni.workers.config.reward import StreamingRewardConfig

from .replica_dispatch import dispatch_reward_groups

__all__ = ["AsyncRewardClient", "create_async_reward_client", "merge_reward_outputs"]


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
    handles: list | dict | None,
    config: StreamingRewardConfig,
    *,
    scorers_by_group: Mapping[str, Sequence[str]] | None = None,
) -> "AsyncRewardClient | None":
    """Route a sample to one legacy worker or one replica per named group."""
    if handles is None:
        return None
    if isinstance(handles, list):
        return AsyncRewardClient(lambda data: random.choice(handles).compute_score.remote(data))

    media_keys = {*ROLLOUT_MEDIA_METADATA_KEYS, "audio", "img_shapes", "fps", "frame_interval"}
    default = None if config.extra_fields is None else media_keys.union(config.extra_fields)
    group_fields = {}
    if config.extra_fields_by_scorer:
        for name in handles:
            terms = (scorers_by_group or {}).get(name)
            if not terms:
                raise ValueError(f"Scorer-specific fields require reward terms for worker group {name!r}")
            selections = [config.extra_fields_by_scorer.get(term, config.extra_fields) for term in terms]
            group_fields[name] = None if None in selections else media_keys.union(*selections)

    def project_group(name, data):
        return _project_extra_fields(data, group_fields[name])

    async def score(data):
        if len(data) != 1:
            raise ValueError(f"Streaming rewards require one sample, got {len(data)}")
        if not group_fields and default is not None:
            data = _project_extra_fields(data, default)
        selected = {name: (random.choice(workers),) for name, workers in handles.items()}
        outputs = await dispatch_reward_groups(data, selected, {}, project=project_group if group_fields else None)
        return merge_reward_outputs([values[0] for values in outputs.values()])

    return AsyncRewardClient(score, config)


def _project_extra_fields(data: DataProto, retained: set[str] | None) -> DataProto:
    if retained is None or "tool_extra_fields" not in data.non_tensor_batch:
        return data
    fields = data.non_tensor_batch["tool_extra_fields"][0]
    projected = {k: v for k, v in fields.items() if k in retained or k.startswith(ARTIFACT_PREFIX)}
    return DataProto(
        batch=data.batch,
        non_tensor_batch={**data.non_tensor_batch, "tool_extra_fields": np.array([projected], dtype=object)},
        meta_info=data.meta_info,
    )


class AsyncRewardClient:
    """Track in-flight scores for one agent worker."""

    def __init__(self, score: Callable[[DataProto], Awaitable[dict]], config: StreamingRewardConfig | None = None):
        self._score = score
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
        await await_owned(asyncio.gather(*self._pending, return_exceptions=True))
