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
"""Phase-local dispatch across complete reward replicas."""

import asyncio
from collections.abc import Mapping

import ray
import torch
from verl.protocol import DataProto, pad_dataproto_to_divisor

from verl_omni.pipelines.rollout_media import ArtifactContractError


def _ray_payload(chunk: DataProto, index: int, refs: dict[int, ray.ObjectRef] | None) -> DataProto | ray.ObjectRef:
    if refs is None:
        return chunk
    if index in refs:
        return refs[index]

    # Estimate Ray's default 100 KiB inline limit without serializing the request.
    limit = 100 * 1024
    size = chunk.batch.bytes() if chunk.batch is not None else 0
    for fields in chunk.non_tensor_batch.get("tool_extra_fields", ()):
        if size >= limit:
            break
        if isinstance(fields, Mapping):
            size += sum(value.nbytes for value in fields.values() if isinstance(value, torch.Tensor))
    if size < limit:
        return chunk
    refs[index] = ray.put(chunk)
    return refs[index]


async def dispatch_reward_groups(
    data: DataProto,
    worker_groups: dict,
    batch_sizes: dict[str, int],
    rpc_owners: dict | None = None,
    *,
    preserve_scoring_error_on_cancel: bool = False,
) -> dict[str, list]:
    """Score groups, restore sample order and drain accepted RPCs before returning.

    Groups absent from ``batch_sizes`` retain static padded splitting. Other
    groups dispatch at most one microbatch per replica, replenishing on completion.
    Failure or caller cancellation stops new dispatch, but does not cancel an RPC.
    Media contract errors take precedence over other scoring errors. With
    ``preserve_scoring_error_on_cancel``, group the selected error with caller
    cancellation after all accepted RPCs settle.
    """
    outputs = {}
    next_index = {}
    static_chunks = {}
    rpc_owners = rpc_owners or {}
    first_ray_group = {}
    shared_refs = {}
    stopped = False
    for name, workers in worker_groups.items():
        if not workers:
            raise ValueError(f"Reward worker group {name!r} has no replicas")
        batch_size = batch_sizes.get(name)
        if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
            raise ValueError(f"Reward worker group {name!r} dispatch_batch_size must be a positive integer")
        next_index[name] = 0
        if batch_size is None and len(data):
            # Equal replica counts give identical padded slices of this dispatch's input.
            direct = name not in rpc_owners and all(isinstance(worker, ray.actor.ActorHandle) for worker in workers)
            first = first_ray_group.setdefault(len(workers), name) if direct else name
            if first != name:
                static_chunks[name] = static_chunks[first]
                shared_refs[name] = shared_refs.setdefault(first, {})
                outputs[name] = [None] * len(outputs[first])
                continue
            padded, _ = pad_dataproto_to_divisor(data, len(workers))
            static_chunks[name] = padded.chunk(len(workers))
            outputs[name] = [None] * len(padded)
        else:
            outputs[name] = [None] * len(data)

    async def run_replica(name, worker, replica_index):
        nonlocal stopped
        try:
            while not stopped and next_index[name] < len(data):
                if name in static_chunks:
                    chunk = static_chunks[name][replica_index]
                    start = replica_index * len(chunk)
                else:
                    start = next_index[name]
                    stop = min(start + batch_sizes[name], len(data))
                    next_index[name] = stop
                    chunk = data[start:stop]
                owner = rpc_owners.get(name)
                if owner is None:
                    payload = _ray_payload(chunk, replica_index, shared_refs.get(name))
                    result = await worker.compute_score_batch.remote(payload)
                else:
                    result = await owner.run_rpc("compute_score_batch", chunk, replica_index=replica_index)
                if len(result) != len(chunk):
                    raise ValueError(
                        f"Reward worker group {name!r} returned {len(result)} results for {len(chunk)} samples"
                    )
                outputs[name][start : start + len(chunk)] = result
                if name in static_chunks:
                    break
        except BaseException:
            stopped = True
            raise

    pending = asyncio.gather(
        *(
            run_replica(name, worker, index)
            for name, workers in worker_groups.items()
            for index, worker in enumerate(workers)
        ),
        return_exceptions=True,
    )
    cancellation = None
    while True:
        try:
            results = await asyncio.shield(pending)
            break
        except asyncio.CancelledError as exc:
            # Remote work can outlive a cancelled await; keep its ownership until completion.
            stopped = True
            cancellation = exc
    _raise_dispatch_error(results, cancellation, preserve_scoring_error_on_cancel=preserve_scoring_error_on_cancel)
    return {name: values[: len(data)] for name, values in outputs.items()}


def _raise_dispatch_error(
    results: list[BaseException | None],
    cancellation: asyncio.CancelledError | None,
    *,
    preserve_scoring_error_on_cancel: bool,
) -> None:
    scoring_error = next((result for result in results if isinstance(result, ArtifactContractError)), None)
    if scoring_error is None:
        scoring_error = next((result for result in results if isinstance(result, BaseException)), None)
    if cancellation is not None:
        if preserve_scoring_error_on_cancel and scoring_error is not None:
            raise BaseExceptionGroup("Reward scoring failed during cancellation", [scoring_error, cancellation])
        if not isinstance(scoring_error, ArtifactContractError):
            raise cancellation
    if scoring_error is not None:
        raise scoring_error
