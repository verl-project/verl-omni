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
import asyncio
import logging
from collections.abc import Awaitable
from typing import Any

import ray
from verl.checkpoint_engine import CheckpointEngineManager, CheckpointEngineRegistry, RolloutPoolHandle
from verl.utils.distributed.ray_utils import auto_await

logger = logging.getLogger(__name__)

# verl's CheckpointEngineWorker gates the "delta_sharded" backend to sglang
# rollouts (its own consumer rides the sglang custom weight loader / the vLLM
# weight-transfer engine of newer pins), and at this pin verl's vLLM
# ServerAdapter only streams the named_tensors bucketed wire (the delta_flush
# dispatch arrives with verl#7227). verl-omni therefore registers a thin
# subclass of verl's DeltaShardedCheckpointEngine under its own backend name:
# the subclass re-declares the wire as named_tensors and flattens the flush
# stream into sentinel-named pairs. verl's worker and the inherited vLLM
# ServerAdapter weight sender drive the sync; the omni adapter adds checked
# replies for IPC updates. Importing this module performs the
# registration (see verl_omni/__init__.py).
try:
    from verl.checkpoint_engine import DeltaShardedCheckpointEngine

    if DeltaShardedCheckpointEngine is not None:

        class OmniDeltaShardedCheckpointEngine(DeltaShardedCheckpointEngine):
            """verl's delta engine presenting its flushes on the stock named_tensors wire.

            ``receive_weights`` flattens the ``(named, is_last)`` flush stream into
            ``(name#<flush>, tensor)`` pairs: the stock bucketed sender keys each
            bucket's metadata dict by tensor name, so the suffix keeps same-named
            sentinels (``__delta_spec__`` / ``__positions__`` / ``__values__``) of
            separate flushes sharing a bucket from overwriting each other's entry;
            the omni rollout worker parses the suffix back off. Everything else --
            the seed/steady state machine, snapshot priming, sparse gather, wire
            encoding -- is verl's, inherited unchanged.
            """

            wire_format = "named_tensors"

            def receive_weights(self, global_steps: int | None = None):
                """Yield the flush stream flattened into ``(name#flush, tensor)`` pairs.

                Every rank must drain this generator to the end: the receive loop's
                collective broadcasts deadlock otherwise. Dropping the per-flush
                ``is_last`` is safe -- flush boundaries are keyed off the sentinel
                ordering, and the bucketed channel marks its final bucket after this
                generator is drained, which is what completes the receiver.
                """
                yield from _flatten_flush_stream(super().receive_weights(global_steps))

        CheckpointEngineRegistry.register("omni_delta_sharded")(OmniDeltaShardedCheckpointEngine)
except ImportError:  # verl records the failure; Registry.get reports it on use
    pass


def _flatten_flush_stream(flushes):
    """Yield ``(name#flush, tensor)`` from ``(named_tensors, is_last)`` flushes.

    ``is_last`` is dropped on purpose: the bucketed sender marks the final
    bucket after this generator is drained, and that is what completes the
    receiver. The suffix keeps same-named sentinels of separate flushes that
    share a bucket from overwriting each other.
    """
    for flush_idx, (named, _is_last) in enumerate(flushes):
        for name, tensor in named:
            yield f"{name}#{flush_idx}", tensor


async def _gather_shielded(*awaitables: Awaitable[Any]) -> list[Any]:
    """Settle rollback work before the caller re-raises the original pause failure."""
    pending = asyncio.gather(*awaitables, return_exceptions=True)
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            continue
    return pending.result()


class OmniRolloutPoolHandle(RolloutPoolHandle):
    """Pool handle that can also pause a pool without aborting its in-flight requests.

    The manager actor must host ``pause_generation_pool`` (``DiffusionLLMServerManager``).
    """

    async def pause_generation(self, mode: str = "keep"):
        await self._manager.pause_generation_pool.remote(self.name, mode=mode)


class OmniCheckpointEngineManager(CheckpointEngineManager):
    """Coordinate rollout pausing and LoRA metadata for weight sync."""

    def __init__(self, *args: Any, pause_mode: str = "abort", **kwargs: Any) -> None:
        if pause_mode not in ("abort", "keep"):
            raise ValueError(f"pause_mode must be 'abort' or 'keep', got {pause_mode!r}")
        self._pause_mode = pause_mode
        super().__init__(*args, **kwargs)

    @auto_await
    async def abort_replicas(self, reject_request: bool = False) -> None:
        """Preserve in-flight requests in keep mode unless new requests must be rejected."""
        if getattr(self, "_pause_mode", "abort") == "keep" and not reject_request:
            if self._rollout_pool is not None:
                # The replicas stay in the manager actor; a pause that fails partway resumes the pool.
                try:
                    await self._rollout_pool.pause_generation(mode="keep")
                except BaseException:
                    # The rollback settles under a repeated cancellation; the pause failure is what propagates.
                    (resume_result,) = await _gather_shielded(self._rollout_pool.resume_generation())
                    if isinstance(resume_result, BaseException):
                        logger.warning(
                            "Failed to resume rollout pool %s after keep-pause failure: %r",
                            self._rollout_pool.name,
                            resume_result,
                        )
                    raise
                return
            replicas = tuple(self.replicas)
            if not replicas:
                return

            pause_tasks = [asyncio.create_task(replica.pause_generation(mode="keep")) for replica in replicas]
            pending_pauses = asyncio.gather(*pause_tasks, return_exceptions=True)
            try:
                pause_results = await asyncio.shield(pending_pauses)
            except asyncio.CancelledError:
                for task in pause_tasks:
                    if not task.done():
                        task.cancel()
                await _gather_shielded(pending_pauses)
                await self._resume_after_failed_keep_pause(replicas)
                raise

            pause_errors = [result for result in pause_results if isinstance(result, BaseException)]
            if pause_errors:
                await self._resume_after_failed_keep_pause(replicas)
                raise pause_errors[0]
        else:
            await super().abort_replicas(reject_request=reject_request)

    async def _resume_after_failed_keep_pause(self, replicas: tuple[Any, ...]) -> None:
        async def _resume_replica(replica: Any) -> Any:
            return await replica.resume_generation()

        resume_results = await _gather_shielded(*(_resume_replica(replica) for replica in replicas))
        for idx, result in enumerate(resume_results):
            if isinstance(result, BaseException):
                logger.warning("Failed to resume replica %d after keep-pause failure: %r", idx, result)

    @auto_await
    async def update_weights(self, global_steps: int = None):
        """Fetch the actor's LoRA ``peft_config`` and stash it on the rollout
        workers before delegating to the parent ``update_weights``.
        """
        if self.backend != "naive":
            peft_config = self._fetch_actor_lora_peft_config()
            self._lora_peft_config = peft_config
            await self._push_lora_peft_config_to_replicas(peft_config)
        await super().update_weights(global_steps=global_steps)

    async def _push_lora_peft_config_to_replicas(self, peft_config: dict | None) -> None:
        """Fetch ``peft_config`` from the actor (collective-free) and stash it
        on every rollout replica's worker extension.

        """
        if self._rollout_pool is not None:
            server_handles = (await self._pool_targets()).server_handles
        else:
            server_handles = [replica.server_handle for replica in self.replicas if replica.server_handle is not None]
        futures = [
            handle.collective_rpc.remote(
                "set_pending_lora_peft_config",
                kwargs={"peft_config": peft_config},
            )
            for handle in server_handles
        ]
        if futures:
            ray.get(futures)

    def _fetch_actor_lora_peft_config(self):
        """Return the actor's LoRA ``peft_config`` dict, or ``None``."""
        if not hasattr(self.actor_wg, "get_lora_peft_config"):
            return None
        results = self.actor_wg.get_lora_peft_config()
        for result in results or []:
            if result is not None:
                return result
        return None
