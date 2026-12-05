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
"""Trainer-side bridge onto vLLM-Omni's ``omni_lora_ipc`` weight-transfer engine.

Composes ``vllm_omni.lora.weight_transfer.MergedLoRAIPCTrainerWeightTransferEngine``
and ``LoRAAdapterWeightSource`` over ``vLLMOmniHttpServer``'s four-phase + abort
RPC surface so verl-omni does not duplicate IPC staging, handle wire encoding,
cross-rank coordination, or abort cleanup.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

import torch
from verl.utils.device import get_torch_device

logger = logging.getLogger(__file__)

_THREADSAFE_RESULT_GRACE_S = 5.0

__all__ = [
    "MergedLoRASyncSession",
    "RolloutWeightSyncClient",
    "WeightSyncNotDispatchedError",
    "normalize_peft_config_for_merged_sync",
]


class WeightSyncNotDispatchedError(RuntimeError):
    """Raised when a weight-sync RPC is cancelled before reaching the rollout server."""


def _weight_transfer_rpc_timeout_s() -> float:
    """Client-side timeout for weight-transfer RPCs; env-overridable for tests."""
    return float(os.getenv("VERL_OMNI_WEIGHT_TRANSFER_RPC_TIMEOUT_S", "120"))


def _consume_cancelled_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve any late exception from a cancelled RPC task to suppress loop warnings."""
    if not task.cancelled():
        task.exception()


def _is_timeout_error(exc: BaseException) -> bool:
    """Return True if *exc* or its chained/Ray cause is a timeout error."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, TimeoutError | concurrent.futures.TimeoutError):
            return True
        cur = getattr(cur, "cause", None) or cur.__cause__ or cur.__context__
    return False


def _normalize_value(value: Any) -> Any:
    """Recursively convert sets, tuples, and enums into msgspec-safe primitives."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, set | frozenset):
        return sorted(_normalize_value(item) for item in value)
    if isinstance(value, tuple):
        return [_normalize_value(item) for item in value]
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalize_value(item) for key, item in value.items()}
    return value


def normalize_peft_config_for_merged_sync(peft_config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a msgspec-safe copy of ``peft_config`` with sets sorted into lists.

    PEFT's ``LoraConfig.to_dict()`` emits ``set`` fields (such as
    ``target_modules``) and ``Enum`` values (``peft_type``). Normalizing them
    keeps payloads deterministic across ranks and avoids set-vs-list mismatches
    in the engine's target matcher.
    """
    if peft_config is None:
        return None
    return {key: _normalize_value(value) for key, value in peft_config.items()}


def _load_vllm_omni_trainer_api() -> tuple[Any, Any, Any]:
    """Import phase-2 merged LoRA trainer classes from ``vllm_omni`` lazily."""
    try:
        from vllm_omni.lora.weight_transfer import (
            LoRAAdapterWeightSource,
            MergedLoRAIPCTrainerInitInfo,
            MergedLoRAIPCTrainerWeightTransferEngine,
        )
    except ImportError as exc:
        raise RuntimeError(
            "actor_rollout_ref.model.lora.merge='engine' requires vLLM-Omni with phase-2 merged LoRA "
            "trainer support (MergedLoRAIPCTrainerWeightTransferEngine from vllm-omni#10998, commit "
            "95513b53 or newer)."
        ) from exc
    return LoRAAdapterWeightSource, MergedLoRAIPCTrainerInitInfo, MergedLoRAIPCTrainerWeightTransferEngine


class RolloutWeightSyncClient:
    """``VLLMWeightSyncClient`` adapter forwarding four-phase + abort RPCs to ``vLLMOmniHttpServer``.

    Runs inside the worker thread that executes
    ``MergedLoRAIPCTrainerWeightTransferEngine.send_weights()`` and dispatches
    each Ray actor call back onto the actor's active asyncio event loop.
    """

    def __init__(
        self,
        server_handle: Any,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        call_fn: Callable[..., Any] | None = None,
        cancel_event: threading.Event | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        """Bind to a ``vLLMOmniHttpServer`` Ray handle (or ``None`` on non-sender ranks)."""
        self._server_handle = server_handle
        self._loop = loop
        self._call_fn = call_fn
        self._cancel_event = cancel_event
        self._rpc_timeout_s = rpc_timeout_s
        self._update_weights_dispatched = False
        self._dispatch_timed_out = False
        self._abort_confirmed = False

    def reset_round_state(self) -> None:
        """Reset per-sync dispatch, timeout, and abort-fencing flags."""
        self._update_weights_dispatched = False
        self._dispatch_timed_out = False
        self._abort_confirmed = False

    @property
    def update_weights_dispatched(self) -> bool:
        """Whether ``update_weights`` passed cancellation checks and submitted an RPC this round."""
        return self._update_weights_dispatched

    @property
    def dispatch_timed_out(self) -> bool:
        """Whether a dispatched ``update_weights`` or ``finish_weight_update`` RPC timed out."""
        return self._dispatch_timed_out

    @property
    def abort_confirmed(self) -> bool:
        """Whether ``abort_weight_update`` completed without error in the current round."""
        return self._abort_confirmed

    def set_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        """Update the asyncio loop used to schedule remote actor calls."""
        self._loop = loop

    def set_cancel_event(self, cancel_event: threading.Event | None) -> None:
        """Update the cancellation signal checked before non-abort RPC steps."""
        self._cancel_event = cancel_event

    def _effective_rpc_timeout_s(self) -> float:
        return self._rpc_timeout_s if self._rpc_timeout_s is not None else _weight_transfer_rpc_timeout_s()

    def _check_cancelled(self, method_name: str) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise WeightSyncNotDispatchedError(f"Merged LoRA weight sync cancelled before {method_name}.")

    def _invoke_on_loop(
        self,
        method_name: str,
        remote_fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        allow_when_cancelled: bool,
    ) -> Any:
        loop = self._loop
        if loop is None:
            raise RuntimeError("RolloutWeightSyncClient requires an active asyncio loop or call_fn.")
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            raise RuntimeError(
                "RolloutWeightSyncClient cannot block the active event loop thread; "
                "run sync() in a worker thread or pass call_fn."
            )
        timeout = self._effective_rpc_timeout_s()

        async def _await_remote() -> Any:
            return await remote_fn(*args, **kwargs)

        async def _call_remote() -> Any:
            if not allow_when_cancelled:
                self._check_cancelled(method_name)
            if method_name == "update_weights":
                self._update_weights_dispatched = True
            remote_task = asyncio.create_task(_await_remote())
            done, _ = await asyncio.wait({remote_task}, timeout=timeout)
            if not done:
                remote_task.cancel()
                remote_task.add_done_callback(_consume_cancelled_task_exception)
                raise TimeoutError(f"Merged LoRA weight sync RPC {method_name} timed out after {timeout}s.")
            return remote_task.result()

        future = asyncio.run_coroutine_threadsafe(_call_remote(), loop)
        try:
            return future.result(timeout=timeout + _THREADSAFE_RESULT_GRACE_S)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            raise TimeoutError(f"Merged LoRA weight sync RPC {method_name} timed out after {timeout}s.") from exc

    def _invoke(self, method_name: str, *args: Any, allow_when_cancelled: bool = False, **kwargs: Any) -> Any:
        if not allow_when_cancelled:
            self._check_cancelled(method_name)
        if self._server_handle is None:
            raise RuntimeError(f"RolloutWeightSyncClient.{method_name} called without a rollout server handle.")
        remote_fn = getattr(self._server_handle, method_name).remote
        try:
            if self._call_fn is not None:
                if method_name == "update_weights":
                    self._update_weights_dispatched = True
                result = self._call_fn(remote_fn, *args, **kwargs)
            else:
                result = self._invoke_on_loop(
                    method_name,
                    remote_fn,
                    args,
                    kwargs,
                    allow_when_cancelled=allow_when_cancelled,
                )
        except Exception as exc:
            if (
                _is_timeout_error(exc)
                and method_name in {"update_weights", "finish_weight_update"}
                and self._update_weights_dispatched
            ):
                self._dispatch_timed_out = True
            raise
        if method_name == "abort_weight_update":
            self._abort_confirmed = True
        return result

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        """Send the backend initialization handshake to enabled rollout stages."""
        self._invoke("init_weight_transfer_engine", init_info)

    def start_weight_update(self, update_id: str | None = None) -> None:
        """Open a weight-update session, tagging it with ``update_id`` when provided."""
        if update_id is None:
            self._invoke("start_weight_update")
        else:
            self._invoke("start_weight_update", update_id=update_id)

    def update_weights(self, update_info: dict[str, Any]) -> None:
        """Deliver one serialized merged-LoRA IPC chunk to enabled rollout stages."""
        self._invoke("update_weights", update_info)

    def finish_weight_update(self) -> None:
        """Commit the active weight-update session on enabled rollout stages."""
        self._invoke("finish_weight_update")

    def abort_weight_update(self, update_id: str | None = None) -> bool:
        """Abort an active session without committing; returns False if another session owns it."""
        if update_id is None:
            return bool(self._invoke("abort_weight_update", allow_when_cancelled=True))
        return bool(self._invoke("abort_weight_update", allow_when_cancelled=True, update_id=update_id))


class MergedLoRASyncSession:
    """Reusable per-worker trainer session for ``omni_lora_ipc`` weight syncs.

    Initializes ``MergedLoRAIPCTrainerWeightTransferEngine`` on the first sync
    (triggering ``init_weight_transfer_engine`` once on sender ranks) and swaps
    in updated adapter tensors via ``LoRAAdapterWeightSource.update`` on later
    steps.
    """

    def __init__(
        self,
        *,
        server_handle: Any,
        is_sender: bool,
        rank: int = 0,
        process_group: Any = None,
        device: torch.device | int | None = None,
        lora_int_id: int = 1,
        encode_handles: bool = True,
        call_fn: Callable[..., Any] | None = None,
        gpu_uuid: str | None = None,
        reduce_tensor_fn: Callable[[torch.Tensor], tuple[Any, tuple[Any, ...]]] | None = None,
        stage_tensor_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ipc_collect_fn: Callable[[], None] | None = None,
        synchronize_fn: Callable[[], None] | None = None,
        release_ipc_counter_fn: Callable[[tuple[Any, ...]], None] | None = None,
        rpc_timeout_s: float | None = None,
    ) -> None:
        """Configure the session state and optional test/runtime seams."""
        self.server_handle = server_handle
        self.is_sender = is_sender
        self.rank = rank
        self._process_group = process_group
        self._device = device
        self._lora_int_id = lora_int_id
        self._encode_handles = encode_handles
        self._gpu_uuid = gpu_uuid
        self._reduce_tensor_fn = reduce_tensor_fn
        self._stage_tensor_fn = stage_tensor_fn
        self._ipc_collect_fn = ipc_collect_fn
        self._synchronize_fn = synchronize_fn
        self._release_ipc_counter_fn = release_ipc_counter_fn
        self._client = RolloutWeightSyncClient(server_handle, call_fn=call_fn, rpc_timeout_s=rpc_timeout_s)
        self._source: Any = None
        self._engine: Any = None
        self._retained_staged_tensors: list[torch.Tensor] = []
        self._round_staged_tensors: list[torch.Tensor] = []
        self._round_unreleased_handles: list[tuple[Any, ...]] = []
        self._round_ipc_collect_requested = False
        self._orig_release_ipc_counter_fn: Callable[[tuple[Any, ...]], None] | None = None
        self._orig_ipc_collect_fn: Callable[[], None] | None = None

    @property
    def retained_staged_tensors(self) -> tuple[torch.Tensor, ...]:
        """Staged tensors kept alive after an unfenced RPC timeout until receiver fencing or shutdown."""
        return tuple(self._retained_staged_tensors)

    def release_retained_buffers(self) -> None:
        """Drop staged tensors retained after an unfenced timeout once the receiver is fenced or stopped."""
        self._retained_staged_tensors.clear()
        if self._orig_ipc_collect_fn is not None:
            self._orig_ipc_collect_fn()

    def _mark_handle_released(self, ipc_args: tuple[Any, ...]) -> None:
        for idx, pending in enumerate(self._round_unreleased_handles):
            if pending is ipc_args:
                del self._round_unreleased_handles[idx]
                return
        for idx, pending in enumerate(self._round_unreleased_handles):
            if pending == ipc_args:
                del self._round_unreleased_handles[idx]
                return

    def _install_engine_cleanup_hooks(self, engine: Any) -> None:
        """Track per-round staged tensors and IPC exports so cleanup matches actual dispatch state."""
        orig_stage = getattr(engine, "_stage_tensor_fn", None)
        if callable(orig_stage):

            def _tracked_stage(tensor: torch.Tensor) -> torch.Tensor:
                staged = orig_stage(tensor)
                self._round_staged_tensors.append(staged)
                return staged

            engine._stage_tensor_fn = _tracked_stage

        orig_reduce = getattr(engine, "_reduce_tensor_fn", None)
        if callable(orig_reduce):

            def _tracked_reduce(tensor: torch.Tensor) -> tuple[Any, tuple[Any, ...]]:
                rebuild_fn, ipc_args = orig_reduce(tensor)
                self._round_unreleased_handles.append(ipc_args)
                return rebuild_fn, ipc_args

            engine._reduce_tensor_fn = _tracked_reduce

        orig_release = getattr(engine, "_release_ipc_counter_fn", None)
        self._orig_release_ipc_counter_fn = orig_release if callable(orig_release) else None
        if self._orig_release_ipc_counter_fn is not None:
            release_fn = self._orig_release_ipc_counter_fn

            def _tracked_release(ipc_args: tuple[Any, ...]) -> None:
                try:
                    release_fn(ipc_args)
                finally:
                    self._mark_handle_released(ipc_args)

            engine._release_ipc_counter_fn = _tracked_release

        orig_collect = getattr(engine, "_ipc_collect_fn", None)
        self._orig_ipc_collect_fn = orig_collect if callable(orig_collect) else None
        if self._orig_ipc_collect_fn is not None:

            def _deferred_collect() -> None:
                self._round_ipc_collect_requested = True

            engine._ipc_collect_fn = _deferred_collect

    def _coordinate_failure_cleanup(
        self,
        local_dispatched: bool,
        local_unfenced_timeout: bool,
    ) -> tuple[bool, bool]:
        """Agree across ranks whether any sender dispatched handles or hit an unfenced timeout."""
        if not torch.distributed.is_initialized():
            return local_dispatched, local_unfenced_timeout
        world_size = torch.distributed.get_world_size(group=self._process_group)
        if world_size <= 1:
            return local_dispatched, local_unfenced_timeout
        outcomes: list[Any] = [None] * world_size
        try:
            torch.distributed.all_gather_object(
                outcomes,
                (local_dispatched, local_unfenced_timeout),
                group=self._process_group,
            )
        except Exception as exc:
            logger.warning(
                "Failed to coordinate omni_lora_ipc cleanup outcome across ranks; retaining IPC buffers: %s",
                exc,
                exc_info=True,
            )
            return True, True
        any_dispatched = any(bool(item[0]) for item in outcomes if isinstance(item, tuple) and len(item) == 2)
        any_unfenced = any(bool(item[1]) for item in outcomes if isinstance(item, tuple) and len(item) == 2)
        return any_dispatched, any_unfenced

    def _finalize_round_after_success(self) -> None:
        self._round_unreleased_handles.clear()
        self._round_staged_tensors.clear()
        if self._round_ipc_collect_requested and self._orig_ipc_collect_fn is not None:
            self._round_ipc_collect_requested = False
            self._orig_ipc_collect_fn()

    def _finalize_round_after_failure(self) -> None:
        local_dispatched = self._client.update_weights_dispatched
        local_unfenced_timeout = (
            local_dispatched and self._client.dispatch_timed_out and not self._client.abort_confirmed
        )
        any_dispatched, any_unfenced_timeout = self._coordinate_failure_cleanup(
            local_dispatched,
            local_unfenced_timeout,
        )
        if any_unfenced_timeout:
            self._retained_staged_tensors.extend(self._round_staged_tensors)
            self._round_staged_tensors.clear()
            self._round_unreleased_handles.clear()
            self._round_ipc_collect_requested = False
            logger.warning(
                "Retaining %d staged omni_lora_ipc tensor(s) after an unfenced RPC timeout until "
                "the rollout session is fenced or the receiver stops.",
                len(self._retained_staged_tensors),
            )
            return

        if not any_dispatched and self._round_unreleased_handles and self._orig_release_ipc_counter_fn is not None:
            for ipc_args in self._round_unreleased_handles:
                try:
                    self._orig_release_ipc_counter_fn(ipc_args)
                except Exception as exc:
                    logger.warning(
                        "Failed to release unpublished CUDA IPC counter after cancelled dispatch: %s",
                        exc,
                        exc_info=True,
                    )
        self._round_unreleased_handles.clear()
        self._round_staged_tensors.clear()
        if self._round_ipc_collect_requested and self._orig_ipc_collect_fn is not None:
            self._round_ipc_collect_requested = False
            try:
                self._orig_ipc_collect_fn()
            except Exception as exc:
                logger.warning(
                    "ipc_collect failed during omni_lora_ipc failure cleanup: %s",
                    exc,
                    exc_info=True,
                )

    def _coordinate_init(self, local_error: BaseException | None) -> None:
        """Exchange initialization status across the transfer group before entering collectives."""
        if not torch.distributed.is_initialized():
            if local_error is not None:
                raise local_error
            return
        world_size = torch.distributed.get_world_size(group=self._process_group)
        if world_size <= 1:
            if local_error is not None:
                raise local_error
            return
        local_msg = f"{type(local_error).__name__}: {local_error}" if local_error is not None else None
        outcomes: list[str | None] = [None] * world_size
        torch.distributed.all_gather_object(outcomes, local_msg, group=self._process_group)
        if local_error is not None:
            raise local_error
        for peer_rank, peer_msg in enumerate(outcomes):
            if peer_msg is not None:
                raise RuntimeError(f"Merged LoRA weight-transfer initialization failed on rank {peer_rank}: {peer_msg}")

    def _init_trainer_engine(
        self,
        lora_weights: Mapping[str, torch.Tensor],
        normalized_cfg: dict[str, Any],
    ) -> None:
        """Initialize the upstream trainer engine and coordinate failures across ranks."""
        source: Any = None
        engine: Any = None
        init_error: BaseException | None = None
        try:
            source_cls, init_info_cls, trainer_engine_cls = _load_vllm_omni_trainer_api()
            source = source_cls(lora_weights, normalized_cfg, lora_int_id=self._lora_int_id)
            device = self._device
            if device is None and self._gpu_uuid is None:
                device = get_torch_device().current_device()
            # IPCTrainerInitInfo derives is_sender from ``rank == 0``; map each
            # rollout replica's leader (rollout_rank == 0) to rank=0 so multi-
            # replica colocated setups publish to every replica server handle.
            init_rank = 0 if self.is_sender else max(1, self.rank)
            init_info = init_info_cls(
                rank=init_rank,
                packed=False,
                process_group=self._process_group,
                encode_handles=self._encode_handles,
                lora_int_id=self._lora_int_id,
                device=device,
                gpu_uuid=self._gpu_uuid,
                reduce_tensor_fn=self._reduce_tensor_fn,
                stage_tensor_fn=self._stage_tensor_fn,
                ipc_collect_fn=self._ipc_collect_fn,
                synchronize_fn=self._synchronize_fn,
                release_ipc_counter_fn=self._release_ipc_counter_fn,
            )
            engine = trainer_engine_cls.trainer_init(init_info, client=self._client, source=source)
        except Exception as exc:
            init_error = exc
        self._coordinate_init(init_error)
        self._install_engine_cleanup_hooks(engine)
        self._source = source
        self._engine = engine

    def sync(
        self,
        lora_weights: Mapping[str, torch.Tensor],
        peft_config: Mapping[str, Any] | None,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """Publish one adapter snapshot through ``MergedLoRAIPCTrainerWeightTransferEngine``."""
        normalized_cfg = normalize_peft_config_for_merged_sync(peft_config)
        if not normalized_cfg:
            raise ValueError("engine-side LoRA merge requires a non-empty peft_config.")

        self._client.set_loop(loop)
        self._client.set_cancel_event(cancel_event)
        try:
            if self._engine is None:
                self._init_trainer_engine(lora_weights, normalized_cfg)
            else:
                self._source.update(lora_weights, peft_config=normalized_cfg, lora_int_id=self._lora_int_id)

            self._client.reset_round_state()
            self._round_staged_tensors.clear()
            self._round_unreleased_handles.clear()
            self._round_ipc_collect_requested = False
            try:
                self._engine.send_weights()
            except BaseException:
                self._finalize_round_after_failure()
                raise
            self._finalize_round_after_success()
        finally:
            self._client.set_cancel_event(None)
