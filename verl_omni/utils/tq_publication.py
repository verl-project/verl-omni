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
"""Sealed candidate publication and manifest-based group readiness for TransferQueue.

Scheduling, writer ownership, and readiness rules:
- ``PolicyGradientDiffusionTrainerV1`` mints fresh ``uuid4`` prompt UIDs per generation or
  validation batch (``_fetch_one_gen_batch``, ``_validate``) and only re-dispatches existing
  ``(partition_id, uid)`` keys in ``_reissue_inflight_prompts`` once in ``fit()`` before the
  training loop on checkpoint-restored ``train`` keys that no live worker is executing. Because
  ``DiffusionAgentLoopWorkerTQ.generate_sequences`` spawns background ``_run_prompt`` tasks
  without a per-key TransferQueue lock, each attempt claims ``publication_writer_id`` (equal to
  ``publication_attempt_id``) with ``status="running"`` and fences retry clears, trajectory puts,
  commit puts, and abort puts against superseded writers.
- ``PromptPublication`` buffers sealed candidate payloads in worker memory and writes the prompt
  manifest only after all eligible ``{uid}_{session}_0`` puts succeed and remain intact.
- Strict training modes (``colocate_async``, ``separate_async``, and ``sync`` with
  ``trainer.v1.sampler.drop_incomplete_groups=true``) set ``require_complete_groups=True``
  (``allow_partial=False`` on ``partition_id="train"``): only ``status="finished"`` +
  ``publication_state="committed"`` groups with all ``0..expected_count - 1`` canonical
  ``{uid}_{session}_0`` rows matching ``publication_attempt_id`` become sampleable.
- Validation (``partition_id="val"``) and default ``sync`` training
  (``drop_incomplete_groups=false``) set ``allow_partial=True``: default ``sync`` dispatches
  ``train_batch_size`` prompts without the ``drop_incomplete_groups`` eviction/refill loop, so
  ``status="failure"`` + ``publication_state="partial"`` groups remain sampleable with their
  manifest-listed surviving ``{uid}_{session}_0`` subset. Zero-survivor groups mark
  ``status="failure"`` (unstamped on a first attempt with no row puts, or
  ``publication_state="failed"`` with ``publication_sessions=[]`` on retries and post-put
  aborts) and admit zero rows.
- Single-survivor (``1`` of ``rollout.n``) behavior in default ``sync``:
  - ``ReplayBuffer`` records ``status="failure"`` groups in ``failure_keys``, bypassing
    ``finished_keys``-only DAPO group filtering.
  - Policy-gradient updates (Flow-GRPO, Dance-GRPO, Flow-DPPO, GRPO-Guard) pad missing slots in
    ``_balance_batch`` (``_balance_is_pad`` excluded from statistics and zeroed) and center the
    sole survivor against its own group mean (``advantage = 0.0``, zero policy-gradient signal).
  - Direct-preference updates do not run ``_balance_batch``: ``DGPO``, ``CRD``, and
    ``DiffusionART`` reject ``drop_incomplete_groups=false`` during config validation; Online
    DPO skips groups with fewer than two candidates (raising ``RuntimeError`` if zero pairs
    remain across the batch); ``AWM`` centers the survivor to ``advantage = 0.0`` (zeroing
    ``policy_loss`` while keeping KL terms active, with no ``reward_prob``); ``OmniNFT`` centers
    the survivor to ``advantage = 0.0`` (``reward_prob = 0.5``, zero reward-term signal while
    retaining contraction toward ``old`` and ``ref_kl_loss``); ``DiffusionNFT`` does the same
    when ``len(rewards) > 1`` across the batch (or ``global_std=false``), whereas under default
    ``global_std=true`` its ``torch.std(rewards)`` (``correction=1``) yields ``NaN`` if a single
    survivor is the only row in the entire batch. Any dropped rows or skipped pairs in Online
    DPO, ``DiffusionNFT``, ``OmniNFT``, or ``AWM`` also shrink ``len(data)``, failing actor
    mini-batch or DP divisibility whenever the surviving count no longer divides evenly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from collections import defaultdict
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from typing import Any

import ray
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync

from verl_omni.utils.asyncio_utils import await_owned, settle_owned

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

PUBLICATION_SCHEMA_VERSION = 1
TAG_PUBLICATION_VERSION = "publication_version"
TAG_PUBLICATION_ATTEMPT_ID = "publication_attempt_id"
TAG_PUBLICATION_WRITER_ID = "publication_writer_id"
TAG_PUBLICATION_STATE = "publication_state"
TAG_PUBLICATION_EXPECTED_COUNT = "publication_expected_count"
TAG_PUBLICATION_SESSIONS = "publication_sessions"
TAG_PUBLICATION_SESSION_ID = "publication_session_id"

PUBLICATION_STATE_SEALED = "sealed"
PUBLICATION_STATE_COMMITTED = "committed"
PUBLICATION_STATE_PARTIAL = "partial"
PUBLICATION_STATE_FAILED = "failed"

_VERSIONED_TAG_KEYS = (
    TAG_PUBLICATION_VERSION,
    TAG_PUBLICATION_ATTEMPT_ID,
    TAG_PUBLICATION_WRITER_ID,
    TAG_PUBLICATION_STATE,
    TAG_PUBLICATION_EXPECTED_COUNT,
    TAG_PUBLICATION_SESSIONS,
    TAG_PUBLICATION_SESSION_ID,
)
_UNSET = object()
_DEFAULT_ASYNC_KV_LIST = tq.async_kv_list
_DEFAULT_ASYNC_KV_PUT = tq.async_kv_put
_DEFAULT_ASYNC_KV_CLEAR = tq.async_kv_clear
_ACTIVE_PROMPT_LEASE: ContextVar[Any] = ContextVar("_active_prompt_lease", default=None)
_GLOBAL_LOCK_CACHE: dict[tuple[int, Any], bool] = {}

__all__ = [
    "PUBLICATION_SCHEMA_VERSION",
    "PUBLICATION_STATE_COMMITTED",
    "PUBLICATION_STATE_FAILED",
    "PUBLICATION_STATE_PARTIAL",
    "PUBLICATION_STATE_SEALED",
    "TAG_PUBLICATION_ATTEMPT_ID",
    "TAG_PUBLICATION_EXPECTED_COUNT",
    "TAG_PUBLICATION_SESSIONS",
    "TAG_PUBLICATION_SESSION_ID",
    "TAG_PUBLICATION_STATE",
    "TAG_PUBLICATION_VERSION",
    "TAG_PUBLICATION_WRITER_ID",
    "PromptPublication",
    "SealedReplayBuffer",
    "SealedReplayBufferAsync",
    "SupersededPublicationError",
    "rollback_trajectory_keys",
    "trajectory_uid_from_key",
    "validate_committed_group",
    "validate_publication_version",
]


class SupersededPublicationError(Exception):
    """Raised when a newer attempt or consumer takes ownership of a prompt key."""


def trajectory_uid_from_key(key: str) -> str:
    """Extract the prompt uid from a ``{uid}_{session}_{output}`` TransferQueue key."""
    parts = key.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else key.split("_")[0]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_token(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and "_" not in value


def _row_has_single_writer(tag: Mapping[str, Any], attempt_id: str) -> bool:
    prefix = f"{TAG_PUBLICATION_WRITER_ID}:"
    writers = [k for k in tag if isinstance(k, str) and k.startswith(prefix)]
    return not writers or writers == [f"{prefix}{attempt_id}"]


def _use_live_tq(tq_mod: Any) -> bool:
    return (
        tq_mod.async_kv_put is _DEFAULT_ASYNC_KV_PUT
        and tq_mod.async_kv_list is _DEFAULT_ASYNC_KV_LIST
        and getattr(tq_mod.interface, "_TQ_CLIENT", None) is not None
    )


def _can_clear_tq(tq_mod: Any) -> bool:
    return (
        tq_mod.async_kv_clear is not _DEFAULT_ASYNC_KV_CLEAR
        or getattr(tq_mod.interface, "_TQ_CLIENT", None) is not None
        or ray.is_initialized()
    )


async def _has_global_kv_lock(tq_mod: Any) -> bool:
    if getattr(tq.kv_lock, "_owned", None):
        return True
    if not ray.is_initialized():
        return False
    ctrl = getattr(tq_mod.interface, "_TQ_CONTROLLER", None)
    actor_id = getattr(ctrl, "_ray_actor_id", None)
    cache_key = (int(getattr(tq.kv_lock, "_closes", 0)), actor_id)
    if actor_id is not None and cache_key in _GLOBAL_LOCK_CACHE:
        return _GLOBAL_LOCK_CACHE[cache_key]

    def _probe() -> bool:
        try:
            ray.get_actor(tq.kv_lock._manager_name(0), namespace=tq.utils.common.ray_namespace())
            return True
        except Exception:
            return False

    available = await asyncio.to_thread(_probe)
    if actor_id is not None:
        _GLOBAL_LOCK_CACHE[cache_key] = available
    return available


@asynccontextmanager
async def _live_prompt_lock(tq_mod: Any, partition_id: str, uid: str) -> AsyncIterator[Any]:
    if not _use_live_tq(tq_mod):
        yield None
        return
    if tq.kv_lock._holding.get() == [True]:
        yield _ACTIVE_PROMPT_LEASE.get()
        return
    async with AsyncExitStack() as stack:
        lease = _ACTIVE_PROMPT_LEASE.get()
        if tq.kv_lock._holding_global.get() != [True] and await _has_global_kv_lock(tq_mod):
            timeout_s = float(getattr(tq.client, "TQ_CONTROLLER_SEND_RECV_TIMEOUT", 200))
            lease = await stack.enter_async_context(
                tq.kv_lock.async_kv_global_lock(uid, partition_id, lease_s=max(60.0, 3.0 * (timeout_s + 15.0)))
            )
        await stack.enter_async_context(tq.kv_lock.async_kv_local_lock(uid, partition_id))
        token = _ACTIVE_PROMPT_LEASE.set(lease)
        try:
            yield lease
        finally:
            _ACTIVE_PROMPT_LEASE.reset(token)


async def _settle(awaitable: Any, *, shield_cancel: bool = False) -> tuple[Any, BaseException | None]:
    res, err, cancel = await settle_owned(awaitable)
    if cancel is not None and not shield_cancel:
        raise cancel
    return res, err


async def _await_shielded(awaitable: Any) -> Any:
    res, err = await _settle(awaitable, shield_cancel=True)
    if err is not None:
        raise err
    return res


async def _read_partition_tags(
    tq_mod: Any, keys: list[str], partition_id: str, *, shield_cancel: bool = False
) -> tuple[str, dict[str, Mapping[str, Any]]]:
    if tq_mod.async_kv_list is not _DEFAULT_ASYNC_KV_LIST:
        listing, error = await _settle(tq_mod.async_kv_list(partition_id), shield_cancel=shield_cancel)
        if error is not None or not isinstance(listing, Mapping):
            return "error", {}
        part = listing.get(partition_id)
        if not isinstance(part, Mapping):
            return "ok", {}
        return "ok", {k: v for k in keys if isinstance((v := part.get(k)), Mapping)}
    if getattr(tq_mod.interface, "_TQ_CLIENT", None) is None:
        return "untracked", {}
    client = tq_mod.get_client()
    meta, error = await _settle(
        client.async_kv_retrieve_meta(keys=keys, partition_id=partition_id, create=False),
        shield_cancel=shield_cancel,
    )
    if error is not None or meta is None:
        return "error", {}
    size = getattr(meta, "size", 0)
    custom = getattr(meta, "custom_meta", None) or ()
    if size == 0:
        return "ok", {}
    if len(custom) != size:
        return "error", {}
    found = keys
    if size != len(keys):
        resolved, key_err = await _settle(
            client.async_kv_retrieve_keys(meta.global_indexes, partition_id),
            shield_cancel=shield_cancel,
        )
        if key_err is not None or not isinstance(resolved, list) or len(resolved) != len(custom):
            return "error", {}
        found = resolved
    return "ok", {k: v for k, v in zip(found, custom, strict=True) if isinstance(v, Mapping)}


async def rollback_trajectory_keys(keys: Sequence[str], partition_id: str, *, tq_mod: Any = tq) -> None:
    """Best-effort clear for standalone trajectory puts outside a prompt publication."""
    target = list(keys)
    if not target or not _can_clear_tq(tq_mod):
        return
    _res, err = await _settle(tq_mod.async_kv_clear(keys=target, partition_id=partition_id), shield_cancel=True)
    if err is not None:
        logger.warning(
            "Failed to roll back uncommitted trajectory keys %s in partition=%s: %s", target, partition_id, err
        )


def validate_publication_version(tag: Mapping[str, Any], *, key: str) -> int | None:
    """Return the validated publication schema version or ``None`` for legacy rows."""
    if TAG_PUBLICATION_VERSION not in tag:
        return None
    version = tag[TAG_PUBLICATION_VERSION]
    if not _is_int(version) or version != PUBLICATION_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported TransferQueue publication schema version {version!r} for key {key!r}; "
            f"expected {PUBLICATION_SCHEMA_VERSION}."
        )
    return version


class PromptPublication:
    """Track per-candidate sealing, writer ownership fencing, and atomic prompt-group commit."""

    def __init__(
        self,
        uid: str,
        expected_count: int,
        *,
        attempt_id: str | None = None,
        allow_partial: bool = False,
        partition_id: str = "train",
    ) -> None:
        # Upstream ReplayBuffer derives uid via key.split("_")[0], so prompt uids cannot contain "_".
        if not _is_token(uid):
            raise ValueError(f"uid must be a non-empty string without '_', got {uid!r}")
        if not _is_int(expected_count) or expected_count <= 0:
            raise ValueError(f"expected_count must be a positive integer, got {expected_count!r}")
        resolved_attempt = secrets.token_hex(16) if attempt_id is None else attempt_id
        if not _is_token(resolved_attempt):
            raise ValueError(f"attempt_id must be a non-empty string without '_', got {resolved_attempt!r}")

        self.uid = uid
        self.expected_count = expected_count
        self.attempt_id = resolved_attempt
        self.allow_partial = allow_partial
        self.partition_id = partition_id
        self.failed = False
        self.is_retry = False
        self.writer_claimed = False
        self._commit_dispatched = False
        self._sealed_sessions: set[int] = set()
        self._failed_sessions: set[int] = set()
        self._buffered_outputs: dict[int, Any] = {}

    @property
    def sealed_sessions(self) -> list[int]:
        """Sorted session ids sealed for this attempt."""
        return sorted(self._sealed_sessions)

    @property
    def failed_sessions(self) -> list[int]:
        """Sorted session ids that failed for this attempt."""
        return sorted(self._failed_sessions)

    @property
    def is_complete(self) -> bool:
        """True only when every expected session sealed with zero failures."""
        return not self.failed and len(self._sealed_sessions) == self.expected_count

    @property
    def session_keys(self) -> list[str]:
        """Canonical ``{uid}_{session}_0`` keys for ``0..expected_count - 1``."""
        return [f"{self.uid}_{sid}_0" for sid in range(self.expected_count)]

    @asynccontextmanager
    async def lock_prompt(self, tq_mod: Any = tq) -> AsyncIterator[Any]:
        """Serialize live TransferQueue operations on ``(partition_id, uid)``."""
        async with _live_prompt_lock(tq_mod, self.partition_id, self.uid) as lease:
            yield lease

    def _check_session(self, session_id: int) -> None:
        if not _is_int(session_id) or not (0 <= session_id < self.expected_count):
            raise ValueError(f"session_id {session_id!r} out of range [0, {self.expected_count}) for uid={self.uid!r}")

    def seal(self, session_id: int, output: Any = _UNSET) -> bool:
        """Seal one candidate; drop ``output`` immediately if the group is already failed and strict."""
        self._check_session(session_id)
        if isinstance(output, BaseException):
            raise ValueError(f"Cannot seal exception {output!r} for uid={self.uid!r}")
        if session_id in self._sealed_sessions or session_id in self._failed_sessions:
            raise ValueError(f"Session {session_id} already settled for uid={self.uid!r}")
        if self.failed and not self.allow_partial:
            return False
        self._sealed_sessions.add(session_id)
        if output is not _UNSET:
            self._buffered_outputs[session_id] = output
        return True

    def fail(self, session_id: int) -> None:
        """Mark a session failed and immediately release buffered sibling payloads when strict."""
        self._check_session(session_id)
        if session_id in self._sealed_sessions:
            raise ValueError(f"Cannot fail already sealed session {session_id} for uid={self.uid!r}")
        self._failed_sessions.add(session_id)
        self.failed = True
        if not self.allow_partial:
            self._buffered_outputs.clear()

    def pop_buffered_outputs(self) -> list[tuple[int, Any]]:
        """Pop and return buffered outputs eligible for publication, releasing references."""
        if not self.is_complete and not (self.allow_partial and self._buffered_outputs):
            self._buffered_outputs.clear()
            return []
        outputs = [(sid, self._buffered_outputs[sid]) for sid in sorted(self._buffered_outputs)]
        self._buffered_outputs.clear()
        return outputs

    def row_tag(self, session_id: int) -> dict[str, Any]:
        """Return sealed-publication metadata attached to one trajectory row."""
        self._check_session(session_id)
        return {
            TAG_PUBLICATION_VERSION: PUBLICATION_SCHEMA_VERSION,
            TAG_PUBLICATION_ATTEMPT_ID: self.attempt_id,
            f"{TAG_PUBLICATION_WRITER_ID}:{self.attempt_id}": True,
            TAG_PUBLICATION_STATE: PUBLICATION_STATE_SEALED,
            TAG_PUBLICATION_EXPECTED_COUNT: self.expected_count,
            TAG_PUBLICATION_SESSION_ID: session_id,
        }

    def commit_tag(self, group_version: int | None) -> dict[str, Any]:
        """Build the atomic prompt manifest tag after all eligible trajectory puts succeed."""
        sessions = self.sealed_sessions
        if self.is_complete:
            if not _is_int(group_version):
                raise ValueError(f"group_version must be an integer, got {group_version!r} for uid={self.uid!r}")
            assert group_version is not None
            return {
                "status": "finished",
                "global_steps": group_version + 1,
                TAG_PUBLICATION_VERSION: PUBLICATION_SCHEMA_VERSION,
                TAG_PUBLICATION_ATTEMPT_ID: self.attempt_id,
                TAG_PUBLICATION_STATE: PUBLICATION_STATE_COMMITTED,
                TAG_PUBLICATION_EXPECTED_COUNT: self.expected_count,
                TAG_PUBLICATION_SESSIONS: sessions,
            }
        if self.allow_partial and sessions:
            return {
                "status": "failure",
                TAG_PUBLICATION_VERSION: PUBLICATION_SCHEMA_VERSION,
                TAG_PUBLICATION_ATTEMPT_ID: self.attempt_id,
                TAG_PUBLICATION_STATE: PUBLICATION_STATE_PARTIAL,
                TAG_PUBLICATION_EXPECTED_COUNT: self.expected_count,
                TAG_PUBLICATION_SESSIONS: sessions,
            }
        return self.abort_tag()

    def abort_tag(self, *, stamp_attempt: bool = False) -> dict[str, Any]:
        """Abort buffered state and return a terminal failure tag."""
        self.failed = True
        self._sealed_sessions.clear()
        self._buffered_outputs.clear()
        if not stamp_attempt:
            return {"status": "failure"}
        return {
            "status": "failure",
            TAG_PUBLICATION_VERSION: PUBLICATION_SCHEMA_VERSION,
            TAG_PUBLICATION_ATTEMPT_ID: self.attempt_id,
            TAG_PUBLICATION_STATE: PUBLICATION_STATE_FAILED,
            TAG_PUBLICATION_EXPECTED_COUNT: self.expected_count,
            TAG_PUBLICATION_SESSIONS: [],
        }

    def _matches_owner(self, prompt_tag: Mapping[str, Any] | None) -> bool:
        if prompt_tag is None:
            return False
        if prompt_tag.get(TAG_PUBLICATION_WRITER_ID) == self.attempt_id:
            return prompt_tag.get("status") == "running"
        return not self.writer_claimed and prompt_tag.get("status") == "pending"

    def _note_prior_tag(self, prior_tag: Mapping[str, Any] | None, *, from_post_put: bool = False) -> None:
        if prior_tag is None:
            return
        prior_attempt = prior_tag.get(TAG_PUBLICATION_ATTEMPT_ID)
        self.is_retry = (
            self.is_retry
            or TAG_PUBLICATION_VERSION in prior_tag
            or (prior_attempt is not None and prior_attempt != self.attempt_id)
        )
        if not from_post_put:
            prior_writer = prior_tag.get(TAG_PUBLICATION_WRITER_ID)
            self.is_retry = (
                self.is_retry
                or (prior_writer is not None and prior_writer != self.attempt_id)
                or prior_tag.get("status") != "pending"
            )

    def _verify_row_tags(self, tags: Mapping[str, Mapping[str, Any]], row_keys: tuple[str, ...]) -> None:
        for rk in row_keys:
            row_tag = tags.get(rk, {})
            if row_tag.get(TAG_PUBLICATION_ATTEMPT_ID) != self.attempt_id or not _row_has_single_writer(
                row_tag, self.attempt_id
            ):
                raise RuntimeError(f"Trajectory rows missing or overwritten before commit for uid={self.uid!r}")

    async def owns_prompt(self, tq_mod: Any = tq, *, shield_cancel: bool = False) -> bool:
        """Return whether this attempt still owns ``(partition_id, uid)``; raise on lookup errors."""
        state, tags = await _read_partition_tags(tq_mod, [self.uid], self.partition_id, shield_cancel=shield_cancel)
        if state == "untracked":
            return True
        if state == "error":
            raise RuntimeError(f"Failed to verify prompt ownership for uid={self.uid!r}")
        return self._matches_owner(tags.get(self.uid))

    async def _put_live_prompt_tag(
        self,
        tq_mod: Any,
        tag: dict[str, Any],
        *,
        required_row_keys: tuple[str, ...],
        claiming: bool,
        shield_cancel: bool,
    ) -> bool:
        async with self.lock_prompt(tq_mod) as lease:
            client = tq_mod.get_client()
            keys = [self.uid, *required_row_keys]
            meta, err = await _settle(
                client.async_kv_retrieve_meta(keys=keys, partition_id=self.partition_id, create=False),
                shield_cancel=shield_cancel,
            )
            if err is not None or meta is None:
                raise err if err is not None else RuntimeError(f"Failed to read prompt metadata for uid={self.uid!r}")
            size = getattr(meta, "size", 0)
            if size != len(keys):
                if size > 0 and required_row_keys and await self.owns_prompt(tq_mod, shield_cancel=shield_cancel):
                    raise RuntimeError(f"Trajectory rows missing before commit for uid={self.uid!r}")
                return False
            if len(getattr(meta, "custom_meta", ()) or ()) != size:
                raise RuntimeError(f"Malformed prompt metadata for uid={self.uid!r}")
            tag_map = {k: v for k, v in zip(keys, meta.custom_meta, strict=True) if isinstance(v, Mapping)}
            prior = tag_map.get(self.uid)
            if claiming:
                if prior is None:
                    return False
                self._note_prior_tag(prior)
            else:
                if not self._matches_owner(prior):
                    return False
                self._verify_row_tags(tag_map, required_row_keys)
            prompt_meta = meta.select_samples([0]) if required_row_keys else meta
            prompt_meta.update_custom_meta([tag])
            if not claiming and required_row_keys:
                self._commit_dispatched = True
            if lease is not None:
                lease.check()
            set_coro = client.async_set_custom_meta(prompt_meta)
            await (_await_shielded(set_coro) if shield_cancel else await_owned(set_coro))
            return True

    async def _put_prompt_tag(
        self,
        tq_mod: Any,
        tag: dict[str, Any],
        *,
        required_row_keys: tuple[str, ...] = (),
        claiming: bool = False,
        shield_cancel: bool = False,
    ) -> bool:
        stamped = {**tag, TAG_PUBLICATION_WRITER_ID: self.attempt_id} if TAG_PUBLICATION_ATTEMPT_ID in tag else tag
        if _use_live_tq(tq_mod):
            return await self._put_live_prompt_tag(
                tq_mod,
                stamped,
                required_row_keys=required_row_keys,
                claiming=claiming,
                shield_cancel=shield_cancel,
            )
        state, tags = await _read_partition_tags(
            tq_mod, [self.uid, *required_row_keys], self.partition_id, shield_cancel=shield_cancel
        )
        if state == "error":
            raise RuntimeError(f"Failed to read prompt metadata for uid={self.uid!r}")
        prior = tags.get(self.uid)
        if state == "ok":
            if claiming:
                if prior is None:
                    return False
                self._note_prior_tag(prior)
            else:
                if not self._matches_owner(prior):
                    return False
                self._verify_row_tags(tags, required_row_keys)
        had_prompt = state == "ok" and bool(prior and prior.get("is_prompt"))
        if not claiming and required_row_keys:
            self._commit_dispatched = True
        put_coro = tq_mod.async_kv_put(key=self.uid, partition_id=self.partition_id, tag=stamped)
        put_meta = await (_await_shielded(put_coro) if shield_cancel else await_owned(put_coro))
        post = getattr(put_meta, "tags", None)
        if post and isinstance(post[0], Mapping):
            if had_prompt and not post[0].get("is_prompt"):
                await _await_shielded(tq_mod.async_kv_clear(keys=[self.uid], partition_id=self.partition_id))
                return False
            if claiming:
                self._note_prior_tag(post[0], from_post_put=True)
        return True

    async def _clear_owned_keys(self, tq_mod: Any, keys: list[str], *, fatal: bool) -> bool:
        async with self.lock_prompt(tq_mod) as lease:
            state, tags = await _read_partition_tags(tq_mod, [self.uid], self.partition_id, shield_cancel=True)
            if state == "error":
                raise RuntimeError(f"Failed to verify prompt ownership before clear for uid={self.uid!r}")
            if state == "ok" and not self._matches_owner(tags.get(self.uid)):
                if fatal:
                    raise SupersededPublicationError
                return False
            if keys and _can_clear_tq(tq_mod):
                if lease is not None:
                    lease.check()
                await _await_shielded(tq_mod.async_kv_clear(keys=keys, partition_id=self.partition_id))
            return True

    async def clear_retry_keys(self, tq_mod: Any = tq, keys: list[str] | None = None) -> None:
        """Fatally clear prior trajectory keys while still owning ``uid``."""
        target = self.session_keys if keys is None else keys
        await await_owned(self._clear_owned_keys(tq_mod, target, fatal=True))

    async def begin(self, tq_mod: Any = tq, *, seen_retry: bool = False) -> None:
        """Claim writer ownership for ``uid`` and fatally clear prior trajectory keys on retry."""
        self.is_retry = seen_retry
        async with self.lock_prompt(tq_mod):
            claimed = await self._put_prompt_tag(
                tq_mod,
                {"status": "running", TAG_PUBLICATION_WRITER_ID: self.attempt_id},
                claiming=True,
            )
            if not claimed:
                raise SupersededPublicationError
            self.writer_claimed = True
            if self.is_retry:
                await self.clear_retry_keys(tq_mod)

    async def prepare_row_put(self, tq_mod: Any, keys: list[str]) -> None:
        """Verify writer ownership before a row batch put and purge any late straggler keys on retry."""
        async with self.lock_prompt(tq_mod):
            query = [self.uid, *keys] if self.is_retry else [self.uid]
            state, tags = await _read_partition_tags(tq_mod, query, self.partition_id)
            if state == "error":
                raise RuntimeError(f"Failed to verify prompt ownership before row put for uid={self.uid!r}")
            if state == "ok":
                if not self._matches_owner(tags.get(self.uid)):
                    raise SupersededPublicationError
                if self.is_retry and (stale := [k for k in keys if k in tags]):
                    await self.clear_retry_keys(tq_mod, stale)

    async def commit(self, group_version: int | None, tq_mod: Any = tq, *, written_keys: Sequence[str] = ()) -> bool:
        """Atomically commit the prompt manifest if this attempt still owns ``uid`` and all ``written_keys``."""
        row_keys = tuple(written_keys)
        tag = self.commit_tag(group_version) if row_keys else self.abort_tag(stamp_attempt=self.is_retry)
        committed = await self._put_prompt_tag(tq_mod, tag, required_row_keys=row_keys)
        if not committed:
            raise SupersededPublicationError
        return bool(row_keys)

    async def abort(
        self,
        tq_mod: Any = tq,
        *,
        pending_keys: Sequence[str] = (),
        mark_failure: bool,
        stamp_attempt: bool,
    ) -> bool:
        """Best-effort roll back uncommitted rows and mark ``status='failure'`` if still owned."""
        target = list(pending_keys)
        if not mark_failure:
            self.abort_tag()
            if not target:
                return True
        async with self.lock_prompt(tq_mod):
            still_owned, err = await _settle(self._clear_owned_keys(tq_mod, target, fatal=False), shield_cancel=True)
            if err is not None:
                logger.warning(
                    "Failed to roll back uncommitted trajectory keys %s in partition=%s: %s",
                    target,
                    self.partition_id,
                    err,
                )
            if not mark_failure:
                return err is None
            if err is not None:
                if self._commit_dispatched or target:
                    return False
            elif not still_owned:
                return True
            _put_ok, put_err = await _settle(
                self._put_prompt_tag(
                    tq_mod,
                    self.abort_tag(stamp_attempt=stamp_attempt or bool(target)),
                    shield_cancel=True,
                ),
                shield_cancel=True,
            )
            if put_err is not None:
                logger.warning(
                    "Failed to record failure tag for uid=%s in partition=%s: %s", self.uid, self.partition_id, put_err
                )
                return False
            return True

    async def reconcile_abort(
        self,
        tq_mod: Any = tq,
        *,
        pending_keys: Sequence[str] = (),
        mark_failure: bool = True,
        stamp_attempt: bool = True,
        retry_delay_s: float = 0.05,
        max_delay_s: float = 1.0,
    ) -> None:
        """Retry unresolved failure or rollback reconciliation after transient TransferQueue errors."""
        delay = retry_delay_s
        while not await await_owned(
            self.abort(
                tq_mod,
                pending_keys=pending_keys,
                mark_failure=mark_failure,
                stamp_attempt=stamp_attempt,
            )
        ):
            await asyncio.sleep(delay)
            delay = min(max_delay_s, delay * 2.0)

    @classmethod
    async def abort_unclaimed(cls, uid: str, partition_id: str, *, tq_mod: Any = tq) -> None:
        """Mark a prompt ``status='failure'`` on pre-claim setup error only if still ``pending``."""
        if not isinstance(uid, str) or not uid:
            return
        if _use_live_tq(tq_mod):
            async with _live_prompt_lock(tq_mod, partition_id, uid) as lease:
                client = tq_mod.get_client()
                meta = await _await_shielded(
                    client.async_kv_retrieve_meta(keys=[uid], partition_id=partition_id, create=False)
                )
                if meta is not None and getattr(meta, "size", 0) == 1:
                    if isinstance(meta.custom_meta[0], Mapping) and meta.custom_meta[0].get("status") == "pending":
                        meta.update_custom_meta([{"status": "failure"}])
                        if lease is not None:
                            lease.check()
                        await _await_shielded(client.async_set_custom_meta(meta))
            return
        state, tags = await _read_partition_tags(tq_mod, [uid], partition_id, shield_cancel=True)
        if state == "error":
            raise RuntimeError(f"Failed to read prompt state for uid={uid!r}")
        prior = tags.get(uid)
        if state == "ok" and (prior is None or prior.get("status") != "pending"):
            return
        await _await_shielded(tq_mod.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"}))


def _expected_manifest_sessions(prompt_tag: Mapping[str, Any], *, allow_partial: bool) -> list[int] | None:
    status = prompt_tag.get("status")
    state = prompt_tag.get(TAG_PUBLICATION_STATE)
    expected = prompt_tag.get(TAG_PUBLICATION_EXPECTED_COUNT)
    if not _is_token(prompt_tag.get(TAG_PUBLICATION_ATTEMPT_ID)) or not _is_int(expected) or expected <= 0:
        return None
    raw_sessions = prompt_tag.get(TAG_PUBLICATION_SESSIONS)
    if status == "finished" and state == PUBLICATION_STATE_COMMITTED:
        full = list(range(expected))
        return (
            full
            if raw_sessions is None or (isinstance(raw_sessions, list | tuple) and list(raw_sessions) == full)
            else None
        )
    if status == "failure" and allow_partial and state == PUBLICATION_STATE_PARTIAL:
        if not isinstance(raw_sessions, list | tuple) or not (0 < len(raw_sessions) < expected):
            return None
        if not all(_is_int(s) and 0 <= s < expected for s in raw_sessions):
            return None
        sessions = [int(s) for s in raw_sessions]
        return sessions if sessions == sorted(set(sessions)) else None
    return None


def validate_committed_group(
    uid: str,
    prompt_tag: Mapping[str, Any],
    row_tags: Mapping[str, Mapping[str, Any]],
    *,
    allow_partial: bool = False,
) -> tuple[bool, set[str], set[str]]:
    """Validate a prompt group's rows against its committed sealed-publication manifest."""
    validate_publication_version(prompt_tag, key=uid)
    for key, tag in row_tags.items():
        validate_publication_version(tag, key=key)

    all_keys = set(row_tags)
    status = prompt_tag.get("status")
    if status not in ("finished", "failure"):
        return False, set(), all_keys

    versioned = any(k in prompt_tag for k in _VERSIONED_TAG_KEYS) or any(
        k in tag for tag in row_tags.values() for k in _VERSIONED_TAG_KEYS
    )
    if not versioned:
        keep = {key for key, tag in row_tags.items() if tag}
        return True, keep, all_keys - keep

    writer_id = prompt_tag.get(TAG_PUBLICATION_WRITER_ID)
    manifest_attempt = prompt_tag.get(TAG_PUBLICATION_ATTEMPT_ID)
    if writer_id is not None and (
        not _is_token(writer_id) or (manifest_attempt is not None and writer_id != manifest_attempt)
    ):
        return False, set(), all_keys

    if (
        status == "failure"
        and allow_partial
        and prompt_tag.get(TAG_PUBLICATION_STATE) in (None, PUBLICATION_STATE_FAILED)
    ):
        return True, set(), all_keys

    target_sessions = _expected_manifest_sessions(prompt_tag, allow_partial=allow_partial)
    if target_sessions is None:
        return False, set(), all_keys

    target_set = set(target_sessions)
    attempt_id = prompt_tag[TAG_PUBLICATION_ATTEMPT_ID]
    expected_count = prompt_tag[TAG_PUBLICATION_EXPECTED_COUNT]
    matched: dict[int, str] = {}
    for key, tag in row_tags.items():
        if tag.get(TAG_PUBLICATION_ATTEMPT_ID) != attempt_id:
            continue
        sid = tag.get(TAG_PUBLICATION_SESSION_ID)
        if (
            tag.get(TAG_PUBLICATION_VERSION) != PUBLICATION_SCHEMA_VERSION
            or tag.get(TAG_PUBLICATION_STATE) != PUBLICATION_STATE_SEALED
            or tag.get(TAG_PUBLICATION_EXPECTED_COUNT) != expected_count
            or not _row_has_single_writer(tag, attempt_id)
            or not _is_int(sid)
            or sid not in target_set
            or sid in matched
            or key.rsplit("_", 2) != [uid, str(sid), "0"]
        ):
            return False, set(), all_keys
        matched[sid] = key

    if len(matched) != len(target_set):
        return False, set(), all_keys
    keep = set(matched.values())
    return True, keep, all_keys - keep


class _SealedReplayBufferMixin:
    """Enforce manifest-verified sealed publication visibility on upstream ReplayBuffer."""

    def __init__(self, *args: Any, require_complete_groups: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.require_complete_groups = require_complete_groups
        self._discardable_keys: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    def trajectory_keys_for_uids(self, partition_id: str, uids: set[str]) -> list[str]:
        """Return active and rejected trajectory keys owned by ``uids`` in ``partition_id``."""
        keys = {key for key in self.partitions[partition_id] if trajectory_uid_from_key(key) in uids}
        discardable = self._discardable_keys[partition_id]
        for uid in uids:
            keys.update(discardable.get(uid, ()))
        return sorted(keys)

    def _register_prompt_group(
        self,
        partition_id: str,
        uid: str,
        prompt_tag: Mapping[str, Any],
        uid_rows: Mapping[str, dict[str, Any]],
    ) -> None:
        self.prompt_global_steps[partition_id][uid] = prompt_tag["global_steps"]
        status = prompt_tag["status"]
        allow_partial = partition_id == "val" or not self.require_complete_groups
        is_valid, keep_keys, discard_keys = validate_committed_group(
            uid, prompt_tag, uid_rows, allow_partial=allow_partial
        )
        if not is_valid and (status == "finished" or (status == "failure" and allow_partial)):
            logger.warning(
                "Rejecting incomplete or mismatched group uid=%s in partition=%s "
                "(status=%r, expected=%r, attempt_id=%r, observed_rows=%d)",
                uid,
                partition_id,
                status,
                prompt_tag.get(TAG_PUBLICATION_EXPECTED_COUNT),
                prompt_tag.get(TAG_PUBLICATION_ATTEMPT_ID),
                len(uid_rows),
            )
        if status == "pending":
            self.pending_keys[partition_id].add(uid)
        elif status == "running":
            self.running_keys[partition_id].add(uid)
        elif status == "finished":
            (self.finished_keys if is_valid else self.failure_keys)[partition_id].add(uid)
        elif status == "failure":
            self.failure_keys[partition_id].add(uid)
        else:
            raise ValueError(f"Unknown status: {status}")

        partition = self.partitions[partition_id]
        for key in keep_keys:
            partition[key] = uid_rows[key]
        if discard_keys:
            self._discardable_keys[partition_id][uid].update(discard_keys)

    def _sync_metadata_from_transfer_queue(self) -> None:
        self.partitions.clear()
        self.pending_keys.clear()
        self.running_keys.clear()
        self.finished_keys.clear()
        self.failure_keys.clear()
        self.prompt_global_steps.clear()
        self._discardable_keys.clear()

        data = tq.kv_list()
        if data is None:
            return
        for partition_id, items in data.items():
            prompt_tags: dict[str, dict[str, Any]] = {}
            rows_by_uid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for key, tag in items.items():
                if tag.get("is_prompt", False):
                    prompt_tags[key] = tag
                else:
                    rows_by_uid[trajectory_uid_from_key(key)][key] = dict(tag)
            for uid, prompt_tag in prompt_tags.items():
                self._register_prompt_group(partition_id, uid, prompt_tag, rows_by_uid.pop(uid, {}))
            for uid_rows in rows_by_uid.values():
                for key, tag in uid_rows.items():
                    validate_publication_version(tag, key=key)

    def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
        if not uids:
            return
        trajectory_keys = self.trajectory_keys_for_uids(partition_id, uids)
        tq.kv_clear(partition_id=partition_id, keys=[*uids, *trajectory_keys])
        for key in trajectory_keys:
            self.partitions[partition_id].pop(key, None)
        for status_keys in (self.pending_keys, self.running_keys, self.finished_keys, self.failure_keys):
            status_keys[partition_id].difference_update(uids)
        for uid in uids:
            self.prompt_global_steps[partition_id].pop(uid, None)
            self._dapo_classification_cache[partition_id].pop(uid, None)
            self._discardable_keys[partition_id].pop(uid, None)

    def _materialize_batch(
        self,
        partition_id: str,
        selected_prompt_uids: list[str],
        partition_snapshot: dict[str, dict[str, Any]],
    ) -> KVBatchMeta:
        selected = set(selected_prompt_uids)
        # Keep _discardable_keys readable until the next sync so drop_incomplete_groups counts rejected rows.
        stale_keys = [
            key for uid in selected_prompt_uids for key in sorted(self._discardable_keys[partition_id].get(uid, ()))
        ]
        if clear_keys := [*selected_prompt_uids, *stale_keys]:
            tq.kv_clear(partition_id=partition_id, keys=clear_keys)
        keys = [key for key in partition_snapshot if trajectory_uid_from_key(key) in selected]
        return KVBatchMeta(partition_id=partition_id, keys=keys, tags=[partition_snapshot[k] for k in keys])


class SealedReplayBuffer(_SealedReplayBufferMixin, ReplayBuffer):
    """Sync replay buffer enforcing sealed candidate publication and manifest-based group readiness."""

    def __init__(self, *args: Any, require_complete_groups: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, require_complete_groups=require_complete_groups, **kwargs)


class SealedReplayBufferAsync(_SealedReplayBufferMixin, ReplayBufferAsync):
    """Async replay buffer enforcing sealed candidate publication and manifest-based group readiness."""
