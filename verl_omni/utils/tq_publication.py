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

Each ``(partition_id, uid)`` prompt has one writer: the trainer mints a fresh ``uuid4`` uid per
generation or validation batch and re-dispatches an existing uid only in
``_reissue_inflight_prompts``, after clearing that prompt's trajectory rows.
``PromptPublication`` buffers sealed candidates in worker memory and writes the prompt manifest
only after every eligible ``{uid}_{session}_0`` row put succeeds.

Strict training modes (async, or ``sync`` with ``drop_incomplete_groups=true``) sample only
``finished`` groups whose committed manifest lists every session. Validation and default ``sync``
also sample the surviving rows of a ``partial`` group (see ``docs/start/diffusion_v1.md``).
Prompts and rows without publication tags keep the upstream readiness rules.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import transfer_queue as tq
from transfer_queue import KVBatchMeta
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync

from verl_omni.utils.asyncio_utils import await_owned, settle_owned

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

PUBLICATION_SCHEMA_VERSION = 1
TAG_PUBLICATION_VERSION = "publication_version"
TAG_PUBLICATION_ATTEMPT_ID = "publication_attempt_id"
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
    TAG_PUBLICATION_STATE,
    TAG_PUBLICATION_EXPECTED_COUNT,
    TAG_PUBLICATION_SESSIONS,
    TAG_PUBLICATION_SESSION_ID,
)
_LIVE_PROMPT_STATUSES = ("pending", "running")
_UNSET = object()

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
    "PromptPublication",
    "SealedReplayBuffer",
    "SealedReplayBufferAsync",
    "SupersededPublicationError",
    "trajectory_uid_from_key",
    "validate_committed_group",
    "validate_publication_version",
]


class SupersededPublicationError(Exception):
    """Raised when the prompt key is gone or already settled, so this attempt must not write it."""


def trajectory_uid_from_key(key: str) -> str:
    """Extract the prompt uid from a ``{uid}_{session}_{output}`` TransferQueue key."""
    parts = key.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else key.split("_")[0]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_token(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and "_" not in value


def _is_live(prompt_tag: Mapping[str, Any] | None) -> bool:
    return prompt_tag is not None and prompt_tag.get("status") in _LIVE_PROMPT_STATUSES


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


async def _read_tags(keys: list[str], partition_id: str) -> tuple[Any, dict[str, Mapping[str, Any]]]:
    # create=False keeps a consumed prompt from being registered again by this read.
    client = tq.get_client()
    meta = await client.async_kv_retrieve_meta(keys=keys, partition_id=partition_id, create=False)
    if meta.size == 0:
        return meta, {}
    found = keys if meta.size == len(keys) else await client.async_kv_retrieve_keys(meta.global_indexes, partition_id)
    return meta, dict(zip(found, meta.custom_meta, strict=True))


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
    """Track per-candidate sealing and the atomic prompt-group commit for one prompt attempt."""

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
        self._manifest_sent = False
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

    async def _put_prompt_tag(
        self, tag: dict[str, Any], *, required_row_keys: tuple[str, ...] = (), shield_cancel: bool = False
    ) -> bool:
        read = _read_tags([self.uid, *required_row_keys], self.partition_id)
        meta, tags = await (_await_shielded(read) if shield_cancel else await_owned(read))
        if not _is_live(tags.get(self.uid)):
            return False
        if any(tags.get(key, {}).get(TAG_PUBLICATION_ATTEMPT_ID) != self.attempt_id for key in required_row_keys):
            raise RuntimeError(f"Trajectory rows missing or overwritten before commit for uid={self.uid!r}")
        # The prompt is the first requested key, so it is sample 0 of the returned metadata.
        prompt_meta = meta.select_samples([0]) if meta.size > 1 else meta
        prompt_meta.update_custom_meta([tag])
        if required_row_keys:
            self._manifest_sent = True
        write = tq.get_client().async_set_custom_meta(prompt_meta)
        await (_await_shielded(write) if shield_cancel else await_owned(write))
        return True

    async def begin(self) -> None:
        """Mark the prompt ``running``; raise ``SupersededPublicationError`` if it is gone or settled."""
        if not await self._put_prompt_tag({"status": "running"}):
            raise SupersededPublicationError

    async def commit(self, group_version: int | None, *, written_keys: Sequence[str] = ()) -> None:
        """Write the prompt manifest once every row in ``written_keys`` still carries this attempt."""
        row_keys = tuple(written_keys)
        tag = self.commit_tag(group_version) if row_keys else self.abort_tag()
        if not await self._put_prompt_tag(tag, required_row_keys=row_keys):
            raise SupersededPublicationError

    async def abort(self, *, pending_keys: Sequence[str] = (), mark_failure: bool) -> bool:
        """Clear uncommitted rows and optionally mark the live prompt failed; return False if unresolved."""
        target = list(pending_keys)
        failure_tag = self.abort_tag(stamp_attempt=bool(target))
        if not mark_failure and not target:
            return True
        read, err = await _settle(_read_tags([self.uid], self.partition_id), shield_cancel=True)
        if err is not None:
            logger.warning(
                "Failed to read prompt state for uid=%s in partition=%s: %s", self.uid, self.partition_id, err
            )
            return False
        prompt_tag = read[1].get(self.uid)
        if not _is_live(prompt_tag):
            # Replay owns rows under a settled prompt, and a sent manifest may already be sampled.
            if prompt_tag is not None or self._manifest_sent:
                return True
            # With the prompt gone, replay never clears these rows and there is nothing left to mark.
            mark_failure = False
        cleared = True
        if target:
            _res, err = await _settle(
                tq.async_kv_clear(keys=target, partition_id=self.partition_id), shield_cancel=True
            )
            if err is not None:
                cleared = False
                logger.warning(
                    "Failed to roll back uncommitted trajectory keys %s in partition=%s: %s",
                    target,
                    self.partition_id,
                    err,
                )
        if not mark_failure:
            return cleared
        # A failure mark with leftover rows is safe: the replay buffer rejects and clears them.
        _res, err = await _settle(self._put_prompt_tag(failure_tag, shield_cancel=True), shield_cancel=True)
        if err is not None:
            logger.warning(
                "Failed to record failure tag for uid=%s in partition=%s: %s", self.uid, self.partition_id, err
            )
            return False
        return True

    async def reconcile_abort(
        self,
        *,
        pending_keys: Sequence[str] = (),
        mark_failure: bool = True,
        retry_delay_s: float = 0.05,
        max_delay_s: float = 1.0,
    ) -> None:
        """Retry an unresolved abort after transient TransferQueue errors."""
        delay = retry_delay_s
        while not await await_owned(self.abort(pending_keys=pending_keys, mark_failure=mark_failure)):
            await asyncio.sleep(delay)
            delay = min(max_delay_s, delay * 2.0)

    @staticmethod
    async def abort_unclaimed(uid: str, partition_id: str) -> None:
        """Mark a still-live prompt failed after a setup error that preceded ``begin``."""
        meta, tags = await _await_shielded(_read_tags([uid], partition_id))
        if not _is_live(tags.get(uid)):
            return
        meta.update_custom_meta([{"status": "failure"}])
        await _await_shielded(tq.get_client().async_set_custom_meta(meta))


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
