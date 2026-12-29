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
"""The duplex action-record contract the trainer reads, and the validation it adds.

The engine (vLLM-Omni's duplex action capture) seals one columnar
:class:`DuplexActionRecordSet` per response or listening scope and hands it to
the trainer as a JSON-safe mapping (``DuplexActionRecordSet.to_wire()``). The
vocabulary and the record classes are the engine's own, imported from
``vllm_omni.protocol.duplex.action_records``; nothing is redeclared here.

What the trainer owns is the validation of a sealed set. The engine validates
one unit's capture payload at ingest, but its wire decoder is lenient about
the sealed set it hands over, so :func:`validate_record_sets` checks the
set-level invariants every trainer consumer relies on. Each violation is a
:class:`RecordSetError` — a ``ValueError`` — never the ``IndexError`` a
misaligned column would raise from the per-unit view, because a rollout's
retry classifier surfaces ``ValueError`` and treats anything else as
transient.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from vllm_omni.protocol.duplex.action_records import (
    ACTION_CAPTURE_RECORD_VERSION,
    ACTION_FORCED,
    ACTION_KINDS,
    ACTION_REEMIT,
    ACTION_SAMPLED,
    INPUT_ORIGINS,
    ORIGIN_CLIENT,
    ORIGIN_ENGINE,
    RECORD_STATUSES,
    STATUS_COMPLETED,
    STATUS_IN_PROGRESS,
    STATUS_TRUNCATED_CANCEL,
    STATUS_TRUNCATED_CLOSE,
    STATUS_TRUNCATED_INTERRUPTION,
    DuplexAction,
    DuplexActionInputChunk,
    DuplexActionRecord,
    DuplexActionRecordSet,
    DuplexActionStream,
)

__all__ = [
    "ACTION_CAPTURE_RECORD_VERSION",
    "ACTION_FORCED",
    "ACTION_KINDS",
    "ACTION_REEMIT",
    "ACTION_SAMPLED",
    "INPUT_ORIGINS",
    "ORIGIN_CLIENT",
    "ORIGIN_ENGINE",
    "RECORD_STATUSES",
    "STATUS_COMPLETED",
    "STATUS_IN_PROGRESS",
    "STATUS_TRUNCATED_CANCEL",
    "STATUS_TRUNCATED_CLOSE",
    "STATUS_TRUNCATED_INTERRUPTION",
    "DuplexAction",
    "DuplexActionInputChunk",
    "DuplexActionRecord",
    "DuplexActionRecordSet",
    "DuplexActionStream",
    "PartialCaptureError",
    "RecordSetError",
    "validate_record_sets",
]


class RecordSetError(ValueError):
    """A record-set payload violates the wire contract.

    Maps to the engine's ``action_capture_invalid`` / ``action_capture_not_retained``
    family: a rollout failure to surface, never data to train on.
    """


class PartialCaptureError(RecordSetError):
    """Fed chunks outnumber client-origin units by more than the close-flush tail.

    The ledger sometimes seals before every fed chunk has become a client unit.
    A surplus of client units over fed chunks stays a plain :class:`RecordSetError`.
    """


def validate_record_sets(record_sets: Sequence[DuplexActionRecordSet], *, session_id: str) -> None:
    """Check the invariants one episode's scopes must satisfy before a consumer reads them.

    Runs before the first :meth:`DuplexActionRecordSet.records()` call: the
    per-unit view indexes the columns unchecked, so a misaligned set has to
    fail here as a :class:`RecordSetError`, not there as an ``IndexError``.

    Per scope: the record schema version this build reads, a sealed status,
    every input origin in :data:`INPUT_ORIGINS`, every action kind in
    :data:`ACTION_KINDS`, the token columns (``token_ids``,
    ``logprobs``, ``action_kinds``, ``reason_codes``, ``stream_names``) of equal
    length, the unit columns (``input_modalities``, ``input_origins``,
    ``input_commit_ns``, ``emission_ns``, ``sampling_params`` and, when carried,
    ``model_actions``) numbering as the units with one ``model_actions`` entry per
    action of its unit, and ``unit_offsets`` starting at 0, strictly increasing
    and ending at the token count.

    Across scopes: one session and non-regressing epochs. ``effective_seed`` is
    deliberately not compared — the engine derives one seed per scope, so a
    listening scope sealed at ``bind_response`` and the response scope that
    follows legitimately carry different seeds.

    Args:
        record_sets: The scopes of one session, in collection order.
        session_id: The episode's session id.

    Raises:
        RecordSetError: On any violation above, or on an empty episode.
    """
    if not record_sets:
        raise RecordSetError(f"duplex episode {session_id} produced no action-record scopes")
    for record_set in record_sets:
        _validate_record_set(record_set, session_id)
    epochs = [record_set.epoch for record_set in record_sets]
    if any(later < earlier for earlier, later in pairwise(epochs)):
        raise RecordSetError(f"duplex episode {session_id} scopes have non-monotonic epochs: {epochs}")


def _validate_record_set(record_set: DuplexActionRecordSet, session_id: str) -> None:
    if record_set.session_id != session_id:
        raise RecordSetError(f"duplex episode {session_id} received records of session {record_set.session_id!r}")
    if record_set.schema_version != ACTION_CAPTURE_RECORD_VERSION:
        raise RecordSetError(
            f"duplex episode {session_id}: unsupported action record schema_version {record_set.schema_version!r}; "
            f"this verl-omni build reads {ACTION_CAPTURE_RECORD_VERSION}. The installed vLLM-Omni capture surface "
            "and verl-omni are out of sync."
        )
    if record_set.status == STATUS_IN_PROGRESS:
        raise RecordSetError(
            f"duplex episode {session_id} assembled an in_progress snapshot for response "
            f"{record_set.response_id!r}; drain the scope to a sealed status before training"
        )
    if record_set.status not in RECORD_STATUSES:
        raise RecordSetError(f"duplex episode {session_id}: invalid action record status {record_set.status!r}")
    _require_column_lengths(
        (
            ("logprobs", record_set.logprobs),
            ("action_kinds", record_set.action_kinds),
            ("reason_codes", record_set.reason_codes),
            ("stream_names", record_set.stream_names),
        ),
        record_set.num_tokens(),
        session_id=session_id,
        what="tokens",
    )
    for kind in record_set.action_kinds:
        if kind not in ACTION_KINDS:
            raise RecordSetError(f"duplex episode {session_id}: invalid action kind {kind!r}")
    for origin in record_set.input_origins:
        if origin not in INPUT_ORIGINS:
            raise RecordSetError(f"duplex episode {session_id}: invalid action input origin {origin!r}")
    _require_column_lengths(
        (
            ("input_modalities", record_set.input_modalities),
            ("input_origins", record_set.input_origins),
            ("input_commit_ns", record_set.input_commit_ns),
            ("emission_ns", record_set.emission_ns),
            ("sampling_params", record_set.sampling_params),
        ),
        record_set.num_units(),
        session_id=session_id,
        what="units",
    )
    _require_unit_offsets(record_set, session_id)
    _require_model_actions(record_set, session_id)


def _require_column_lengths(
    columns: Sequence[tuple[str, Sequence[Any]]], expected: int, *, session_id: str, what: str
) -> None:
    for name, column in columns:
        if len(column) != expected:
            raise RecordSetError(
                f"duplex episode {session_id}: action record column {name!r} has {len(column)} entries "
                f"for {expected} {what}"
            )


def _require_unit_offsets(record_set: DuplexActionRecordSet, session_id: str) -> None:
    unit_offsets = record_set.unit_offsets
    num_units = record_set.num_units()
    num_tokens = record_set.num_tokens()
    if (
        len(unit_offsets) != num_units + 1
        or unit_offsets[0] != 0
        or unit_offsets[-1] != num_tokens
        or any(later <= earlier for earlier, later in pairwise(unit_offsets))
    ):
        raise RecordSetError(
            f"duplex episode {session_id}: action record unit_offsets {unit_offsets} must hold one strictly "
            f"increasing entry per unit boundary, from 0 to the token count {num_tokens} ({num_units} units)"
        )


def _require_model_actions(record_set: DuplexActionRecordSet, session_id: str) -> None:
    model_actions = record_set.model_actions
    if not model_actions:
        return
    num_units = record_set.num_units()
    if len(model_actions) != num_units:
        raise RecordSetError(
            f"duplex episode {session_id}: action record column 'model_actions' has "
            f"{len(model_actions)} entries for {num_units} units"
        )
    for unit_index, (start, end) in enumerate(pairwise(record_set.unit_offsets)):
        if len(model_actions[unit_index]) != end - start:
            raise RecordSetError(
                f"duplex episode {session_id}: action record column 'model_actions' unit {unit_index} has "
                f"{len(model_actions[unit_index])} entries for {end - start} actions"
            )
