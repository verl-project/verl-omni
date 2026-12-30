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
"""CPU tests for the trainer-side validation of the engine's duplex action records."""

from dataclasses import replace

import numpy as np
import pytest
from vllm_omni.protocol.duplex.action_records import ACTION_FORCED, ACTION_SAMPLED, DuplexActionRecordSet

from tests.utils.duplex._duplex_fixtures import CHUNK_EOS_TOKEN_ID, LISTEN_TOKEN_ID, record_set_wire
from verl_omni.utils.duplex import records
from verl_omni.utils.duplex.records import STATUS_IN_PROGRESS, RecordSetError, validate_record_sets
from verl_omni.utils.duplex.trajectory import AXIS_TURN, DuplexEpisodeEvent, DuplexTrajectory

_SESSION = "duplex-abc"
_ONE_UNIT = [{"action": (LISTEN_TOKEN_ID, ACTION_SAMPLED, -0.1)}]


def _decoded(wire: dict) -> DuplexActionRecordSet:
    return DuplexActionRecordSet.from_wire(wire)


def test_record_classes_are_the_engine_s_own():
    from vllm_omni.protocol.duplex import action_records as upstream

    assert records.DuplexActionRecordSet is upstream.DuplexActionRecordSet
    assert records.RecordSetError.__mro__[1] is ValueError


def test_validation_passes_forced_kinds_and_engine_origins():
    wire = record_set_wire(
        units=[
            {"action": (LISTEN_TOKEN_ID, ACTION_FORCED, None), "reason": "silent_unit_listen", "origin": "engine"},
            {"action": (CHUNK_EOS_TOKEN_ID, ACTION_FORCED, None), "reason": "chunk_token_cap"},
            {"action": (CHUNK_EOS_TOKEN_ID, "reemit", None), "reason": "terminator_reemit"},
        ]
    )
    record_set = _decoded(wire)
    validate_record_sets([record_set], session_id=_SESSION)
    kinds = [action.action_kind for record in record_set.records() for action in record.actions]
    assert kinds == [ACTION_FORCED, ACTION_FORCED, "reemit"]
    assert [record.input_chunk.origin for record in record_set.records()] == ["engine", "client", "client"]


def test_validation_passes_an_empty_scope_and_a_partial_model_actions_column():
    empty = _decoded(record_set_wire())
    validate_record_sets([empty], session_id=_SESSION)
    assert empty.num_units() == 0 and empty.num_tokens() == 0
    wire = record_set_wire(
        units=[
            {"actions": [(LISTEN_TOKEN_ID, ACTION_SAMPLED, -0.1), (CHUNK_EOS_TOKEN_ID, ACTION_SAMPLED, -0.2)]},
            {"action": (LISTEN_TOKEN_ID, ACTION_SAMPLED, -0.3)},
        ]
    )
    record_set = replace(_decoded(wire), model_actions=())
    validate_record_sets([record_set], session_id=_SESSION)
    assert [action.model for record in record_set.records() for action in record.actions] == [{}, {}, {}]


def test_validation_runs_before_the_per_unit_view_indexes_the_columns():
    # The engine's decoder is lenient about the sealed set: offsets past the
    # token count decode, and only the view raises — an IndexError a rollout's
    # retry classifier would treat as transient.
    wire = record_set_wire(units=_ONE_UNIT)
    wire["unit_offsets"] = [0, 2]
    with pytest.raises(IndexError):
        list(_decoded(wire).records())
    with pytest.raises(RecordSetError, match="unit_offsets"):
        validate_record_sets([_decoded(wire)], session_id=_SESSION)


def _mutate_wire(wire: dict, mutation: str) -> None:
    if mutation == "schema-version":
        wire["schema_version"] = 2
    elif mutation == "status-unknown":
        wire["status"] = "sealed"
    elif mutation == "status-in-progress":
        wire["status"] = STATUS_IN_PROGRESS
    elif mutation == "origin-unknown":
        wire["input_origins"] = ["server"]
    elif mutation == "logprobs-length":
        wire["logprobs"] = [-0.1, -0.2]
    elif mutation == "action-kinds-length":
        wire["action_kinds"] = []
    elif mutation == "action-kind-unknown":
        wire["action_kinds"] = ["guessed"]
    elif mutation == "reason-codes-absent":
        del wire["reason_codes"]
    elif mutation == "stream-names-length":
        wire["stream_names"] = ["content", "content"]
    elif mutation == "unit-offsets-past-end":
        wire["unit_offsets"] = [0, 2]
    elif mutation == "unit-offsets-not-from-zero":
        wire["unit_offsets"] = [1, 1]
    elif mutation == "unit-offsets-not-increasing":
        wire["unit_offsets"] = [0, 0]
    elif mutation == "unit-offsets-short":
        wire["unit_offsets"] = [0]
    elif mutation == "unit-columns-mismatch":
        wire["stage_ids"] = [0, 0]
    elif mutation == "input-modalities-short":
        wire["input_modalities"] = []
    elif mutation == "input-commit-ns-short":
        wire["input_commit_ns"] = []
    elif mutation == "emission-ns-short":
        wire["emission_ns"] = []
    elif mutation == "sampling-params-short":
        wire["sampling_params"] = []
    else:
        raise AssertionError(f"unknown mutation {mutation!r}")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        pytest.param("schema-version", "schema_version", id="schema-version"),
        pytest.param("status-unknown", "status", id="status-unknown"),
        pytest.param("status-in-progress", "drain the scope", id="status-in-progress"),
        pytest.param("origin-unknown", "origin", id="origin-unknown"),
        pytest.param("logprobs-length", "'logprobs'", id="logprobs-length"),
        pytest.param("action-kinds-length", "'action_kinds'", id="action-kinds-length"),
        pytest.param("action-kind-unknown", "invalid action kind 'guessed'", id="action-kind-unknown"),
        pytest.param("reason-codes-absent", "'reason_codes'", id="reason-codes-absent"),
        pytest.param("stream-names-length", "'stream_names'", id="stream-names-length"),
        pytest.param("unit-offsets-past-end", "unit_offsets", id="unit-offsets-past-end"),
        pytest.param("unit-offsets-not-from-zero", "unit_offsets", id="unit-offsets-not-from-zero"),
        pytest.param("unit-offsets-not-increasing", "unit_offsets", id="unit-offsets-not-increasing"),
        pytest.param("unit-offsets-short", "unit_offsets", id="unit-offsets-short"),
        pytest.param("unit-columns-mismatch", "'input_modalities'", id="unit-columns-mismatch"),
        pytest.param("input-modalities-short", "'input_modalities'", id="input-modalities-short"),
        pytest.param("input-commit-ns-short", "'input_commit_ns'", id="input-commit-ns-short"),
        pytest.param("emission-ns-short", "'emission_ns'", id="emission-ns-short"),
        pytest.param("sampling-params-short", "'sampling_params'", id="sampling-params-short"),
    ],
)
def test_set_level_violations_are_record_set_errors(mutation, message):
    # RecordSetError is the ValueError the rollout surfaces; the per-unit view
    # would raise IndexError on the same set, which it would retry instead.
    wire = record_set_wire(units=_ONE_UNIT)
    _mutate_wire(wire, mutation)
    with pytest.raises(RecordSetError, match=message):
        validate_record_sets([_decoded(wire)], session_id=_SESSION)


@pytest.mark.parametrize(
    ("model_actions", "message"),
    [
        pytest.param((({"k": 1},), ({"k": 2},)), "2 entries for 1 units", id="units-mismatch"),
        pytest.param((({"k": 1}, {"k": 2}),), "2 entries for 1 actions", id="actions-mismatch"),
    ],
)
def test_model_actions_column_must_number_as_units_and_actions(model_actions, message):
    record_set = replace(_decoded(record_set_wire(units=_ONE_UNIT)), model_actions=model_actions)
    with pytest.raises(RecordSetError, match=message):
        validate_record_sets([record_set], session_id=_SESSION)


def test_cross_set_validation_rejects_mixed_sessions_and_live_snapshots():
    listening = record_set_wire(response_id=None, session_id="duplex-one", status="truncated_close")
    speaking = record_set_wire(response_id="resp-1", session_id="duplex-two", status="completed")
    with pytest.raises(RecordSetError, match="session"):
        validate_record_sets([_decoded(listening), _decoded(speaking)], session_id="duplex-one")
    with pytest.raises(RecordSetError, match="in_progress"):
        validate_record_sets([_decoded(record_set_wire(status=STATUS_IN_PROGRESS))], session_id=_SESSION)
    with pytest.raises(RecordSetError, match="no action-record scopes"):
        validate_record_sets([], session_id=_SESSION)


def test_cross_set_validation_allows_one_seed_per_scope_and_requires_monotonic_epochs():
    # The engine derives a seed per scope (the listening scope sealed at bind, then
    # the response scope); differing effective seeds across one episode's scopes are legit.
    listening = record_set_wire(response_id=None, status="truncated_close", seed=7)
    speaking = record_set_wire(response_id="resp-1", status="completed", seed=8)
    record_sets = [_decoded(listening), _decoded(speaking)]
    validate_record_sets(record_sets, session_id=_SESSION)
    assert [record_set.effective_seed for record_set in record_sets] == [7, 8]
    speaking["epoch"] = -1
    with pytest.raises(RecordSetError, match="non-monotonic epochs"):
        validate_record_sets([_decoded(listening), _decoded(speaking)], session_id=_SESSION)


def test_installed_vllm_omni_exposes_the_duplex_engine_client():
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    assert isinstance(DuplexOmni, type)


def _unit_payload(unit_index: int, seq: int, token_id: int, kind: str, logprob, *, stream: str = "content", **extra):
    from vllm_omni.protocol.duplex.action_records import build_unit_payload

    return build_unit_payload(
        session_id="duplex-fold",
        stage_id=0,
        unit_index=unit_index,
        seq=seq,
        epoch=0,
        token_ids=[token_id],
        logprobs=[logprob],
        action_kinds=[kind],
        stream_names=[stream],
        sampling_params={"temperature": 0.7},
        effective_seed=11,
        **extra,
    )


def test_engine_ledger_folds_a_units_decode_steps_into_one_record():
    """A spoken unit's decode steps — its restated terminator included — are one record the trainer replays once."""
    from vllm_omni.engine.duplex.session.action_ledger import SessionActionLedger

    ledger = SessionActionLedger(session_id="duplex-fold")
    ledger.bind_response("resp-1", epoch=0, turn_id=1, response_index=1)
    # One fed append per unit, in submit order: both units are client-origin
    # (an unnoted unit is a model-minted continuation, engine-origin).
    for seq in (100, 104):
        ledger.note_input_unit(0, seq, modality="audio", origin="client")
    # Unit 0: two content steps, the boundary token, then the terminator the
    # next unit's open re-emits under the unit it closes. Unit 1: a listen decision.
    deliveries = [
        _unit_payload(0, 100, 88, "sampled", -1.3),
        _unit_payload(0, 101, 88, "sampled", -1.2),
        _unit_payload(
            0, 102, 5, "sampled", -0.4, stream="boundary", terminators=[{"token_id": 5, "kind": "chunk_eos"}]
        ),
        _unit_payload(
            0,
            103,
            5,
            "reemit",
            None,
            stream="boundary",
            reason_codes=["terminator_reemit"],
            terminators=[{"token_id": 5, "kind": "chunk_eos"}],
        ),
        _unit_payload(1, 104, 6, "sampled", -0.2),
    ]
    for payload in deliveries:
        ledger.ingest(payload, epoch=0, turn_id=1, response_id="resp-1", stage_id=0)
    ledger.seal_active_response("resp-1")
    engine_set = ledger.take_terminal_sets()[0]
    wire = engine_set.to_wire()

    validate_record_sets([engine_set], session_id="duplex-fold")
    decoded = DuplexActionRecordSet.from_wire(wire)
    validate_record_sets([decoded], session_id="duplex-fold")
    assert decoded.num_units() == 2
    assert decoded.unit_offsets == (0, 4, 5) == tuple(engine_set.unit_offsets)
    first, second = decoded.records()
    assert [(action.token_id, action.action_kind) for action in first.actions] == [
        (88, "sampled"),
        (88, "sampled"),
        (5, "sampled"),
        (5, "reemit"),
    ]
    assert first.input_chunk.origin == "client"  # the unit's first step keeps the append's annotation
    assert decoded.terminators[0][-1] == {"token_id": 5, "kind": "chunk_eos"}
    assert [action.token_id for action in second.actions] == [6]

    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-fold",
        seed=11,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=0.0),
        record_set_wires=[wire],
        client_audio_chunks=[np.zeros(16000, dtype=np.float32), np.zeros(16000, dtype=np.float32)],
    )
    decisions = trajectory.unit_decisions(silence_token_ids=frozenset({6}))
    assert [(decision.unit_index, decision.action_token_ids) for decision in decisions] == [
        (0, (88, 88, 5)),
        (1, (6,)),
    ]
    assert decisions[0].action_kinds == ("sampled", "sampled", "sampled")  # the reemit restatement is no decision
