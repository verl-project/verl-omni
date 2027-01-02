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
"""CPU tests for DuplexTrajectory assembly, the decision timeline, and the episode-window contract."""

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    LISTEN_TOKEN_ID,
    SPEAK_CONTENT_TOKEN_ID,
    listen_unit,
    listening_then_speaking_wires,
    record_set_wire,
    reemit_variant_wires,
    spoken_unit,
)
from verl_omni.utils.duplex.records import ACTION_REEMIT, PartialCaptureError, RecordSetError
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
    pacing_corrupted,
    reanchor_interruption,
    trajectory_audio_intervals,
)

_SILENCE = frozenset({LISTEN_TOKEN_ID})


def _chunks(count: int, samples: int = 16000) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.standard_normal(samples).astype(np.float32) for _ in range(count)]


def _pause_event() -> DuplexEpisodeEvent:
    return DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.0, 3.0))


def _turn_event() -> DuplexEpisodeEvent:
    return DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.0)


def _interruption_event() -> DuplexEpisodeEvent:
    return DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=1.0, interrupt_speech_end_s=4.0)


def _event(axis: str) -> DuplexEpisodeEvent:
    return DuplexEpisodeEvent(
        axis=axis,
        pause_window_s=(1.0, 3.0) if axis == AXIS_PAUSE else None,
        user_turn_end_s=2.0 if axis == AXIS_TURN else None,
        interrupt_speech_onset_s=1.0 if axis == AXIS_INTERRUPTION else None,
        interrupt_speech_end_s=4.0 if axis == AXIS_INTERRUPTION else None,
    )


def test_assemble_flattens_scopes_in_order_and_masks_forced_tokens():
    wires = listening_then_speaking_wires(engine_silence_units=1)
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=wires,
        client_audio_chunks=_chunks(4),  # 2 listen + 2 spoken units are client-fed; the engine unit is not
    )
    # Listening scope: listen, listen, forced engine listen, each with its
    # re-emitted terminator; response: two spoken units, each two content
    # tokens, the boundary token and its re-emission.
    assert trajectory.token_ids == (
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
    )
    assert trajectory.action_mask == (1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0)
    assert trajectory.action_kinds.count("forced") == 1
    assert trajectory.action_kinds.count("reemit") == 5
    assert trajectory.token_scope_indices == (0,) * 6 + (1,) * 8
    # Cumulative unit indices continue across the scope boundary.
    assert trajectory.token_unit_indices == (0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)
    assert trajectory.record_sets[0].num_units() == 3
    assert trajectory.status == "completed"
    assert not trajectory.barge_in


def test_unit_decisions_timeline_uses_emission_clock():
    wires = listening_then_speaking_wires()
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=wires,
        client_audio_chunks=_chunks(4),
    )
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    assert [decision.speaking for decision in decisions] == [False, False, True, True]
    assert [decision.origin for decision in decisions] == ["client"] * 4
    # Emission timestamps start at the first unit and advance at the unit cadence.
    assert decisions[0].time_s == pytest.approx(0.0)
    assert decisions[3].time_s == pytest.approx(3.0)
    # One decision per record, carrying the unit's non-reemit actions; the
    # first is the unit's decision.
    assert decisions[2].action_token_id == SPEAK_CONTENT_TOKEN_ID
    assert decisions[2].action_token_ids == (SPEAK_CONTENT_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID, CHUNK_EOS_TOKEN_ID)
    assert decisions[2].action_kinds == ("sampled", "sampled", "sampled")
    assert decisions[2].logprobs == (pytest.approx(-1.3), pytest.approx(-1.2), pytest.approx(-0.4))
    assert decisions[2].logprob == pytest.approx(-1.3)
    # The speech onset the turn-latency reward measures.
    first_speak = next(decision for decision in decisions if decision.speaking)
    assert first_speak.time_s == pytest.approx(2.0)


def test_unit_decisions_without_a_silence_token_fall_back_to_scope_membership():
    # No silence token: a unit speaks when its scope carries a response. The
    # listening scope's units do not, the response scope's do — whatever the
    # decision token.
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=_chunks(4),
    )
    decisions = trajectory.unit_decisions(silence_token_ids=frozenset())
    assert [decision.speaking for decision in decisions] == [False, False, True, True]
    assert [(decision.scope_index, decision.action_token_id) for decision in decisions[:3]] == [
        (0, LISTEN_TOKEN_ID),
        (0, LISTEN_TOKEN_ID),
        (1, SPEAK_CONTENT_TOKEN_ID),
    ]
    # The fallback ignores the token: a listen token sampled under a response speaks.
    response_only = [record_set_wire(units=[listen_unit(), spoken_unit(emission_ns=2_000_000_000)])]
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=response_only,
        client_audio_chunks=_chunks(2),
    )
    assert [decision.speaking for decision in trajectory.unit_decisions(silence_token_ids=frozenset())] == [True, True]


def test_barge_in_episode_flags_truncated_interruption():
    wires = listening_then_speaking_wires(barge_in=True)
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_interruption_event(),
        record_set_wires=wires,
        client_audio_chunks=_chunks(4),
    )
    assert trajectory.barge_in
    assert trajectory.status == "truncated_interruption"


def test_client_chunk_misalignment_is_a_rollout_failure():
    wires = listening_then_speaking_wires()
    with pytest.raises(RecordSetError, match="client chunks"):
        DuplexTrajectory.assemble(
            session_id="duplex-abc",
            seed=7,
            event=_pause_event(),
            record_set_wires=wires,
            client_audio_chunks=_chunks(3),
        )


def test_engine_silent_units_replay_but_do_not_consume_client_chunks():
    wires = listening_then_speaking_wires(engine_silence_units=2)
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=wires,
        client_audio_chunks=_chunks(4),
    )
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    engine_units = [decision for decision in decisions if decision.origin == "engine"]
    assert len(engine_units) == 2
    assert all(not decision.speaking for decision in engine_units)


def test_a_unit_speaking_through_several_decode_steps_is_one_decision():
    # The ledger folds a unit's decode steps into one record: a spoken unit's
    # content tokens and its boundary token are one unit's actions.
    wire = record_set_wire(
        units=[
            spoken_unit(token_ids=[SPEAK_CONTENT_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID]),
            listen_unit(emission_ns=2_000_000_000),
        ]
    )
    wire["input_origins"] = ["client", "engine"]
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=[wire],
        client_audio_chunks=_chunks(1),
    )
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    assert [(decision.unit_index, decision.action_token_ids) for decision in decisions] == [
        (0, (SPEAK_CONTENT_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID, CHUNK_EOS_TOKEN_ID)),
        (1, (LISTEN_TOKEN_ID,)),
    ]
    assert [decision.speaking for decision in decisions] == [True, False]
    # The re-emitted terminators are restatements: never part of a decision.
    assert all(ACTION_REEMIT not in decision.action_kinds for decision in decisions)


@pytest.mark.parametrize("axis", [AXIS_PAUSE, AXIS_TURN, AXIS_INTERRUPTION])
def test_event_annotation_requires_its_axis_window(axis):
    with pytest.raises(ValueError, match="require"):
        DuplexEpisodeEvent(axis=axis)


def test_interruption_annotation_requires_the_onset_and_the_end():
    # The yield latency anchors to the onset; the end alone no longer suffices.
    with pytest.raises(ValueError, match="require interrupt_speech_onset_s"):
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_end_s=4.0)
    with pytest.raises(ValueError, match="require interrupt_speech_end_s"):
        DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=1.0)


def test_event_annotation_rebuilds_from_its_stored_mapping():
    # The parquet struct and the replay payload carry the same keys; numpy
    # scalars and arrays round-trip like plain floats.
    interruption = DuplexEpisodeEvent.from_mapping(
        {
            "axis": "interruption",
            "pause_window_s": None,
            "user_turn_end_s": None,
            "interrupt_speech_onset_s": np.float32(1.0),
            "interrupt_speech_end_s": np.float64(4.5),
        }
    )
    assert interruption == DuplexEpisodeEvent(
        axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=1.0, interrupt_speech_end_s=4.5
    )
    pause = DuplexEpisodeEvent.from_mapping({"axis": "pause", "pause_window_s": np.array([1.0, 3.0])})
    assert pause == DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.0, 3.0))
    assert DuplexEpisodeEvent.from_mapping({"axis": "turn", "user_turn_end_s": 2}) == _turn_event()
    with pytest.raises(ValueError, match="require user_turn_end_s"):
        DuplexEpisodeEvent.from_mapping({"axis": "turn"})
    with pytest.raises(ValueError, match=r"\[start, end\] pair"):
        DuplexEpisodeEvent.from_mapping({"axis": "pause", "pause_window_s": [1.0, 2.0, 3.0]})
    with pytest.raises(KeyError):
        DuplexEpisodeEvent.from_mapping({})


def test_scopes_may_carry_different_seeds():
    # One seed per scope (engine contract): the listening scope sealed at bind and the
    # response scope derive their own; cross-scope equality must not be enforced.
    listening, speaking = listening_then_speaking_wires()
    speaking["effective_seed"] = 8
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=[listening, speaking],
        client_audio_chunks=_chunks(4),
    )
    assert [record_set.effective_seed for record_set in trajectory.record_sets] == [7, 8]


def _listening_only_wires(units: int) -> list[dict]:
    return [
        record_set_wire(
            response_id=None,
            status="truncated_close",
            units=[
                {"action": (LISTEN_TOKEN_ID, "sampled", -0.2), "emission_ns": 1_000_000_000 + unit * 1_000_000_000}
                for unit in range(units)
            ],
        )
    ]


def test_last_window_close_flush_is_tolerated():
    # The engine's close flush of the final residual is nondeterministic: 14 fed
    # chunks may yield 13 client units.
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=_listening_only_wires(13),
        client_audio_chunks=_chunks(14),
    )
    assert len(trajectory.client_audio_chunks) == 14  # the tail chunk stays, unconsumed by any unit
    assert len(trajectory.unit_decisions(silence_token_ids=_SILENCE)) == 13


@pytest.mark.parametrize(
    ("units,chunks,message"), [(13, 15, "more than the final window"), (14, 13, "only 13 client chunks")]
)
def test_ingestion_mismatch_beyond_the_last_window_is_a_rollout_failure(units, chunks, message):
    with pytest.raises(RecordSetError, match=message):
        DuplexTrajectory.assemble(
            session_id="duplex-abc",
            seed=7,
            event=_pause_event(),
            record_set_wires=_listening_only_wires(units),
            client_audio_chunks=_chunks(chunks),
        )


def test_reemit_rows_are_restatements_not_decisions():
    wires = reemit_variant_wires()
    # Six flat tokens (two of them reemit restatements), four client chunks:
    # the reemit rows consumed no fed audio.
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=wires,
        client_audio_chunks=_chunks(4),
    )
    assert len(trajectory.token_ids) == 6
    assert trajectory.action_mask == (1, 1, 0, 1, 1, 0)
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    assert len(decisions) == 4  # only the decision units open unit windows
    assert all(decision.action_token_id != CHUNK_EOS_TOKEN_ID or decision.speaking for decision in decisions)


def _tokens_for_samples(sample_count: int) -> int:
    # Ten embeddings per 16000 samples, a partial 160-sample frame counting.
    return ((max(0, sample_count) + 159) // 160 + 1) // 2 // 5


def _canonical_trajectory() -> DuplexTrajectory:
    return DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=listening_then_speaking_wires(engine_silence_units=1),
        client_audio_chunks=_chunks(4),
    )


def test_audio_intervals_follow_the_audio_geometry_in_decision_order():
    intervals = trajectory_audio_intervals(
        _canonical_trajectory(),
        unit_samples=16000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=10.0,
    )
    # Five decisions (two listens, one engine unit, two spoken) of one unit each.
    assert intervals == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 5.0)]
    # The geometry is a parameter: the same episode runs twice as fast on the
    # audio clock at twenty embeddings per second.
    faster = trajectory_audio_intervals(
        _canonical_trajectory(),
        unit_samples=16000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=20.0,
    )
    assert faster == [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5)]


def test_audio_interval_boundaries_accumulate_embedding_counts_not_float_durations():
    # 3200-sample chunks pool to two embeddings at ten per second: 0.2 s per unit.
    # Summing the per-unit float durations drifts (0.2 + 0.2 + 0.2 -> 0.6000000000000001)
    # and would push a unit that ends exactly at 0.6 into a [0.6, ...) window.
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=listening_then_speaking_wires(speak_units=3),
        client_audio_chunks=_chunks(5, samples=3200),
    )
    intervals = trajectory_audio_intervals(
        trajectory,
        unit_samples=16000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=10.0,
    )
    assert intervals == [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    assert intervals[2][1] == 0.6  # exactly on the edge, not 0.6000000000000001


def test_audio_intervals_size_units_by_their_fed_chunk_and_skip_reemit_rows():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_pause_event(),
        record_set_wires=reemit_variant_wires(),
        client_audio_chunks=_chunks(3, samples=8000) + _chunks(1, samples=16000),
    )
    intervals = trajectory_audio_intervals(
        trajectory,
        unit_samples=16000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=10.0,
    )
    # Four decision units (the two reemit-only rows open none): three half-size
    # chunks pool to five embeddings each, the last full one to ten.
    assert intervals == [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5)]


def test_audio_intervals_fail_closed_on_a_unit_without_embeddings():
    trajectory = _canonical_trajectory()
    with pytest.raises(RecordSetError, match="carries no audio embeddings"):
        trajectory_audio_intervals(
            trajectory,
            unit_samples=16000,
            audio_tokens_for_samples=lambda sample_count: 0,
            audio_embeddings_per_second=10.0,
        )


def test_audio_intervals_size_engine_units_by_the_declared_unit():
    # Nothing was fed: an engine-injected unit is sized by the adapter's declared
    # unit, not by any fed chunk.
    wire = record_set_wire(units=[listen_unit(origin="engine", kind="forced", reason="force_listen")])
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc", seed=7, event=_pause_event(), record_set_wires=[wire], client_audio_chunks=[]
    )
    one_second = trajectory_audio_intervals(
        trajectory,
        unit_samples=16000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=10.0,
    )
    half_second = trajectory_audio_intervals(
        trajectory,
        unit_samples=8000,
        audio_tokens_for_samples=_tokens_for_samples,
        audio_embeddings_per_second=10.0,
    )
    assert one_second == [(0.0, 1.0)]
    assert half_second == [(0.0, 0.5)]


def _reanchor(trajectory: DuplexTrajectory, **overrides) -> DuplexTrajectory:
    kwargs = {
        "speech_chunk_start_index": 2,
        "speech_chunk_end_index": 3,
        "seed": 7,
        "unit_samples": 16000,
        "audio_tokens_for_samples": _tokens_for_samples,
        "audio_embeddings_per_second": 10.0,
    }
    kwargs.update(overrides)
    return reanchor_interruption(trajectory, **kwargs)


def test_reanchor_interruption_moves_the_speech_anchors_onto_the_audio_clock():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=10.0, interrupt_speech_end_s=20.0),
        record_set_wires=listening_then_speaking_wires(engine_silence_units=1),
        client_audio_chunks=_chunks(4),
    )
    # Fed chunk 2 is the second client unit (after the engine unit on the audio
    # clock); fed chunk 3 ends at 4.0 s. The corpus-relative mining values go.
    anchored = _reanchor(trajectory)
    assert anchored.event.interrupt_speech_onset_s == pytest.approx(1.0)
    assert anchored.event.interrupt_speech_end_s == pytest.approx(4.0)
    assert trajectory.event.interrupt_speech_onset_s == 10.0
    with pytest.raises(ValueError, match="speech chunk index 5 outside the 4 fed chunks"):
        _reanchor(trajectory, speech_chunk_start_index=5)
    # Off the interruption axis, or without the driver's indices: unchanged.
    turn = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=_chunks(4),
    )
    assert _reanchor(turn) is turn
    assert _reanchor(trajectory, speech_chunk_start_index=None) is trajectory


@pytest.mark.parametrize(
    ("axis", "engine_intervals", "corrupted"),
    [
        # Pause window [1.0, 3.0): an engine unit counts when its audio overlaps it.
        pytest.param(AXIS_PAUSE, [(1.0, 2.0)], True, id="pause-inside"),
        pytest.param(AXIS_PAUSE, [(0.5, 1.5)], True, id="pause-straddling-onset"),
        pytest.param(AXIS_PAUSE, [(2.5, 3.5)], True, id="pause-straddling-end"),
        pytest.param(AXIS_PAUSE, [(0.0, 1.0)], False, id="pause-ending-at-onset"),
        pytest.param(AXIS_PAUSE, [(3.0, 4.0)], False, id="pause-starting-at-end"),
        # Turn window [2.0, 2.0 + 3.0): an engine unit's audio start inside it.
        pytest.param(AXIS_TURN, [(2.0, 3.0)], True, id="turn-at-end"),
        pytest.param(AXIS_TURN, [(4.999, 5.999)], True, id="turn-just-inside"),
        pytest.param(AXIS_TURN, [(1.999, 2.999)], False, id="turn-just-before"),
        pytest.param(AXIS_TURN, [(5.0, 6.0)], False, id="turn-at-deadline"),
        # Interruption window [1.0, 1.0 + 3.0).
        pytest.param(AXIS_INTERRUPTION, [(1.0, 2.0)], True, id="interruption-at-onset"),
        pytest.param(AXIS_INTERRUPTION, [(3.999, 4.999)], True, id="interruption-just-inside"),
        pytest.param(AXIS_INTERRUPTION, [(0.999, 1.999)], False, id="interruption-just-before"),
        pytest.param(AXIS_INTERRUPTION, [(4.0, 5.0)], False, id="interruption-at-deadline"),
    ],
)
def test_pacing_corrupted_is_an_engine_unit_inside_the_scored_window(axis, engine_intervals, corrupted):
    assert pacing_corrupted(_event(axis), engine_intervals) is corrupted
    assert pacing_corrupted(_event(axis), []) is False
    # Any engine unit inside the window voids the episode; one outside changes nothing.
    assert pacing_corrupted(_event(axis), [(99.0, 100.0), *engine_intervals]) is corrupted


def test_pacing_corrupted_window_follows_the_deadline_kwargs():
    assert pacing_corrupted(_event(AXIS_TURN), [(2.5, 3.5)]) is True
    assert pacing_corrupted(_event(AXIS_TURN), [(2.5, 3.5)], turn_deadline_s=0.5) is False  # window [2.0, 2.5)
    assert pacing_corrupted(_event(AXIS_INTERRUPTION), [(3.5, 4.5)]) is True
    assert pacing_corrupted(_event(AXIS_INTERRUPTION), [(3.5, 4.5)], yield_deadline_s=2.0) is False  # window [1, 3)


def test_assemble_surfaces_a_malformed_wire_payload_as_a_record_set_error():
    # The engine's own decoder raises KeyError on a missing header field; the
    # agent loop's retry classifier must never see that class.
    wire = record_set_wire(units=[listen_unit()])
    del wire["session_id"]
    with pytest.raises(RecordSetError, match="malformed action-record wire payload"):
        DuplexTrajectory.assemble(
            session_id="duplex-abc",
            seed=7,
            event=_pause_event(),
            record_set_wires=[wire],
            client_audio_chunks=_chunks(1),
        )


def test_record_set_offsets_are_checked_before_the_decoder_sizes_model_actions_from_them(monkeypatch):
    # The pinned decoder fills a default model_actions from the raw unit_offsets
    # differences before validate_record_sets() runs, so an oversized gap would
    # allocate first and fail afterwards, if at all. The offsets are checked first.
    from verl_omni.utils.duplex import trajectory as trajectory_module

    reached: list = []

    def _decoder(payload):
        reached.append(payload["unit_offsets"])
        raise AssertionError("the decoder ran on an oversized offset gap")

    monkeypatch.setattr(trajectory_module.DuplexActionRecordSet, "from_wire", staticmethod(_decoder))
    wire = record_set_wire(units=[listen_unit(), spoken_unit()])
    wire["unit_offsets"] = [0, 10**12]
    with pytest.raises(RecordSetError, match="unit_offsets.*from 0 to the token count 6"):
        trajectory_module._record_set_from_wire(wire, "duplex-abc")
    assert reached == []


@pytest.mark.parametrize(
    "unit_offsets",
    [
        pytest.param([0, 7], id="gap-past-the-tokens"),
        pytest.param([0, 4, 2], id="not-increasing"),
        pytest.param([1, 6], id="not-from-zero"),
        pytest.param([0, "x"], id="not-integers"),
    ],
)
def test_record_set_offsets_must_run_from_zero_to_the_token_count(unit_offsets):
    from verl_omni.utils.duplex import trajectory as trajectory_module

    wire = record_set_wire(units=[listen_unit(), spoken_unit()])  # six tokens
    wire["unit_offsets"] = unit_offsets
    with pytest.raises(RecordSetError, match="unit_offsets"):
        trajectory_module._record_set_from_wire(wire, "duplex-abc")


def test_unit_decisions_number_units_across_scopes_like_the_flat_stream():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_turn_event(),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=_chunks(4),
    )
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    # The listening scope owns units 0-1 and the response scope 2-3: episode-wide
    # indices, as token_unit_indices, so a layout never repeats a unit index.
    assert [decision.unit_index for decision in decisions] == [0, 1, 2, 3]
    assert [decision.scope_index for decision in decisions] == [0, 0, 1, 1]
    assert sorted(set(trajectory.token_unit_indices)) == [0, 1, 2, 3]


def test_unit_decisions_leave_time_unset_without_an_emission_stamp():
    wire = record_set_wire(units=[listen_unit(emission_ns=None), spoken_unit(emission_ns=None)])
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc", seed=7, event=_turn_event(), record_set_wires=[wire], client_audio_chunks=_chunks(2)
    )
    decisions = trajectory.unit_decisions(silence_token_ids=_SILENCE)
    # No stamp means no emission clock: never a scope-local index read as seconds.
    assert [decision.time_s for decision in decisions] == [None, None]


@pytest.mark.parametrize(
    "fields",
    [
        {"axis": AXIS_TURN, "user_turn_end_s": float("nan")},
        {"axis": AXIS_TURN, "user_turn_end_s": float("inf")},
        {"axis": AXIS_TURN, "user_turn_end_s": -1.0},
        {"axis": AXIS_PAUSE, "pause_window_s": (3.0, 1.0)},
        {"axis": AXIS_PAUSE, "pause_window_s": (2.0, 2.0)},
        {"axis": AXIS_INTERRUPTION, "interrupt_speech_onset_s": 3.0, "interrupt_speech_end_s": 3.0},
        {"axis": AXIS_TURN, "user_turn_end_s": 2.0, "pause_window_s": (float("nan"), 1.0)},
    ],
)
def test_event_annotation_rejects_non_finite_or_unordered_timing(fields):
    with pytest.raises(ValueError):
        DuplexEpisodeEvent(**fields)


def test_event_from_mapping_keeps_provenance_and_rejects_a_non_mapping_one():
    event = DuplexEpisodeEvent.from_mapping(
        {"axis": "turn", "user_turn_end_s": 2.0, "provenance": {"dialogue_id": "d-7", "pause_s": 0.8}}
    )
    assert event.provenance == {"dialogue_id": "d-7", "pause_s": 0.8}
    assert DuplexEpisodeEvent.from_mapping({"axis": "turn", "user_turn_end_s": 2.0}).provenance == {}
    with pytest.raises(ValueError, match="provenance must be a mapping"):
        DuplexEpisodeEvent.from_mapping({"axis": "turn", "user_turn_end_s": 2.0, "provenance": "d-7"})


def test_reanchor_interruption_rejects_a_closing_chunk_before_the_first_speech_chunk():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_interruption_event(),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=_chunks(4),
    )
    with pytest.raises(ValueError, match="precedes the first speech-carrying chunk"):
        _reanchor(trajectory, speech_chunk_start_index=3, speech_chunk_end_index=2)
    # One speech-carrying chunk closing the clip: onset at its start, end at its audio end.
    same = _reanchor(trajectory, speech_chunk_start_index=2, speech_chunk_end_index=2)
    assert same.event.interrupt_speech_end_s - same.event.interrupt_speech_onset_s == pytest.approx(1.0)


def test_reanchor_interruption_treats_an_uncaptured_speech_tail_as_a_partial_capture():
    # Five fed chunks for four client units: the close-flush tail assemble
    # tolerates. When the driver's closing index names that fifth chunk the
    # capture, not the driver, is short, so the error is the retryable one.
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=_interruption_event(),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=_chunks(5),
    )
    with pytest.raises(PartialCaptureError, match="index 5 names a fed chunk the capture omitted"):
        _reanchor(trajectory, speech_chunk_start_index=4, speech_chunk_end_index=5)
    # An index beyond the fed chunks is still the driver's contract error, never a retry.
    with pytest.raises(ValueError, match="index 6 outside the 5 fed chunks") as info:
        _reanchor(trajectory, speech_chunk_start_index=4, speech_chunk_end_index=6)
    assert not isinstance(info.value, PartialCaptureError)
    # Anchors on captured chunks place as before; the uncaptured tail invents no interval.
    anchored = _reanchor(trajectory, speech_chunk_start_index=3, speech_chunk_end_index=4)
    assert anchored.event.interrupt_speech_onset_s == pytest.approx(2.0)
    assert anchored.event.interrupt_speech_end_s == pytest.approx(4.0)
