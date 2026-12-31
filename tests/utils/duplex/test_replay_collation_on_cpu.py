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
"""CPU tests for the unit-window replay collation behind a model's layout.

Every model fact comes from the fixture layout; nothing here names a model.
"""

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    LISTEN_TOKEN_ID,
    SPEAK_CONTENT_TOKEN_ID,
    FakeDuplexLayout,
    listening_then_speaking_wires,
    reemit_variant_wires,
)
from verl_omni.utils.duplex.records import RecordSetError
from verl_omni.utils.duplex.replay import ContextLayout, build_replay
from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY, DuplexRefAudio, DuplexReplay
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
    DuplexTrajectory,
)

#: ``[9101, 9102, <instructions id>]`` for the fixture layout's default instructions.
_PREFIX_IDS = [9101, 9102, sum(map(ord, FakeDuplexLayout.DEFAULT_INSTRUCTIONS))]
_SUFFIX_IDS = [9107]
_REF_ROWS = 60
_REF_SAMPLES = 96000  # 6.0 s at 16 kHz → 60 embeddings at ten per second


def _trajectory(engine_silence_units: int = 0) -> DuplexTrajectory:
    wires = listening_then_speaking_wires(engine_silence_units=engine_silence_units)
    rng = np.random.default_rng(1)
    return DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.0),
        record_set_wires=wires,
        client_audio_chunks=[rng.standard_normal(16000).astype(np.float32) for _ in range(4)],
    )


def _ref_audio(
    samples: int = _REF_SAMPLES, rows: int | None = None, sample_rate: int = 16000, source: str = "test"
) -> DuplexRefAudio:
    layout = FakeDuplexLayout()
    return DuplexRefAudio(
        pcm=np.linspace(-1.0, 1.0, samples, dtype=np.float32),
        sample_rate=sample_rate,
        num_audio_tokens=rows if rows is not None else layout.audio_tokens_for_samples(samples),
        source=source,
    )


def test_replay_rebuilds_the_engine_unit_layout():
    layout = FakeDuplexLayout()
    replay = build_replay(_trajectory(), layout)
    assert replay.prompt_ids == _PREFIX_IDS + _SUFFIX_IDS
    prompt_length = len(replay.prompt_ids)
    # A listen unit is the opener + 10 placeholders + its action + the close: 13 tokens.
    assert replay.response_ids[:13] == [
        layout.unit_token_id,
        *[layout.audio_placeholder_token_id] * 10,
        LISTEN_TOKEN_ID,
        layout.unit_end_token_id,
    ]
    # Each spoken unit holds its two content tokens and the boundary: 15 tokens. Four units, two of each.
    assert len(replay.response_ids) == 2 * 13 + 2 * 15
    assert len(replay.response_mask) == len(replay.response_ids)
    assert len(replay.response_logprobs) == len(replay.response_ids)
    assert replay.action_token_ids() == [
        LISTEN_TOKEN_ID,
        LISTEN_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        SPEAK_CONTENT_TOKEN_ID,
        CHUNK_EOS_TOKEN_ID,
    ]
    assert sum(replay.response_mask) == 8
    assert replay.unit_layouts[2].action_position == 2 * 13 + 11
    assert replay.unit_layouts[2].action_positions == (2 * 13 + 11, 2 * 13 + 12, 2 * 13 + 13)
    assert replay.audio_bounds[0] == [prompt_length + 1, prompt_length + 11]
    assert replay.audio_bounds[2] == [prompt_length + 2 * 13 + 1, prompt_length + 2 * 13 + 11]
    assert all(
        replay.response_ids[start - prompt_length : end - prompt_length]
        == [layout.audio_placeholder_token_id] * (end - start)
        for start, end in replay.audio_bounds
    )
    assert replay.response_logprobs[11] == pytest.approx(-0.2)
    assert replay.ref_audio is None
    # The framing the adapter declared rides the replay.
    assert (replay.sample_rate_hz, replay.unit_samples) == (16000, 16000)
    assert replay.instructions == FakeDuplexLayout.DEFAULT_INSTRUCTIONS


def test_replay_masks_forced_engine_units_and_replays_silence():
    layout = FakeDuplexLayout()
    replay = build_replay(_trajectory(engine_silence_units=1), layout, ref_audio=_ref_audio())
    engine_layout = next(layout_ for layout_ in replay.unit_layouts if layout_.origin == "engine")
    assert engine_layout.num_audio_tokens == 10
    assert replay.unit_pcm[engine_layout.unit_index].shape == (layout.unit_samples,)
    assert np.all(replay.unit_pcm[engine_layout.unit_index] == 0.0)
    assert replay.response_mask[engine_layout.action_position] == 0
    # Eight sampled action tokens; the forced engine listen unit is masked out.
    assert sum(replay.response_mask) == 8
    assert [layout_.audio_start_s for layout_ in replay.unit_layouts] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # The reference block leads the bounds; the engine unit's span shifts with the rest.
    assert replay.audio_bounds[0] == [len(_PREFIX_IDS) + 1, len(_PREFIX_IDS) + 1 + _REF_ROWS]
    bare = build_replay(_trajectory(engine_silence_units=1), layout)
    shift = len(replay.prompt_ids) - len(bare.prompt_ids)
    assert replay.audio_bounds[1:] == [[start + shift, end + shift] for start, end in bare.audio_bounds]


def test_reference_audio_rides_the_context_and_the_first_span():
    layout = FakeDuplexLayout()
    ref = _ref_audio()
    assert ref.num_audio_tokens == _REF_ROWS
    replay = build_replay(_trajectory(), layout, ref_audio=ref)
    assert replay.prompt_ids[: len(_PREFIX_IDS) + 1] == [*_PREFIX_IDS, 9108]
    assert (
        replay.prompt_ids[len(_PREFIX_IDS) + 1 : len(_PREFIX_IDS) + 1 + _REF_ROWS] == [layout.unit_token_id] * _REF_ROWS
    )
    assert replay.prompt_ids[-2:] == [9109, 9107]
    assert replay.ref_audio is ref
    # The reference block is the first span; every unit span shifts by the whole prompt.
    assert replay.audio_bounds[0] == [len(_PREFIX_IDS) + 1, len(_PREFIX_IDS) + 1 + _REF_ROWS]
    bare = build_replay(_trajectory(), layout)
    shift = len(replay.prompt_ids) - len(bare.prompt_ids)
    assert shift == _REF_ROWS + 2
    assert replay.audio_bounds[1:] == [[start + shift, end + shift] for start, end in bare.audio_bounds]
    assert replay.response_ids == bare.response_ids
    assert [layout_.action_position for layout_ in replay.unit_layouts] == [
        layout_.action_position for layout_ in bare.unit_layouts
    ]


def test_model_path_resolves_the_layouts_default_reference():
    class WithDefaultRef(FakeDuplexLayout):
        def resolve_default_ref_audio(self, model_path):
            if model_path != "fixture-model":
                return None
            return DuplexRefAudio(pcm=np.zeros(_REF_SAMPLES, dtype=np.float32), sample_rate=16000, num_audio_tokens=60)

    layout = WithDefaultRef()
    assert build_replay(_trajectory(), layout).ref_audio is None  # no model path, no default consulted
    assert build_replay(_trajectory(), layout, model_path="other-model").ref_audio is None
    resolved = build_replay(_trajectory(), layout, model_path="fixture-model")
    assert resolved.ref_audio is not None and resolved.ref_audio.num_audio_tokens == 60
    assert resolved.audio_bounds[0] == [len(_PREFIX_IDS) + 1, len(_PREFIX_IDS) + 1 + _REF_ROWS]
    # An explicit clip wins over the default.
    explicit = _ref_audio(source="explicit")
    assert build_replay(_trajectory(), layout, ref_audio=explicit, model_path="fixture-model").ref_audio is explicit


def test_reference_clip_must_match_its_declared_rows_and_rate():
    layout = FakeDuplexLayout()
    with pytest.raises(RecordSetError, match="pools to 60 audio embeddings for 96000 samples but declares 10"):
        build_replay(_trajectory(), layout, ref_audio=_ref_audio(rows=10))
    with pytest.raises(RecordSetError, match="at 12000 Hz but the stream runs at 16000 Hz"):
        build_replay(_trajectory(), layout, ref_audio=DuplexRefAudio(np.zeros(16000), 12000, 10))
    with pytest.raises(RecordSetError, match="carries no mono PCM"):
        build_replay(_trajectory(), layout, ref_audio=DuplexRefAudio(None, 16000, 10))

    class Misencoding(FakeDuplexLayout):
        def context_layout(self, instructions, *, ref_audio_rows):
            context = super().context_layout(instructions, ref_audio_rows=ref_audio_rows)
            return ContextLayout(
                prefix_ids=context.prefix_ids,
                reference_ids=context.reference_ids[:-1],  # one placeholder short of the clip
                suffix_ids=context.suffix_ids,
                instructions=context.instructions,
            )

    with pytest.raises(RecordSetError, match="reserves 59 reference placeholders but the clip pools to 60"):
        build_replay(_trajectory(), Misencoding(), ref_audio=_ref_audio())


def test_extra_fields_roundtrip():
    replay = build_replay(_trajectory(), FakeDuplexLayout())
    payload = {DUPLEX_REPLAY_KEY: replay.to_extra_fields()}
    restored = DuplexReplay.from_extra_fields(payload[DUPLEX_REPLAY_KEY])
    assert restored.prompt_ids == replay.prompt_ids
    assert restored.response_ids == replay.response_ids
    assert restored.response_mask == replay.response_mask
    assert restored.audio_bounds == replay.audio_bounds
    assert restored.unit_layouts == replay.unit_layouts
    assert all(np.array_equal(left, right) for left, right in zip(restored.unit_pcm, replay.unit_pcm, strict=True))
    assert restored.status == "completed"
    assert restored.event["axis"] == AXIS_TURN
    assert restored.ref_audio is None
    assert (restored.sample_rate_hz, restored.unit_samples, restored.instructions) == (
        replay.sample_rate_hz,
        replay.unit_samples,
        replay.instructions,
    )


def test_replay_event_carries_both_interruption_anchors():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=1.0, interrupt_speech_end_s=4.0),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in range(4)],
    )
    replay = build_replay(trajectory, FakeDuplexLayout())
    assert DuplexEpisodeEvent.from_mapping(replay.to_extra_fields()["event"]) == trajectory.event
    assert replay.event["interrupt_speech_onset_s"] == 1.0


def test_instructions_reach_the_context_and_the_effective_text_is_recorded():
    layout = FakeDuplexLayout()
    custom = build_replay(_trajectory(), layout, instructions="You are terse.")
    assert custom.instructions == "You are terse."
    default = build_replay(_trajectory(), layout)
    # The layout owns the default it substitutes on a falsy value, as the engine does.
    assert default.instructions == FakeDuplexLayout.DEFAULT_INSTRUCTIONS
    assert build_replay(_trajectory(), layout, instructions="").instructions == FakeDuplexLayout.DEFAULT_INSTRUCTIONS
    assert custom.prompt_ids != default.prompt_ids
    assert custom.prompt_ids[-1] == _SUFFIX_IDS[0]
    assert custom.prompt_ids[:2] == _PREFIX_IDS[:2]
    assert custom.prompt_ids[2] == sum(map(ord, "You are terse."))


def test_pg_tokens_must_be_a_known_mode():
    with pytest.raises(RecordSetError, match="pg_tokens must be one of"):
        build_replay(_trajectory(), FakeDuplexLayout(), pg_tokens="text")


def test_replay_skips_reemit_windows_and_keeps_chunk_alignment():
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.0, 2.0)),
        record_set_wires=reemit_variant_wires(),
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in range(4)],
    )
    replay = build_replay(trajectory, FakeDuplexLayout())
    # Four decision windows of 13 tokens; the reemit restatements open none.
    assert len(replay.response_ids) == 4 * 13
    assert len(replay.unit_layouts) == 4
    assert sum(replay.response_mask) == 4


def test_audio_clock_rejects_a_layout_whose_embeddings_disagree_with_the_fed_samples():
    class DoubleSpeed(FakeDuplexLayout):
        def audio_tokens_for_samples(self, sample_count):
            return super().audio_tokens_for_samples(sample_count) * 4

    with pytest.raises(RecordSetError, match="fed 16000 samples \\(1.0000 s\\) but pools to 40 embeddings"):
        build_replay(_trajectory(), DoubleSpeed())


def test_replay_event_keeps_the_mining_provenance():
    event = DuplexEpisodeEvent(
        axis=AXIS_INTERRUPTION,
        interrupt_speech_onset_s=1.0,
        interrupt_speech_end_s=4.0,
        provenance={"dialogue_id": "d-7"},
    )
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=event,
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in range(4)],
    )
    replay = build_replay(trajectory, FakeDuplexLayout())
    assert replay.event["provenance"] == {"dialogue_id": "d-7"}
    assert DuplexEpisodeEvent.from_mapping(replay.to_extra_fields()["event"]) == event
