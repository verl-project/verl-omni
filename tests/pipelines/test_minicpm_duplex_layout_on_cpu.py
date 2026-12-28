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
"""CPU tests for the MiniCPM-o 4.5 duplex layout: the replay it builds and the engine facts it mirrors."""

import numpy as np
import pytest

from tests.pipelines._minicpm_duplex_fixtures import (
    REF_SAMPLES,
    TOKEN_TABLE,
    FakeStreamingProcessor,
    FakeTokenizer,
    layout,
    trajectory,
)
from tests.utils.duplex._duplex_fixtures import CHUNK_EOS_TOKEN_ID, LISTEN_TOKEN_ID, SPEAK_CONTENT_TOKEN_ID
from verl_omni.pipelines.minicpm.duplex_layout import (
    DEFAULT_SESSION_INSTRUCTIONS,
    MiniCPMODuplexLayout,
    resolve_duplex_layout,
)
from verl_omni.utils.duplex.records import RecordSetError
from verl_omni.utils.duplex.replay import build_replay
from verl_omni.utils.duplex.replay_payload import DuplexRefAudio


def _ref_audio(samples: int = REF_SAMPLES, rows: int | None = None) -> DuplexRefAudio:
    pcm = np.linspace(-1.0, 1.0, samples, dtype=np.float32)
    return DuplexRefAudio(
        pcm=pcm,
        sample_rate=16000,
        num_audio_tokens=rows if rows is not None else MiniCPMODuplexLayout.audio_tokens_for_samples(samples),
        source="test",
    )


def test_audio_token_count_matches_the_unit_cadence():
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(16000) == 10
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(0) == 0
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(160) == 0  # mel frame, cnn rounds to 1, pooling floors
    # The bundled reference clip: 6.016 s → 602 mel → 301 CNN → 60 rows, never a constant.
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(REF_SAMPLES) == 60


def test_mel_frame_pooling_matches_the_checkpoint_tower():
    pooled = {frames: MiniCPMODuplexLayout.audio_tokens_for_mel_frames(frames) for frames in (602, 104, 102, 101, 10)}
    assert pooled == {602: 60, 104: 10, 102: 10, 101: 10, 10: 1}  # 102: a row's first unit, no prefix context
    assert (
        MiniCPMODuplexLayout.audio_tokens_for_mel_frames(8) == MiniCPMODuplexLayout.audio_tokens_for_mel_frames(0) == 0
    )


def test_framing_tokens_resolve_from_the_tokenizer_and_declare_the_geometry():
    vocabulary = layout()
    assert vocabulary.unit_token_id == TOKEN_TABLE["<unit>"]
    assert vocabulary.unit_end_token_id == TOKEN_TABLE["</unit>"]
    assert vocabulary.audio_placeholder_token_id == TOKEN_TABLE["<|audio|>"]
    assert vocabulary.decision_token_ids() == frozenset(
        {LISTEN_TOKEN_ID, TOKEN_TABLE["<|speak|>"], TOKEN_TABLE["<|turn_eos|>"], CHUNK_EOS_TOKEN_ID}
    )
    assert vocabulary.silence_token_ids() == frozenset({LISTEN_TOKEN_ID})
    assert (vocabulary.unit_samples, vocabulary.sample_rate_hz, vocabulary.audio_embeddings_per_second) == (
        16000,
        16000,
        10.0,
    )
    assert resolve_duplex_layout(FakeStreamingProcessor()).unit_token_id == TOKEN_TABLE["<unit>"]


def test_an_unresolvable_framing_token_fails_closed():
    class Unresolved(FakeTokenizer):
        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return []

    with pytest.raises(RecordSetError, match="no single id for duplex token '<unit>'"):
        MiniCPMODuplexLayout(Unresolved())


def test_replay_rebuilds_the_engine_unit_layout():
    replay = build_replay(trajectory(), layout())
    vocabulary = layout()
    # Context prefix: the system prompt, no reference block.
    assert replay.prompt_ids == [
        TOKEN_TABLE["<|im_start|>"],
        TOKEN_TABLE["system"],
        TOKEN_TABLE["\n"],
        TOKEN_TABLE["Streaming"],
        TOKEN_TABLE["Omni"],
        TOKEN_TABLE["Conversation."],
        TOKEN_TABLE["<|im_end|>"],
    ]
    prompt_length = len(replay.prompt_ids)
    # A listen unit is <unit> + 10 placeholders + its action + </unit>: 13 tokens.
    assert replay.response_ids[:13] == [
        vocabulary.unit_token_id,
        *[vocabulary.audio_placeholder_token_id] * 10,
        LISTEN_TOKEN_ID,
        vocabulary.unit_end_token_id,
    ]
    # Each spoken unit holds its two content tokens and the boundary chunk_eos:
    # 15 tokens. Four units, two of each.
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
        == [vocabulary.audio_placeholder_token_id] * (end - start)
        for start, end in replay.audio_bounds
    )
    assert replay.response_logprobs[11] == pytest.approx(-0.2)
    assert replay.ref_audio is None
    assert replay.instructions == DEFAULT_SESSION_INSTRUCTIONS
    assert (replay.sample_rate_hz, replay.unit_samples) == (16000, 16000)


def test_replay_masks_forced_engine_units_and_replays_silence():
    replay = build_replay(trajectory(engine_silence_units=1), layout(), ref_audio=_ref_audio())
    engine_layout = next(layout_ for layout_ in replay.unit_layouts if layout_.origin == "engine")
    assert engine_layout.num_audio_tokens == 10
    assert np.all(replay.unit_pcm[engine_layout.unit_index] == 0.0)
    assert replay.response_mask[engine_layout.action_position] == 0
    assert sum(replay.response_mask) == 8
    assert replay.audio_bounds[0] == [8, 68]
    bare = build_replay(trajectory(engine_silence_units=1), layout())
    shift = len(replay.prompt_ids) - len(bare.prompt_ids)
    assert replay.audio_bounds[1:] == [[start + shift, end + shift] for start, end in bare.audio_bounds]


def test_reference_audio_rides_the_context_and_the_first_span():
    vocabulary = layout()
    ref = _ref_audio()
    assert ref.num_audio_tokens == 60
    replay = build_replay(trajectory(), vocabulary, ref_audio=ref)
    # session_context_texts: system text + <|audio_start|>, 60 <unit> rows, <|audio_end|><|im_end|>.
    assert replay.prompt_ids[:8] == [
        TOKEN_TABLE["<|im_start|>"],
        TOKEN_TABLE["system"],
        TOKEN_TABLE["\n"],
        TOKEN_TABLE["Streaming"],
        TOKEN_TABLE["Omni"],
        TOKEN_TABLE["Conversation."],
        TOKEN_TABLE["\n"],
        TOKEN_TABLE["<|audio_start|>"],
    ]
    assert replay.prompt_ids[8:68] == [vocabulary.unit_token_id] * 60
    assert replay.prompt_ids[68:] == [TOKEN_TABLE["<|audio_end|>"], TOKEN_TABLE["<|im_end|>"]]
    assert len(replay.prompt_ids) == 70  # the engine's context size
    assert replay.ref_audio is ref
    assert replay.audio_bounds[0] == [8, 68]
    bare = build_replay(trajectory(), vocabulary)
    shift = len(replay.prompt_ids) - len(bare.prompt_ids)
    assert shift == 63
    assert replay.audio_bounds[1:] == [[start + shift, end + shift] for start, end in bare.audio_bounds]
    assert replay.response_ids == bare.response_ids
    assert [layout_.action_position for layout_ in replay.unit_layouts] == [
        layout_.action_position for layout_ in bare.unit_layouts
    ]


def test_custom_instructions_reach_the_context_prefix_and_falsy_ones_take_the_default():
    replay = build_replay(trajectory(), layout(), instructions="You are terse.")
    assert replay.instructions == "You are terse."
    assert TOKEN_TABLE["terse."] in replay.prompt_ids[:8]
    default = build_replay(trajectory(), layout())
    assert default.instructions == DEFAULT_SESSION_INSTRUCTIONS
    assert replay.prompt_ids != default.prompt_ids
    # A null and an empty instructions both take the engine's default, as the engine does.
    assert build_replay(trajectory(), layout(), instructions=None).prompt_ids == default.prompt_ids
    assert build_replay(trajectory(), layout(), instructions="").prompt_ids == default.prompt_ids


def test_resolve_default_ref_audio_mirrors_the_engine_asset_rule(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    model_dir = tmp_path / "snapshot"
    (model_dir / "assets").mkdir(parents=True)
    wav_path = model_dir / "assets" / "HT_ref_audio.wav"
    soundfile.write(str(wav_path), np.zeros((REF_SAMPLES, 2), dtype=np.float32) + np.array([[0.25, 0.75]]), 16000)
    ref = layout().resolve_default_ref_audio(str(model_dir))
    assert ref is not None
    assert ref.pcm.dtype == np.float32 and ref.pcm.shape == (REF_SAMPLES,)  # channels averaged to mono
    assert np.allclose(ref.pcm, 0.5)
    assert ref.sample_rate == 16000
    assert ref.num_audio_tokens == 60
    assert ref.source == str(wav_path)
    # The engine refuses an audio session without the asset; the layout refuses the replay.
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(RecordSetError, match="bundles no assets/HT_ref_audio.wav"):
        layout().resolve_default_ref_audio(str(bare))
    assert layout().resolve_default_ref_audio(None) is None
    # The model-path parameter threads the asset into the context.
    replay = build_replay(trajectory(), layout(), model_path=str(model_dir))
    assert len(replay.prompt_ids) == 70 and replay.audio_bounds[0] == [8, 68]


def test_resampled_reference_clip_follows_the_engine_normalization(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    pytest.importorskip("torchaudio")
    model_dir = tmp_path / "snapshot"
    (model_dir / "assets").mkdir(parents=True)
    # 6.016 s at 8 kHz: half the samples, resampled to 16 kHz on resolution.
    soundfile.write(str(model_dir / "assets" / "HT_ref_audio.wav"), np.zeros(REF_SAMPLES // 2, dtype=np.float32), 8000)
    ref = layout().resolve_default_ref_audio(str(model_dir))
    assert ref is not None
    assert ref.sample_rate == 16000
    assert ref.pcm.size == pytest.approx(REF_SAMPLES, abs=64)
    assert ref.num_audio_tokens == MiniCPMODuplexLayout.audio_tokens_for_samples(ref.pcm.size)
    assert ref.num_audio_tokens in (59, 60, 61)


def test_streaming_mel_extraction_pools_every_clip_to_its_span():
    replay = build_replay(trajectory(), layout())
    features, lens = layout().extract_unit_mels(FakeStreamingProcessor(), replay)
    assert len(features) == len(replay.unit_layouts)
    # Mel frames per clip: the first unit's chunk is 16480 samples, later ones 16000.
    assert lens == [104, 101, 101, 101]
    assert all(clip.shape == (80, frames) for clip, frames in zip(features, lens, strict=True))
    assert all(MiniCPMODuplexLayout.audio_tokens_for_mel_frames(frames) == 10 for frames in lens)


def test_streaming_call_sequence_mirrors_the_engine_session():
    replay = build_replay(trajectory(), layout())
    shared = FakeStreamingProcessor()
    shared_mel = shared._streaming_mel_processor
    shared_extractor = shared.audio_processor
    layout().extract_unit_mels(shared, replay)
    # Configured exactly once per episode, as the engine's per-session copy.
    assert shared.set_streaming_mode_calls == [
        {
            "mode": "exact",
            "chunk_ms": 1000,
            "first_chunk_ms": 1035,
            "cnn_redundancy_ms": 20,
            "enable_sliding_window": True,
            "slide_trigger_seconds": 30.0,
            "slide_stride_seconds": 10.0,
        }
    ]
    assert shared.reset_streaming_calls == [0]  # once, before any chunk
    # Every chunk: reset=False, return_batch_feature=True — the reset is the session's, never a unit's.
    assert [call[1:] for call in shared.streaming_calls] == [(False, True)] * 4
    # Ingestion geometry: the 1035 ms first chunk (hop-aligned 16480 samples, zero pre-roll),
    # then one 16000-sample chunk per unit off the concatenated stream.
    assert [call[0] for call in shared.streaming_calls] == [16480, 16000, 16000, 16000]
    first_unit = replay.unit_pcm[0]
    first_chunk = shared.processed_chunks[0]
    assert np.all(first_chunk[:560] == 0.0)
    np.testing.assert_array_equal(first_chunk[560:], first_unit[:15920])
    np.testing.assert_array_equal(shared.processed_chunks[1][:80], first_unit[15920:])
    # The shared processor keeps its own extractor and mel processor: the copy's are new objects.
    assert shared._streaming_mel_processor is shared_mel
    assert shared.audio_processor is shared_extractor


def test_reference_front_end_must_pool_to_the_placeholders():
    replay = build_replay(trajectory(), layout(), ref_audio=_ref_audio())

    class ShortFrames(FakeStreamingProcessor):
        def process_audio(self, audios):
            return {"audio_features": np.ones((1, 80, 300), dtype=np.float32), "audio_feature_lens": [np.array([300])]}

    with pytest.raises(RecordSetError, match="60 <unit> placeholders"):
        layout().extract_unit_mels(ShortFrames(), replay)

    class NoOffline(FakeStreamingProcessor):
        process_audio = None

    with pytest.raises(RecordSetError, match="process_audio"):
        layout().extract_unit_mels(NoOffline(), replay)


def test_unit_clips_must_pool_to_their_spans():
    replay = build_replay(trajectory(), layout())

    class ShortUnits(FakeStreamingProcessor):
        def process_audio_streaming(self, audio_chunk, reset=False, return_batch_feature=False):
            feature = super().process_audio_streaming(audio_chunk, reset, return_batch_feature)
            frames = feature["audio_feature_lens"][0] - 10  # 91 frames pool to 9 rows, not the span's 10
            feature["audio_features"] = feature["audio_features"][:, :, : int(frames[0])]
            feature["audio_feature_lens"] = [frames]
            return feature

    with pytest.raises(RecordSetError, match="cannot splice one-to-one"):
        layout().extract_unit_mels(ShortUnits(), replay)


def test_processor_without_streaming_api_fails_loudly():
    replay = build_replay(trajectory(), layout())

    class Offline:
        sampling_rate = 16000

    with pytest.raises(RecordSetError, match="process_audio_streaming"):
        layout().extract_unit_mels(Offline(), replay)


def test_sample_rate_mismatch_is_rejected():
    replay = build_replay(trajectory(), layout())

    class WrongRate(FakeStreamingProcessor):
        sampling_rate = 44100

    with pytest.raises(RecordSetError, match="44100"):
        layout().extract_unit_mels(WrongRate(), replay)


# Engine contracts: the layout's mirrors against the pinned vLLM-Omni.


def _engine_policy():
    return pytest.importorskip(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.policy",
        reason="the engine's MiniCPM-o 4.5 duplex policy module is not importable",
    )


@pytest.mark.parametrize("instructions", [None, "", "You are terse."])
def test_context_layout_mirrors_the_engine_session_context(instructions):
    policy = _engine_policy()
    engine_prefix, engine_suffix = policy.MiniCPMO45DuplexPolicy.session_context_texts(instructions, True)
    vocabulary = layout()
    context = vocabulary.context_layout(instructions, ref_audio_rows=60)
    assert vocabulary._tokenizer.encode(engine_prefix, add_special_tokens=False) == context.prefix_ids
    assert vocabulary._tokenizer.encode(engine_suffix, add_special_tokens=False) == context.suffix_ids
    engine_text = instructions if isinstance(instructions, str) and instructions else "Streaming Omni Conversation."
    assert context.instructions == engine_text


def test_default_instructions_are_the_engine_default():
    policy = _engine_policy()
    engine_prefix, _ = policy.MiniCPMO45DuplexPolicy.session_context_texts(None, False)
    assert engine_prefix == f"<|im_start|>system\n{DEFAULT_SESSION_INSTRUCTIONS}"
    # A non-string takes the default too, as the engine's own check does.
    assert layout().context_layout(123, ref_audio_rows=None).instructions == DEFAULT_SESSION_INSTRUCTIONS


@pytest.mark.parametrize("sample_count", [0, 1, 159, 160, 161, 800, 1600, 8000, 16000, 16560, REF_SAMPLES])
def test_audio_token_count_locks_to_the_engine(sample_count):
    policy = _engine_policy()
    assert MiniCPMODuplexLayout.audio_tokens_for_samples(sample_count) == (
        policy.MiniCPMO45DuplexPolicy.audio_token_count(sample_count)
    )


def test_forbidden_set_locks_to_the_engine_composition():
    policy = _engine_policy()

    class StubTokenizer(FakeTokenizer):
        unk_token_id = 0
        bad_token_ids = [12, 13]

    stub = StubTokenizer()
    engine_ids = policy.MiniCPMO45DuplexPolicy.token_ids_from_tokenizer(stub)
    engine_set = policy.MiniCPMO45DuplexPolicy.native_forbidden_token_ids(engine_ids, bad_token_ids=stub.bad_token_ids)
    assert (
        MiniCPMODuplexLayout.forbidden_token_ids(stub)
        == engine_set
        == [
            TOKEN_TABLE["<|tts_pad|>"],
            12,
            13,
            CHUNK_EOS_TOKEN_ID,
        ]
    )
    assert MiniCPMODuplexLayout.forbidden_token_ids(FakeTokenizer()) == [TOKEN_TABLE["<|tts_pad|>"], CHUNK_EOS_TOKEN_ID]
