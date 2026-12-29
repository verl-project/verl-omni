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
"""Shared fakes for the MiniCPM-o duplex CPU tests: a tokenizer, a streaming processor and a trajectory.

The tokenizer speaks the duplex framing vocabulary through a deterministic id table; the processor
mirrors the checkpoint processor's audio API shapes (``process_audio_streaming(...,
return_batch_feature=True)`` returning ``[1, 80, frames]`` features, ``process_audio([clip])`` for
the offline front end) with the exact streaming mel processor's chunk geometry. The trajectory is
two listen units then two spoken units — four client chunks of one second each.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from tests.utils.duplex._duplex_fixtures import CHUNK_EOS_TOKEN_ID, LISTEN_TOKEN_ID, TURN_EOS_TOKEN_ID
from verl_omni.pipelines.minicpm.duplex_layout import MiniCPMODuplexLayout
from verl_omni.utils.duplex.trajectory import AXIS_TURN, DuplexEpisodeEvent, DuplexTrajectory

#: A deterministic id table: every framing token is one id, none equal to unk.
TOKEN_TABLE = {
    "<unit>": 9001,
    "</unit>": 9002,
    "<|listen|>": LISTEN_TOKEN_ID,
    "<|speak|>": 151667,
    "<|turn_eos|>": TURN_EOS_TOKEN_ID,
    "<|chunk_eos|>": CHUNK_EOS_TOKEN_ID,
    "<|audio|>": 9004,
    "<|tts_pad|>": 9005,
    "<|tts_bos|>": 9006,
    "<|tts_eos|>": 9007,
    "<|chunk_tts_eos|>": 9008,
    "<|im_start|>": 9101,
    "system": 9102,
    "\n": 9103,
    "Streaming": 9104,
    "Omni": 9105,
    "Conversation.": 9106,
    "<|im_end|>": 9107,
    "<|audio_start|>": 9108,
    "<|audio_end|>": 9109,
    "You": 9201,
    "are": 9202,
    "terse.": 9203,
}

#: The bundled ``assets/HT_ref_audio.wav`` of MiniCPM-o 4.5: 6.016 s at 16 kHz.
REF_SAMPLES = 96256
MEL_HOP = 160


class FakeTokenizer:
    unk_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return TOKEN_TABLE.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split special markers off first (they glue to words in the rendered
        # context, e.g. "<|im_start|>system"), then split words on spaces.
        ids: list[int] = []
        for part in re.split(r"(<\|[^|]+\|>|</unit>|<unit>)", text):
            if not part:
                continue
            if part in TOKEN_TABLE:
                ids.append(TOKEN_TABLE[part])
                continue
            for word in part.replace("\n", " \n ").split(" "):
                # An unknown word encodes to nothing here (a real tokenizer pieces it out).
                if word and word in TOKEN_TABLE:
                    ids.append(TOKEN_TABLE[word])
        return ids


class StubDuplexTokenizer:
    """A checkpoint tokenizer stub: the duplex specials resolve to their table ids, everything else to unk.

    ``special_ids`` overrides one special token's id (e.g. to ``unk_token_id`` to fail a resolver);
    ``bad_token_ids`` is only set when given, so resolvers see the attribute exactly when provided.
    """

    unk_token_id = 0

    def __init__(self, bad_token_ids: list[int] | None = None, **special_ids: int) -> None:
        self.ids = {"<|tts_pad|>": TOKEN_TABLE["<|tts_pad|>"], "<|chunk_eos|>": CHUNK_EOS_TOKEN_ID} | special_ids
        if bad_token_ids is not None:
            self.bad_token_ids = bad_token_ids

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.ids.get(token, self.unk_token_id)

    def encode(self, token: str, add_special_tokens: bool = False) -> list[int]:
        return []


class FakeMelProcessor:
    """The exact streaming mel processor's chunk geometry (``StreamingMelProcessorExact``)."""

    sample_rate = 16000

    def __init__(self) -> None:
        self.chunk_samples = 1000 * 16000 // 1000
        self.first_chunk_samples = max(MEL_HOP, (int(1035 * 16000 / 1000) // MEL_HOP) * MEL_HOP)
        self.is_first = True
        self.resets = 0

    def get_chunk_size(self) -> int:
        return self.first_chunk_samples if self.is_first else self.chunk_samples

    def get_config(self) -> dict[str, float]:
        return {"effective_first_chunk_ms": self.first_chunk_samples / self.sample_rate * 1000.0}

    def reset(self) -> None:
        self.resets += 1


class FakeStreamingProcessor:
    """Mirrors the checkpoint processor's audio API shapes and records every call.

    ``process_audio_streaming(..., return_batch_feature=True)`` returns ``audio_features``
    ``[1, 80, frames]`` and ``audio_feature_lens`` ``[tensor([frames])]`` in mel frames;
    ``process_audio([clip])`` returns the offline ``[1, 80, frames]`` form; ``set_streaming_mode``
    rebuilds the streaming mel processor on the processor's own extractor, as the remote code does.
    """

    sampling_rate = 16000

    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.audio_processor = object()
        self._streaming_mel_processor = FakeMelProcessor()
        self.streaming_calls: list[tuple[int, bool, bool]] = []
        self.processed_chunks: list[np.ndarray] = []
        self.set_streaming_mode_calls: list[dict[str, Any]] = []
        self.reset_streaming_calls: list[int] = []
        self.process_audio_calls: list[np.ndarray] = []

    def set_streaming_mode(self, **kwargs: Any) -> None:
        self.set_streaming_mode_calls.append(dict(kwargs))
        self._streaming_mel_processor = FakeMelProcessor()

    def reset_streaming(self) -> None:
        self.reset_streaming_calls.append(len(self.streaming_calls))
        self._streaming_mel_processor.reset()

    def get_streaming_chunk_size(self) -> int:
        return self._streaming_mel_processor.get_chunk_size()

    def process_audio_streaming(self, audio_chunk, reset: bool = False, return_batch_feature: bool = False):
        self.streaming_calls.append((len(audio_chunk), reset, return_batch_feature))
        self.processed_chunks.append(np.array(audio_chunk, dtype=np.float32, copy=True))
        frames = len(audio_chunk) // MEL_HOP + 1
        self._streaming_mel_processor.is_first = False
        return {
            "audio_features": np.ones((1, 80, frames), dtype=np.float32) * len(audio_chunk),
            "audio_feature_lens": [np.array([frames])],
        }

    def process_audio(self, audios):
        (clip,) = audios
        self.process_audio_calls.append(np.asarray(clip))
        frames = len(clip) // MEL_HOP + 1
        return {
            "audio_features": np.full((1, 80, frames), -1.0, dtype=np.float32),
            "audio_feature_lens": [np.array([frames])],
        }


def layout() -> MiniCPMODuplexLayout:
    """The MiniCPM-o layout over the fake tokenizer."""
    return MiniCPMODuplexLayout(FakeTokenizer())


def trajectory(engine_silence_units: int = 0) -> DuplexTrajectory:
    """A turn episode: two listen units, two spoken units, one second of client audio per unit."""
    from tests.utils.duplex._duplex_fixtures import listening_then_speaking_wires

    rng = np.random.default_rng(1)
    return DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.0),
        record_set_wires=listening_then_speaking_wires(engine_silence_units=engine_silence_units),
        client_audio_chunks=[rng.standard_normal(16000).astype(np.float32) for _ in range(4)],
    )
