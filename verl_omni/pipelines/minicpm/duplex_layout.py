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
"""MiniCPM-o 4.5's duplex engine layout: the model facts the replay consumes.

vLLM-Omni's native duplex stage opens every audio session with the system
prompt and the checkpoint's bundled reference clip (``assets/HT_ref_audio.wav``
between ``<|audio_start|>`` and ``<|audio_end|>``, one ``<unit>`` placeholder
per audio-embedding row), then feeds ``<unit>`` + ten bare ``<|audio|>``
placeholders + the unit's sampled action tokens per unit window.
:class:`MiniCPMODuplexLayout` states that layout for
:func:`verl_omni.utils.duplex.replay.build_replay` — framing token ids, the
context template with the engine-mirroring default instructions, the audio
geometry, the reference-clip rule and the sampler's forbidden set — and
re-derives a replay's mel features as the engine's per-session processor
does. Engine-contract tests lock the mirrored facts against the pinned
vLLM-Omni.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from verl_omni.utils.duplex.records import RecordSetError
from verl_omni.utils.duplex.replay import ContextLayout
from verl_omni.utils.duplex.replay_payload import DuplexRefAudio, DuplexReplay

__all__ = ["DEFAULT_SESSION_INSTRUCTIONS", "MiniCPMODuplexLayout", "resolve_duplex_layout"]

#: The system text the engine opens a session with when none is given.
DEFAULT_SESSION_INSTRUCTIONS = "Streaming Omni Conversation."

# 16 kHz stream, 160-sample mel hop, stride-2 CNN, stride-5 pooling.
_MEL_HOP_SAMPLES = 160
_AUDIO_POOL_STEP = 5

# Streaming-tower configuration the engine applies to its per-session processor copy;
# the engine's stage defaults. A run that overrides chunk_ms / first_chunk_ms /
# cnn_redundancy_ms on the stage must mirror them here or the mel derivation desyncs.
_STREAMING_CHUNK_MS = 1000
_STREAMING_FIRST_CHUNK_MS = 1035


def _resolve_token_id(tokenizer: Any, token: str) -> int:
    """One special token's id: a single-id ``convert_tokens_to_ids`` that is not the unk id, else a single-id encode.

    Raises:
        RecordSetError: When the token does not resolve to one id — replaying
            with an unresolved token would silently build a mismatched context.
    """
    value = tokenizer.convert_tokens_to_ids(token)
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    try:
        token_id = int(value) if value is not None else -1
    except (TypeError, ValueError):
        token_id = -1
    if token_id < 0 or token_id == unk_id:
        ids = tokenizer.encode(token, add_special_tokens=False)
        token_id = int(ids[0]) if len(ids) == 1 and int(ids[0]) != unk_id else -1
    if token_id < 0:
        raise RecordSetError(f"MiniCPM-o 4.5 tokenizer has no single id for duplex token {token!r}")
    return token_id


class MiniCPMODuplexLayout:
    """The :class:`~verl_omni.utils.duplex.replay.DuplexReplayLayout` of MiniCPM-o 4.5.

    Build one from the checkpoint's processor or tokenizer
    (:meth:`from_processor`). The framing token ids resolve once, at
    construction; the audio geometry is the class's. Every engine-mirrored
    fact here is locked by an engine-contract test against the pinned
    vLLM-Omni.
    """

    #: PCM samples in one engine unit (1 s).
    unit_samples = 16000
    #: The duplex stream's PCM sample rate.
    sample_rate_hz = 16000
    #: Audio embeddings per second of audio (ten per 1 s unit).
    audio_embeddings_per_second = 10.0

    # The framing token ids the protocol names, plus the decision specials.
    unit_token_id: int
    unit_end_token_id: int
    audio_placeholder_token_id: int
    listen_token_id: int
    speak_token_id: int
    turn_eos_token_id: int
    chunk_eos_token_id: int
    tts_pad_token_id: int

    def __init__(self, tokenizer: Any) -> None:
        """Resolve the framing token ids from ``tokenizer``.

        Args:
            tokenizer: The checkpoint's tokenizer (or the processor's).

        Raises:
            RecordSetError: When a framing token does not resolve to a single id.
        """
        self._tokenizer = tokenizer
        self.unit_token_id = _resolve_token_id(tokenizer, "<unit>")
        self.unit_end_token_id = _resolve_token_id(tokenizer, "</unit>")
        self.audio_placeholder_token_id = _resolve_token_id(tokenizer, "<|audio|>")
        self.listen_token_id = _resolve_token_id(tokenizer, "<|listen|>")
        self.speak_token_id = _resolve_token_id(tokenizer, "<|speak|>")
        self.turn_eos_token_id = _resolve_token_id(tokenizer, "<|turn_eos|>")
        self.chunk_eos_token_id = _resolve_token_id(tokenizer, "<|chunk_eos|>")
        self.tts_pad_token_id = _resolve_token_id(tokenizer, "<|tts_pad|>")

    @classmethod
    def from_processor(cls, processor_or_tokenizer: Any) -> MiniCPMODuplexLayout:
        """Build the layout from a checkpoint processor (or its tokenizer).

        Args:
            processor_or_tokenizer: The checkpoint's processor; a tokenizer passes through.

        Returns:
            The layout.
        """
        tokenizer = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
        return cls(tokenizer)

    def context_layout(self, instructions: str | None, *, ref_audio_rows: int | None) -> ContextLayout:
        """Encode the session context as the engine's ``_prepare_session_context`` does.

        The system text, then — when the session embeds reference audio —
        ``<|audio_start|>``, one ``<unit>`` id per audio-embedding row of the
        clip, ``<|audio_end|>``; the prefix and suffix are encoded whole. A
        falsy or non-string ``instructions`` takes the engine's default, as
        the engine does.

        Args:
            instructions: The session's system-prompt text.
            ref_audio_rows: Audio-embedding rows of the embedded reference
                clip, or ``None`` for a reference-less context.

        Returns:
            The context around the reference block, carrying the effective
            instruction text.

        Raises:
            RecordSetError: On a non-positive ``ref_audio_rows``.
        """
        if ref_audio_rows is not None and int(ref_audio_rows) <= 0:
            raise RecordSetError(
                f"the embedded reference audio must span at least one <unit> row, got {ref_audio_rows}"
            )
        system_prompt = instructions if isinstance(instructions, str) and instructions else DEFAULT_SESSION_INSTRUCTIONS
        prefix = f"<|im_start|>system\n{system_prompt}"
        suffix = "<|im_end|>"
        if ref_audio_rows is not None:
            prefix += "\n<|audio_start|>"
            suffix = "<|audio_end|>" + suffix
        return ContextLayout(
            prefix_ids=list(self._tokenizer.encode(prefix, add_special_tokens=False)),
            reference_ids=[self.unit_token_id] * int(ref_audio_rows) if ref_audio_rows is not None else [],
            suffix_ids=list(self._tokenizer.encode(suffix, add_special_tokens=False)),
            instructions=system_prompt,
        )

    def decision_token_ids(self) -> frozenset[int]:
        """Ids of the tokens that choose the duplex action: listen, speak, turn_eos and chunk_eos.

        Returns:
            The decision-token ids.
        """
        return frozenset({self.listen_token_id, self.speak_token_id, self.turn_eos_token_id, self.chunk_eos_token_id})

    def silence_token_ids(self) -> frozenset[int]:
        """The token whose decision keeps a unit silent: ``<|listen|>``.

        Returns:
            The silence-token id set.
        """
        return frozenset({self.listen_token_id})

    @staticmethod
    def audio_tokens_for_samples(sample_count: int) -> int:
        """Audio embeddings of a clip of ``sample_count`` PCM samples (the engine's ``audio_token_count``).

        A partial 160-sample mel frame counts, the stride-2 CNN rounds up, the stride-5 pooling
        rounds down; one exact unit (16000 samples) is ten embeddings.

        Args:
            sample_count: The clip's PCM sample count.

        Returns:
            The clip's audio-embedding count.
        """
        mel_frames = (max(0, int(sample_count)) + _MEL_HOP_SAMPLES - 1) // _MEL_HOP_SAMPLES
        cnn_frames = (mel_frames + 1) // 2
        return cnn_frames // _AUDIO_POOL_STEP

    @staticmethod
    def audio_tokens_for_mel_frames(mel_frames: int) -> int:
        """Audio embeddings the frozen tower pools a clip of ``mel_frames`` mel frames to.

        Mirrors the checkpoint's ``_get_feat_extract_output_lengths``: the
        placeholder span the actor's tower splices into.

        Args:
            mel_frames: The clip's mel-frame count.

        Returns:
            The pooled audio-embedding count.
        """
        cnn_frames = (max(0, int(mel_frames)) - 1) // 2 + 1
        return (cnn_frames - _AUDIO_POOL_STEP) // _AUDIO_POOL_STEP + 1

    @classmethod
    def forbidden_token_ids(cls, tokenizer: Any) -> list[int]:
        """The engine's native forbidden set: ``[tts_pad, *bad_token_ids, chunk_eos]``.

        The composition of ``MiniCPMO45DuplexPolicy.native_forbidden_token_ids``,
        resolved from the checkpoint tokenizer carrying ``bad_token_ids``; the
        boundary id is the last element by construction.

        Args:
            tokenizer: The checkpoint tokenizer carrying ``bad_token_ids``.

        Returns:
            The forbidden ids.

        Raises:
            RecordSetError: When ``<|tts_pad|>`` or ``<|chunk_eos|>`` does not
                resolve to a single id — masking an unresolved id would
                silently corrupt stage 2 of the measure.
        """
        tts_pad = _resolve_token_id(tokenizer, "<|tts_pad|>")
        chunk_eos = _resolve_token_id(tokenizer, "<|chunk_eos|>")
        bad_token_ids = [int(value) for value in getattr(tokenizer, "bad_token_ids", None) or ()]
        return [tts_pad, *bad_token_ids, chunk_eos]

    @staticmethod
    def resolve_default_ref_audio_path(model_path: str | None) -> Path | None:
        """Locate ``<model>/assets/HT_ref_audio.wav``, resolving hub ids on demand.

        Args:
            model_path: The checkpoint directory or hub repo id; ``None`` or empty
                returns ``None`` for a reference-less context.

        Returns:
            Path to the bundled reference WAV, or ``None`` when ``model_path`` is empty.

        Raises:
            RecordSetError: When the checkpoint bundles no ``assets/HT_ref_audio.wav``
                or a hub id cannot be resolved.
        """
        if not model_path:
            return None
        model_dir = Path(model_path)
        if not model_dir.is_dir():
            from huggingface_hub import snapshot_download

            try:
                model_dir = Path(snapshot_download(model_path, allow_patterns=["assets/*"]))
            except Exception as exc:
                raise RecordSetError(
                    f"resolving the bundled reference audio for {model_path!r} failed: {exc!r}"
                ) from exc
        path = model_dir.joinpath("assets", "HT_ref_audio.wav")
        if not path.is_file():
            raise RecordSetError(
                f"model {model_path!r} bundles no assets/HT_ref_audio.wav; the engine embeds it in every "
                "audio duplex session and refuses to open one without it — the replay cannot match the engine context"
            )
        return path

    def resolve_default_ref_audio(self, model_path: str | None) -> DuplexRefAudio | None:
        """The snapshot's bundled reference clip, resolved as the engine resolves it.

        ``<model>/assets/HT_ref_audio.wav`` read as float32, channels averaged
        to mono, resampled to the stream rate when the file's differs. The
        engine embeds this clip in every audio session and refuses to open
        one without it, so a checkpoint that bundles none fails here too.

        Args:
            model_path: The checkpoint directory; a hub repo id resolves its
                ``assets/`` at the hub's current revision.

        Returns:
            The clip; ``None`` only when ``model_path`` is empty.

        Raises:
            RecordSetError: When the checkpoint bundles no usable asset or a
                hub id cannot be resolved.
        """
        path = self.resolve_default_ref_audio_path(model_path)
        if path is None:
            return None
        import soundfile as sf

        waveform, file_rate = sf.read(str(path), dtype="float32", always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            # soundfile is samples-first; the engine's reader hands the loader
            # (channels, samples) and averages axis 0.
            waveform = waveform.T.mean(axis=0)
        pcm = np.ascontiguousarray(waveform.reshape(-1), dtype=np.float32)
        if pcm.size == 0:
            raise RecordSetError(f"bundled reference audio {path} is empty")
        if file_rate != self.sample_rate_hz:
            import torch
            import torchaudio

            audio = torch.from_numpy(pcm).to(dtype=torch.float32).unsqueeze(0)
            pcm = torchaudio.functional.resample(audio, int(file_rate), self.sample_rate_hz).squeeze(0).cpu().numpy()
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        return DuplexRefAudio(
            pcm=pcm,
            sample_rate=self.sample_rate_hz,
            num_audio_tokens=self.audio_tokens_for_samples(pcm.size),
            source=str(path),
        )

    def extract_unit_mels(self, processor: Any, replay: DuplexReplay) -> tuple[list[Any], list[int]]:
        """Re-derive the replay's mel clips: the reference block, then every unit.

        The reference clip rides the offline front end (``process_audio``) on
        the shared processor, as the engine stages it at session init; the
        units ride a per-episode processor copy configured as the engine's
        per-session copy, driven with its ingestion geometry (the first chunk
        left-padded to the first-chunk window, then one chunk per unit).

        Args:
            processor: The checkpoint's processor (streaming and offline audio APIs).
            replay: The built replay (its ``unit_pcm`` is the stream).

        Returns:
            ``(features, lens)``: one ``(n_mels, frames)`` float32 clip per
            ``audio_bounds`` span — the reference block first when the replay
            carries one — and its mel-frame count; every clip pools to its
            span's placeholder count.

        Raises:
            RecordSetError: On a missing audio API, a malformed clip, a clip
                that pools to a count other than its span's, a stream short of
                a unit, or a processor rate other than the stream's.
        """
        declared_rate = getattr(processor, "sampling_rate", None) or getattr(
            getattr(processor, "feature_extractor", None), "sampling_rate", None
        )
        if isinstance(declared_rate, int) and declared_rate != self.sample_rate_hz:
            raise RecordSetError(
                f"duplex replay streams at {self.sample_rate_hz} Hz but the processor expects {declared_rate} Hz"
            )
        features: list[Any] = []
        lens: list[int] = []
        if replay.ref_audio is not None:
            clip, frames = _ref_audio_clip(processor, replay.ref_audio, self, session_id=replay.session_id)
            features.append(clip)
            lens.append(frames)
        if replay.unit_pcm:
            unit_clips = self._stream_unit_mels(processor, replay)
            features.extend(unit_clips)
            lens.extend(int(clip.shape[-1]) for clip in unit_clips)
        for span, clip, frames in zip(replay.audio_bounds, features, lens, strict=True):
            if self.audio_tokens_for_mel_frames(frames) != span[1] - span[0]:
                raise RecordSetError(
                    f"duplex replay span {span} of {replay.session_id}: {frames} mel frames pool to "
                    f"{self.audio_tokens_for_mel_frames(frames)} audio feature rows but the span covers "
                    f"{span[1] - span[0]} placeholder tokens — the tower output cannot splice one-to-one"
                )
        return features, lens

    def _stream_unit_mels(self, processor: Any, replay: DuplexReplay) -> list[Any]:
        """Stream every unit clip of ``replay`` through the engine-configured processor copy."""
        streaming = _episode_streaming_processor(processor)
        process = getattr(streaming, "process_audio_streaming", None)
        if not callable(process):
            raise RecordSetError(
                "the MiniCPM-o 4.5 processor does not expose process_audio_streaming(); duplex replay "
                "cannot re-derive streaming mel features — check the checkpoint's remote code"
            )
        chunks = [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in replay.unit_pcm]
        buffer = np.concatenate([_pad_first_chunk(chunks[0], streaming, self.sample_rate_hz), *chunks[1:]])
        clips = []
        for unit_index in range(len(chunks)):
            chunk_size = _streaming_chunk_size(streaming, self.sample_rate_hz)
            if buffer.size < chunk_size:
                raise RecordSetError(
                    f"duplex replay unit {unit_index} of {replay.session_id}: audio not enough: need {chunk_size} "
                    f"samples, only {buffer.size}"
                )
            batch_feature = process(buffer[:chunk_size], reset=False, return_batch_feature=True)
            buffer = buffer[_consumed_audio_samples(streaming, unit_index, chunk_size, self.sample_rate_hz) :]
            clips.append(_mel_clip(batch_feature, f"unit {unit_index} of {replay.session_id}")[0])
        return clips


def resolve_duplex_layout(processor_or_tokenizer: Any) -> MiniCPMODuplexLayout:
    """The MiniCPM-o 4.5 duplex layout of a checkpoint's processor or tokenizer.

    Args:
        processor_or_tokenizer: The checkpoint's processor; a tokenizer passes through.

    Returns:
        The layout.
    """
    return MiniCPMODuplexLayout.from_processor(processor_or_tokenizer)


def _episode_streaming_processor(processor: Any) -> Any:
    """A per-episode streaming processor, configured as the engine's per-session copy.

    A shallow copy carrying deep copies of ``audio_processor`` and
    ``_streaming_mel_processor`` under one memo (the mel processor keeps
    pointing at its own extractor: the streaming mel front end mutates the
    extractor's log-mel floor on every chunk, which must not leak into the
    shared processor's offline ``process_audio``), then the engine's
    ``set_streaming_mode(mode="exact", ...)`` and ``reset_streaming()``; older
    remote code exposes ``configure_streaming`` instead.
    """
    episode = copy.copy(processor)
    memo: dict[int, Any] = {}
    shared_extractor = getattr(processor, "audio_processor", None)
    if shared_extractor is not None:
        episode.audio_processor = copy.deepcopy(shared_extractor, memo)
    shared_mel = getattr(processor, "_streaming_mel_processor", None)
    if shared_mel is not None:
        episode._streaming_mel_processor = copy.deepcopy(shared_mel, memo)
    set_streaming_mode = getattr(episode, "set_streaming_mode", None)
    if callable(set_streaming_mode):
        set_streaming_mode(
            mode="exact",
            chunk_ms=_STREAMING_CHUNK_MS,
            first_chunk_ms=_STREAMING_FIRST_CHUNK_MS,
            cnn_redundancy_ms=20,
            enable_sliding_window=True,
            slide_trigger_seconds=30.0,
            slide_stride_seconds=10.0,
        )
        reset_streaming = getattr(episode, "reset_streaming", None)
        if callable(reset_streaming):
            reset_streaming()
        return episode
    configure_streaming = getattr(episode, "configure_streaming", None)
    if callable(configure_streaming):
        configure_streaming(
            chunk_ms=_STREAMING_CHUNK_MS,
            enable_sliding_window=True,
            slide_trigger_seconds=30.0,
            slide_stride_seconds=10.0,
        )
    return episode


def _mel_sample_rate(streaming: Any, default: int) -> int:
    """The streaming mel processor's rate (the engine's ``_sample_rate``)."""
    mel = getattr(streaming, "_streaming_mel_processor", None)
    return int(getattr(mel, "sample_rate", default) or default)


def _pad_first_chunk(first_chunk: np.ndarray, streaming: Any, sample_rate: int) -> np.ndarray:
    """Left-pad the stream's first chunk to the first-chunk window.

    The engine's ``_pad_first_audio_chunk_if_needed``: the hop-aligned first
    chunk sits below 1035 ms; the zero pre-roll gives the exact mel processor
    the right-context frames it needs to emit at the 1 s cadence from the
    first unit on.
    """
    mel = getattr(streaming, "_streaming_mel_processor", None)
    if mel is None or first_chunk.size == 0:
        return first_chunk
    rate = _mel_sample_rate(streaming, sample_rate)
    first_chunk_samples = int(_STREAMING_FIRST_CHUNK_MS * rate / 1000)
    if first_chunk.size >= first_chunk_samples:
        return first_chunk
    return np.concatenate([np.zeros(first_chunk_samples - first_chunk.size, dtype=np.float32), first_chunk])


def _streaming_chunk_size(streaming: Any, sample_rate: int) -> int:
    """Samples of the next processor chunk (the engine's ``_streaming_chunk_size``)."""
    get_chunk = getattr(streaming, "get_streaming_chunk_size", None)
    return int(get_chunk()) if callable(get_chunk) else _STREAMING_CHUNK_MS * sample_rate // 1000


def _consumed_audio_samples(streaming: Any, chunk_idx: int, chunk_size: int, sample_rate: int) -> int:
    """Samples the encoder chunk ``chunk_idx`` consumes off the stream (the engine's ``_consumed_audio_samples``)."""
    rate = _mel_sample_rate(streaming, sample_rate)
    if chunk_idx != 0:
        return int(_STREAMING_CHUNK_MS * rate / 1000)
    get_config = getattr(getattr(streaming, "_streaming_mel_processor", None), "get_config", None)
    if callable(get_config):
        config = get_config()
        if isinstance(config, Mapping):
            consumed_ms = int(config.get("effective_first_chunk_ms", _STREAMING_FIRST_CHUNK_MS))
            return int(consumed_ms * rate / 1000)
    return chunk_size


def _declared_frames(lens: Any, what: str) -> int | None:
    """The clip's mel-frame count from a batch feature's ``audio_feature_lens``."""
    if lens is None:
        return None
    if hasattr(lens, "reshape") and not isinstance(lens, list | tuple):
        lens = lens.reshape(-1).tolist()
    if isinstance(lens, list | tuple):
        if not lens:
            return None
        if len(lens) != 1:
            raise RecordSetError(f"duplex replay {what} declares {len(lens)} audio clips; expected one")
        return _declared_frames(lens[0], what)
    if isinstance(lens, bool) or not isinstance(lens, int | float):
        raise RecordSetError(f"duplex replay {what} declares a non-numeric audio feature length {lens!r}")
    return int(lens)


def _mel_clip(batch_feature: Any, what: str) -> tuple[np.ndarray, int]:
    """The one ``(n_mels, frames)`` float32 clip of a processor batch feature and its frame count."""
    if isinstance(batch_feature, Mapping):
        features, lens = batch_feature.get("audio_features"), batch_feature.get("audio_feature_lens")
    else:
        features, lens = (
            getattr(batch_feature, "audio_features", None),
            getattr(batch_feature, "audio_feature_lens", None),
        )
    if features is None:
        raise RecordSetError(f"duplex replay {what} produced no audio features")
    if isinstance(features, list | tuple):
        if len(features) != 1:
            raise RecordSetError(f"duplex replay {what} produced {len(features)} audio clips; expected one")
        features = features[0]
    if hasattr(features, "detach"):  # the processor hands torch tensors
        features = features.detach().float().cpu().numpy()
    clip = np.asarray(features)
    if clip.ndim == 3 and clip.shape[0] == 1:
        clip = clip[0]
    if clip.ndim != 2:
        raise RecordSetError(
            f"duplex replay {what} produced audio features of shape {clip.shape}; "
            "expected [1, n_mels, frames] or [n_mels, frames]"
        )
    frames = _declared_frames(lens, what)
    if frames is None:
        frames = int(clip.shape[-1])
    if frames <= 0:
        raise RecordSetError(f"duplex replay {what} produced empty features")
    if frames > clip.shape[-1]:
        raise RecordSetError(f"duplex replay {what} declares {frames} mel frames but carries {clip.shape[-1]}")
    return np.ascontiguousarray(clip[:, :frames], dtype=np.float32), frames


def _ref_audio_clip(
    processor: Any, ref_audio: DuplexRefAudio, layout: MiniCPMODuplexLayout, *, session_id: str
) -> tuple[np.ndarray, int]:
    """Encode the reference clip through the offline front end (the engine's ``_stage_ref_audio_embeddings``).

    Runs on the shared processor, as the engine stages the reference at session init.

    Raises:
        RecordSetError: When the clip carries no PCM, the processor exposes no
            ``process_audio``, or the clip's pooled rows differ from the
            context's placeholders.
    """
    what = f"reference clip of {session_id}"
    if ref_audio.pcm is None:
        raise RecordSetError(f"duplex replay {what} carries no PCM; extract its mel features before dropping PCM")
    process_audio = getattr(processor, "process_audio", None)
    if not callable(process_audio):
        raise RecordSetError(
            "the MiniCPM-o 4.5 processor does not expose process_audio(); the embedded reference audio cannot be "
            "encoded through the offline front end — check the checkpoint's remote code"
        )
    clip, frames = _mel_clip(process_audio([ref_audio.pcm]), what)
    rows = layout.audio_tokens_for_mel_frames(frames)
    if rows != ref_audio.num_audio_tokens:
        raise RecordSetError(
            f"duplex replay {what}: the offline front end yields {frames} mel frames ({rows} tower rows) but the "
            f"context carries {ref_audio.num_audio_tokens} <unit> placeholders — "
            "the tower output cannot splice one-to-one"
        )
    return clip, frames
