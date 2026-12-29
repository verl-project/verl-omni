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
"""The duplex episode dataset: parquet episode specs → fed PCM chunks.

Rows are mined episode specs (see :mod:`verl_omni.utils.duplex.mining`)
stamped with their framing — ``sample_rate_hz``, ``unit_samples`` and
``tail_silence_s`` — by ``tools/duplex/build_episodes.py``, plus the user
track's word timestamps inside the window and the corpus ``data_source``.
The spec is the source of truth for framing: ``__getitem__`` loads the user
track at the spec's rate, cuts the episode window into the spec's units, and
emits the chunks with speech hints and the framing fields — everything the
duplex agent loop needs to drive one real duplex session. The user track's
content never reacts to the policy (replay, not closed loop).

Selected from the run config::

    data.custom_cls.path=verl_omni/utils/duplex/episode_dataset.py
    data.custom_cls.name=DuplexEpisodeDataset
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from verl_omni.utils.duplex.mining import DuplexEpisodeSpec

logger = logging.getLogger(__name__)

__all__ = ["DuplexEpisodeDataset", "build_episode_chunks", "interruption_feed_spans"]


def _load_user_track(reference: str, sample_rate: int) -> np.ndarray:
    """Load the user track as float32 mono at ``sample_rate``."""
    wav, source_rate = sf.read(reference, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if source_rate != sample_rate:
        import torchaudio.functional as audio_f

        wav = audio_f.resample(torch.from_numpy(wav), orig_freq=source_rate, new_freq=sample_rate).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def build_episode_chunks(
    waveform: np.ndarray,
    *,
    start_s: float,
    end_s: float,
    unit_samples: int,
    sample_rate: int,
    words: list[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cut one episode window into unit chunks with speech hints.

    Args:
        waveform: The full user track (mono float32 at ``sample_rate``).
        start_s: Episode window start, seconds into the track.
        end_s: Episode window end, seconds into the track.
        unit_samples: PCM samples of one engine unit, as the episode's spec
            declares it.
        sample_rate: The stream's sample rate, as the episode's spec declares it.
        words: Word timestamps (``start_s`` / ``end_s``, track-absolute) for
            the speech hints; a chunk that overlaps any word carries
            ``is_speech=True``.

    Returns:
        ``[{"pcm": float32[unit_samples], "is_speech": bool, "start_s": float}, ...]``
        in feed order. ``is_speech`` uses the unpadded slice, so silence added
        to fill the last unit does not inherit a word from the gap after it.

    Raises:
        ValueError: On a window that starts before the track, is empty, or
            lies entirely past the audio.
    """
    start_sample = int(round(start_s * sample_rate))
    end_sample = int(round(end_s * sample_rate))
    if start_sample < 0:
        raise ValueError(
            f"duplex episode window starts at {start_s}s, before the track; a negative index would read the file's tail"
        )
    if end_sample <= start_sample:
        raise ValueError(f"duplex episode window [{start_s}, {end_s}) is empty")
    if start_sample >= waveform.shape[-1]:
        raise ValueError(
            f"duplex episode window starts at sample {start_sample} but the user track has "
            f"{waveform.shape[-1]}; the mined window lies past the audio"
        )
    # A corpus's last utterance can end at the file end, so the mined tail
    # may outrun the track — clip to what exists (the final chunk pads).
    end_sample = min(end_sample, waveform.shape[-1])
    segment = np.asarray(waveform[start_sample:end_sample], dtype=np.float32)
    words = list(words or [])
    chunks: list[dict[str, Any]] = []
    for offset in range(0, max(segment.size, 1), unit_samples):
        chunk = segment[offset : offset + unit_samples]
        real_samples = int(chunk.size)
        if chunk.size < unit_samples:
            chunk = np.pad(chunk, (0, unit_samples - chunk.size))
        chunk_start_s = start_s + offset / sample_rate
        chunk_end_s = chunk_start_s + real_samples / sample_rate
        is_speech = any(
            float(word.get("start_s", 0.0)) < chunk_end_s and float(word.get("end_s", 0.0)) > chunk_start_s
            for word in words
        )
        chunks.append({"pcm": chunk, "is_speech": is_speech, "start_s": chunk_start_s})
    return chunks


def interruption_feed_spans(spec: DuplexEpisodeSpec) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """``(lead-in, clip+tail)`` corpus spans, or ``None`` when the row has no lead-in.

    The gap between the completed utterance and the clip is not fed. A chunk
    that would straddle the clip start belongs to the clip.
    """
    lead_end = spec.lead_in_end_s
    speech = spec.interrupt_speech_s
    if lead_end is None or speech is None:
        return None
    clip_start = float(speech[0])
    lead_end = min(float(lead_end), clip_start)
    if lead_end <= float(spec.start_s):
        return None
    return (float(spec.start_s), lead_end), (clip_start, float(spec.end_s))


def _framed_spec(payload: Mapping[str, Any], *, index: int) -> DuplexEpisodeSpec:
    """The row's spec, refusing one the episode build left unstamped."""
    spec = DuplexEpisodeSpec.from_dict(payload)
    missing = [name for name in ("sample_rate_hz", "unit_samples", "tail_silence_s") if getattr(spec, name) is None]
    if missing:
        raise ValueError(
            f"duplex episode row {index} ({spec.episode_id}) carries no {', '.join(missing)}; "
            "rebuild the parquet with tools/duplex/build_episodes.py so every spec carries its framing"
        )
    tail_silence_ok = math.isfinite(spec.tail_silence_s) and spec.tail_silence_s >= 0
    if spec.sample_rate_hz <= 0 or spec.unit_samples <= 0 or not tail_silence_ok:
        raise ValueError(
            f"duplex episode row {index} ({spec.episode_id}) declares framing sample_rate_hz={spec.sample_rate_hz}, "
            f"unit_samples={spec.unit_samples}, tail_silence_s={spec.tail_silence_s}; the rate and unit must be "
            "positive and the tail silence finite and non-negative"
        )
    return spec


def _optional_float(row: Mapping[str, Any], key: str) -> float | None:
    """The row's optional float column; an absent or null (parquet NaN) column reads as ``None``."""
    value = row.get(key)
    return None if value is None or pd.isna(value) else float(value)


class DuplexEpisodeDataset(Dataset):
    """Loads mined duplex episodes and emits fed-chunk columns per sample."""

    #: Per-worker track cache bound: a corpus-scale run must not pin every track.
    _WAVEFORM_CACHE_LIMIT = 8

    def __init__(
        self,
        data_files: list[str],
        tokenizer=None,
        processor=None,
        config: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        """Read the episode parquet and validate every row's framing; media loads lazily.

        Args:
            data_files: Parquet files of mined, framing-stamped episode rows.
            tokenizer: Unused (duplex episodes carry no text prompt).
            processor: Unused (the replay drives the processor at rollout).
            config: The data config (unused; the episode spec owns the framing).
            kwargs: Forwarded compatibility (ignored).

        Raises:
            ValueError: When the parquet lacks a required column, a row's spec
                carries no framing, or a row has no corpus ``data_source``.
        """
        self.dataframe = pd.read_parquet(data_files)
        required = {"episode", "user_words", "data_source"}
        missing = required - set(self.dataframe.columns)
        if missing:
            raise ValueError(
                f"duplex episode parquet is missing columns {sorted(missing)}; "
                "rows come from tools/duplex/build_episodes.py over verl_omni.utils.duplex.mining"
            )
        if self.dataframe["data_source"].isna().any():
            raise ValueError("duplex episode parquet has rows without a corpus data_source")
        self.specs = [_framed_spec(payload, index=index) for index, payload in enumerate(self.dataframe["episode"])]
        # Keyed by the track and the requested rate: the same file at two
        # rates is two waveforms, and a stale one would be sliced at the
        # wrong rate's sample indices.
        self._waveform_cache: dict[tuple[str, int], np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.dataframe)

    def _waveform(self, spec: DuplexEpisodeSpec) -> np.ndarray:
        key = (spec.user_audio_ref, spec.sample_rate_hz)
        if key not in self._waveform_cache:
            if len(self._waveform_cache) >= self._WAVEFORM_CACHE_LIMIT:
                self._waveform_cache.pop(next(iter(self._waveform_cache)))
            self._waveform_cache[key] = _load_user_track(*key)
        return self._waveform_cache[key]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataframe.iloc[index].to_dict()
        spec = self.specs[index]
        # Parquet hands back numpy containers; truth-testing an ndarray is
        # ambiguous, so normalize explicitly.
        words = row.get("user_words")
        words = [] if words is None else list(words)
        dialogue_id = row.get("dialogue_id")
        instructions = row.get("instructions")
        waveform = self._waveform(spec)
        framing = {"unit_samples": spec.unit_samples, "sample_rate": spec.sample_rate_hz}
        window_words = [
            {"start_s": float(word["start_s"]), "end_s": float(word["end_s"])}
            for word in words
            if float(word["end_s"]) > spec.start_s and float(word["start_s"]) < spec.end_s
        ]
        spans = interruption_feed_spans(spec)
        if spans is None:
            chunks = build_episode_chunks(
                waveform, start_s=spec.start_s, end_s=spec.end_s, words=window_words, **framing
            )
            clip_chunks = None
        else:
            (lead_start, lead_end), (clip_start, clip_end) = spans
            chunks = build_episode_chunks(waveform, start_s=lead_start, end_s=lead_end, words=window_words, **framing)
            clip_chunks = build_episode_chunks(
                waveform, start_s=clip_start, end_s=clip_end, words=window_words, **framing
            )
        episode: dict[str, Any] = {
            "episode_id": spec.episode_id,
            "axis": spec.axis,
            "event": {
                "axis": spec.event.axis,
                "pause_window_s": list(spec.event.pause_window_s) if spec.event.pause_window_s else None,
                "user_turn_end_s": spec.event.user_turn_end_s,
                "interrupt_speech_onset_s": spec.event.interrupt_speech_onset_s,
                "interrupt_speech_end_s": spec.event.interrupt_speech_end_s,
            },
            "chunks": [{"pcm": chunk["pcm"], "is_speech": chunk["is_speech"]} for chunk in chunks],
            "sample_rate_hz": spec.sample_rate_hz,
            "unit_samples": spec.unit_samples,
            "tail_silence_s": spec.tail_silence_s,
            "instructions": None if instructions is None or pd.isna(instructions) else str(instructions),
            "inject_delay_s": spec.inject_delay_s,
            # The build tool stamps commit on every episode row; the agent loop
            # forwards it so the driver commits on the last speech chunk.
            "commit": bool(row.get("commit")),
        }
        for key in ("tail_horizon_s", "speak_wait_horizon_s"):
            value = _optional_float(row, key)
            if value is not None:
                episode[key] = value
        if clip_chunks is not None:
            episode["inject_clip_chunks"] = [
                {"pcm": chunk["pcm"], "is_speech": chunk["is_speech"]} for chunk in clip_chunks
            ]
        return {
            "duplex_episode": episode,
            "duplex_seed": int(row.get("duplex_seed", 0) or 0),
            # verl v1 mints per-sample uids off raw_prompt; the episode id keeps
            # them stable across the parquet round-trip.
            "raw_prompt": str(spec.episode_id),
            # Reward managers read the per-sample ground truth before calling
            # the scorer; the duplex rule rewards ignore it, so it stays empty.
            "reward_model": {"ground_truth": ""},
            # The corpus tag plus the axis: validation metrics split per axis.
            "data_source": f"{row['data_source']}-duplex-{spec.axis}",
            # The mined dialogue (``dialogue_id`` on the parquet); rows built
            # before the column existed carry none.
            "dialogue_id": None if dialogue_id is None or pd.isna(dialogue_id) else str(dialogue_id),
            "index": int(index),
            # TODO(data): drop once DataProto retires the non-empty-batch requirement.
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
        }
