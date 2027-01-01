#!/usr/bin/env python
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
"""Build synthetic duplex episode parquets for the MiniCPM-o 4.5 duplex GRPO smoke.

Every row is a :class:`~verl_omni.utils.duplex.mining.DuplexEpisodeSpec` built
through the classes ``tools/duplex/build_episodes.py`` mines with, so the
parquet is schema-true: axis, window, event anchors, the interruption clip
span and injection delay, and the framing stamped with the adapter's
declarations. Only the audio is synthetic — 16 kHz mono 440 Hz tone bursts
standing in for the user's utterances — so the timing-only rewards score the
policy's decisions on a known timeline. The random-weights policy mostly
speaks; reward accuracy is not a gate.

Usage:
    python tests/special_e2e/create_dummy_minicpmo_duplex_episodes.py \
        --output-dir ~/data/minicpmo_duplex_smoke
"""

from __future__ import annotations

import argparse
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from verl_omni.utils.duplex.mining import DuplexEpisodeSpec
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    AXIS_TURN,
    DuplexEpisodeEvent,
)

_SAMPLE_RATE_HZ = 16000
_UNIT_SAMPLES = 16000
_TAIL_SILENCE_S = 2.0
_TONE_HZ = 440.0
_FADE_S = 0.02
_DATA_SOURCE = "minicpmo-duplex-smoke"
#: Train rows per axis; the val split carries one per axis.
_TRAIN_ROWS_PER_AXIS = 4


@dataclass(frozen=True)
class _AxisLayout:
    """One axis's synthetic timeline: tone bursts into the track, the window's end, the spec's fields."""

    bursts: tuple[tuple[float, float], ...]
    #: The episode window's end in seconds (it starts at 0, so event anchors are episode-relative).
    end_s: float
    event: DuplexEpisodeEvent
    #: The interruption axis's clip span, injection delay and lead-in end; empty elsewhere.
    spec_fields: dict[str, Any]


#: The three axes' layouts. Times are seconds into the track; the window starts
#: at 0, so the event anchors are episode-relative too — the shape a window
#: mined at the track start has.
_AXIS_LAYOUTS: dict[str, _AxisLayout] = {
    AXIS_TURN: _AxisLayout(
        bursts=((0.5, 3.0),),
        end_s=7.0,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=3.0),
        spec_fields={},
    ),
    AXIS_PAUSE: _AxisLayout(
        # A 0.8 s intra-utterance silence the policy must sit through.
        bursts=((0.5, 1.5), (2.3, 3.5)),
        end_s=6.0,
        event=DuplexEpisodeEvent(axis=AXIS_PAUSE, pause_window_s=(1.5, 2.3)),
        spec_fields={},
    ),
    AXIS_INTERRUPTION: _AxisLayout(
        # A completed lead-in utterance, then the interrupting clip 3 s later.
        bursts=((0.5, 3.0), (6.0, 8.0)),
        end_s=11.0,
        event=DuplexEpisodeEvent(axis=AXIS_INTERRUPTION, interrupt_speech_onset_s=6.0, interrupt_speech_end_s=8.0),
        spec_fields={"interrupt_speech_s": (6.0, 8.0), "inject_delay_s": 0.6, "lead_in_end_s": 3.0},
    ),
}
_AXIS_ORDER = (AXIS_TURN, AXIS_PAUSE, AXIS_INTERRUPTION)


def _tone_bursts(duration_s: float, bursts: tuple[tuple[float, float], ...]) -> list[float]:
    """``duration_s`` of audio whose ``bursts`` are tones with linear fades, silence elsewhere."""
    samples = [0.0] * int(round(duration_s * _SAMPLE_RATE_HZ))
    fade_samples = int(round(_FADE_S * _SAMPLE_RATE_HZ))
    for start_s, end_s in bursts:
        start, end = int(round(start_s * _SAMPLE_RATE_HZ)), int(round(end_s * _SAMPLE_RATE_HZ))
        for index in range(start, min(end, len(samples))):
            envelope = min(1.0, (index - start) / fade_samples, (end - index) / fade_samples)
            samples[index] = envelope * math.sin(2 * math.pi * _TONE_HZ * (index - start) / _SAMPLE_RATE_HZ)
    return samples


def _write_wav(path: Path, samples: list[float]) -> None:
    """Write mono 16-bit PCM at the stream rate."""
    pcm = struct.pack(f"<{len(samples)}h", *(int(max(-1.0, min(1.0, value)) * 32767) for value in samples))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(_SAMPLE_RATE_HZ)
        handle.writeframes(pcm)


def _spec(index: int, layout: _AxisLayout, wav: Path, dialogue_id: str) -> DuplexEpisodeSpec:
    """Episode ``index`` of ``layout``'s axis, stamped with the MiniCPM-o 4.5 framing."""
    return DuplexEpisodeSpec(
        episode_id=f"smoke-{index:04d}",
        axis=layout.event.axis,
        user_audio_ref=str(wav),
        start_s=0.0,
        end_s=layout.end_s,
        event=layout.event,
        sample_rate_hz=_SAMPLE_RATE_HZ,
        unit_samples=_UNIT_SAMPLES,
        tail_silence_s=_TAIL_SILENCE_S,
        provenance={"dialogue_id": dialogue_id},
        **layout.spec_fields,
    )


def _row(spec: DuplexEpisodeSpec, layout: _AxisLayout, *, seed: int) -> dict[str, Any]:
    """The parquet row of one spec: the window's word timestamps, the seed, the source, ``commit``."""
    window_words = [
        {"text": f"tone-{number}", "start_s": start_s, "end_s": end_s}
        for number, (start_s, end_s) in enumerate(layout.bursts)
        if end_s > spec.start_s and start_s < spec.end_s
    ]
    return {
        "episode": spec.to_dict(),
        "user_words": window_words,
        "duplex_seed": seed,
        "data_source": _DATA_SOURCE,
        "dialogue_id": spec.provenance["dialogue_id"],
        "commit": True,
    }


def build(output_dir: Path) -> None:
    """Write one track per episode and the train / val parquets over their specs.

    Train cycles the axes (4 rows per axis); val carries one row per axis.
    Each episode's track is its axis's tone layout, so the row's speech hints
    match its own audio.

    Args:
        output_dir: Destination for ``train.parquet``, ``val.parquet`` and the wavs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for index in range(3 * _TRAIN_ROWS_PER_AXIS + len(_AXIS_ORDER)):
        split = "train" if index < 3 * _TRAIN_ROWS_PER_AXIS else "val"
        dialogue_id = f"{split}-{index:04d}"
        wav = output_dir / f"{split}_{index:04d}.wav"
        layout = _AXIS_LAYOUTS[_AXIS_ORDER[index % len(_AXIS_ORDER)]]
        _write_wav(wav, _tone_bursts(layout.end_s, layout.bursts))
        rows[split].append(_row(_spec(index, layout, wav, dialogue_id), layout, seed=1000 + index))
    for split, split_rows in rows.items():
        pd.DataFrame(split_rows).to_parquet(output_dir / f"{split}.parquet", index=False, use_dictionary=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    build(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
