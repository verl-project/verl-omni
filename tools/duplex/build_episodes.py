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
"""Build the duplex episode parquet from a transcripts manifest.

One JSON line per dialogue::

    {"dialogue_id": "dt-0001",
     "data_source": "my-corpus",
     "user_audio": "/data/my-corpus/user/dt-0001.wav",
     "user_words": [{"text": "hello", "start_s": 0.52, "end_s": 0.91}, ...],
     "model_words": [{"text": "hi", "start_s": 1.20, "end_s": 1.45}, ...]}

Times are seconds into each track (the two-track corpus records the
speakers on separate channels; ``user_audio`` must already be the user
channel as a mono file — split the stereo mix first). ``data_source`` is the
corpus tag the dataset prefixes its per-axis source tags with.

Every episode the parquet carries is stamped with the session's audio framing
(``--sample-rate-hz``, ``--unit-samples``, ``--tail-silence-s``): the stream
rate and the PCM samples of one engine unit must equal what the model's
rollout adapter declares, and the tail silence is what the driver feeds after
the user's audio before the episode closes. Output rows are what
``DuplexEpisodeDataset`` reads: the mined episode spec, the user words
inside each window (track-absolute — the dataset relativizes), the source
``dialogue_id``, the sample's base seed, and ``commit=true``. This checkpoint
does not open a response on its own; the dataset reads that column and the
driver commits only when it is true. Run on CPU, before any training.

The val split is by dialogue, on ``crc32(dialogue_id)`` (stable across
processes). ``--per-axis-cap auto`` then balances the axes inside each split
to that split's smallest axis, so neither parquet is dominated by one axis.

Usage::

    python tools/duplex/build_episodes.py --manifest manifest.jsonl \\
        --output episodes.parquet --sample-rate-hz 16000 --unit-samples 16000 \\
        [--tail-silence-s 2.0] [--val-fraction 0.05] [--seed 2026] \\
        [--per-axis-cap auto|N] [--min-pause-s 0.6 --max-pause-s 1.8 --min-interrupt-s 1.5]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from verl_omni.utils.duplex.mining import WordTimestamp, mine_episodes


def _per_axis_cap(value: str) -> int | None:
    """``auto`` → ``None`` (balance per split after the val split); an int cap; 0 = no cap."""
    if value == "auto":
        return None
    try:
        cap = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"per-axis cap must be 'auto' or an integer, got {value!r}") from error
    if cap < 0:
        raise argparse.ArgumentTypeError(f"per-axis cap must be >= 0, got {cap}")
    return cap


def _positive_int(value: str) -> int:
    """A positive integer (the framing's rate and unit length)."""
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {parsed}")
    return parsed


def _non_negative_float(value: str) -> float:
    """A non-negative float (the tail silence)."""
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(f"must be a finite, non-negative number, got {value!r}")
    return parsed


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="JSONL manifest (one dialogue per line)")
    parser.add_argument("--output", required=True, help="output parquet path")
    parser.add_argument(
        "--sample-rate-hz",
        type=_positive_int,
        required=True,
        help="the duplex stream's PCM sample rate; must equal the rollout adapter's declared rate",
    )
    parser.add_argument(
        "--unit-samples",
        type=_positive_int,
        required=True,
        help="PCM samples of one engine unit; must equal the rollout adapter's declared unit length",
    )
    parser.add_argument(
        "--tail-silence-s",
        type=_non_negative_float,
        default=2.0,
        help="seconds of silence fed after the user's audio before the episode closes (default: 2.0)",
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.05, help="held-out dialogues, by crc32 of the dialogue id"
    )
    parser.add_argument("--seed", type=int, default=2026, help="base seed column stamped per sample")
    parser.add_argument("--max-episodes", type=int, default=0, help="cap total episodes (0 = no cap)")
    parser.add_argument(
        "--per-axis-cap",
        type=_per_axis_cap,
        default=None,
        help="cap episodes per axis: 'auto' (default) balances every axis to the smallest one inside each split "
        "after the val split; an integer caps each axis during mining; 0 = no cap",
    )
    parser.add_argument("--min-pause-s", type=float, default=0.6, help="shortest same-speaker silence mined as a pause")
    parser.add_argument("--max-pause-s", type=float, default=1.8, help="longest same-speaker silence mined as a pause")
    parser.add_argument(
        "--min-interrupt-s", type=float, default=1.5, help="shortest user utterance mined as an interrupting clip"
    )
    parser.add_argument("--inject-delay-s", type=float, default=0.6, help="delay after speak onset before the clip")
    parser.add_argument(
        "--interruption-lead-s",
        type=float,
        default=3.0,
        help="seconds of the previous utterance kept before an interrupting clip",
    )
    args = parser.parse_args(argv)
    if args.min_pause_s > args.max_pause_s:
        parser.error(f"--min-pause-s ({args.min_pause_s}) must not exceed --max-pause-s ({args.max_pause_s})")
    return args


def build_rows(manifest_path: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Mine every manifest dialogue into framing-stamped dataset rows (the val split flagged per row)."""
    framing = {
        "sample_rate_hz": args.sample_rate_hz,
        "unit_samples": args.unit_samples,
        "tail_silence_s": args.tail_silence_s,
    }
    rows: list[dict[str, Any]] = []
    axis_counts = {"pause": 0, "turn": 0, "interruption": 0}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        dialogue = json.loads(line)
        user_words = [
            WordTimestamp(text=str(word["text"]), start_s=float(word["start_s"]), end_s=float(word["end_s"]))
            for word in dialogue.get("user_words") or []
        ]
        model_words = [
            WordTimestamp(text=str(word["text"]), start_s=float(word["start_s"]), end_s=float(word["end_s"]))
            for word in dialogue.get("model_words") or []
        ]
        specs = mine_episodes(
            user_words,
            model_words,
            user_audio_ref=str(dialogue["user_audio"]),
            dialogue_id=str(dialogue["dialogue_id"]),
            min_pause_s=args.min_pause_s,
            max_pause_s=args.max_pause_s,
            min_interrupt_s=args.min_interrupt_s,
            inject_delay_s=args.inject_delay_s,
            interruption_lead_s=args.interruption_lead_s,
        )
        dialogue_id = str(dialogue["dialogue_id"])
        data_source = dialogue.get("data_source")
        if not (isinstance(data_source, str) and data_source):
            raise ValueError(
                f"manifest dialogue {dialogue_id!r} carries no usable data_source ({data_source!r}); "
                "every dialogue needs a non-empty string corpus tag, not a null or non-string one that would "
                "become a 'None-...' tag on the dataset rows"
            )
        for spec in specs:
            if args.per_axis_cap and axis_counts[spec.axis] >= args.per_axis_cap:
                continue
            window_words = [
                {"start_s": word.start_s, "end_s": word.end_s}
                for word in user_words
                if word.end_s > spec.start_s and word.start_s < spec.end_s
            ]
            rows.append(
                {
                    "episode": replace(spec, **framing).to_dict(),
                    "user_words": window_words,
                    "duplex_seed": args.seed,
                    "data_source": data_source,
                    "dialogue_id": dialogue_id,
                    "commit": True,
                    # Held-out split by dialogue, not by episode, so no
                    # dialogue straddles train and val.
                    "is_val": _is_val(dialogue_id, args.val_fraction),
                }
            )
            axis_counts[spec.axis] += 1
    if args.max_episodes and len(rows) > args.max_episodes:
        random.Random(args.seed).shuffle(rows)
        rows = rows[: args.max_episodes]
    return rows


def _is_val(dialogue_id: str, fraction: float) -> bool:
    """Whether a dialogue is held out: ``crc32(dialogue_id)`` against the fraction."""
    return fraction > 0 and (zlib.crc32(dialogue_id.encode("utf-8")) % 1000) < int(fraction * 1000)


#: The three mining axes auto balance promised (the docstring and README name all three).
_ALL_AXES = ("pause", "turn", "interruption")


def _balance_axes(split: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Cap every axis to ``split``'s smallest axis (seeded choice of the rows kept).

    Auto mode promises a three-axis balance, so a non-empty split missing an
    axis fails instead of reading as balanced: ``value_counts()`` would
    silently drop the absent axis and let a val split or ``--max-episodes``
    sample write as 1:1 when it is 1:1:0.
    """
    if split.empty:
        return split
    axes = split["episode"].map(lambda spec: spec["axis"])
    counts = axes.value_counts()
    missing = [axis for axis in _ALL_AXES if counts.get(axis, 0) == 0]
    if missing:
        raise SystemExit(
            "--per-axis-cap auto needs all three axes (pause, turn, interruption) in every split; "
            f"this split mined none of {', '.join(missing)}. Mine the missing axis, or pass "
            "--per-axis-cap 0 to keep the mix uncapped."
        )
    cap = int(min(counts[axis] for axis in _ALL_AXES))
    return split.groupby(axes).sample(n=cap, random_state=seed).sort_index()


def _split_summary(split: pd.DataFrame) -> dict[str, Any]:
    axes = split["episode"].map(lambda spec: spec["axis"]).value_counts().to_dict()
    return {"episodes": len(split), "axes": axes}


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    rows = build_rows(Path(args.manifest), args)
    if not rows:
        raise SystemExit("manifest produced no episodes; check the word timestamps and mining thresholds")
    frame = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    train, val = frame[~frame["is_val"]], frame[frame["is_val"]]
    if args.per_axis_cap is None:
        train, val = _balance_axes(train, args.seed), _balance_axes(val, args.seed)
    train_path = output.with_name(output.stem + "_train.parquet")
    val_path = output.with_name(output.stem + "_val.parquet")
    train.drop(columns=["is_val"]).to_parquet(train_path)
    val.drop(columns=["is_val"]).to_parquet(val_path)
    print(json.dumps({"train": _split_summary(train), "val": _split_summary(val)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
