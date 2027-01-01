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
"""Prepare a recording-disjoint Temporal LALM split for four-choice audio reasoning."""

import argparse
import hashlib
import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from examples.gspo_trainer.data_process.audiomcq import build_rl_row

TASKS = ("earliest_start", "latest_end", "longest_duration")
HOLDOUT = 0.15


def _partition(rows: list[dict], recordings: dict[str, tuple[str, float]], seed: int) -> dict[str, str]:
    """Balance task and answer counts and total audio duration without using model scores."""
    groups = sorted({digest for digest, _ in recordings.values()})
    n = round(len(groups) * HOLDOUT)
    if not n:
        raise ValueError("Too few recordings for three splits")
    index = {digest: i for i, digest in enumerate(groups)}
    # Normalize deviations by one question, two per task, three per task/letter, and 100 seconds.
    scales = np.array([1] + [2] * len(TASKS) + [3] * (4 * len(TASKS)) + [100])
    counts = np.zeros((len(groups), len(scales)))
    for row in rows:
        info = row["extra_info"]
        digest, duration = recordings[info["source_id"]]
        task = TASKS.index(info["task"])
        choice = row["reward_model"]["ground_truth"]["correct_choice_index"]
        features = counts[index[digest]]
        features[0] += 1
        features[1 + task] += 1
        features[1 + len(TASKS) + 4 * task + choice] += 1
        features[-1] += duration

    target = counts.sum(axis=0) * HOLDOUT

    def cost(ids: list[int]) -> float:
        return float(np.sum(((counts[ids].sum(axis=0) - target) / scales) ** 2))

    rng = random.Random(seed)
    order = list(range(len(groups)))
    best_cost = float("inf")
    best = order.copy()
    for _ in range(12_000):
        rng.shuffle(order)
        loss = cost(order[:n]) + cost(order[n : 2 * n])
        if loss < best_cost:
            best, best_cost = order.copy(), loss
    names = ["validation"] * n + ["test"] * n + ["train"] * (len(groups) - 2 * n)
    return {groups[i]: split for i, split in zip(best, names, strict=True)}


def convert(source: Path, output_dir: Path, seed: int = 42) -> dict[str, int]:
    """Extract embedded clips once and keep identical decoded recordings in one split."""
    output_dir.mkdir(parents=True, exist_ok=False)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir()
    recordings = {}
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=64):
        for item in batch.to_pylist():
            name = item["filename"]
            if Path(name).name != name or not name.endswith(".mp3"):
                raise ValueError(f"Invalid audio filename: {name}")
            path = audio_dir / name
            audio = item["audio"]["bytes"]
            if name in recordings:
                if path.read_bytes() != audio:
                    raise ValueError(f"Inconsistent audio for {name}")
            else:
                samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
                if not np.isfinite(samples).all() or not samples.any():
                    raise ValueError(f"Invalid audio for {name}")
                recordings[name] = hashlib.sha256(samples.tobytes()).hexdigest(), len(samples) / rate
                path.write_bytes(audio)
            choices = [item[f"option_{letter}"] for letter in "abcd"]
            answer = item["correct_text"]
            if item["correct_answer"] not in list("ABCD") or choices["ABCD".index(item["correct_answer"])] != answer:
                raise ValueError(f"Inconsistent answer for {name}")
            record = dict(
                question=item["question"],
                choices=choices,
                answer=answer,
                audio_path=name,
                id=name,
                source_dataset="TACOS",
            )
            row = build_rl_row(record, audio_dir, len(rows))
            row["data_source"] = "temporal-lalm"
            row["extra_info"]["task"] = item["task"]
            rows.append(row)

    assignment = _partition(rows, recordings, seed)
    splits = {"train": [], "validation": [], "test": []}
    for row in rows:
        info = row["extra_info"]
        digest, _ = recordings[info["source_id"]]
        info["split"] = assignment[digest]
        splits[info["split"]].append(row)
    for split, subset in splits.items():
        pd.DataFrame(subset).to_parquet(output_dir / f"{split}.parquet", index=False)
    return {split: len(subset) for split, subset in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(convert(args.input_parquet, args.output_dir, args.seed))
