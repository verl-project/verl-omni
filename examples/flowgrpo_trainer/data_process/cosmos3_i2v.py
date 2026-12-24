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
"""Convert single-image first-frame I2V JSONL splits to Cosmos3 FlowGRPO parquet files.

Each JSONL row must carry a non-empty ``prompt`` string and a single conditioning
image path (``image`` or 1-element ``images`` list) relative to ``--input-dir``.
Negative prompts are text-only (no ``<image>`` placeholder) to match Cosmos3's
first-frame conditioning contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_DATA_SOURCE = "cosmos3_i2v"


def _resolve_image_name(example: dict[str, Any]) -> str:
    image = example.get("image")
    if image is not None:
        if not isinstance(image, str):
            raise ValueError(f"Cosmos3 I2V 'image' field must be a string path, got {type(image).__name__}.")
        resolved = image.strip()
        if not resolved:
            raise ValueError("Each Cosmos3 I2V row must specify a non-empty reference image path.")
        return resolved
    images = example.get("images")
    if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], str):
        raise ValueError("Each Cosmos3 I2V row must contain exactly one string reference image path.")
    resolved = images[0].strip()
    if not resolved:
        raise ValueError("Each Cosmos3 I2V row must specify a non-empty reference image path.")
    return resolved


def convert_split(
    input_dir: Path,
    split: str,
    *,
    max_samples: int = -1,
    data_source: str = DEFAULT_DATA_SOURCE,
    negative_prompt: str = "",
) -> pd.DataFrame:
    """Convert ``<input_dir>/<split>.jsonl`` into a Cosmos3 I2V parquet DataFrame."""
    if max_samples < -1 or max_samples == 0:
        raise ValueError(f"max_samples must be -1 (all) or a positive integer, got {max_samples}.")
    rows: list[dict[str, Any]] = []
    jsonl_path = input_dir / f"{split}.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Expected JSONL split at {jsonl_path}")

    with jsonl_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            if max_samples >= 0 and len(rows) >= max_samples:
                break
            example = json.loads(line)
            if not isinstance(example, dict):
                raise ValueError(f"Expected JSON object at {split} line {line_number}.")
            raw_prompt = example.get("prompt")
            prompt = raw_prompt.strip() if isinstance(raw_prompt, str) else ""
            if not prompt:
                raise ValueError(f"Empty prompt at {split} line {line_number}.")
            image_name = _resolve_image_name(example)
            image_path = Path(image_name)
            if not image_path.is_absolute():
                image_path = input_dir / image_path
            if not image_path.is_file():
                raise FileNotFoundError(f"Condition image not found: {image_path}")

            row_index = len(rows)
            raw_negative = example.get("negative_prompt")
            row_negative = negative_prompt if raw_negative is None else str(raw_negative)
            rows.append(
                {
                    "data_source": data_source,
                    "prompt": [{"role": "user", "content": f"<image>{prompt}"}],
                    "negative_prompt": [{"role": "user", "content": row_negative}],
                    "ability": "image_to_video",
                    "images": [{"bytes": image_path.read_bytes()}],
                    "reward_model": {"style": "model", "ground_truth": prompt},
                    "extra_info": {
                        "split": split,
                        "index": row_index,
                        "source_image": image_name,
                        "raw_prompt": prompt,
                    },
                }
            )
    if not rows:
        raise ValueError(f"Split {jsonl_path} yielded 0 rows.")
    return pd.DataFrame(rows)


def main() -> None:
    """Parse CLI flags and write Cosmos3 I2V train/test parquet files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl and test.jsonl.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("~/data/cosmos3_i2v"))
    parser.add_argument("--hdfs-dir", default=None)
    parser.add_argument("--data-source", default=DEFAULT_DATA_SOURCE)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--train-size", type=int, default=-1)
    parser.add_argument("--val-size", type=int, default=-1)
    args = parser.parse_args()
    if args.train_size < -1 or args.train_size == 0:
        parser.error(f"--train-size must be -1 (all) or positive, got {args.train_size}")
    if args.val_size < -1 or args.val_size == 0:
        parser.error(f"--val-size must be -1 (all) or positive, got {args.val_size}")

    input_dir = args.input_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = convert_split(
        input_dir,
        "train",
        max_samples=args.train_size,
        data_source=args.data_source,
        negative_prompt=args.negative_prompt,
    )
    val_df = convert_split(
        input_dir,
        "test",
        max_samples=args.val_size,
        data_source=args.data_source,
        negative_prompt=args.negative_prompt,
    )
    train_df.to_parquet(output_dir / "train.parquet", row_group_size=500)
    val_df.to_parquet(output_dir / "test.parquet", row_group_size=500)
    print(f"Wrote {len(train_df)} train / {len(val_df)} validation I2V samples to {output_dir}")

    if args.hdfs_dir:
        from verl.utils.hdfs_io import copy, makedirs

        makedirs(args.hdfs_dir)
        copy(src=str(output_dir), dst=args.hdfs_dir)


if __name__ == "__main__":
    main()
