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
"""Prepare text-to-image prompt parquet splits for Cosmos3 FlowGRPO training.

Stores raw user and negative prompts so the Cosmos3 rollout prompt hook can snap
runtime geometry, format duration/resolution templates, and tokenize through the
checkpoint's ``text_tokenizer/`` chat template.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import datasets

DEFAULT_DATASET = "CarperAI/pickapic_v1_no_images_training_sfw"
DEFAULT_DATA_SOURCE = "pickapic_v1"
DEFAULT_OUTPUT_DIR = "~/data/pickapic_v1/cosmos3_t2i"
DEFAULT_OCR_OUTPUT_DIR = "~/data/ocr/cosmos3_t2i"


def read_prompt_file(path: Path) -> list[str]:
    """Read a one-prompt-per-line text split while preserving prompt order."""
    if not path.is_file():
        raise FileNotFoundError(f"Prompt split does not exist: {path}")
    captions = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not captions:
        raise ValueError(f"Prompt split is empty: {path}")
    return captions


def extract_ocr_solution(caption: str) -> str:
    """Extract the single double-quoted target text expected by genrm_ocr."""
    if not isinstance(caption, str):
        raise ValueError(f"OCR prompt must be a string with double-quoted target text, got: {caption!r}")
    parts = caption.split('"')
    if len(parts) != 3 or not parts[1].strip():
        raise ValueError(f"OCR prompt must contain exactly one non-empty double-quoted target text, got: {caption!r}")
    return parts[1].strip()


def resolve_data_source(data_source: str | None, *, ocr: bool) -> str:
    """Resolve and validate the dataset data_source label."""
    if data_source is not None:
        if not isinstance(data_source, str) or not data_source.strip():
            raise ValueError("--data-source must be a non-empty string when set.")
        return data_source.strip()
    return "flow_grpo/ocr" if ocr else DEFAULT_DATA_SOURCE


def resolve_output_dir(output_dir: str | None, *, ocr: bool) -> Path:
    """Resolve and validate the output directory, keeping OCR and preference defaults separate."""
    if output_dir is not None:
        if not isinstance(output_dir, str) or not output_dir.strip():
            raise ValueError("--output-dir must be a non-empty string when set.")
        return Path(output_dir.strip()).expanduser()
    return Path(DEFAULT_OCR_OUTPUT_DIR if ocr else DEFAULT_OUTPUT_DIR).expanduser()


def split_captions(
    captions: list[str],
    *,
    seed: int,
    validation_size: int,
    min_spaces: int = 3,
    train_size: int | None = None,
) -> tuple[list[str], list[str]]:
    """Normalize, deduplicate, filter, and deterministically split prompts."""
    if validation_size <= 0:
        raise ValueError(f"validation_size must be positive, got {validation_size}.")
    if min_spaces < 0:
        raise ValueError(f"min_spaces must be non-negative, got {min_spaces}.")
    if train_size is not None and train_size <= 0:
        raise ValueError(f"train_size must be positive when set, got {train_size}.")

    normalized = {
        re.sub(r"\s+", " ", caption).strip() for caption in captions if isinstance(caption, str) and caption.strip()
    }
    eligible = sorted(caption for caption in normalized if len(caption) >= 3 and caption.count(" ") >= min_spaces)
    random.Random(seed).shuffle(eligible)

    required = validation_size + (train_size or 1)
    if len(eligible) < required:
        raise ValueError(f"Need at least {required} unique prompts, but only found {len(eligible)}.")
    validation = eligible[:validation_size]
    train = eligible[validation_size:]
    if train_size is not None:
        train = train[:train_size]
    return train, validation


def build_split(
    captions: list[str],
    split: str,
    *,
    source: str = DEFAULT_DATASET,
    data_source: str = DEFAULT_DATA_SOURCE,
    negative_prompt: str = "",
    ocr: bool = False,
) -> datasets.Dataset:
    """Build the parquet schema consumed by Cosmos3 T2I FlowGRPO training."""
    rows = []
    ability = "ocr" if ocr else "preference_alignment"
    for index, caption in enumerate(captions):
        ground_truth = extract_ocr_solution(caption) if ocr else caption
        rows.append(
            {
                "data_source": data_source,
                "prompt": [{"role": "user", "content": caption}],
                "negative_prompt": [{"role": "user", "content": negative_prompt}],
                "ability": ability,
                "reward_model": {"style": "model", "ground_truth": ground_truth},
                "extra_info": {
                    "split": split,
                    "index": index,
                    "source": source,
                    "raw_prompt": caption,
                },
            }
        )
    return datasets.Dataset.from_list(rows)


def main() -> None:
    """Parse CLI flags and write Cosmos3 T2I train/test parquet files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset name or local path.")
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Optional directory with train.txt and test.txt; preserves the provided split.",
    )
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--caption-column", default="caption")
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            f"Directory for train/test parquet files "
            f"(defaults to {DEFAULT_OCR_OUTPUT_DIR} with --ocr, otherwise {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument("--hdfs-dir", default=None)
    parser.add_argument("--data-source", default=None)
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Extract double-quoted target text into reward_model.ground_truth for genrm_ocr.",
    )
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-spaces", type=int, default=3)
    parser.add_argument("--train-size", type=int, default=4096, help="0 keeps all remaining prompts.")
    parser.add_argument("--validation-size", type=int, default=128)
    parser.add_argument("--num-proc", type=int, default=8)
    args = parser.parse_args()

    if args.train_size < 0:
        parser.error(f"--train-size must be non-negative, got {args.train_size}")
    if args.validation_size <= 0:
        parser.error(f"--validation-size must be positive, got {args.validation_size}")
    if args.min_spaces < 0:
        parser.error(f"--min-spaces must be non-negative, got {args.min_spaces}")
    if args.num_proc <= 0:
        parser.error(f"--num-proc must be positive, got {args.num_proc}")
    try:
        data_source = resolve_data_source(args.data_source, ocr=args.ocr)
        output_dir = resolve_output_dir(args.output_dir, ocr=args.ocr)
    except ValueError as exc:
        parser.error(str(exc))

    train_size = args.train_size or None
    if args.input_dir:
        input_dir = Path(args.input_dir).expanduser()
        train_captions = read_prompt_file(input_dir / "train.txt")
        validation_captions = read_prompt_file(input_dir / "test.txt")
        if train_size is not None:
            train_captions = train_captions[:train_size]
        validation_captions = validation_captions[: args.validation_size]
        source_label = str(input_dir)
        split_strategy = "provided train.txt/test.txt"
    else:
        source = datasets.load_dataset(args.dataset, split=args.source_split, num_proc=args.num_proc)
        if args.caption_column not in source.column_names:
            raise KeyError(
                f"Caption column {args.caption_column!r} is absent; available columns: {source.column_names}."
            )
        train_captions, validation_captions = split_captions(
            source[args.caption_column],
            seed=args.seed,
            validation_size=args.validation_size,
            min_spaces=args.min_spaces,
            train_size=train_size,
        )
        source_label = args.dataset
        split_strategy = "normalized, deduplicated, filtered, and seeded shuffle"

    train_dataset = build_split(
        train_captions,
        "train",
        source=source_label,
        data_source=data_source,
        negative_prompt=args.negative_prompt,
        ocr=args.ocr,
    )
    validation_dataset = build_split(
        validation_captions,
        "validation",
        source=source_label,
        data_source=data_source,
        negative_prompt=args.negative_prompt,
        ocr=args.ocr,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset.to_parquet(output_dir / "train.parquet")
    validation_dataset.to_parquet(output_dir / "test.parquet")
    metadata = {
        "source": source_label,
        "split_strategy": split_strategy,
        "seed": args.seed,
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "data_source": data_source,
        "ocr": args.ocr,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(train_dataset)} train / {len(validation_dataset)} validation prompts to {output_dir}")

    if args.hdfs_dir:
        from verl.utils.misc.hdfs_io import copy, makedirs

        makedirs(args.hdfs_dir)
        copy(src=str(output_dir), dst=args.hdfs_dir)


if __name__ == "__main__":
    main()
