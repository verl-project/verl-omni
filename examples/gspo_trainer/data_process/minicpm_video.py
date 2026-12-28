# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Build MiniCPM-o video QA parquet rows for the thinker GSPO recipe.

Two modes:

* ``--synthetic`` renders short digit clips with PyAV (no source data
  needed) for end-to-end pipeline smoke runs: every frame of a clip shows one
  digit on a shifting background, and the four-option question asks which digit
  it is. The rule reward (choice_reward) stays fully deterministic.
* ``--annotations`` + ``--video-root`` converts an annotation JSON of
  ``{"video": name, "question": str, "options": [4 strs], "answer": 0-3}``
  records the same way :mod:`avqa_video` builds Qwen3 rows, but with the
  MiniCPM loader's video block shape (path + fps + max_frames).

The ``videos`` column keeps the verl/RLHFDataset dict form — the loader picks
``fps`` / ``max_frames`` from it and decodes on the training nodes.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

DATA_SOURCE = "minicpm_video_qa"
ABILITY = "video_qa"
DATASET_NAME = "MiniCPM-o Video QA"

SYSTEM_PROMPT = (
    "Please think about this question as if you were a human pondering deeply, carefully considering the "
    "visual information before answering, engaging in an internal dialogue using expressions such as "
    "let me think, wait, hmm, oh I see, or let's break it down, including self-reflection or verification in the "
    "reasoning process, providing the detailed reasoning between the <think> </think> tags, and finally giving "
    "only the single option letter (e.g., A, B, C, D, etc.) as the final answer within the <answer> </answer> tags."
)

# AVQA preset sampling: one frame per second, at most 32 frames (the engine
# caps any video at 64).
DEFAULT_FPS = 1.0
DEFAULT_MAX_FRAMES = 32


def synthesize_clip(path: Path, digit: int, seed: int, *, seconds: int = 4, source_fps: int = 4, size: int = 256):
    """Render one clip whose every frame shows ``digit`` on a shifting color."""
    import av
    import numpy as np
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=source_fps)
        stream.width = size
        stream.height = size
        stream.pix_fmt = "yuv420p"
        for _ in range(seconds * source_fps):
            background = tuple(rng.randrange(64, 192) for _ in range(3))
            image = Image.new("RGB", (size, size), color=background)
            draw = ImageDraw.Draw(image)
            # A thick centered digit survives 256x256 -> 448x448 rescaling.
            draw.text((size * 0.32, size * 0.22), str(digit), fill="white")
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def build_rl_row(video: Path, question: str, options: list[str], answer: int, index: int, split: str) -> dict:
    """Validate one record and emit the RL parquet row."""
    if len(options) != 4 or len(set(options)) != 4:
        raise ValueError(f"record {index} ({split}) needs four distinct options, got {options!r}")
    if isinstance(answer, bool) or not isinstance(answer, int) or not 0 <= answer < 4:
        raise ValueError(f"record {index} ({split}) needs an integer answer in [0, 3], got {answer!r}")
    lines = "\n".join(f"{'ABCD'[i]}. {text}" for i, text in enumerate(options))
    content = f"<video>{question.strip()}\nOptions:\n{lines}"
    return {
        "data_source": DATA_SOURCE,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "videos": [
            {
                "video": str(video),
                "fps": DEFAULT_FPS,
                "max_frames": DEFAULT_MAX_FRAMES,
            }
        ],
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": f"<answer>{'ABCD'[answer]}</answer>"},
        "extra_info": {"split": split, "index": index, "dataset": DATASET_NAME},
    }


def convert_annotations(annotation_path: Path, video_root: Path, output_path: Path, split: str) -> int:
    """Convert an annotation JSON into one parquet split."""
    records = json.loads(annotation_path.read_text(encoding="utf-8"))
    rows = []
    missing = []
    for index, record in enumerate(records):
        video = (video_root / record["video"]).resolve()
        if not video.is_file():
            missing.append(f"annotation {index}: {video}")
            continue
        row = build_rl_row(video, record["question"], record["options"], int(record["answer"]), index, split)
        if row is not None:
            rows.append(row)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(records)} {split} annotations have no video under {video_root}:\n  "
            + "\n  ".join(missing)
        )
    pd.DataFrame(rows).to_parquet(output_path)
    return len(rows)


def convert_synthetic(output_dir: Path, num_train: int, num_val: int, seed: int) -> None:
    """Render digit clips and emit train/validation parquet next to them."""
    rng = random.Random(seed)
    clips = output_dir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", num_train), ("validation", num_val)):
        rows = []
        for index in range(count):
            digit = rng.randrange(10)
            render_seed = (seed * 1_000_003 + index) & 0xFFFFFFFF
            # The generation fingerprint lives in the filename: an unchanged
            # generation reuses its file verbatim, while a changed seed (or a
            # shifted draw) renders to a brand-new file instead of replacing
            # one the previously published parquet still references. The
            # parquet is written only after the whole split renders.
            video = clips / f"{split}_{index:04d}_d{digit}_s{render_seed:08x}.mp4"
            if not video.is_file():
                # Render to a staging name and rename only after the encode
                # finishes, so a retry never mistakes a partial file for a
                # complete clip.
                staging = video.with_name(video.stem + ".staging.mp4")
                synthesize_clip(staging, digit, seed=render_seed)
                staging.replace(video)
            distract = rng.sample([d for d in range(10) if d != digit], 3)
            options = [str(digit)] + [str(d) for d in distract]
            rng.shuffle(options)
            answer = options.index(str(digit))
            row = build_rl_row(video, "What digit appears in the video?", options, answer, index, split)
            rows.append(row)
        pd.DataFrame(rows).to_parquet(output_dir / f"{split}.parquet")
        print(f"{split}: {len(rows)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true", help="render deterministic digit clips (E2E smoke)")
    parser.add_argument("--num-train", type=int, default=64)
    parser.add_argument("--num-val", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--annotations", type=Path, help="annotation JSON for real data conversion")
    parser.add_argument("--video-root", type=Path, help="directory holding the videos named by the annotations")
    parser.add_argument("--split", default="train", choices=("train", "validation"))
    args = parser.parse_args()

    if args.synthetic and (args.annotations is not None or args.video_root is not None):
        parser.error("--synthetic cannot be combined with --annotations/--video-root")
    if not args.synthetic and args.video_root is not None and args.annotations is None:
        parser.error("--video-root belongs to the annotation mode; pass --annotations too")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        convert_synthetic(args.output_dir, args.num_train, args.num_val, args.seed)
        return
    if args.annotations is None or args.video_root is None:
        parser.error("real-data mode needs --annotations and --video-root")
    output = args.output_dir / f"{args.split}.parquet"
    count = convert_annotations(args.annotations, args.video_root, output, args.split)
    print(f"{args.split}: {count} rows")


if __name__ == "__main__":
    main()
