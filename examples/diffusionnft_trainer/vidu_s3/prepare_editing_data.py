"""Write Editing Mini training rows from JSONL containing prompt, video and reference_images."""

import argparse
import json
from pathlib import Path

import pandas as pd


def prepare(source, destination):
    rows = []
    with source.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            entry = json.loads(line)
            text = entry["prompt"].strip()
            refs = entry["reference_images"]
            if not text or not isinstance(refs, list) or len(refs) not in (1, 2):
                raise ValueError(f"Line {index + 1} needs an instruction and one or two reference images")
            video, *images = [(source.parent / item).resolve(strict=True) for item in (entry["video"], *refs)]
            # Keep typed media entries in the raw prompt. The model's V1 prompt
            # preparer passes shared paths directly to the native codec.
            content = [{"type": "video", "video": str(video)}]
            content.extend({"type": "image", "image": str(path)} for path in images)
            content.append({"type": "text", "text": text})
            rows.append(
                {
                    "data_source": "vidu_s3_editing",
                    "prompt": [{"role": "user", "content": content}],
                    "reward_model": {"style": "model", "ground_truth": text},
                    "extra_info": {"index": index},
                }
            )
    if not rows:
        raise ValueError("Editing dataset is empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(destination, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
