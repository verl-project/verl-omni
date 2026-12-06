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

"""Convert image-edit JSONL to Parquet with the original reference images."""

import argparse
import json
from io import BytesIO
from itertools import islice
from pathlib import Path

from PIL import Image


def convert_record(
    sample: dict, input_dir: Path, split: str, source_index: int, *, data_source: str = "image_edit"
) -> dict:
    """Preserve the instruction and reference images for the actor and edit scorer."""
    instruction = sample.get("prompt")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("The editing prompt must be nonempty text.")
    metadata = sample.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("Editing metadata must be an object when supplied.")
    sample_id = metadata.get("global_id", f"{split}:{source_index}")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Editing metadata.global_id must be a nonempty string when supplied.")
    media = sample.get("media")
    if not isinstance(media, list) or not 1 <= len(media) <= 4:
        raise ValueError("Editing requires 1–4 conditioning images.")
    marker_count = instruction.count("<image>")
    if marker_count not in (0, len(media)):
        raise ValueError("Existing <image> markers must match the number of conditioning images.")
    prompt = instruction if marker_count else "<image>\n" * len(media) + instruction
    references = []
    root = input_dir.resolve()
    for item in media:
        if not isinstance(item, dict) or item.get("modality") != "image" or item.get("role") != "condition":
            raise ValueError("Editing media must be images with role=condition.")
        path = item.get("uri")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Each condition image requires a relative path in media[].uri.")
        uri = Path(path)
        image_path = (root / uri).resolve()
        if uri.is_absolute() or not image_path.is_relative_to(root):
            raise ValueError("Condition image paths must remain inside input_dir.")
        payload = image_path.read_bytes()
        with Image.open(BytesIO(payload)) as image:
            image.load()
        references.append({"bytes": payload})
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": prompt}],
        "negative_prompt": [{"role": "user", "content": " "}],
        # RLHFDataset mutates the actor image dictionary. The scorer needs a separate copy.
        "images": [dict(reference) for reference in references],
        "reward_model": {"style": "model", "ground_truth": instruction},
        "extra_info": {
            "index": sample_id,
            "task": "image_edit",
            "split": split,
            "source_index": source_index,
            "source_record": json.dumps(sample, ensure_ascii=False),
            "reference_images": references,
        },
    }


def convert_split(input_dir: Path, output_dir: Path, split: str, *, data_source: str = "image_edit") -> int:
    """Write records in source order and keep one batch of images in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    count = 0
    writer = None
    schema = None
    try:
        with (input_dir / f"{split}.jsonl").open(encoding="utf-8") as source:
            while lines := list(islice(source, 32)):
                records = [
                    convert_record(json.loads(line), input_dir, split, count + index, data_source=data_source)
                    for index, line in enumerate(lines)
                ]
                table = pa.Table.from_pylist(records, schema=schema)
                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(output_dir / f"{split}.parquet", schema)
                writer.write_table(table)
                count += len(records)
    finally:
        if writer is not None:
            writer.close()
    if not count:
        raise ValueError(f"The editing {split} split is empty.")
    return count


def main(args) -> None:
    """Convert both splits with their original membership and order."""
    if not args.data_source.strip():
        raise ValueError("The editing data source must be a nonempty string.")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    counts = {
        split: convert_split(args.input_dir, args.output_dir, split, data_source=args.data_source)
        for split in ("train", "test")
    }
    print(f"Wrote {counts['train']} training and {counts['test']} test records to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with train/test.jsonl and images")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-source", default="image_edit", help="Source label to write to Parquet")
    main(parser.parse_args())
