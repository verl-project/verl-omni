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

"""Convert OCR Parquet data to single-user messages for Qwen-Image 2.1."""

import argparse
from pathlib import Path

from datasets import Dataset

LEGACY_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
)


def _normalize_messages(messages: object, field: str) -> list[dict]:
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise ValueError(f"OCR {field} must be a list of messages.")
    if len(messages) == 2 and messages[0] == {"role": "system", "content": LEGACY_SYSTEM_PROMPT}:
        messages = messages[1:]
    if len(messages) != 1 or messages[0].get("role") != "user" or not isinstance(messages[0].get("content"), str):
        raise ValueError(f"Expected OCR {field} with one text user message and an optional legacy system message.")
    return messages


def convert_record(row: dict) -> dict:
    """Normalize OCR prompts and keep the input source label when supplied."""
    prompt = _normalize_messages(row.get("prompt"), "prompt")
    negative_prompt = row.get("negative_prompt")
    if negative_prompt is None:
        negative_prompt = [{"role": "user", "content": " "}]
    else:
        negative_prompt = _normalize_messages(negative_prompt, "negative_prompt")
    reward = row.get("reward_model")
    if not isinstance(reward, dict) or not isinstance(reward.get("ground_truth"), str):
        raise ValueError("OCR reward_model.ground_truth must be text.")
    data_source = row.get("data_source")
    if data_source is None:
        data_source = "ocr"
    if not isinstance(data_source, str) or not data_source.strip():
        raise ValueError("OCR data_source must be a nonempty string when supplied.")
    return {"data_source": data_source, "prompt": prompt, "negative_prompt": negative_prompt}


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for split, source in (("train", args.train), ("val", args.val)):
        dataset = Dataset.from_parquet(str(source))
        cached_columns = [
            name for name in ("prompt_token_ids", "negative_prompt_token_ids") if name in dataset.column_names
        ]
        dataset = dataset.map(convert_record, remove_columns=cached_columns)
        dataset.to_parquet(str(args.output_dir / f"{split}.parquet"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    main(parser.parse_args())
