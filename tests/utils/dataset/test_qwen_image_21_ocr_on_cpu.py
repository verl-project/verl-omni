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

"""Check that OCR conversion preserves samples, labels, and split membership."""

from types import SimpleNamespace

import pytest
from datasets import Dataset

from examples.diffusionnft_trainer.qwen_image_21.prepare_ocr_data import LEGACY_SYSTEM_PROMPT, convert_record, main


def test_ocr_conversion_preserves_records_and_splits(tmp_path):
    row = {
        "data_source": "flow_grpo/ocr",
        "prompt": [
            {"role": "system", "content": LEGACY_SYSTEM_PROMPT},
            {"role": "user", "content": 'The image displays "HELLO".'},
        ],
        "negative_prompt": [
            {"role": "system", "content": LEGACY_SYSTEM_PROMPT},
            {"role": "user", "content": " "},
        ],
        "reward_model": {"style": "model", "ground_truth": "HELLO"},
        "extra_info": {"index": 91, "split": "train"},
    }
    train = tmp_path / "original-train.parquet"
    val = tmp_path / "original-test.parquet"
    train_row = {**row, "prompt_token_ids": [123, 456], "negative_prompt_token_ids": [789]}
    Dataset.from_list([train_row]).to_parquet(str(train))
    val_row = {
        **row,
        "data_source": "custom/signs",
        "prompt": row["prompt"][1:],
        "negative_prompt": [{"role": "user", "content": "blurry lettering"}],
    }
    unlabeled_val_row = {
        **val_row,
        "data_source": None,
        "negative_prompt": None,
        "extra_info": {"index": 17, "split": "test"},
    }
    Dataset.from_list([val_row, unlabeled_val_row]).to_parquet(str(val))
    output = tmp_path / "converted"
    main(SimpleNamespace(train=train, val=val, output_dir=output))
    blank = [{"role": "user", "content": " "}]
    for split, originals, expected_negatives in (
        ("train", [row], [blank]),
        ("val", [val_row, unlabeled_val_row], [val_row["negative_prompt"], blank]),
    ):
        converted_rows = Dataset.from_parquet(str(output / f"{split}.parquet"))
        assert "prompt_token_ids" not in converted_rows.column_names
        assert "negative_prompt_token_ids" not in converted_rows.column_names
        for converted, original, expected_negative in zip(converted_rows, originals, expected_negatives, strict=True):
            assert converted["prompt"] == row["prompt"][1:]
            assert converted["negative_prompt"] == expected_negative
            assert converted["data_source"] == (original["data_source"] or "ocr")
            assert converted["reward_model"] == original["reward_model"]
            assert converted["extra_info"] == original["extra_info"]


@pytest.mark.parametrize("field", ["prompt", "negative_prompt"])
def test_ocr_conversion_rejects_unrecognized_system_instructions(field):
    messages = [{"role": "user", "content": "hello"}]
    row = {"prompt": messages, field: [{"role": "system", "content": "custom instructions"}, *messages]}
    with pytest.raises(ValueError, match=f"OCR {field}"):
        convert_record(row)
