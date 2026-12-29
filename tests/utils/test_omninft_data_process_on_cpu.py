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

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from examples.omninft_trainer.data_process import prepare_data

_PROMPTS = {"prompt_av": "A bell swings and rings.", "prompt_v": "A swinging bell.", "prompt_a": "A ringing sound."}


def test_omninft_parquet_preserves_reward_prompts_and_group_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    record = {**_PROMPTS, "idx": 42, "category": "bells"}
    train.write_text(json.dumps(record) + "\ninvalid JSON\n", encoding="utf-8")
    val.write_text("\n" + json.dumps(_PROMPTS), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_data.py",
            "--train_file",
            str(train),
            "--val_file",
            str(val),
            "--output_dir",
            str(tmp_path),
            "--train_size",
            "1",
        ],
    )
    prepare_data.main()

    (row,) = pq.read_table(tmp_path / "train.parquet").to_pylist()
    assert row["prompt"] == [{"role": "user", "content": record["prompt_av"]}]
    assert row["reward_model"]["ground_truth"] == record["prompt_av"]
    assert row["reward_inputs"]["text"] == {"video": record["prompt_v"], "audio": record["prompt_a"]}
    assert row["uid"] == "42"
    assert row["extra_info"] == {"split": "train", "index": 42, "category": "bells", "metadata": record}

    (validation,) = pq.read_table(tmp_path / "test.parquet").to_pylist()
    assert validation["uid"] == "0"
    assert validation["extra_info"] == {"split": "test", "index": 0, "category": "validation", "metadata": _PROMPTS}


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"prompt_a": "  "}, "prompt_a"),
        ({"prompt_v": None}, "prompt_v"),
        ({"idx": 7}, "category"),
        ({"idx": True, "category": "bells"}, "idx"),
        ({"idx": 0, "category": "bells"}, "Duplicate prompt-group idx=0"),
    ],
)
def test_omninft_rejects_invalid_prompt_groups(tmp_path: Path, changes: dict, error: str) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(_PROMPTS) + "\n" + json.dumps({**_PROMPTS, **changes}), encoding="utf-8")
    with pytest.raises(ValueError, match=error) as exc:
        prepare_data._read_records(str(source), "train", max_samples=-1)
    assert "train.jsonl:2" in str(exc.value)
