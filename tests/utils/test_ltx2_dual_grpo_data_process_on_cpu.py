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

import importlib.util
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from PIL import Image


def _load_module(relative: str, name: str):
    path = Path(__file__).parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


prepare_data = _load_module("examples/dualgrpo_trainer/ltx2/prepare_data.py", "ltx2_dual_prepare_data")
prepare_ti2va_data = _load_module(
    "examples/dualgrpo_trainer/ltx2/prepare_ti2va_data.py", "ltx2_dual_prepare_ti2va_data"
)


def test_t2av_row_stamps_the_optimizer_system_prompt(tmp_path: Path) -> None:
    (tmp_path / "train.txt").write_text("A fox in snow.\n", encoding="utf-8")
    frame = prepare_data._convert_split(tmp_path, "train", max_samples=-1)
    row = frame.to_dict(orient="records")[0]

    assert row["prompt"] == [
        {"role": "system", "content": prepare_data.SYSTEM_PROMPT},
        {"role": "user", "content": "A fox in snow."},
    ]
    assert "Revised Prompt:" in row["prompt"][0]["content"]
    assert row["reward_model"]["ground_truth"] == "A fox in snow."
    assert "reprompt_template" not in row["extra_info"]


def test_ti2va_row_keeps_the_image_placeholder_and_optimizer_prompt(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "fox.png"
    image_path.parent.mkdir()
    Image.new("RGB", (32, 24), color="orange").save(image_path)
    (tmp_path / "train.jsonl").write_text(
        json.dumps({"prompt": "The fox turns toward the camera.", "image": "images/fox.png"}) + "\n",
        encoding="utf-8",
    )

    frame = prepare_ti2va_data._convert_split(tmp_path, "train", max_samples=-1)
    output = tmp_path / "train.parquet"
    frame.to_parquet(output, row_group_size=500)
    row = pq.read_table(output).to_pylist()[0]

    assert row["prompt"] == [
        {"role": "system", "content": prepare_ti2va_data.SYSTEM_PROMPT},
        {"role": "user", "content": "<image>The fox turns toward the camera."},
    ]
    assert row["images"][0]["bytes"].startswith(b"\x89PNG")
    assert row["reward_model"]["ground_truth"] == "The fox turns toward the camera."
    assert prepare_ti2va_data.SYSTEM_PROMPT == prepare_data.SYSTEM_PROMPT
    assert "reprompt_template" not in row["extra_info"]


@pytest.mark.parametrize(
    "record",
    [
        {"prompt": "Move.", "images": []},
        {"prompt": "Move.", "images": ["a.png", "b.png"]},
    ],
)
def test_ti2va_convert_rejects_non_single_image_rows(tmp_path: Path, record: dict) -> None:
    (tmp_path / "train.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one image"):
        prepare_ti2va_data._convert_split(tmp_path, "train", max_samples=-1)
