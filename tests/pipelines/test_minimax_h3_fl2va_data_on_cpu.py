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

import pytest

SCRIPT = Path(__file__).parents[2] / "examples/diffusionnft_trainer/minimax_h3/prepare_fl2va_data.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("prepare_fl2va_data_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("frame_mode", "frame_indices", "expected"),
    [("first", [0], [b"first"]), ("last", [-1], [b"last"]), ("first_last", [0, -1], [b"first", b"last"])],
)
def test_explicit_frame_names_follow_frame_mode(tmp_path, frame_mode, frame_indices, expected):
    (tmp_path / "first.png").write_bytes(b"first")
    (tmp_path / "last.png").write_bytes(b"last")
    row = {"prompt": "A sunrise.", "first_image": "first.png", "last_image": "last.png"}
    (tmp_path / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    split = _load_script()._convert_split(tmp_path, "train", frame_mode, -1)

    assert [image["bytes"] for image in split["images"][0]] == expected
    assert split["extra_info"][0]["frame_indices"] == frame_indices
