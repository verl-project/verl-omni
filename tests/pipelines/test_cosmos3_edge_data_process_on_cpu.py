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
"""CPU unit tests for Cosmos3 T2I and first-frame I2V dataset preprocessors."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_PROCESS_DIR = _REPO_ROOT / "examples" / "flowgrpo_trainer" / "data_process"


def _load_script(name: str) -> ModuleType:
    path = _DATA_PROCESS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"cosmos3_data_process_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cosmos3_t2i_split_and_schema(tmp_path: Path):
    mod = _load_script("cosmos3_t2i")

    captions = [
        "too short",
        "A red ceramic teacup sitting on a wooden desk",
        "A red ceramic teacup sitting on a wooden desk",
        "Golden sunset over snow capped mountain peaks",
        "Vintage bicycle parked beside a cobblestone alley",
        "Macro photo of morning dew on green fern leaves",
    ]
    train, val = mod.split_captions(captions, seed=7, validation_size=1, min_spaces=3, train_size=2)
    assert len(train) == 2 and len(val) == 1
    assert set(train).isdisjoint(val)

    ds = mod.build_split(train, "train", source="unit", data_source="pickapic_v1", negative_prompt="blurry")
    assert len(ds) == 2
    row = ds[0]
    assert row["data_source"] == "pickapic_v1"
    assert row["prompt"] == [{"role": "user", "content": train[0]}]
    assert row["negative_prompt"] == [{"role": "user", "content": "blurry"}]
    assert row["reward_model"] == {"style": "model", "ground_truth": train[0]}
    assert row["extra_info"]["raw_prompt"] == train[0]

    txt = tmp_path / "train.txt"
    txt.write_text("\nFirst caption here\nSecond caption here\n", encoding="utf-8")
    assert mod.read_prompt_file(txt) == ["First caption here", "Second caption here"]

    with pytest.raises(ValueError, match="validation_size must be positive"):
        mod.split_captions(captions, seed=7, validation_size=0, min_spaces=3)
    with pytest.raises(ValueError, match="train_size must be positive"):
        mod.split_captions(captions, seed=7, validation_size=1, min_spaces=3, train_size=0)
    with pytest.raises(ValueError, match="min_spaces must be non-negative"):
        mod.split_captions(captions, seed=7, validation_size=1, min_spaces=-1)


def test_cosmos3_i2v_convert_split_and_validation(tmp_path: Path):
    mod = _load_script("cosmos3_i2v")

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "frame_0.png"
    Image.new("RGB", (64, 64), color=(12, 34, 56)).save(img_path)

    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(
        json.dumps({"prompt": "Camera pans right smoothly", "image": "images/frame_0.png"}) + "\n",
        encoding="utf-8",
    )
    df = mod.convert_split(tmp_path, "train", data_source="cosmos3_i2v", negative_prompt="static")
    assert len(df) == 1
    row = df.iloc[0]
    assert row["data_source"] == "cosmos3_i2v"
    assert row["prompt"] == [{"role": "user", "content": "<image>Camera pans right smoothly"}]
    assert row["negative_prompt"] == [{"role": "user", "content": "static"}]
    assert len(row["images"]) == 1 and isinstance(row["images"][0]["bytes"], bytes)
    assert row["reward_model"] == {"style": "model", "ground_truth": "Camera pans right smoothly"}

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(
        json.dumps({"prompt": "Two images", "images": ["images/frame_0.png", "images/frame_0.png"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one string reference image"):
        mod.convert_split(tmp_path, "bad")

    non_str_image_jsonl = tmp_path / "non_str_image.jsonl"
    non_str_image_jsonl.write_text(
        json.dumps({"prompt": "A wave", "image": ["images/frame_0.png"]}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must be a string path"):
        mod.convert_split(tmp_path, "non_str_image")

    with pytest.raises(ValueError, match="max_samples must be -1"):
        mod.convert_split(tmp_path, "train", max_samples=0)

    blank_image_jsonl = tmp_path / "blank_image.jsonl"
    blank_image_jsonl.write_text(json.dumps({"prompt": "A wave", "image": "   "}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty reference image path"):
        mod.convert_split(tmp_path, "blank_image")

    null_prompt_jsonl = tmp_path / "null_prompt.jsonl"
    null_prompt_jsonl.write_text(json.dumps({"prompt": None, "image": "images/frame_0.png"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty prompt"):
        mod.convert_split(tmp_path, "null_prompt")

    null_neg_jsonl = tmp_path / "null_neg.jsonl"
    null_neg_jsonl.write_text(
        json.dumps({"prompt": "A wave", "image": "images/frame_0.png", "negative_prompt": None}) + "\n",
        encoding="utf-8",
    )
    null_neg_df = mod.convert_split(tmp_path, "null_neg", negative_prompt="blurry")
    assert null_neg_df.iloc[0]["negative_prompt"] == [{"role": "user", "content": "blurry"}]


def test_cosmos3_i2v_blank_lines_do_not_consume_max_samples_and_indices_are_sequential(tmp_path: Path):
    mod = _load_script("cosmos3_i2v")

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "frame.png"
    Image.new("RGB", (32, 32), color=(90, 80, 70)).save(img_path)

    jsonl = tmp_path / "train.jsonl"
    jsonl.write_text(
        "\n"
        + "   \n"
        + json.dumps({"prompt": "First prompt", "image": "images/frame.png"})
        + "\n\n"
        + json.dumps({"prompt": "Second prompt", "image": "images/frame.png"})
        + "\n"
        + json.dumps({"prompt": "Third prompt", "image": "images/frame.png"})
        + "\n",
        encoding="utf-8",
    )

    df = mod.convert_split(tmp_path, "train", max_samples=2)
    assert len(df) == 2
    assert [row["extra_info"]["index"] for _, row in df.iterrows()] == [0, 1]
    assert [row["extra_info"]["raw_prompt"] for _, row in df.iterrows()] == ["First prompt", "Second prompt"]


def test_cosmos3_i2v_rejects_conflicting_images_placeholders_and_out_of_root_paths(tmp_path: Path):
    mod = _load_script("cosmos3_i2v")

    input_dir = tmp_path / "dataset"
    img_dir = input_dir / "images"
    img_dir.mkdir(parents=True)
    img_a = img_dir / "a.png"
    img_b = img_dir / "b.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_a)
    Image.new("RGB", (32, 32), color=(40, 50, 60)).save(img_b)

    # Matching image + 1-element images is accepted
    (input_dir / "matching.jsonl").write_text(
        json.dumps({"prompt": "Calm water", "image": "images/a.png", "images": ["images/a.png"]}) + "\n",
        encoding="utf-8",
    )
    assert len(mod.convert_split(input_dir, "matching")) == 1

    # Conflicting image vs images rejected
    (input_dir / "conflict.jsonl").write_text(
        json.dumps({"prompt": "Calm water", "image": "images/a.png", "images": ["images/b.png"]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting Cosmos3 I2V"):
        mod.convert_split(input_dir, "conflict")

    # Multi-image images list still rejected even when image is set
    (input_dir / "multi_with_image.jsonl").write_text(
        json.dumps({"prompt": "Calm water", "image": "images/a.png", "images": ["images/a.png", "images/b.png"]})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one string reference image"):
        mod.convert_split(input_dir, "multi_with_image")

    # Reserved media placeholders rejected in prompt, row negative_prompt, and CLI fallback negative_prompt
    (input_dir / "prompt_placeholder.jsonl").write_text(
        json.dumps({"prompt": "<image>A wave", "image": "images/a.png"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reserved media placeholder"):
        mod.convert_split(input_dir, "prompt_placeholder")

    (input_dir / "neg_placeholder.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": "images/a.png", "negative_prompt": "<video>static"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reserved media placeholder"):
        mod.convert_split(input_dir, "neg_placeholder")

    with pytest.raises(ValueError, match="reserved media placeholder"):
        mod.convert_split(input_dir, "matching", negative_prompt="<image>blurry")

    # Non-string negative_prompt rejected
    (input_dir / "bad_neg_type.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": "images/a.png", "negative_prompt": 123}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="'negative_prompt' must be a string"):
        mod.convert_split(input_dir, "bad_neg_type")

    # Absolute path, relative traversal, symlink escape, and non-image bytes rejected
    outside = tmp_path / "outside.png"
    Image.new("RGB", (32, 32), color=(99, 88, 77)).save(outside)

    (input_dir / "abs_path.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": str(outside)}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be relative to --input-dir"):
        mod.convert_split(input_dir, "abs_path")

    (input_dir / "traversal.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": "../outside.png"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes --input-dir"):
        mod.convert_split(input_dir, "traversal")

    link_path = img_dir / "escape_link.png"
    link_path.symlink_to(outside)
    (input_dir / "symlink_escape.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": "images/escape_link.png"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes --input-dir"):
        mod.convert_split(input_dir, "symlink_escape")

    fake_img = img_dir / "not_an_image.png"
    fake_img.write_text("secret text payload", encoding="utf-8")
    (input_dir / "non_image.jsonl").write_text(
        json.dumps({"prompt": "A wave", "image": "images/not_an_image.png"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a valid image file"):
        mod.convert_split(input_dir, "non_image")


def test_cosmos3_t2i_ocr_mode_extracts_quoted_ground_truth():
    mod = _load_script("cosmos3_t2i")

    prompts = [
        'A neon street sign glowing at night that reads "Open Late"',
        'A wooden trail marker with the text "Summit 4200ft" carved into it',
    ]
    assert mod.extract_ocr_solution(prompts[0]) == "Open Late"
    ds = mod.build_split(prompts, "train", source="flow_grpo/ocr", data_source="flow_grpo/ocr", ocr=True)
    assert len(ds) == 2
    assert ds[0]["ability"] == "ocr"
    assert ds[0]["data_source"] == "flow_grpo/ocr"
    assert ds[0]["reward_model"] == {"style": "model", "ground_truth": "Open Late"}
    assert ds[0]["extra_info"]["raw_prompt"] == prompts[0]

    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution("A street sign without quotes")
    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution('A blank sign saying "   "')
    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution('A neon sign reading "Open Late')
    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution('A sign reading "Open" and "Closed"')
    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution('A 12" sign reading "Open"')
    with pytest.raises(ValueError, match="double-quoted target text"):
        mod.extract_ocr_solution(None)

    assert mod.resolve_data_source(None, ocr=False) == "pickapic_v1"
    assert mod.resolve_data_source(None, ocr=True) == "flow_grpo/ocr"
    assert mod.resolve_data_source("  custom/ocr  ", ocr=True) == "custom/ocr"
    with pytest.raises(ValueError, match="--data-source must be a non-empty string"):
        mod.resolve_data_source("", ocr=False)
    with pytest.raises(ValueError, match="--data-source must be a non-empty string"):
        mod.resolve_data_source("   ", ocr=True)

    assert mod.resolve_output_dir(None, ocr=False) == Path(mod.DEFAULT_OUTPUT_DIR).expanduser()
    assert mod.resolve_output_dir(None, ocr=True) == Path(mod.DEFAULT_OCR_OUTPUT_DIR).expanduser()
    assert mod.resolve_output_dir(None, ocr=False) != mod.resolve_output_dir(None, ocr=True)
    assert mod.resolve_output_dir("  ~/custom_ocr_out  ", ocr=True) == Path("~/custom_ocr_out").expanduser()
    with pytest.raises(ValueError, match="--output-dir must be a non-empty string"):
        mod.resolve_output_dir("", ocr=False)
    with pytest.raises(ValueError, match="--output-dir must be a non-empty string"):
        mod.resolve_output_dir("   ", ocr=True)
