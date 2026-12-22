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
"""A cached MiniMax-H3 tiny checkpoint built at an older format version must be rebuilt, not reused."""

import importlib.util
import json
from pathlib import Path

import pytest

_BUILDER_PATH = Path(__file__).resolve().parents[2] / "tests/special_e2e/build_minimax_h3_tiny_random.py"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("minimax_h3_tiny_builder_under_test", _BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_checkpoint(output: Path, format_version: int) -> None:
    for variant in ("", "FL2VA", "Ref2VA"):
        base = output / variant if variant else output
        for rel in ("transformer/config.json", "transformer/diffusion_pytorch_model.safetensors"):
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_text("{}")
        if variant:
            (base / "model_index.json").write_text("{}")
            for part in (
                "text_encoder/config.json",
                "text_encoder/model.safetensors",
                "tokenizer/tokenizer.json",
                "processor/tokenizer.json",
            ):
                (base / part).parent.mkdir(parents=True, exist_ok=True)
                (base / part).write_text("{}")
            for part in ("video_vae/config.json", "audio_vae/config.json"):
                (base / part).parent.mkdir(parents=True, exist_ok=True)
                (base / part).write_text("{}")
    (output / "tiny_checkpoint.json").write_text(json.dumps({"format_version": format_version}))


def test_previous_format_version_is_not_reused(tmp_path, builder):
    current = builder._CHECKPOINT_FORMAT_VERSION
    _write_checkpoint(tmp_path, current - 1)
    assert builder._checkpoint_is_complete(tmp_path) is False


def test_current_format_version_is_complete(tmp_path, builder):
    _write_checkpoint(tmp_path, builder._CHECKPOINT_FORMAT_VERSION)
    assert builder._checkpoint_is_complete(tmp_path) is True
