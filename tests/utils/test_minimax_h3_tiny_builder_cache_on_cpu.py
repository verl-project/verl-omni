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
import torch

_BUILDER_PATH = Path(__file__).resolve().parents[2] / "tests/special_e2e/build_minimax_h3_tiny_random.py"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("minimax_h3_tiny_builder_under_test", _BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_OFFLINE_RUNTIME_FILES = (
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
    "processor/config.json",
    "processor/processor_config.json",
    "processor/tokenizer_config.json",
    "processor/chat_template.jinja",
    "video_vae/tiny_h3_video_vae.py",
    "video_vae/tiny_video_vae.pt",
    "audio_vae/tiny_h3_audio_vae.py",
    "audio_vae/tiny_audio_vae.pt",
)


def _write_checkpoint(output: Path, format_version: int, *, offline: bool = False) -> None:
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
            if offline:
                for part in _OFFLINE_RUNTIME_FILES:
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


@pytest.mark.parametrize("freq_key", ["rope_freq_dim", "rope_inv_freq_len"])
def test_expanded_transformer_carries_its_rope_frequencies(tmp_path, builder, freq_key):
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed
    from safetensors.torch import load_file, save_file

    source = tmp_path / "source"
    source.mkdir()
    save_file({"x": torch.zeros(2, 2)}, source / "diffusion_pytorch_model.safetensors")
    config = {"text_dim": 64, freq_key: 16, "rope_theta": 10000.0}
    target = tmp_path / "target"
    builder._write_expanded_transformer(source, target, config=config, seed=0)
    written = load_file(target / "diffusion_pytorch_model.safetensors")
    assert torch.equal(
        written["rope.inv_freq"], MiniMaxH3RotaryPosEmbed(config[freq_key], config["rope_theta"]).inv_freq
    )


def _fresh_build(root: Path) -> Path:
    built = root / "staging" / "checkpoint"
    built.mkdir(parents=True)
    (built / "tiny_checkpoint.json").write_text(json.dumps({"format_version": 99}))
    return built


def test_publish_installs_a_fresh_checkpoint(tmp_path, builder):
    output = tmp_path / "out"
    builder._publish_offline_checkpoint(_fresh_build(tmp_path), output)

    assert json.loads((output / "tiny_checkpoint.json").read_text()) == {"format_version": 99}
    assert not (tmp_path / "staging" / "checkpoint").exists()


def test_publish_replaces_a_stale_checkpoint_the_builder_owns(tmp_path, builder):
    output = tmp_path / "out"
    output.mkdir()
    (output / "tiny_checkpoint.json").write_text(json.dumps({"format_version": builder._CHECKPOINT_FORMAT_VERSION - 1}))
    (output / "transformer").mkdir()
    (output / "transformer" / "config.json").write_text("{}")

    builder._publish_offline_checkpoint(_fresh_build(tmp_path), output)

    assert json.loads((output / "tiny_checkpoint.json").read_text()) == {"format_version": 99}
    assert not (output / "transformer").exists()
    assert not output.with_name(output.name + ".stale").exists()


def test_publish_keeps_a_complete_checkpoint_published_first(tmp_path, builder):
    output = tmp_path / "out"
    _write_checkpoint(output, builder._CHECKPOINT_FORMAT_VERSION, offline=True)
    built = _fresh_build(tmp_path)

    builder._publish_offline_checkpoint(built, output)

    assert json.loads((output / "tiny_checkpoint.json").read_text()) == {
        "format_version": builder._CHECKPOINT_FORMAT_VERSION
    }
    assert built.exists()
    assert (tmp_path / "out.lock").is_file()


def test_publish_refuses_to_touch_a_foreign_directory(tmp_path, builder):
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep.txt").write_text("user data")
    (output / "tiny_checkpoint.json").write_text("not this builder's metadata")

    with pytest.raises(OSError):
        builder._publish_offline_checkpoint(_fresh_build(tmp_path), output)

    assert (output / "keep.txt").read_text() == "user data"
    assert (output / "tiny_checkpoint.json").read_text() == "not this builder's metadata"


def test_publish_leaves_pre_existing_sibling_directories_alone(tmp_path, builder):
    output = tmp_path / "out"
    output.mkdir()
    (output / "tiny_checkpoint.json").write_text(json.dumps({"format_version": builder._CHECKPOINT_FORMAT_VERSION - 1}))
    unrelated = tmp_path / "out.stale"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("user data")

    builder._publish_offline_checkpoint(_fresh_build(tmp_path), output)

    assert (unrelated / "keep.txt").read_text() == "user data"
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("out.stale-")]
