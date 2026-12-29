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
"""CPU tests for the tiny MiniCPM-o checkpoint builder's config shrink."""

import importlib.util
import sys
from pathlib import Path

import pytest

_BUILDER_PATH = Path(__file__).resolve().parents[2] / "tests/special_e2e/build_minicpmo_tiny_random.py"
_GENERATOR_PATH = Path(__file__).resolve().parents[2] / "tests/special_e2e/create_dummy_minicpmo_talker_data.py"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_builder():
    return _load_module("minicpmo_tiny_builder_under_test", _BUILDER_PATH)


def _load_generator():
    return _load_module("minicpmo_talker_data_generator_under_test", _GENERATOR_PATH)


def _source_config(**overrides) -> dict:
    """The source-checkpoint fields the shrink touches, plus merge siblings."""
    config = {
        "version": "4.5",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_window_layers": 36,
        "vocab_size": 151748,
        "query_num": 64,
        "stream_input": True,
        "init_tts": True,
        "audio_config": {
            "d_model": 1024,
            "encoder_layers": 24,
            "encoder_attention_heads": 16,
            "encoder_ffn_dim": 4096,
            "num_mel_bins": 80,
            "max_source_positions": 1500,
        },
        "vision_config": {
            "hidden_size": 1152,
            "num_hidden_layers": 27,
            "intermediate_size": 4304,
            "image_size": 980,
            "patch_size": 14,
        },
        "auto_map": {"AutoModel": "modeling_minicpmo.MiniCPMO"},
        "tts_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 20,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "max_position_embeddings": 4096,
            "num_audio_tokens": 6562,
            "num_text_tokens": 152064,
            "num_vq": 1,
            "llm_dim": 4096,
            "llm_hidden_size": 4096,
            "audio_bos_token_id": 151687,
            "text_eos_token_id": 151692,
            "normalize_projected_hidden": True,
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


def test_shrink_applies_overlays_and_keeps_siblings():
    builder = _load_builder()

    config = builder._shrink_config(_source_config())

    assert config["hidden_size"] == 256
    assert config["num_hidden_layers"] == 2
    assert config["init_tts"] is False
    # Sub-dicts merge; untouched siblings stay at source values.
    assert config["audio_config"]["num_mel_bins"] == 80
    assert config["audio_config"]["max_source_positions"] == 1500
    assert config["vision_config"]["hidden_size"] == 1152
    assert config["vision_config"]["image_size"] == 980
    # Pipeline routing and prompt-parity keys must survive the shrink.
    assert config["version"] == "4.5"
    assert config["stream_input"] is True
    assert config["query_num"] == 64
    assert config["auto_map"] == {"AutoModel": "modeling_minicpmo.MiniCPMO"}
    # The source dict is not mutated.
    assert _source_config()["hidden_size"] == 4096


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"hidden_size": 100}, "multiple of 128"),
        ({"num_attention_heads": 5}, "head_dim"),
        ({"audio_config": {"encoder_ffn_dim": 1025}}, "multiple of 4"),
        ({"audio_config": {"d_model": 250}}, "divisible by encoder_attention_heads"),
        ({"vision_config": {"image_size": 981}}, "divisible by patch_size"),
    ],
)
def test_validate_rejects_invariant_violations(override, match):
    """The cross-field invariants gate the finished config, not just the source."""
    builder = _load_builder()

    config = builder._shrink_config(_source_config())
    for key, value in override.items():
        if isinstance(value, dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value

    with pytest.raises(ValueError, match=match):
        builder._validate_tiny_config(config)


def test_shrink_output_passes_validation():
    """The unmodified shrink output satisfies every cross-field invariant."""
    builder = _load_builder()

    builder._validate_tiny_config(builder._shrink_config(_source_config()))


def test_shrink_fails_closed_on_missing_source_keys():
    builder = _load_builder()

    config = _source_config()
    del config["audio_config"]["encoder_ffn_dim"]
    with pytest.raises(KeyError, match="encoder_ffn_dim"):
        builder._shrink_config(config)


def test_thinker_shrink_leaves_the_tts_stage_unbuilt_and_untouched():
    builder = _load_builder()

    config = builder._shrink_config(_source_config())

    assert config["init_tts"] is False
    assert config["tts_config"] == _source_config()["tts_config"]


def test_talker_shrink_builds_the_tts_stage_at_the_thinker_width():
    builder = _load_builder()

    config = builder._shrink_config(_source_config(), "talker")

    assert config["init_tts"] is True
    # The thinker towers shrink exactly as in the thinker variant; the talker
    # shrinks to the same width, and projector_semantic's input (llm_dim)
    # follows the thinker hidden size it consumes.
    assert config["hidden_size"] == 256
    tts = config["tts_config"]
    assert tts["hidden_size"] == 256
    assert tts["llm_dim"] == config["hidden_size"]
    assert tts["intermediate_size"] == 512
    assert tts["num_hidden_layers"] == 2
    assert (tts["num_attention_heads"], tts["num_key_value_heads"]) == (4, 2)
    # Codec/text tables stay at the source values: the engine samples the
    # production codec vocabulary and emb_text must index every thinker token.
    assert tts["num_audio_tokens"] == 6562
    assert tts["num_vq"] == 1
    assert tts["num_text_tokens"] == 152064
    assert tts["max_position_embeddings"] == 4096
    assert tts["audio_bos_token_id"] == 151687
    # The thinker table is not mutated by the talker overlay.
    assert builder._overrides_for("thinker")["init_tts"] is False
    assert _source_config()["tts_config"]["hidden_size"] == 768
    with pytest.raises(ValueError, match="Unknown MiniCPM-o tiny variant"):
        builder._overrides_for("duplex")


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"llm_dim": 4096}, "must equal hidden_size"),
        ({"num_attention_heads": 3}, "divisible by num_attention_heads"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
        ({"num_vq": 2}, "num_vq"),
        ({"num_text_tokens": 1000}, "num_text_tokens"),
    ],
)
def test_talker_validate_rejects_invariant_violations(override, match):
    """The talker invariants gate the finished config, not just the source."""
    builder = _load_builder()

    config = builder._shrink_config(_source_config(), "talker")
    config["tts_config"].update(override)

    with pytest.raises(ValueError, match=match):
        builder._validate_tiny_config(config)


def test_talker_shrink_fails_closed_on_missing_tts_keys():
    builder = _load_builder()

    config = _source_config()
    del config["tts_config"]["llm_dim"]
    with pytest.raises(KeyError, match="llm_dim"):
        builder._shrink_config(config, "talker")


_TTS_TENSORS = (
    "tts.model.layers.0.self_attn.q_proj.weight",
    "tts.emb_text.weight",
    "tts.emb_code.0.weight",
    "tts.head_code.0.weight_g",
    "tts.projector_semantic.linear1.weight",
    "tts.projector_spk.linear1.weight",
)
_TTS_MODULES = ("tts.model", "tts.emb_text", "tts.emb_code", "tts.head_code", "tts.projector_semantic")
_THINKER_TENSORS = (
    "llm.embed_tokens.weight",
    "vpm.embeddings.class_embedding",
    "apm.encoder.layers.0.self_attn.k_proj.weight",
)


@pytest.mark.parametrize("missing", range(len(_TTS_MODULES)), ids=_TTS_MODULES)
def test_validate_tts_tensors_requires_every_module_the_adapter_reaches(missing):
    builder = _load_builder()
    tensors = list(_THINKER_TENSORS) + [name for index, name in enumerate(_TTS_TENSORS) if index != missing]

    with pytest.raises(ValueError, match="missing"):
        builder._validate_tts_tensors(tensors, init_tts=True)

    builder._validate_tts_tensors(list(_THINKER_TENSORS) + list(_TTS_TENSORS), init_tts=True)


def test_validate_tts_tensors_forbids_the_stage_in_the_thinker_checkpoint():
    builder = _load_builder()

    builder._validate_tts_tensors(list(_THINKER_TENSORS), init_tts=False)
    with pytest.raises(ValueError, match="must not carry TTS"):
        builder._validate_tts_tensors(list(_THINKER_TENSORS) + list(_TTS_TENSORS), init_tts=False)


def test_saved_tensor_names_reads_the_single_file_and_the_shard_index(tmp_path):
    import json

    import torch
    from safetensors.torch import save_file

    builder = _load_builder()

    save_file(
        {"tts.emb_text.weight": torch.zeros(1), "llm.embed_tokens.weight": torch.zeros(1)},
        tmp_path / "model.safetensors",
    )
    assert builder._saved_tensor_names(str(tmp_path)) == ["llm.embed_tokens.weight", "tts.emb_text.weight"]

    # The index wins over the single file, as for ``from_pretrained``, as long as its shard exists.
    shard = tmp_path / "model-00001-of-00002.safetensors"
    shard.write_bytes(b"")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {_TTS_TENSORS[0]: shard.name}}))
    assert builder._saved_tensor_names(str(tmp_path)) == [_TTS_TENSORS[0]]
    shard.unlink()
    with pytest.raises(ValueError, match="shards missing"):
        builder._saved_tensor_names(str(tmp_path))


def test_checkpoint_is_complete_requires_the_tts_stage_only_for_the_talker_variant(tmp_path):
    import torch
    from safetensors.torch import save_file

    builder = _load_builder()
    tmp_path.joinpath("config.json").write_text('{"init_tts": true}', encoding="utf-8")
    assert builder._checkpoint_is_complete(tmp_path) is False

    save_file({name: torch.zeros(1) for name in _THINKER_TENSORS}, tmp_path / "model.safetensors")

    # The thinker predicate is the base one: weights plus a JSON-object config.
    assert builder._checkpoint_is_complete(tmp_path) is True
    assert builder._checkpoint_is_complete(tmp_path, "thinker") is True
    # The same directory is no talker checkpoint: the adapter cannot load the stage.
    assert builder._checkpoint_is_complete(tmp_path, "talker") is False

    save_file({name: torch.zeros(1) for name in (*_THINKER_TENSORS, *_TTS_TENSORS)}, tmp_path / "model.safetensors")
    assert builder._checkpoint_is_complete(tmp_path, "talker") is True

    # A malformed weight file is fail-closed for the talker, never an error.
    (tmp_path / "model.safetensors").write_bytes(b"not safetensors")
    assert builder._checkpoint_is_complete(tmp_path, "talker") is False


def test_saved_tensor_names_fails_closed_on_a_malformed_shard_index(tmp_path):
    import json

    import torch
    from safetensors.torch import save_file

    builder = _load_builder()
    tmp_path.joinpath("config.json").write_text('{"init_tts": true}', encoding="utf-8")
    save_file({name: torch.zeros(1) for name in (*_THINKER_TENSORS, *_TTS_TENSORS)}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": None}), encoding="utf-8")

    # The index wins over the single file, as it does for ``from_pretrained``; a malformed one is
    # a ValueError for the reader and an absent stage for the talker gate.
    with pytest.raises(ValueError, match="weight_map"):
        builder._saved_tensor_names(str(tmp_path))
    assert builder._checkpoint_is_complete(tmp_path, "talker") is False
    for malformed in (b"[]", b"null"):
        (tmp_path / "model.safetensors.index.json").write_bytes(malformed)
        with pytest.raises(ValueError, match="JSON object"):
            builder._saved_tensor_names(str(tmp_path))
        assert builder._checkpoint_is_complete(tmp_path, "talker") is False


def test_drop_stale_shard_layout_removes_only_the_sharded_files(tmp_path):
    import json

    builder = _load_builder()
    for name in (
        "model.safetensors",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "config.json",
    ):
        tmp_path.joinpath(name).write_bytes(b"x")
    tmp_path.joinpath("model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")

    builder._drop_stale_shard_layout(str(tmp_path))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json", "model.safetensors"]
    # A single-file checkpoint has nothing to drop and is left untouched.
    builder._drop_stale_shard_layout(str(tmp_path))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json", "model.safetensors"]


def test_talker_data_generator_publishes_each_split_by_rename(tmp_path, monkeypatch):
    import pandas as pd

    generator = _load_generator()
    real_to_parquet = pd.DataFrame.to_parquet
    writes = []

    def interrupted_to_parquet(self, path, *args, **kwargs):
        writes.append(Path(path).name)
        if len(writes) == 2:
            raise OSError("interrupted")
        return real_to_parquet(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted_to_parquet)
    with pytest.raises(OSError, match="interrupted"):
        generator.build(tmp_path)
    # The finished split is under its final name; nothing half-written is.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["train.parquet"]

    monkeypatch.setattr(pd.DataFrame, "to_parquet", real_to_parquet)
    generator.build(tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["train.parquet", "validation.parquet"]


def test_talker_data_generator_writers_do_not_share_a_temporary(tmp_path, monkeypatch):
    import pandas as pd

    generator = _load_generator()
    real_to_parquet = pd.DataFrame.to_parquet
    temporaries = []

    def recording_to_parquet(self, path, *args, **kwargs):
        temporaries.append(Path(path))
        return real_to_parquet(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", recording_to_parquet)
    generator.build(tmp_path)
    generator.build(tmp_path)
    # Four writes, four distinct temporaries, none left behind.
    assert len(temporaries) == 4 and len(set(temporaries)) == 4
    assert not any(path.suffix == ".tmp" for path in tmp_path.iterdir())
