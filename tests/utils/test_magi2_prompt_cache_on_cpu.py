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
"""CPU unit tests for the standalone MAGI-2 §4.4 offline prompt-embedding cache."""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import types
import weakref
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_MODULE_PATH = Path(__file__).resolve().parents[2] / "verl_omni/utils/dataset/magi2_prompt_cache.py"


def _load_cache_module():
    try:
        import verl_omni.utils.dataset.magi2_prompt_cache as mod

        return mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("magi2_prompt_cache_under_test", _MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


cache_mod = _load_cache_module()

PromptCacheCorruptionError = cache_mod.PromptCacheCorruptionError
PromptCacheError = cache_mod.PromptCacheError
PromptCacheMismatchError = cache_mod.PromptCacheMismatchError
PromptCacheMissingError = cache_mod.PromptCacheMissingError
PromptCacheSample = cache_mod.PromptCacheSample
PromptEmbeddingCacheReader = cache_mod.PromptEmbeddingCacheReader
PromptEmbeddingCacheWriter = cache_mod.PromptEmbeddingCacheWriter
PromptEncoderSpec = cache_mod.PromptEncoderSpec
EncodedPrompt = cache_mod.EncodedPrompt
Magi2TextEncoderAdapter = cache_mod.Magi2TextEncoderAdapter
build_prompt_embeds_mask = cache_mod.build_prompt_embeds_mask
build_spec_from_model_dir = cache_mod.build_spec_from_model_dir
compute_config_digest = cache_mod.compute_config_digest
compute_reference_digest = cache_mod.compute_reference_digest
produce_prompt_embedding_cache = cache_mod.produce_prompt_embedding_cache
resolve_model_revision = cache_mod.resolve_model_revision
sha256_file = cache_mod.sha256_file
sha256_text = cache_mod.sha256_text


class _TinyDeterministicEncoder:
    """Lightweight CPU mock matching the MAGI-2 prefix+prompt-suffix contract."""

    def __init__(self, hidden_size: int = 16, dtype: torch.dtype = torch.bfloat16) -> None:
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.calls: list[tuple[str, list[dict[str, Any]] | None]] = []
        torch.manual_seed(42)
        self._embed_table = torch.randn(512, hidden_size, dtype=torch.float32)
        self._proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self._proj.weight.copy_(torch.eye(hidden_size) * 0.5 + 0.01 * torch.randn(hidden_size, hidden_size))

    def _tokenize(self, prompt: str, groups: list[dict[str, Any]] | None) -> tuple[list[int], int]:
        prefix = [10, 11, 12]
        if groups:
            prefix.extend([20 + len(groups), 21])
        prompt_ids = [100 + (ord(ch) % 200) for ch in prompt]
        # Mirror MAGI-2 build_inputs trailing <|im_end|> token after prompt suffix.
        return prefix + prompt_ids + [13], len(prefix)

    def encode_with_inputs(self, prompt: str, groups: list[dict[str, Any]] | None = None) -> EncodedPrompt:
        self.calls.append((prompt, groups))
        all_ids, prompt_start = self._tokenize(prompt, groups)
        input_ids = torch.tensor([all_ids], dtype=torch.int64)
        attention_mask = torch.ones((1, len(all_ids)), dtype=torch.int64)
        with torch.inference_mode():
            hidden = self._proj(self._embed_table[input_ids[0]])
            # Mirror Magi2TextEncoder.encode slicing from prompt_start onward.
            features = hidden[prompt_start:].to(device="cpu", dtype=self.dtype).contiguous()
        return EncodedPrompt(
            prompt_embeds=features,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=prompt_start,
            prompt_embeds_mask=torch.ones((features.shape[0],), dtype=torch.bool),
            prompt_sha256=sha256_text(prompt),
            reference_digest=compute_reference_digest(groups) if groups else None,
        )


def _make_spec(hidden_size: int = 16, dtype: str = "bfloat16", **overrides: Any) -> PromptEncoderSpec:
    defaults: dict[str, Any] = {
        "model_id": "Qwen/Qwen3.5-27B",
        "encoder_revision": "rev-enc-0001",
        "tokenizer_revision": "rev-tok-0001",
        "config_digest": "a" * 64,
        "feature_layer": 61,
        "hidden_size": hidden_size,
        "dtype": dtype,
    }
    defaults.update(overrides)
    return PromptEncoderSpec(**defaults)


def _fixed_samples() -> list[PromptCacheSample]:
    return [
        PromptCacheSample(sample_id="clip-001", prompt="A runner sprints"),
        PromptCacheSample(
            sample_id="clip/002 with spaces",
            prompt="Rain hits glass",
            groups=[{"audio": "/tmp/rain.wav"}],
        ),
        PromptCacheSample(sample_id="clip-003", prompt="Hi!"),
    ]


def test_roundtrip_and_uncached_parity(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()
    cache_dir = tmp_path / "cache"

    # Reference uncached outputs.
    uncached = {sample.sample_id: encoder.encode_with_inputs(sample.prompt, sample.groups) for sample in samples}
    encoder.calls.clear()

    manifest_path = produce_prompt_embedding_cache(cache_dir, spec, samples, encoder, verify_roundtrip=True)
    assert manifest_path.is_file()
    assert len(encoder.calls) == len(samples)

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert len(reader) == len(samples)
    assert reader.sample_ids == tuple(sorted(s.sample_id for s in samples))
    assert reader.validate_all() == len(samples)

    for sample in samples:
        assert sample.sample_id in reader
        ref = uncached[sample.sample_id]
        cached = reader.read(
            sample.sample_id,
            expected_input_ids=ref.input_ids,
            expected_attention_mask=ref.attention_mask,
            expected_prompt=sample.prompt,
            expected_prompt_start=ref.prompt_start,
            expected_reference_digest=sample.reference_digest,
        )
        # Exact MAGI-2 contract shapes & dtypes.
        expected_len = ref.prompt_embeds.shape[0]
        assert cached.prompt_embeds.shape == (1, expected_len, 16)
        assert cached.prompt_embeds.dtype == torch.bfloat16
        assert cached.prompt_embeds_mask.shape == (1, expected_len)
        assert cached.prompt_embeds_mask.dtype == torch.bool
        assert bool(cached.prompt_embeds_mask.all().item())
        assert cached.input_ids.shape == ref.input_ids.shape
        assert cached.attention_mask.shape == ref.attention_mask.shape
        assert cached.prompt_start == ref.prompt_start

        # Exact bitwise parity against uncached encoding.
        torch.testing.assert_close(cached.prompt_embeds, ref.prompt_embeds.unsqueeze(0), rtol=0, atol=0)
        assert torch.equal(cached.input_ids, ref.input_ids)
        assert torch.equal(cached.attention_mask, ref.attention_mask)
        assert set(cached.to_training_dict().keys()) == {"prompt_embeds", "prompt_embeds_mask"}

    # Returned tensors must be isolated copies (mutating caller copy does not affect cache).
    first_read = reader.read("clip-001")
    first_read.prompt_embeds.zero_()
    second_read = reader.read("clip-001")
    torch.testing.assert_close(
        second_read.prompt_embeds,
        uncached["clip-001"].prompt_embeds.unsqueeze(0),
        rtol=0,
        atol=0,
    )


def test_read_batch_right_padding_and_mask(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()
    cache_dir = tmp_path / "cache"
    produce_prompt_embedding_cache(cache_dir, spec, samples, encoder)

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    batch = reader.read_batch([s.sample_id for s in samples])
    expected_lengths = [reader.read(s.sample_id).prompt_embeds.shape[1] for s in samples]
    max_len = max(expected_lengths)

    assert batch.prompt_embeds.shape == (len(samples), max_len, 16)
    assert batch.prompt_embeds.dtype == torch.bfloat16
    assert batch.prompt_embeds_mask.shape == (len(samples), max_len)
    assert batch.prompt_embeds_mask.dtype == torch.bool
    for idx, seq_len in enumerate(expected_lengths):
        assert bool(batch.prompt_embeds_mask[idx, :seq_len].all().item())
        assert not bool(batch.prompt_embeds_mask[idx, seq_len:].any().item())
        assert bool((batch.prompt_embeds[idx, seq_len:] == 0).all().item())

    padded = reader.read("clip-003", pad_to_length=max_len + 4)
    assert padded.prompt_embeds.shape == (1, max_len + 4, 16)
    assert padded.prompt_embeds_mask.shape == (1, max_len + 4)
    short_len = expected_lengths[2]
    assert bool(padded.prompt_embeds_mask[0, :short_len].all().item())
    assert not bool(padded.prompt_embeds_mask[0, short_len:].any().item())

    with pytest.raises(PromptCacheMismatchError, match="pad_to_length"):
        reader.read("clip-001", pad_to_length=1)


def test_build_prompt_embeds_mask_helper() -> None:
    mask = build_prompt_embeds_mask(3, pad_to_length=5)
    assert mask.shape == (1, 5)
    assert mask.dtype == torch.bool
    assert mask.tolist() == [[True, True, True, False, False]]

    with pytest.raises(PromptCacheMismatchError):
        build_prompt_embeds_mask(4, pad_to_length=2)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("model_id", "Qwen/Qwen3.5-9B"),
        ("encoder_revision", "rev-enc-stale"),
        ("tokenizer_revision", "rev-tok-stale"),
        ("config_digest", "b" * 64),
        ("feature_layer", 60),
        ("hidden_size", 32),
        ("dtype", "float32"),
        ("prompt_template_digest", "c" * 64),
        ("extra", {"sdpa_backend": "flash"}),
    ],
)
def test_rejects_stale_or_mismatched_spec_on_open(tmp_path: Path, field_name: str, bad_value: Any) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "cache"
    produce_prompt_embedding_cache(cache_dir, spec, _fixed_samples()[:1], encoder)

    mismatched = replace(spec, **{field_name: bad_value})
    with pytest.raises(PromptCacheMismatchError, match=field_name):
        PromptEmbeddingCacheReader.open(cache_dir, mismatched)


def test_rejects_mismatched_sample_bindings(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()
    cache_dir = tmp_path / "cache"
    produce_prompt_embedding_cache(cache_dir, spec, samples, encoder)

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    ref = encoder.encode_with_inputs(samples[0].prompt, samples[0].groups)

    with pytest.raises(PromptCacheMissingError):
        reader.read("does-not-exist")

    # Wrong input_ids (same length, different token)
    bad_ids = ref.input_ids.clone()
    bad_ids[0, -2] += 1
    with pytest.raises(PromptCacheMismatchError, match="input_ids"):
        reader.read(samples[0].sample_id, expected_input_ids=bad_ids)

    # Wrong attention_mask (bit flipped)
    bad_mask = ref.attention_mask.clone()
    bad_mask[0, 0] = 0
    with pytest.raises(PromptCacheMismatchError, match="attention_mask"):
        reader.read(samples[0].sample_id, expected_attention_mask=bad_mask)

    # Non-binary attention_mask
    non_binary_mask = ref.attention_mask.clone()
    non_binary_mask[0, 0] = 2
    with pytest.raises(PromptCacheMismatchError, match="strictly 0 or 1"):
        reader.read(samples[0].sample_id, expected_attention_mask=non_binary_mask)

    # Wrong prompt text / digest
    with pytest.raises(PromptCacheMismatchError, match="prompt_sha256"):
        reader.read(samples[0].sample_id, expected_prompt="Different prompt")

    # Wrong prompt_start
    with pytest.raises(PromptCacheMismatchError, match="prompt_start"):
        reader.read(samples[0].sample_id, expected_prompt_start=ref.prompt_start + 1)

    # Wrong reference_digest
    with pytest.raises(PromptCacheMismatchError, match="reference_digest"):
        reader.read(samples[1].sample_id, expected_reference_digest=compute_reference_digest([{"audio": "other.wav"}]))


def test_rejects_corrupted_or_tampered_shard_and_manifest(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()[:2]
    cache_dir = tmp_path / "cache"
    produce_prompt_embedding_cache(cache_dir, spec, samples, encoder)

    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shard0 = cache_dir / manifest["entries"]["clip-001"]["file"]
    shard1 = cache_dir / manifest["entries"]["clip/002 with spaces"]["file"]
    orig_shard0_bytes = shard0.read_bytes()

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)

    # 1. Bit-flip corruption caught by SHA-256 checksum.
    corrupted = bytearray(orig_shard0_bytes)
    corrupted[-1] ^= 0xFF
    shard0.write_bytes(bytes(corrupted))
    with pytest.raises(PromptCacheCorruptionError, match="Checksum mismatch"):
        reader.read("clip-001")

    # Restore shard0.
    shard0.write_bytes(orig_shard0_bytes)
    assert reader.read("clip-001").sample_id == "clip-001"

    # 2. Swapped shards caught even when checksum verification is skipped (sample_id metadata mismatch).
    orig_shard1_bytes = shard1.read_bytes()
    shard0.write_bytes(orig_shard1_bytes)
    with pytest.raises(PromptCacheMismatchError, match="sample_id"):
        reader.read("clip-001", verify_checksum=False)
    shard0.write_bytes(orig_shard0_bytes)

    # 3. Corrupted tensor dtype inside shard caught even without checksum verification.
    with safe_open(str(shard0), framework="pt", device="cpu") as handle:
        meta = dict(handle.metadata() or {})
        tensors = {k: handle.get_tensor(k) for k in handle.keys()}
    bad_tensors = dict(tensors)
    bad_tensors["prompt_embeds"] = tensors["prompt_embeds"].to(dtype=torch.float32)
    save_file(bad_tensors, str(shard0), metadata=meta)
    with pytest.raises(PromptCacheCorruptionError, match="dtype"):
        reader.read("clip-001", verify_checksum=False)

    # 4. Non-finite value inside shard caught even without checksum verification.
    nan_tensors = dict(tensors)
    nan_embeds = tensors["prompt_embeds"].clone()
    nan_embeds[0, 0] = float("nan")
    nan_tensors["prompt_embeds"] = nan_embeds
    save_file(nan_tensors, str(shard0), metadata=meta)
    with pytest.raises(PromptCacheCorruptionError, match="non-finite"):
        reader.read("clip-001", verify_checksum=False)

    # 5. Tampered shape inside shard caught even without checksum verification.
    shape_tensors = dict(tensors)
    shape_tensors["prompt_embeds"] = tensors["prompt_embeds"][:, :8].contiguous()
    save_file(shape_tensors, str(shard0), metadata=meta)
    with pytest.raises(PromptCacheCorruptionError, match="hidden_size"):
        reader.read("clip-001", verify_checksum=False)

    # 6. Extra unexpected tensor key inside shard rejected.
    extra_tensors = dict(tensors)
    extra_tensors["rogue"] = torch.zeros(1)
    save_file(extra_tensors, str(shard0), metadata=meta)
    with pytest.raises(PromptCacheCorruptionError, match="Unexpected tensor keys"):
        reader.read("clip-001", verify_checksum=False)

    # 7. Restore shard0 and tamper manifest spec_digest -> rejected on open.
    shard0.write_bytes(orig_shard0_bytes)
    bad_manifest = dict(manifest)
    bad_manifest["spec_digest"] = "0" * 64
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(PromptCacheCorruptionError, match="spec_digest"):
        PromptEmbeddingCacheReader.open(cache_dir, spec)

    # 8. Path traversal in manifest rejected on open.
    traversal_manifest = json.loads(json.dumps(manifest))
    traversal_manifest["entries"]["clip-001"]["file"] = "../escape.safetensors"
    manifest_path.write_text(json.dumps(traversal_manifest), encoding="utf-8")
    with pytest.raises(PromptCacheCorruptionError, match="escapes cache directory"):
        PromptEmbeddingCacheReader.open(cache_dir, spec)

    # 9. Schema version mismatch rejected on open.
    schema_manifest = json.loads(json.dumps(manifest))
    schema_manifest["schema_version"] = 999
    manifest_path.write_text(json.dumps(schema_manifest), encoding="utf-8")
    with pytest.raises(PromptCacheMismatchError, match="schema_version"):
        PromptEmbeddingCacheReader.open(cache_dir, spec)


def test_writer_rejects_bad_inputs_and_duplicates(tmp_path: Path) -> None:
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "cache"
    with PromptEmbeddingCacheWriter(cache_dir, spec) as writer:
        good = EncodedPrompt(
            prompt_embeds=torch.ones((4, 16), dtype=torch.bfloat16),
            input_ids=torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64),
            attention_mask=torch.ones((6,), dtype=torch.int64),
            prompt_start=2,
        )
        writer.write_entry("s1", good, prompt="hello")

        with pytest.raises(PromptCacheError, match="Duplicate sample_id"):
            writer.write_entry("s1", good, prompt="hello")

        with pytest.raises(PromptCacheError, match="non-finite"):
            bad = replace(good, prompt_embeds=torch.tensor([[float("inf")] * 16], dtype=torch.bfloat16))
            writer.write_entry("s_inf", bad)

        with pytest.raises(PromptCacheError, match="tail length"):
            too_long = replace(good, prompt_embeds=torch.ones((5, 16), dtype=torch.bfloat16))
            writer.write_entry("s_long", too_long)

    # Non-empty dir rejected unless overwrite=True.
    with pytest.raises(PromptCacheError, match="non-empty"):
        PromptEmbeddingCacheWriter(cache_dir, spec)


def test_config_digest_and_magi2_encoder_adapter(tmp_path: Path) -> None:
    model_dir = tmp_path / "qwen35"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"hidden_size": 5120, "num_hidden_layers": 64}\n', encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text('{"bos_token": null}\n', encoding="utf-8")

    spec1 = build_spec_from_model_dir(
        model_dir,
        encoder_revision="hf-rev-1",
        tokenizer_revision="tok-rev-1",
        hidden_size=16,
    )
    digest_before = compute_config_digest(model_dir)
    assert spec1.config_digest == digest_before

    # Changing tokenizer_config.json changes config_digest.
    (model_dir / "tokenizer_config.json").write_text('{"bos_token": "<|im_start|>"}\n', encoding="utf-8")
    assert compute_config_digest(model_dir) != digest_before

    # Adapter calls build_inputs() once and wraps Magi2TextEncoder interface.
    class _FakeMagi2TextEncoder:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.build_calls = 0

        def build_inputs(self, prompt: str, groups: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], int]:
            self.build_calls += 1
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64),
                "attention_mask": torch.ones((1, 6), dtype=torch.int64),
            }, 2

        def _embed(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            seq = inputs["input_ids"].shape[1]
            return torch.ones((1, seq, 16), dtype=torch.bfloat16), torch.arange(seq).unsqueeze(0)

        def encode_prepared(self, features: dict[str, Any]) -> torch.Tensor:
            start = features["prompt_start"]
            return features["inputs_embeds"][0, start:].to(device="cpu", dtype=torch.bfloat16)

    fake = _FakeMagi2TextEncoder()
    adapter = Magi2TextEncoderAdapter(fake)
    encoded = adapter.encode_with_inputs("test prompt", groups=[{"image": "a.png"}])
    assert fake.build_calls == 1
    assert encoded.prompt_embeds.shape == (4, 16)
    assert encoded.prompt_embeds.dtype == torch.bfloat16
    assert encoded.prompt_start == 2
    assert encoded.prompt_embeds_mask is not None and encoded.prompt_embeds_mask.dtype == torch.bool
    assert encoded.reference_digest == compute_reference_digest([{"image": "a.png"}])
    assert encoded.prompt_sha256 == sha256_text("test prompt")


def test_spec_rejects_empty_revisions_and_preserves_bool_attention_mask(tmp_path: Path) -> None:
    with pytest.raises(PromptCacheError, match="encoder_revision"):
        _make_spec(encoder_revision="   ")
    with pytest.raises(PromptCacheError, match="tokenizer_revision"):
        _make_spec(tokenizer_revision="")
    with pytest.raises(PromptCacheError, match="config_digest"):
        _make_spec(config_digest="")
    with pytest.raises(PromptCacheError, match="dtype"):
        _make_spec(dtype="int8")

    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "bool_mask_cache"
    bool_mask = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    encoded = EncodedPrompt(
        prompt_embeds=torch.arange(32, dtype=torch.bfloat16).reshape(2, 16),
        input_ids=torch.tensor([[1, 2, 3, 4, 0]], dtype=torch.int64),
        attention_mask=bool_mask,
        prompt_start=2,
    )
    with PromptEmbeddingCacheWriter(cache_dir, spec) as writer:
        writer.write_entry("bool-1", encoded, prompt="ab")

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    loaded = reader.read("bool-1", expected_attention_mask=bool_mask)
    assert loaded.attention_mask.dtype == torch.bool
    assert torch.equal(loaded.attention_mask, bool_mask)
    assert loaded.prompt_embeds.shape == (1, 2, 16)
    assert loaded.prompt_embeds_mask.shape == (1, 2)
    assert loaded.prompt_embeds_mask.dtype == torch.bool
    torch.testing.assert_close(loaded.prompt_embeds, encoded.prompt_embeds.unsqueeze(0), rtol=0, atol=0)


def test_sdpa_backend_persisted_and_validated(tmp_path: Path) -> None:
    with pytest.raises(PromptCacheError, match="sdpa_backend"):
        _make_spec(sdpa_backend="   ")

    spec = _make_spec(hidden_size=16, sdpa_backend="cudnn")
    cache_dir = tmp_path / "sdpa_cache"
    encoded = EncodedPrompt(
        prompt_embeds=torch.ones((2, 16), dtype=torch.bfloat16),
        input_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
        attention_mask=torch.ones((1, 3), dtype=torch.int64),
        prompt_start=1,
    )
    with PromptEmbeddingCacheWriter(cache_dir, spec) as writer:
        writer.write_entry("s1", encoded, prompt="hi")

    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["binding"]["sdpa_backend"] == "cudnn"

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert reader.spec.sdpa_backend == "cudnn"

    with pytest.raises(PromptCacheMismatchError, match="sdpa_backend"):
        PromptEmbeddingCacheReader.open(cache_dir, replace(spec, sdpa_backend="flash"))
    with pytest.raises(PromptCacheMismatchError, match="sdpa_backend"):
        PromptEmbeddingCacheReader.open(cache_dir, replace(spec, sdpa_backend=None))


def test_resolve_model_revision_and_auto_spec(tmp_path: Path) -> None:
    sha_hf = "a" * 40
    snap_dir = tmp_path / "hub" / "models--Qwen--Qwen3.5-27B" / "snapshots" / sha_hf
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text('{"hidden_size": 5120}\n', encoding="utf-8")
    (snap_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")

    # Direct HF snapshot layout
    assert resolve_model_revision(snap_dir) == sha_hf

    # Symlink pointing into HF snapshot layout
    link_dir = tmp_path / "model_link"
    link_dir.symlink_to(snap_dir)
    assert resolve_model_revision(link_dir) == sha_hf

    # Auto-resolved spec from snapshot directory with sdpa_backend
    spec = build_spec_from_model_dir(snap_dir, hidden_size=16, sdpa_backend="cudnn")
    assert spec.encoder_revision == sha_hf
    assert spec.tokenizer_revision == sha_hf
    assert spec.sdpa_backend == "cudnn"

    # Git checkout: detached HEAD
    sha_git = "b" * 40
    git_repo = tmp_path / "git_model"
    (git_repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (git_repo / ".git" / "HEAD").write_text(f"{sha_git}\n", encoding="utf-8")
    assert resolve_model_revision(git_repo) == sha_git

    # Git checkout: symbolic ref -> loose ref
    sha_main = "c" * 40
    (git_repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_repo / ".git" / "refs" / "heads" / "main").write_text(f"{sha_main}\n", encoding="utf-8")
    assert resolve_model_revision(git_repo) == sha_main

    # Git checkout: symbolic ref -> packed-refs
    sha_packed = "d" * 40
    (git_repo / ".git" / "refs" / "heads" / "main").unlink()
    (git_repo / ".git" / "packed-refs").write_text(f"# pack-refs\n{sha_packed} refs/heads/main\n", encoding="utf-8")
    assert resolve_model_revision(git_repo) == sha_packed

    # Plain directory falls back or raises clearly
    plain_dir = tmp_path / "plain_model"
    plain_dir.mkdir()
    assert resolve_model_revision(plain_dir, fallback_revision="manual-rev") == "manual-rev"
    with pytest.raises(PromptCacheError, match="Could not resolve model revision"):
        resolve_model_revision(plain_dir)


def test_adapter_resolves_module_level_reference_sdpa_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, Any]] = []

    mod = types.ModuleType("_fake_magi2_encoder_mod")

    @contextmanager
    def _reference_sdpa_backend(device: torch.device):
        events.append(("enter", device))
        try:
            yield
        finally:
            events.append(("exit", device))

    mod._reference_sdpa_backend = _reference_sdpa_backend  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    class _EncoderWithoutMethod:
        def __init__(self) -> None:
            self.device = torch.device("cpu")

        def build_inputs(self, prompt: str, groups: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], int]:
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
                "attention_mask": torch.ones((1, 4), dtype=torch.int64),
            }, 1

        def _embed(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            assert events == [("enter", self.device)]
            seq = inputs["input_ids"].shape[1]
            return torch.ones((1, seq, 16), dtype=torch.bfloat16), torch.arange(seq).unsqueeze(0)

        def encode_prepared(self, features: dict[str, Any]) -> torch.Tensor:
            assert events == [("enter", self.device), ("exit", self.device)]
            return features["inputs_embeds"][0, features["prompt_start"] :].to(device="cpu", dtype=torch.bfloat16)

    _EncoderWithoutMethod.__module__ = mod.__name__
    fake = _EncoderWithoutMethod()
    assert not hasattr(fake, "_reference_sdpa_backend")
    encoded = Magi2TextEncoderAdapter(fake).encode_with_inputs("hello")
    assert events == [("enter", fake.device), ("exit", fake.device)]
    assert encoded.prompt_embeds.shape == (3, 16)

    # Subclass defined in another module still resolves _reference_sdpa_backend via MRO.
    sub_mod = types.ModuleType("_fake_magi2_encoder_submod")
    monkeypatch.setitem(sys.modules, sub_mod.__name__, sub_mod)

    class _EncoderSubclass(_EncoderWithoutMethod):
        pass

    _EncoderSubclass.__module__ = sub_mod.__name__
    events.clear()
    sub_fake = _EncoderSubclass()
    encoded_sub = Magi2TextEncoderAdapter(sub_fake).encode_with_inputs("hello subclass")
    assert events == [("enter", sub_fake.device), ("exit", sub_fake.device)]
    assert encoded_sub.prompt_embeds.shape == (3, 16)


def test_streaming_verify_roundtrip_releases_prior_tensors(tmp_path: Path) -> None:
    refs: list[weakref.ReferenceType[torch.Tensor]] = []

    class _WeakrefCheckingEncoder:
        def encode_with_inputs(self, prompt: str, groups: list[dict[str, Any]] | None = None) -> EncodedPrompt:
            gc.collect()
            for idx, ref in enumerate(refs):
                assert ref() is None, f"Prior prompt_embeds tensor {idx} was retained before encoding {prompt!r}"
            embeds = torch.full((3, 16), float(len(refs) + 1), dtype=torch.bfloat16)
            refs.append(weakref.ref(embeds))
            return EncodedPrompt(
                prompt_embeds=embeds,
                input_ids=torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64),
                attention_mask=torch.ones((1, 5), dtype=torch.int64),
                prompt_start=1,
                prompt_embeds_mask=torch.ones((3,), dtype=torch.bool),
                prompt_sha256=sha256_text(prompt),
                reference_digest=compute_reference_digest(groups) if groups else None,
            )

    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = [PromptCacheSample(sample_id=f"s-{i}", prompt=f"prompt {i}") for i in range(4)]
    cache_dir = tmp_path / "streaming_cache"

    produce_prompt_embedding_cache(cache_dir, spec, samples, _WeakrefCheckingEncoder(), verify_roundtrip=True)
    assert len(refs) == len(samples)
    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert len(reader) == len(samples)
    for idx, sample in enumerate(samples):
        loaded = reader.read(sample.sample_id, expected_prompt=sample.prompt)
        assert bool((loaded.prompt_embeds == float(idx + 1)).all().item())


def test_overwrite_is_non_destructive_and_cleans_superseded_shards(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()
    cache_dir = tmp_path / "cache"
    entries_dir = cache_dir / "entries"

    produce_prompt_embedding_cache(cache_dir, spec, samples, encoder)
    old_manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    old_files = {p.name for p in entries_dir.iterdir()}
    assert len(old_files) == len(samples)

    # (a) Mid-build exception during overwrite=True preserves prior cache and leaks no staged shards.
    with pytest.raises(RuntimeError, match="boom"):
        with PromptEmbeddingCacheWriter(cache_dir, spec, overwrite=True) as writer:
            enc0 = encoder.encode_with_inputs(samples[0].prompt, samples[0].groups)
            writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)
            assert len({p.name for p in entries_dir.iterdir()}) == len(old_files) + 1
            raise RuntimeError("boom")

    assert {p.name for p in entries_dir.iterdir()} == old_files
    assert json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8")) == old_manifest
    reader_after_fail = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert reader_after_fail.validate_all() == len(samples)

    # (b) A reader opened before finalize() keeps reading old shards while rebuild writes new ones.
    old_reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    new_samples = [
        PromptCacheSample(sample_id="clip-001", prompt="Updated runner prompt"),
        PromptCacheSample(sample_id="clip-004", prompt="Brand new prompt"),
    ]
    with PromptEmbeddingCacheWriter(cache_dir, spec, overwrite=True) as writer:
        enc_new_0 = encoder.encode_with_inputs(new_samples[0].prompt, new_samples[0].groups)
        first_rec = writer.write_entry(new_samples[0].sample_id, enc_new_0, prompt=new_samples[0].prompt)
        # Intra-build overwrite replaces clip-001 and must clean up first_rec on finalize().
        enc_new_0_v2 = encoder.encode_with_inputs("Final runner prompt", new_samples[0].groups)
        writer.write_entry(
            new_samples[0].sample_id,
            enc_new_0_v2,
            prompt="Final runner prompt",
            allow_overwrite_entry=True,
        )
        enc_new_1 = encoder.encode_with_inputs(new_samples[1].prompt, new_samples[1].groups)
        writer.write_entry(new_samples[1].sample_id, enc_new_1, prompt=new_samples[1].prompt)

        # Old reader still reads pre-overwrite entries cleanly before finalize().
        assert old_reader.validate_all() == len(samples)
        old_clip1 = old_reader.read("clip-001", expected_prompt=samples[0].prompt)
        assert old_clip1.sample_id == "clip-001"
        writer.finalize()

    # (c) After finalize(), superseded old shards and intra-build replaced shard are deleted.
    new_manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_new_files = {Path(rec["file"]).name for rec in new_manifest["entries"].values()}
    assert {p.name for p in entries_dir.iterdir()} == expected_new_files
    assert not (cache_dir / first_rec["file"]).exists()
    assert not (old_files & expected_new_files)
    new_reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert new_reader.sample_ids == ("clip-001", "clip-004")
    assert new_reader.validate_all() == 2


def test_resolve_model_revision_prefers_fallback_over_hub_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def _make_stub(exc: Exception | None = None, sha: str = "f" * 40) -> types.ModuleType:
        stub = types.ModuleType("huggingface_hub")

        class _FakeHfApi:
            def model_info(self, model_id: str) -> Any:
                calls.append(model_id)
                if exc is not None:
                    raise exc
                return types.SimpleNamespace(sha=sha)

        stub.HfApi = _FakeHfApi  # type: ignore[attr-defined]
        return stub

    monkeypatch.setitem(sys.modules, "huggingface_hub", _make_stub(sha="f" * 40))
    assert (
        resolve_model_revision(
            "nonexistent-org/nonexistent-model-xyz",
            fallback_revision="explicit-rev",
            allow_hub_lookup=True,
        )
        == "explicit-rev"
    )
    assert calls == []

    monkeypatch.setitem(sys.modules, "huggingface_hub", _make_stub(exc=RuntimeError("hub down")))
    assert (
        resolve_model_revision(
            "nonexistent-org/nonexistent-model-xyz",
            fallback_revision="explicit-rev",
            allow_hub_lookup=True,
        )
        == "explicit-rev"
    )
    assert calls == []


def test_conflicting_reference_digest_and_deep_copied_extra(tmp_path: Path) -> None:
    spec = _make_spec(hidden_size=16, extra={"nested": {"backend": "cudnn", "items": [1, 2]}})
    cache_dir = tmp_path / "extra_cache"

    raw_extra: dict[str, Any] = {"nested": {"k": "v1"}}
    spec_from_raw = _make_spec(hidden_size=16, extra=raw_extra)
    raw_extra["nested"]["k"] = "mutated-raw"
    assert spec_from_raw.extra["nested"]["k"] == "v1"

    exported = spec.to_dict()
    exported["extra"]["nested"]["backend"] = "mutated-export"
    assert spec.extra["nested"]["backend"] == "cudnn"

    expected_binding = spec.to_dict()
    expected_digest = spec.digest()
    clean_spec = PromptEncoderSpec.from_dict(expected_binding)

    with PromptEmbeddingCacheWriter(cache_dir, spec) as writer:
        # Mutate nested dict on the caller's spec object after writer initialization.
        spec.extra["nested"]["backend"] = "mutated-after-init"
        spec.extra["nested"]["items"].append(99)

        conflicting = EncodedPrompt(
            prompt_embeds=torch.ones((2, 16), dtype=torch.bfloat16),
            input_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64),
            attention_mask=torch.ones((1, 3), dtype=torch.int64),
            prompt_start=1,
            reference_digest="1" * 64,
        )
        with pytest.raises(PromptCacheMismatchError, match="reference_digest"):
            writer.write_entry("bad-ref", conflicting, prompt="hi", reference_digest="2" * 64)

        good = replace(conflicting, reference_digest="1" * 64)
        writer.write_entry("ok-ref", good, prompt="hi", reference_digest="1" * 64)

    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["spec_digest"] == expected_digest
    assert manifest["binding"] == expected_binding
    reader = PromptEmbeddingCacheReader.open(cache_dir, clean_spec)
    loaded = reader.read("ok-ref", expected_reference_digest="1" * 64)
    assert loaded.metadata["spec_digest"] == expected_digest


def test_default_config_files_include_tokenizer_and_chat_template(tmp_path: Path) -> None:
    for required in ("chat_template.jinja", "tokenizer.json", "vocab.json", "merges.txt"):
        assert required in cache_mod.DEFAULT_CONFIG_FILES

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}\n", encoding="utf-8")
    (model_dir / "tokenizer.json").write_text('{"version": "1"}\n', encoding="utf-8")
    (model_dir / "chat_template.jinja").write_text("{{ prompt }}\n", encoding="utf-8")

    d0 = compute_config_digest(model_dir)
    (model_dir / "tokenizer.json").write_text('{"version": "2"}\n', encoding="utf-8")
    d1 = compute_config_digest(model_dir)
    assert d1 != d0

    (model_dir / "chat_template.jinja").write_text("{% if true %}{{ prompt }}{% endif %}\n", encoding="utf-8")
    d2 = compute_config_digest(model_dir)
    assert d2 != d1


def test_compute_reference_digest_hashes_file_contents(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    media = tmp_path / "clip.bin"
    media.write_bytes(b"first-content")

    groups_str = [{"video": str(media), "nested": {"refs": (str(media), "missing.wav", "a\x00b", "x" * 5000)}}]
    groups_path = [{"video": media, "nested": {"refs": [media, "missing.wav", "a\x00b", "x" * 5000]}}]
    digest_v1 = compute_reference_digest(groups_str)
    assert compute_reference_digest(groups_path) == digest_v1

    # (a) Bare words under non-path keys are CWD-independent even if a same-named file exists in CWD.
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    note_before = compute_reference_digest([{"note": "LICENSE"}])
    (cwd_dir / "LICENSE").write_bytes(b"local license text")
    note_after = compute_reference_digest([{"note": "LICENSE"}])
    assert note_after == note_before

    # Explicit path-like key and Path objects are hashed and distinct from literal {"path": ..., "sha256": ...} dicts.
    literal_dict_digest = compute_reference_digest([{"path": str(media), "sha256": sha256_file(media)}])
    assert compute_reference_digest([{"path": str(media)}]) != literal_dict_digest

    # (b) Unreadable files (PermissionError / OSError during sha256_file) fall back cleanly without crashing.
    def _raise_permission_error(_path: Any) -> str:
        raise PermissionError("denied")

    hashed_path_digest = compute_reference_digest([{"path": str(media)}])
    plain_path_digest = sha256_text(json.dumps([{"path": str(media)}], sort_keys=True, separators=(",", ":")))
    with monkeypatch.context() as mp:
        mp.setattr(cache_mod, "sha256_file", _raise_permission_error)
        fallback_digest = compute_reference_digest([{"path": str(media)}])
    assert fallback_digest == plain_path_digest
    assert fallback_digest != hashed_path_digest

    # (c) Replace file contents at the exact same path -> digest changes and reader rejects stale entry.
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "ref_cache"
    sample = PromptCacheSample(sample_id="vid-1", prompt="A clip", groups=[{"path": str(media)}])
    produce_prompt_embedding_cache(cache_dir, spec, [sample], encoder)

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    reader.read("vid-1", expected_reference_digest=compute_reference_digest([{"path": str(media)}]))

    media.write_bytes(b"second-content")
    assert compute_reference_digest(groups_str) != digest_v1
    with pytest.raises(PromptCacheMismatchError, match="reference_digest"):
        reader.read("vid-1", expected_reference_digest=compute_reference_digest([{"path": str(media)}]))


def test_path_validation_and_symlink_escape_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "sec_cache"
    produce_prompt_embedding_cache(cache_dir, spec, _fixed_samples()[:1], encoder)

    manifest_path = cache_dir / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for bad_path in (
        "",
        ".",
        "./.",
        "././.",
        "/etc/passwd",
        "C:/foo/bar.safetensors",
        "entries/a.safetensors/",
        "entries\\bad.safetensors",
        "entries/../../escape.safetensors",
        "a\x00b",
    ):
        bad_manifest = json.loads(json.dumps(orig_manifest))
        bad_manifest["entries"]["clip-001"]["file"] = bad_path
        manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        with pytest.raises(PromptCacheCorruptionError):
            PromptEmbeddingCacheReader.open(cache_dir, spec)

    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    rel_file = orig_manifest["entries"]["clip-001"]["file"]
    shard_path = cache_dir / rel_file
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(shard_path.read_bytes())
    shard_path.unlink()
    shard_path.symlink_to(outside)

    # open() stays lexical without calling Path.resolve() per entry; read() rejects symlink escape lazily.
    resolve_calls: list[Path] = []
    orig_resolve = Path.resolve

    def _counting_resolve(self: Path, strict: bool = False) -> Path:
        resolve_calls.append(self)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _counting_resolve)
    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert all(p.name != shard_path.name for p in resolve_calls)
    with pytest.raises(PromptCacheCorruptionError, match="escapes cache directory"):
        reader.read("clip-001")


def test_resolve_model_revision_linked_git_worktree_commondir(tmp_path: Path) -> None:
    common_git = tmp_path / "main_repo" / ".git"
    wt_git = common_git / "worktrees" / "wt1"
    (common_git / "refs" / "heads").mkdir(parents=True)
    wt_git.mkdir(parents=True)
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    (wt_git / "HEAD").write_text("ref: refs/heads/feat\n", encoding="utf-8")

    wt_dir = tmp_path / "worktree"
    wt_dir.mkdir()
    (wt_dir / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")

    sha_loose = "e" * 40
    (common_git / "refs" / "heads" / "feat").write_text(f"{sha_loose}\n", encoding="utf-8")
    assert resolve_model_revision(wt_dir) == sha_loose

    sha_packed = "f" * 40
    (common_git / "refs" / "heads" / "feat").unlink()
    (common_git / "packed-refs").write_text(f"{sha_packed} refs/heads/feat\n", encoding="utf-8")
    assert resolve_model_revision(wt_dir) == sha_packed


def test_read_batch_moves_ids_and_mask_to_device_and_trimmed_exports(tmp_path: Path) -> None:
    assert not hasattr(cache_mod, "MAGI2_NUM_DECODER_LAYERS")
    assert "MAGI2_NUM_DECODER_LAYERS" not in cache_mod.__all__

    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()[:2]
    cache_dir = tmp_path / "batch_dev_cache"
    produce_prompt_embedding_cache(cache_dir, spec, samples, encoder)

    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    batch = reader.read_batch([s.sample_id for s in samples], device=torch.device("meta"))
    assert batch.prompt_embeds.device == torch.device("meta")
    assert batch.prompt_embeds_mask.device == torch.device("meta")
    assert all(t.device == torch.device("meta") for t in batch.input_ids)
    assert all(t.device == torch.device("meta") for t in batch.attention_mask)


def test_finalize_overwrite_never_deletes_manifest_or_unrelated_files(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    cache_dir = tmp_path / "cache"
    entries_dir = cache_dir / "entries"
    entries_dir.mkdir(parents=True)

    unrelated = cache_dir / "unrelated.txt"
    unrelated.write_text("keep-me\n", encoding="utf-8")
    root_st = cache_dir / "root.safetensors"
    root_st.write_bytes(b"keep-root")
    entries_txt = entries_dir / "notes.txt"
    entries_txt.write_text("keep-notes\n", encoding="utf-8")
    manifest_path = cache_dir / "manifest.json"

    # (a) Malformed prior manifest pointing directly at manifest.json and unrelated files.
    malformed_manifest = {
        "schema_version": 1,
        "entries": {
            "bad-manifest": {"file": "manifest.json"},
            "bad-unrelated": {"file": "unrelated.txt"},
            "bad-root-st": {"file": "root.safetensors"},
            "bad-entries-txt": {"file": "entries/notes.txt"},
        },
    }
    manifest_path.write_text(json.dumps(malformed_manifest), encoding="utf-8")

    produce_prompt_embedding_cache(cache_dir, spec, _fixed_samples()[:1], encoder, overwrite=True)

    assert manifest_path.is_file()
    assert unrelated.read_text(encoding="utf-8") == "keep-me\n"
    assert root_st.read_bytes() == b"keep-root"
    assert entries_txt.read_text(encoding="utf-8") == "keep-notes\n"
    reader = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert reader.validate_all() == 1

    # (b) Symlink inside entries/ pointing to manifest.json must never delete manifest.json.
    symlink_entry = entries_dir / "link_to_manifest.safetensors"
    symlink_entry.symlink_to(manifest_path)
    symlink_manifest = {
        "schema_version": 1,
        "entries": {
            "bad-symlink": {"file": "entries/link_to_manifest.safetensors"},
        },
    }
    manifest_path.write_text(json.dumps(symlink_manifest), encoding="utf-8")

    produce_prompt_embedding_cache(cache_dir, spec, _fixed_samples()[:1], encoder, overwrite=True)

    assert manifest_path.is_file()
    reader2 = PromptEmbeddingCacheReader.open(cache_dir, spec)
    assert reader2.validate_all() == 1


def test_writer_exit_cleans_staged_shards_when_implicit_finalize_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()[:2]

    def _fail_write_json(_target: Path, _payload: Any) -> None:
        raise OSError("disk full")

    # (a) Fresh cache directory: failed implicit finalize leaves zero orphan shards.
    fresh_dir = tmp_path / "fresh_cache"
    with monkeypatch.context() as mp:
        mp.setattr(cache_mod, "_atomic_write_json", _fail_write_json)
        with pytest.raises(OSError, match="disk full"):
            with PromptEmbeddingCacheWriter(fresh_dir, spec) as writer:
                enc0 = encoder.encode_with_inputs(samples[0].prompt, samples[0].groups)
                writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)
                assert len(list((fresh_dir / "entries").iterdir())) == 1

    assert list((fresh_dir / "entries").iterdir()) == []
    assert not (fresh_dir / "manifest.json").exists()

    # (b) Existing cache with overwrite=True: failed implicit finalize preserves old cache with no leaked shards.
    existing_dir = tmp_path / "existing_cache"
    produce_prompt_embedding_cache(existing_dir, spec, samples[:1], encoder)
    prior_entries = {p.name for p in (existing_dir / "entries").iterdir()}
    prior_manifest = json.loads((existing_dir / "manifest.json").read_text(encoding="utf-8"))

    with monkeypatch.context() as mp:
        mp.setattr(cache_mod, "_atomic_write_json", _fail_write_json)
        with pytest.raises(OSError, match="disk full"):
            with PromptEmbeddingCacheWriter(existing_dir, spec, overwrite=True) as writer:
                enc1 = encoder.encode_with_inputs(samples[1].prompt, samples[1].groups)
                writer.write_entry(samples[1].sample_id, enc1, prompt=samples[1].prompt)
                assert len(list((existing_dir / "entries").iterdir())) == len(prior_entries) + 1

    assert {p.name for p in (existing_dir / "entries").iterdir()} == prior_entries
    assert json.loads((existing_dir / "manifest.json").read_text(encoding="utf-8")) == prior_manifest


def test_resolve_model_revision_ignores_non_hf_snapshots_ancestor(tmp_path: Path) -> None:
    # Git checkout nested under an arbitrary ancestor named "snapshots" must resolve the Git SHA.
    git_sha = "1234567890abcdef1234567890abcdef12345678"
    git_model = tmp_path / "snapshots" / "models" / "qwen"
    (git_model / ".git").mkdir(parents=True)
    (git_model / ".git" / "HEAD").write_text(f"{git_sha}\n", encoding="utf-8")
    assert resolve_model_revision(git_model) == git_sha

    # Non-git directory under an arbitrary "snapshots" ancestor must NOT capture "models".
    plain_under_snapshots = tmp_path / "other" / "snapshots" / "models" / "qwen"
    plain_under_snapshots.mkdir(parents=True)
    with pytest.raises(PromptCacheError, match="Could not resolve model revision"):
        resolve_model_revision(plain_under_snapshots)
    assert resolve_model_revision(plain_under_snapshots, fallback_revision="fb-rev") == "fb-rev"

    # Leaf snapshots/<sha> without HF Hub markers (models--*, refs/, blobs/) is not treated as HF cache.
    unmarked_snap = tmp_path / "plain_parent" / "snapshots" / git_sha
    unmarked_snap.mkdir(parents=True)
    with pytest.raises(PromptCacheError, match="Could not resolve model revision"):
        resolve_model_revision(unmarked_snap)

    # Custom HF repo directory containing refs/ or blobs/ is accepted when leaf is a hex SHA.
    custom_hf = tmp_path / "custom_repo"
    (custom_hf / "refs").mkdir(parents=True)
    custom_snap = custom_hf / "snapshots" / git_sha
    custom_snap.mkdir(parents=True)
    assert resolve_model_revision(custom_snap) == git_sha


def test_reference_digest_pil_image_and_fail_fast_unsupported_types() -> None:
    pil_image = pytest.importorskip("PIL.Image")

    img_a = pil_image.new("RGB", (4, 4), color=(10, 20, 30))
    img_b = pil_image.new("RGB", (4, 4), color=(10, 20, 30))
    img_c = pil_image.new("RGB", (4, 4), color=(10, 20, 30))
    img_c.putpixel((2, 3), (11, 20, 30))

    digest_a = compute_reference_digest([{"image": img_a}])
    assert compute_reference_digest([{"image": img_b}]) == digest_a
    assert compute_reference_digest([{"image": img_c}]) != digest_a

    # Bytes/bytearray values hash deterministically.
    assert compute_reference_digest([{"blob": b"abc"}]) == compute_reference_digest([{"blob": bytearray(b"abc")}])
    assert compute_reference_digest([{"blob": b"abc"}]) != compute_reference_digest([{"blob": b"abd"}])

    # Unsupported reference objects and non-finite floats raise PromptCacheError (never raw TypeError).
    with pytest.raises(PromptCacheError, match="Unsupported reference value type"):
        compute_reference_digest([{"image": object()}])
    with pytest.raises(PromptCacheError, match="Non-finite float"):
        compute_reference_digest([{"weight": float("nan")}])
    with pytest.raises(PromptCacheError, match="keys must be strings"):
        compute_reference_digest([{1: "bad"}])

    class _CountingFakeEncoder:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.build_calls = 0

        def build_inputs(self, prompt: str, groups: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], int]:
            self.build_calls += 1
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
                "attention_mask": torch.ones((1, 4), dtype=torch.int64),
            }, 1

        def _embed(self, inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            seq = inputs["input_ids"].shape[1]
            return torch.ones((1, seq, 16), dtype=torch.bfloat16), torch.arange(seq).unsqueeze(0)

        def encode_prepared(self, features: dict[str, Any]) -> torch.Tensor:
            return features["inputs_embeds"][0, features["prompt_start"] :].to(device="cpu", dtype=torch.bfloat16)

    fake = _CountingFakeEncoder()
    adapter = Magi2TextEncoderAdapter(fake)

    with pytest.raises(PromptCacheError, match="Unsupported reference value type"):
        adapter.encode_with_inputs("prompt", groups=[{"image": object()}])
    assert fake.build_calls == 0

    encoded = adapter.encode_with_inputs("prompt", groups=[{"image": img_a}])
    assert fake.build_calls == 1
    assert encoded.reference_digest == digest_a


def test_reference_digest_audio_track_sentinel_and_tilde_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # (a) {"audio": "track"} sentinel must not hash a same-named "track" file in CWD.
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    digest_without_file = compute_reference_digest([{"video": "clip.mp4", "audio": "track"}])
    (cwd_dir / "track").write_bytes(b"unrelated local file named track")
    digest_with_file = compute_reference_digest([{"video": "clip.mp4", "audio": "track"}])
    assert digest_with_file == digest_without_file

    # (b) Tilde-prefixed paths expand HOME and hash file contents.
    fake_home = tmp_path / "home_dir"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    ref_file = fake_home / "ref_frame.bin"
    ref_file.write_bytes(b"frame-v1")

    tilde_digest_v1 = compute_reference_digest([{"image": "~/ref_frame.bin"}])
    abs_digest_v1 = compute_reference_digest([{"image": str(ref_file)}])
    assert tilde_digest_v1 == abs_digest_v1
    assert compute_reference_digest([{"image": Path("~/ref_frame.bin")}]) == tilde_digest_v1

    ref_file.write_bytes(b"frame-v2")
    assert compute_reference_digest([{"image": "~/ref_frame.bin"}]) != tilde_digest_v1


def test_aborted_writer_rejects_subsequent_write_and_finalize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()[:2]
    enc0 = encoder.encode_with_inputs(samples[0].prompt, samples[0].groups)
    enc1 = encoder.encode_with_inputs(samples[1].prompt, samples[1].groups)

    fresh_dir = tmp_path / "aborted_mid_block"
    aborted_writer: PromptEmbeddingCacheWriter | None = None
    with pytest.raises(RuntimeError, match="mid-build failure"):
        with PromptEmbeddingCacheWriter(fresh_dir, spec) as writer:
            aborted_writer = writer
            writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)
            raise RuntimeError("mid-build failure")

    assert aborted_writer is not None
    assert list((fresh_dir / "entries").iterdir()) == []
    assert not (fresh_dir / "manifest.json").exists()
    with pytest.raises(PromptCacheError, match="aborted"):
        aborted_writer.finalize()
    with pytest.raises(PromptCacheError, match="aborted"):
        aborted_writer.write_entry(samples[1].sample_id, enc1, prompt=samples[1].prompt)
    assert not (fresh_dir / "manifest.json").exists()

    existing_dir = tmp_path / "aborted_implicit_finalize"
    produce_prompt_embedding_cache(existing_dir, spec, samples[:1], encoder)
    prior_entries = {p.name for p in (existing_dir / "entries").iterdir()}
    prior_manifest = json.loads((existing_dir / "manifest.json").read_text(encoding="utf-8"))

    def _fail_write_json(_target: Path, _payload: Any) -> None:
        raise OSError("disk full")

    failed_finalize_writer: PromptEmbeddingCacheWriter | None = None
    with monkeypatch.context() as mp:
        mp.setattr(cache_mod, "_atomic_write_json", _fail_write_json)
        with pytest.raises(OSError, match="disk full"):
            with PromptEmbeddingCacheWriter(existing_dir, spec, overwrite=True) as writer:
                failed_finalize_writer = writer
                writer.write_entry(samples[1].sample_id, enc1, prompt=samples[1].prompt)

    assert failed_finalize_writer is not None
    with pytest.raises(PromptCacheError, match="aborted"):
        failed_finalize_writer.finalize()
    with pytest.raises(PromptCacheError, match="aborted"):
        failed_finalize_writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)

    assert {p.name for p in (existing_dir / "entries").iterdir()} == prior_entries
    assert json.loads((existing_dir / "manifest.json").read_text(encoding="utf-8")) == prior_manifest
    reader = PromptEmbeddingCacheReader.open(existing_dir, spec)
    assert reader.sample_ids == (samples[0].sample_id,)
    assert reader.validate_all() == 1


def test_pil_image_palette_transparency_and_closed_image() -> None:
    pil_image = pytest.importorskip("PIL.Image")

    palette_red_green = [255, 0, 0, 0, 255, 0] + [0] * (768 - 6)
    palette_blue_yellow = [0, 0, 255, 255, 255, 0] + [0] * (768 - 6)

    p_img_a = pil_image.new("P", (2, 2))
    p_img_a.putdata([0, 1, 0, 1])
    p_img_a.putpalette(palette_red_green)

    p_img_b = pil_image.new("P", (2, 2))
    p_img_b.putdata([0, 1, 0, 1])
    p_img_b.putpalette(palette_blue_yellow)

    assert p_img_a.tobytes() == p_img_b.tobytes()
    assert compute_reference_digest([{"image": p_img_a}]) != compute_reference_digest([{"image": p_img_b}])

    p_trans_0 = pil_image.new("P", (2, 2))
    p_trans_0.putdata([0, 1, 0, 1])
    p_trans_0.putpalette(palette_red_green)
    p_trans_0.info["transparency"] = 0

    p_trans_1 = pil_image.new("P", (2, 2))
    p_trans_1.putdata([0, 1, 0, 1])
    p_trans_1.putpalette(palette_red_green)
    p_trans_1.info["transparency"] = 1

    assert p_trans_0.tobytes() == p_trans_1.tobytes()
    assert compute_reference_digest([{"image": p_trans_0}]) != compute_reference_digest([{"image": p_trans_1}])
    assert compute_reference_digest([{"image": p_trans_0}]) != compute_reference_digest([{"image": p_img_a}])

    closed_rgb = pil_image.new("RGB", (4, 4), color=(10, 20, 30))
    closed_rgb.close()
    with pytest.raises(PromptCacheError, match="PIL image"):
        compute_reference_digest([{"image": closed_rgb}])

    closed_palette = pil_image.new("P", (2, 2))
    closed_palette.putpalette(palette_red_green)
    closed_palette.close()
    with pytest.raises(PromptCacheError, match="PIL image"):
        compute_reference_digest([{"image": closed_palette}])


def test_fresh_build_retry_allows_empty_entries_dir_without_overwrite(tmp_path: Path) -> None:
    encoder = _TinyDeterministicEncoder(hidden_size=16, dtype=torch.bfloat16)
    spec = _make_spec(hidden_size=16, dtype="bfloat16")
    samples = _fixed_samples()[:1]
    enc0 = encoder.encode_with_inputs(samples[0].prompt, samples[0].groups)
    fresh_dir = tmp_path / "retry_cache"

    with pytest.raises(RuntimeError, match="transient error"):
        with PromptEmbeddingCacheWriter(fresh_dir, spec, overwrite=False) as writer:
            writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)
            raise RuntimeError("transient error")

    assert (fresh_dir / "entries").is_dir()
    assert list((fresh_dir / "entries").iterdir()) == []
    assert not (fresh_dir / "manifest.json").exists()

    with PromptEmbeddingCacheWriter(fresh_dir, spec, overwrite=False) as retry_writer:
        retry_writer.write_entry(samples[0].sample_id, enc0, prompt=samples[0].prompt)

    reader = PromptEmbeddingCacheReader.open(fresh_dir, spec)
    assert reader.validate_all() == 1

    non_empty_entries_dir = tmp_path / "non_empty_entries"
    (non_empty_entries_dir / "entries").mkdir(parents=True)
    (non_empty_entries_dir / "entries" / "stray.safetensors").write_bytes(b"data")
    with pytest.raises(PromptCacheError, match="non-empty"):
        PromptEmbeddingCacheWriter(non_empty_entries_dir, spec, overwrite=False)

    extra_file_dir = tmp_path / "extra_file_dir"
    (extra_file_dir / "entries").mkdir(parents=True)
    (extra_file_dir / "stray.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(PromptCacheError, match="non-empty"):
        PromptEmbeddingCacheWriter(extra_file_dir, spec, overwrite=False)


def test_compute_reference_digest_top_level_validation() -> None:
    empty_digest = compute_reference_digest(None)
    assert compute_reference_digest([]) == empty_digest
    assert compute_reference_digest(()) == empty_digest

    for bad_groups in (
        "",
        "abc",
        b"",
        b"abc",
        bytearray(),
        bytearray(b"abc"),
        memoryview(b""),
        memoryview(b"abc"),
        {},
        {"image": "a.png"},
        42,
    ):
        with pytest.raises(PromptCacheError, match="sequence of mappings"):
            compute_reference_digest(bad_groups)  # type: ignore[arg-type]

    for bad_element_groups in (
        ["not-a-mapping"],
        [123],
        [{"image": "a.png"}, "not-a-mapping"],
        [[{"image": "a.png"}]],
    ):
        with pytest.raises(PromptCacheError, match="must be a mapping"):
            compute_reference_digest(bad_element_groups)  # type: ignore[arg-type]
