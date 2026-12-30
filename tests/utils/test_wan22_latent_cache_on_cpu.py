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
"""CPU unit tests for the standalone Wan2.2 Stage 3 offline paired-latent cache."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import sys
import threading
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

_MODULE_PATH = Path(__file__).resolve().parents[2] / "verl_omni/utils/dataset/wan22_latent_cache.py"


def _load_cache_module() -> Any:
    try:
        import verl_omni.utils.dataset.wan22_latent_cache as mod

        return mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("wan22_latent_cache_under_test", _MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


cache_mod = _load_cache_module()

CACHE_SCHEMA_VERSION = cache_mod.CACHE_SCHEMA_VERSION
ENTRIES_DIRNAME = cache_mod.ENTRIES_DIRNAME
MANIFEST_FILENAME = cache_mod.MANIFEST_FILENAME
VALID_CACHE_MODES = cache_mod.VALID_CACHE_MODES
VALID_ENCODE_DTYPES = cache_mod.VALID_ENCODE_DTYPES
VALID_STORAGE_DTYPES = cache_mod.VALID_STORAGE_DTYPES
WAN22_LATENT_CHANNELS = cache_mod.WAN22_LATENT_CHANNELS
WAN22_PATCH_SPATIAL_STRIDE = cache_mod.WAN22_PATCH_SPATIAL_STRIDE
WAN22_SPATIAL_STRIDE = cache_mod.WAN22_SPATIAL_STRIDE
WAN22_TEMPORAL_STRIDE = cache_mod.WAN22_TEMPORAL_STRIDE
Wan22LatentCacheEntry = cache_mod.Wan22LatentCacheEntry
Wan22LatentCacheError = cache_mod.Wan22LatentCacheError
Wan22LatentCacheReader = cache_mod.Wan22LatentCacheReader
Wan22LatentCacheRecord = cache_mod.Wan22LatentCacheRecord
Wan22LatentCacheSample = cache_mod.Wan22LatentCacheSample
Wan22LatentCacheSpec = cache_mod.Wan22LatentCacheSpec
Wan22LatentCacheWriter = cache_mod.Wan22LatentCacheWriter
Wan22LatentEncoderAdapter = cache_mod.Wan22LatentEncoderAdapter
build_wan22_latent_cache = cache_mod.build_wan22_latent_cache
collate_wan22_latent_batch = cache_mod.collate_wan22_latent_batch
compute_degradation_digest = cache_mod.compute_degradation_digest
compute_latent_norm_digest = cache_mod.compute_latent_norm_digest
compute_source_digest = cache_mod.compute_source_digest
crop_video_to_size = cache_mod.crop_video_to_size
denormalize_wan22_latents = cache_mod.denormalize_wan22_latents
normalize_wan22_latents = cache_mod.normalize_wan22_latents
pad_video_to_multiple = cache_mod.pad_video_to_multiple
resolve_vae_revision = cache_mod.resolve_vae_revision
validate_wan22_frame_count = cache_mod.validate_wan22_frame_count


def _make_norm_vectors(channels: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.linspace(-0.5, 0.5, steps=channels, dtype=torch.float32)
    std = torch.linspace(0.5, 2.0, steps=channels, dtype=torch.float32)
    return mean, std


def _make_spec(
    *,
    latent_channels: int = 8,
    cache_mode: str = "paired",
    storage_dtype: str = "bfloat16",
    vae_encode_dtype: str = "float32",
    **overrides: Any,
) -> Any:
    mean, std = _make_norm_vectors(latent_channels)
    defaults: dict[str, Any] = {
        "vae_model_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "vae_revision": "a" * 40,
        "latent_norm_digest": compute_latent_norm_digest(mean, std, latent_channels=latent_channels),
        "degradation_digest": compute_degradation_digest({"scale": 2, "codec": "h264", "crf": 23}),
        "cache_mode": cache_mode,
        "vae_encode_dtype": vae_encode_dtype,
        "storage_dtype": storage_dtype,
        "latent_channels": latent_channels,
        "temporal_stride": WAN22_TEMPORAL_STRIDE,
        "spatial_stride": WAN22_SPATIAL_STRIDE,
        "patch_spatial_stride": WAN22_PATCH_SPATIAL_STRIDE,
        "text_mode": "text_free",
        "prompt_cache_digest": None,
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    defaults.update(overrides)
    return Wan22LatentCacheSpec(**defaults)


_DEFAULT_ORIG_HR = object()


def _make_sample(
    sample_id: str = "clip-001",
    *,
    channels: int = 8,
    t_v: int = 3,
    lr_hw: tuple[int, int] = (4, 6),
    hr_hw: tuple[int, int] | None = (8, 12),
    with_prompt: bool = False,
    orig_hr_size: tuple[int, int] | None | object = _DEFAULT_ORIG_HR,
    orig_lr_size: tuple[int, int] | None = None,
    source_digest: str | None = "b" * 64,
    metadata: dict[str, Any] | None = None,
) -> Any:
    seed = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16)
    gen = torch.Generator().manual_seed(seed)
    z_lr = torch.randn((channels, t_v, lr_hw[0], lr_hw[1]), generator=gen, dtype=torch.float32)
    z_hr = (
        None if hr_hw is None else torch.randn((channels, t_v, hr_hw[0], hr_hw[1]), generator=gen, dtype=torch.float32)
    )
    prompt_embeds = None
    prompt_mask = None
    if with_prompt:
        prompt_embeds = torch.randn((1, 5, 16), generator=gen, dtype=torch.bfloat16)
        prompt_mask = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    if orig_hr_size is _DEFAULT_ORIG_HR:
        resolved_orig = (
            None if hr_hw is None else (hr_hw[0] * WAN22_SPATIAL_STRIDE - 8, hr_hw[1] * WAN22_SPATIAL_STRIDE)
        )
    else:
        resolved_orig = orig_hr_size
    return Wan22LatentCacheSample(
        sample_id=sample_id,
        z_lr=z_lr,
        z_hr=z_hr,
        prompt_embeds=prompt_embeds,
        prompt_embeds_mask=prompt_mask,
        orig_hr_height=None if resolved_orig is None else resolved_orig[0],
        orig_hr_width=None if resolved_orig is None else resolved_orig[1],
        orig_lr_height=None if orig_lr_size is None else orig_lr_size[0],
        orig_lr_width=None if orig_lr_size is None else orig_lr_size[1],
        source_digest=source_digest,
        metadata=metadata,
    )


def test_public_constants_and_spec_defaults() -> None:
    assert CACHE_SCHEMA_VERSION == 1
    assert MANIFEST_FILENAME == "manifest.json"
    assert ENTRIES_DIRNAME == "entries"
    assert WAN22_LATENT_CHANNELS == 48
    assert WAN22_TEMPORAL_STRIDE == 4
    assert WAN22_SPATIAL_STRIDE == 16
    assert WAN22_PATCH_SPATIAL_STRIDE == 2
    assert VALID_CACHE_MODES == ("paired", "lr_only")
    assert VALID_STORAGE_DTYPES == ("bfloat16", "float16", "float32")
    assert VALID_ENCODE_DTYPES == ("float32", "bfloat16", "float16")

    spec = _make_spec(latent_channels=WAN22_LATENT_CHANNELS)
    assert spec.effective_spatial_multiple == 32
    assert spec.encode_torch_dtype == torch.float32
    assert spec.storage_torch_dtype == torch.bfloat16
    assert Wan22LatentCacheSpec.from_dict(spec.to_dict()) == spec


def test_paired_and_lr_only_roundtrip_and_offline_item(tmp_path: Path) -> None:
    paired_spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    s1 = _make_sample(
        "clip-001", channels=8, t_v=3, lr_hw=(4, 6), hr_hw=(8, 12), with_prompt=True, metadata={"fps": 24}
    )
    s2 = _make_sample(
        "clip/002 space",
        channels=8,
        t_v=2,
        lr_hw=(3, 5),
        hr_hw=(6, 10),
        with_prompt=False,
        orig_hr_size=None,
    )
    paired_dir = tmp_path / "paired_cache"
    manifest_path = build_wan22_latent_cache(paired_dir, paired_spec, [s1, s2], verify_all=True)
    assert manifest_path == paired_dir / MANIFEST_FILENAME
    assert manifest_path.is_file()

    reader = Wan22LatentCacheReader.open(paired_dir, expected_spec=paired_spec)
    assert len(reader) == 2
    assert "clip-001" in reader
    assert "missing" not in reader
    assert reader.sample_ids() == ("clip-001", "clip/002 space")
    assert reader.validate_all() == 2

    rec1 = reader.read("clip-001")
    assert isinstance(rec1, Wan22LatentCacheRecord)
    assert isinstance(rec1.entry, Wan22LatentCacheEntry)
    assert rec1.z_lr.shape == (8, 3, 4, 6)
    assert rec1.z_lr.dtype == torch.bfloat16
    assert rec1.z_hr is not None and rec1.z_hr.shape == (8, 3, 8, 12)
    assert rec1.prompt_embeds is not None and rec1.prompt_embeds.shape == (5, 16)
    assert rec1.prompt_embeds_mask is not None and rec1.prompt_embeds_mask.shape == (5,)
    assert rec1.prompt_embeds_mask.dtype == torch.bool
    torch.testing.assert_close(rec1.z_lr, s1.z_lr.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(rec1.z_hr, s1.z_hr.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(rec1.prompt_embeds, s1.prompt_embeds[0], rtol=0, atol=0)
    assert torch.equal(rec1.prompt_embeds_mask, s1.prompt_embeds_mask[0])
    assert rec1.metadata == {"fps": 24}

    offline_item = rec1.to_offline_item()
    assert set(offline_item.keys()) == {
        "sample_id",
        "z_lr",
        "z_hr",
        "prompt_embeds",
        "prompt_embeds_mask",
        "orig_hr_height",
        "orig_hr_width",
    }
    assert offline_item["orig_hr_height"] == 120
    assert offline_item["orig_hr_width"] == 192
    assert offline_item["prompt_embeds"].shape == (5, 16)
    assert offline_item["prompt_embeds_mask"].shape == (5,)

    rec1_fp32 = reader.read("clip-001", dtype=torch.float32)
    assert rec1_fp32.z_lr.dtype == torch.float32
    assert rec1_fp32.z_hr is not None and rec1_fp32.z_hr.dtype == torch.float32
    assert rec1_fp32.prompt_embeds is not None and rec1_fp32.prompt_embeds.dtype == torch.bfloat16

    rec1.z_lr.zero_()
    assert not torch.equal(reader.read("clip-001").z_lr, rec1.z_lr)

    rec2 = reader.read("clip/002 space")
    assert rec2.prompt_embeds is None and rec2.prompt_embeds_mask is None
    assert set(rec2.to_offline_item().keys()) == {"sample_id", "z_lr", "z_hr"}

    lr_spec = _make_spec(latent_channels=8, cache_mode="lr_only", storage_dtype="float32")
    lr_sample = _make_sample("lr-001", channels=8, t_v=2, lr_hw=(5, 7), hr_hw=None, orig_hr_size=None)
    lr_dir = tmp_path / "lr_only_cache"
    build_wan22_latent_cache(lr_dir, lr_spec, [lr_sample], verify_all=True)

    lr_reader = Wan22LatentCacheReader(lr_dir, expected_spec=lr_spec)
    assert lr_reader.validate_all() == 1
    lr_rec = lr_reader.read("lr-001")
    assert lr_rec.z_hr is None
    assert set(lr_rec.to_offline_item().keys()) == {"sample_id", "z_lr"}
    torch.testing.assert_close(lr_rec.z_lr, lr_sample.z_lr, rtol=0, atol=0)


def test_normalization_padding_cropping_and_frame_validation() -> None:
    mean, std = _make_norm_vectors(WAN22_LATENT_CHANNELS)
    digest_a = compute_latent_norm_digest(mean, std)
    digest_b = compute_latent_norm_digest(mean.tolist(), std.tolist())
    assert digest_a == digest_b
    assert digest_a != compute_latent_norm_digest(mean + 1e-4, std)

    torch.manual_seed(7)
    raw_4d = torch.randn((WAN22_LATENT_CHANNELS, 3, 4, 6), dtype=torch.float32)
    norm_4d = normalize_wan22_latents(raw_4d, mean, std)
    expected_norm = (raw_4d - mean.view(-1, 1, 1, 1)) * (1.0 / std.view(-1, 1, 1, 1))
    torch.testing.assert_close(norm_4d, expected_norm, rtol=0, atol=0)
    recovered_4d = denormalize_wan22_latents(norm_4d, mean, std)
    torch.testing.assert_close(recovered_4d, raw_4d, rtol=1e-6, atol=1e-6)

    raw_5d = raw_4d.unsqueeze(0).to(torch.bfloat16)
    norm_5d = normalize_wan22_latents(raw_5d, mean, std)
    assert norm_5d.dtype == torch.float32
    recovered_5d = denormalize_wan22_latents(norm_5d, mean, std)
    torch.testing.assert_close(recovered_5d, raw_5d.float(), rtol=1e-6, atol=1e-6)

    with pytest.raises(Wan22LatentCacheError, match="strictly positive"):
        compute_latent_norm_digest(mean, torch.zeros_like(std))
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        bad_mean = mean.clone()
        bad_mean[0] = float("nan")
        compute_latent_norm_digest(bad_mean, std)

    video_4d = torch.randn((3, 5, 1080, 1920), dtype=torch.float32)
    padded_4d, orig_hw = pad_video_to_multiple(video_4d, multiple=32, mode="replicate")
    assert orig_hw == (1080, 1920)
    assert padded_4d.shape == (3, 5, 1088, 1920)
    torch.testing.assert_close(padded_4d[:, :, 1080:, :], video_4d[:, :, -1:, :].expand(-1, -1, 8, -1))
    cropped_4d = crop_video_to_size(padded_4d, orig_hw[0], orig_hw[1])
    assert cropped_4d.shape == (3, 5, 1080, 1920)
    torch.testing.assert_close(cropped_4d, video_4d, rtol=0, atol=0)

    video_5d = torch.randn((2, 3, 5, 34, 62), dtype=torch.float32)
    padded_5d, orig_5d = pad_video_to_multiple(video_5d, multiple=32, mode="replicate")
    assert orig_5d == (34, 62)
    assert padded_5d.shape == (2, 3, 5, 64, 64)
    torch.testing.assert_close(crop_video_to_size(padded_5d, 34, 62), video_5d, rtol=0, atol=0)

    aligned = torch.randn((3, 5, 64, 96))
    same, aligned_hw = pad_video_to_multiple(aligned, multiple=32)
    assert aligned_hw == (64, 96)
    assert same is aligned

    with pytest.raises(Wan22LatentCacheError, match="exceeds"):
        crop_video_to_size(aligned, 96, 96)

    assert validate_wan22_frame_count(1) == 1
    assert validate_wan22_frame_count(5) == 2
    assert validate_wan22_frame_count(9) == 3
    assert validate_wan22_frame_count(81) == 21
    for invalid_frames in (0, -3, 2, 4, 80, True):
        with pytest.raises(Wan22LatentCacheError):
            validate_wan22_frame_count(invalid_frames)


def test_encoder_adapter_fp32_parity_and_spec(tmp_path: Path) -> None:
    channels = 8
    mean, std = _make_norm_vectors(channels)

    class _FakeDistMode:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor

        def mode(self) -> torch.Tensor:
            return self._t

    class _FakeDistMean:
        def __init__(self, tensor: torch.Tensor) -> None:
            self.mean = tensor

    class _FakeWanVAE:
        def __init__(self, *, use_mode: bool) -> None:
            self.config = types.SimpleNamespace(latents_mean=mean.tolist(), latents_std=std.tolist())
            self.seen_dtypes: list[torch.dtype] = []
            self._use_mode = use_mode

        def encode(self, x: torch.Tensor) -> Any:
            self.seen_dtypes.append(x.dtype)
            b, _c, t, h, w = x.shape
            t_v = 1 + (t - 1) // 4
            raw = torch.zeros((b, channels, t_v, h // 16, w // 16), dtype=x.dtype, device=x.device)
            raw[:, 0] = x[:, 0, ::4, ::16, ::16]
            dist = _FakeDistMode(raw) if self._use_mode else _FakeDistMean(raw)
            return types.SimpleNamespace(latent_dist=dist)

    video = torch.randn((3, 5, 32, 64), dtype=torch.bfloat16)
    vae_mode = _FakeWanVAE(use_mode=True)
    adapter_mode = Wan22LatentEncoderAdapter(vae_mode)
    assert adapter_mode.encode_dtype == "float32"
    assert adapter_mode.storage_dtype == "bfloat16"

    latents_mode = adapter_mode.encode_video(video)
    assert vae_mode.seen_dtypes == [torch.float32]
    assert latents_mode.shape == (channels, 2, 2, 4)
    assert latents_mode.dtype == torch.bfloat16

    vae_mean = _FakeWanVAE(use_mode=False)
    adapter_mean = Wan22LatentEncoderAdapter(vae_mean, storage_dtype="float32")
    latents_mean_5d = adapter_mean.encode_video(video.unsqueeze(0))
    assert vae_mean.seen_dtypes == [torch.float32]
    assert latents_mean_5d.shape == (1, channels, 2, 2, 4)
    torch.testing.assert_close(latents_mean_5d[0].to(torch.bfloat16), latents_mode, rtol=0, atol=0)

    deg_digest = compute_degradation_digest({"scale": 4, "blur_sigma": 1.25})
    spec = adapter_mode.build_spec(
        vae_model_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        vae_revision="c" * 40,
        degradation_digest=deg_digest,
        cache_mode="paired",
    )
    assert spec.vae_encode_dtype == "float32"
    assert spec.storage_dtype == "bfloat16"
    assert spec.latent_channels == channels
    assert spec.latent_norm_digest == compute_latent_norm_digest(mean, std, latent_channels=channels)

    with pytest.raises(Wan22LatentCacheError, match="temporal alignment"):
        adapter_mode.encode_video(torch.randn((3, 4, 32, 64), dtype=torch.float32))


def test_spec_mismatch_and_tampered_shard_rejected(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    sample = _make_sample("clip-001", channels=8, t_v=2, lr_hw=(4, 4), hr_hw=(8, 8))
    cache_dir = tmp_path / "cache"
    build_wan22_latent_cache(cache_dir, spec, [sample])

    mismatch_overrides: list[dict[str, Any]] = [
        {"vae_model_id": "other/vae"},
        {"vae_revision": "d" * 40},
        {"latent_norm_digest": "e" * 64},
        {"degradation_digest": "f" * 64},
        {"cache_mode": "lr_only"},
        {"vae_encode_dtype": "bfloat16"},
        {"storage_dtype": "float32"},
        {"latent_channels": 16},
        {"temporal_stride": 8},
        {"spatial_stride": 8},
        {"patch_spatial_stride": 4},
        {"text_mode": "prompt_embeds"},
        {"prompt_cache_digest": "1" * 64},
    ]
    for override in mismatch_overrides:
        with pytest.raises(Wan22LatentCacheError, match="spec mismatch"):
            Wan22LatentCacheReader.open(cache_dir, expected_spec=replace(spec, **override))

    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    shard_rel = reader.manifest["entries"]["clip-001"]["file"]
    shard_path = cache_dir / shard_rel
    raw_bytes = bytearray(shard_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    shard_path.write_bytes(bytes(raw_bytes))

    with pytest.raises(Wan22LatentCacheError, match="Checksum mismatch"):
        reader.read("clip-001", verify_checksum=True)


def test_tensor_validation_failures_on_write(tmp_path: Path) -> None:
    paired_spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    with pytest.raises(Wan22LatentCacheError, match="z_hr is required"):
        build_wan22_latent_cache(
            tmp_path / "missing_hr",
            paired_spec,
            [_make_sample("s1", channels=8, hr_hw=None)],
        )

    lr_spec = _make_spec(latent_channels=8, cache_mode="lr_only", storage_dtype="bfloat16")
    with pytest.raises(Wan22LatentCacheError, match="z_hr must be None"):
        build_wan22_latent_cache(
            tmp_path / "unexpected_hr",
            lr_spec,
            [_make_sample("s1", channels=8, hr_hw=(8, 8))],
        )

    bad_nan = _make_sample("nan-sample", channels=8, hr_hw=(8, 8))
    bad_nan.z_lr[0, 0, 0, 0] = float("nan")
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        build_wan22_latent_cache(tmp_path / "nan_cache", paired_spec, [bad_nan])

    bad_inf = _make_sample("inf-sample", channels=8, hr_hw=(8, 8))
    bad_inf.z_hr[0, 0, 0, 0] = float("inf")
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        build_wan22_latent_cache(tmp_path / "inf_cache", paired_spec, [bad_inf])

    fp16_spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="float16")
    overflow_sample = _make_sample("overflow", channels=8, hr_hw=(8, 8))
    overflow_sample.z_lr.fill_(1e5)
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        build_wan22_latent_cache(tmp_path / "fp16_overflow", fp16_spec, [overflow_sample])

    wrong_channels = _make_sample("wrong-ch", channels=4, hr_hw=(8, 8))
    with pytest.raises(Wan22LatentCacheError, match="channels"):
        build_wan22_latent_cache(tmp_path / "wrong_ch", paired_spec, [wrong_channels])

    mismatch_t = Wan22LatentCacheSample(
        sample_id="bad-t",
        z_lr=torch.zeros((8, 2, 4, 4)),
        z_hr=torch.zeros((8, 3, 8, 8)),
    )
    with pytest.raises(Wan22LatentCacheError, match=r"\[C, T_v\]"):
        build_wan22_latent_cache(tmp_path / "bad_t", paired_spec, [mismatch_t])

    odd_hr = _make_sample("odd-hr", channels=8, hr_hw=(7, 8))
    with pytest.raises(Wan22LatentCacheError, match="patch_spatial_stride"):
        build_wan22_latent_cache(tmp_path / "odd_hr", paired_spec, [odd_hr], require_patch_aligned=True)

    build_wan22_latent_cache(tmp_path / "odd_hr_allowed", paired_spec, [odd_hr], require_patch_aligned=False)
    relaxed_reader = Wan22LatentCacheReader.open(
        tmp_path / "odd_hr_allowed", expected_spec=paired_spec, require_patch_aligned=False
    )
    assert relaxed_reader.read("odd-hr").z_hr.shape == (8, 3, 7, 8)

    orphan_mask = Wan22LatentCacheSample(
        sample_id="orphan-mask",
        z_lr=torch.zeros((8, 2, 4, 4)),
        z_hr=torch.zeros((8, 2, 8, 8)),
        prompt_embeds_mask=torch.ones((1, 4), dtype=torch.bool),
    )
    with pytest.raises(Wan22LatentCacheError, match="prompt_embeds_mask"):
        build_wan22_latent_cache(tmp_path / "orphan_mask", paired_spec, [orphan_mask])


def test_degradation_digest_determinism_and_validation() -> None:
    d1 = compute_degradation_digest({"scale": 2, "noise": {"sigma": 0.1, "enabled": True}, "tags": ["a", "b"]})
    d2 = compute_degradation_digest({"tags": ("a", "b"), "noise": {"enabled": True, "sigma": 0.1}, "scale": 2})
    assert d1 == d2

    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        compute_degradation_digest({"sigma": float("nan")})
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        compute_degradation_digest({"sigma": float("inf")})
    with pytest.raises(Wan22LatentCacheError, match="keys must be strings"):
        compute_degradation_digest({1: "bad"})
    with pytest.raises(Wan22LatentCacheError, match="unsupported type"):
        compute_degradation_digest({"obj": object()})


def test_symlink_protection_and_path_traversal_rejected(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "cache"
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 8))])

    manifest_path = cache_dir / MANIFEST_FILENAME
    symlink_shard = cache_dir / ENTRIES_DIRNAME / "evil_manifest_link.safetensors"
    symlink_shard.symlink_to(manifest_path)

    crafted = json.loads(manifest_path.read_text(encoding="utf-8"))
    crafted["entries"]["s1"]["file"] = f"{ENTRIES_DIRNAME}/evil_manifest_link.safetensors"
    manifest_path.write_text(json.dumps(crafted), encoding="utf-8")

    with pytest.raises(Wan22LatentCacheError, match="Symlink entry shard"):
        Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)

    build_wan22_latent_cache(cache_dir, spec, [_make_sample("s2", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert manifest_path.is_file()
    assert symlink_shard.is_symlink()
    reopened = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    assert reopened.sample_ids() == ("s2",)

    outside_file = tmp_path / "outside.safetensors"
    save_file({"z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16)}, str(outside_file))
    escape_link = cache_dir / ENTRIES_DIRNAME / "escape.safetensors"
    escape_link.symlink_to(outside_file)

    bad_paths = [
        "../outside.safetensors",
        "entries/../../outside.safetensors",
        "/etc/passwd",
        ".",
        "./.",
        "./entries/a.safetensors",
        "entries\\a.safetensors",
        "C:\\evil.safetensors",
        MANIFEST_FILENAME,
        f"{ENTRIES_DIRNAME}/escape.safetensors",
    ]
    base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for bad_path in bad_paths:
        tampered = json.loads(json.dumps(base_manifest))
        tampered["entries"]["s2"]["file"] = bad_path
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(Wan22LatentCacheError):
            Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)


def test_aborted_writer_and_overwrite_retry_semantics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "cache"
    s1 = _make_sample("initial", channels=8, hr_hw=(8, 8))
    build_wan22_latent_cache(cache_dir, spec, [s1])
    initial_manifest_text = (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
    initial_shards = set((cache_dir / ENTRIES_DIRNAME).iterdir())

    aborted_writer: Any = None
    with pytest.raises(RuntimeError, match="boom"):
        with Wan22LatentCacheWriter(cache_dir, spec, overwrite=True) as writer:
            aborted_writer = writer
            writer.write_entry(_make_sample("replacement", channels=8, hr_hw=(8, 8)))
            raise RuntimeError("boom")

    assert (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8") == initial_manifest_text
    assert set((cache_dir / ENTRIES_DIRNAME).iterdir()) == initial_shards
    with pytest.raises(Wan22LatentCacheError, match="aborted"):
        aborted_writer.write_entry(_make_sample("after-abort", channels=8, hr_hw=(8, 8)))
    with pytest.raises(Wan22LatentCacheError, match="aborted"):
        aborted_writer.finalize()

    def _fail_manifest_write(target: Path, payload: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cache_mod, "_atomic_write_json", _fail_manifest_write)
    failed_finalize_writer: Any = None
    with pytest.raises(OSError, match="disk full"):
        with Wan22LatentCacheWriter(cache_dir, spec, overwrite=True) as writer:
            failed_finalize_writer = writer
            writer.write_entry(_make_sample("staged-before-fail", channels=8, hr_hw=(8, 8)))

    assert (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8") == initial_manifest_text
    assert set((cache_dir / ENTRIES_DIRNAME).iterdir()) == initial_shards
    with pytest.raises(Wan22LatentCacheError, match="aborted"):
        failed_finalize_writer.write_entry(_make_sample("late", channels=8, hr_hw=(8, 8)))
    with pytest.raises(Wan22LatentCacheError, match="aborted"):
        failed_finalize_writer.finalize()
    monkeypatch.undo()

    retry_dir = tmp_path / "retry_cache"
    with pytest.raises(RuntimeError, match="first attempt failed"):
        with Wan22LatentCacheWriter(retry_dir, spec, overwrite=False) as writer:
            writer.write_entry(_make_sample("tmp", channels=8, hr_hw=(8, 8)))
            raise RuntimeError("first attempt failed")

    assert (retry_dir / ENTRIES_DIRNAME).is_dir()
    assert list((retry_dir / ENTRIES_DIRNAME).iterdir()) == []
    build_wan22_latent_cache(retry_dir, spec, [s1], overwrite=False, verify_all=True)

    with pytest.raises(Wan22LatentCacheError, match="already exists"):
        Wan22LatentCacheWriter(retry_dir, spec, overwrite=False)

    non_empty_entries = tmp_path / "non_empty_entries"
    (non_empty_entries / ENTRIES_DIRNAME).mkdir(parents=True)
    (non_empty_entries / ENTRIES_DIRNAME / "stray.safetensors").write_bytes(b"x")
    with pytest.raises(Wan22LatentCacheError, match="already exists"):
        Wan22LatentCacheWriter(non_empty_entries, spec, overwrite=False)

    extra_file_dir = tmp_path / "extra_file_dir"
    (extra_file_dir / ENTRIES_DIRNAME).mkdir(parents=True)
    (extra_file_dir / "stray.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="already exists"):
        Wan22LatentCacheWriter(extra_file_dir, spec, overwrite=False)


def test_resolve_vae_revision_hf_snapshot_vs_git(tmp_path: Path) -> None:
    snap_sha = "1" * 40
    git_sha = "2" * 40
    packed_sha = "3" * 40

    assert resolve_vae_revision("Wan-AI/Wan2.2-TI2V-5B-Diffusers", explicit_revision="explicit-rev") == "explicit-rev"
    with pytest.raises(Wan22LatentCacheError):
        resolve_vae_revision("Wan-AI/Wan2.2-TI2V-5B-Diffusers", explicit_revision="   ")

    hf_snap = tmp_path / "hub" / "models--Wan-AI--Wan2.2-TI2V-5B" / "snapshots" / snap_sha
    hf_snap.mkdir(parents=True)
    assert resolve_vae_revision(hf_snap) == snap_sha

    hf_refs_snap = tmp_path / "custom_repo" / "snapshots" / snap_sha
    hf_refs_snap.mkdir(parents=True)
    (tmp_path / "custom_repo" / "refs").mkdir()
    assert resolve_vae_revision(hf_refs_snap) == snap_sha

    git_under_snapshots = tmp_path / "work" / "snapshots" / snap_sha
    (git_under_snapshots / ".git" / "refs" / "heads").mkdir(parents=True)
    (git_under_snapshots / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (git_under_snapshots / ".git" / "refs" / "heads" / "main").write_text(f"{git_sha}\n", encoding="utf-8")
    assert resolve_vae_revision(git_under_snapshots) == git_sha

    packed_repo = tmp_path / "packed_repo"
    (packed_repo / ".git").mkdir(parents=True)
    (packed_repo / ".git" / "HEAD").write_text("ref: refs/heads/release\n", encoding="utf-8")
    (packed_repo / ".git" / "packed-refs").write_text(
        f"# pack-refs\n{packed_sha} refs/heads/release\n", encoding="utf-8"
    )
    assert resolve_vae_revision(packed_repo) == packed_sha

    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()
    with pytest.raises(Wan22LatentCacheError, match="Could not resolve VAE revision"):
        resolve_vae_revision(plain_dir)


def test_compute_source_digest_portable_root_and_rejection(tmp_path: Path) -> None:
    mount_a = tmp_path / "mount_a"
    mount_b = tmp_path / "mount_b"
    file_a = mount_a / "clips" / "001.mp4"
    file_b = mount_b / "clips" / "001.mp4"
    file_a.parent.mkdir(parents=True)
    file_b.parent.mkdir(parents=True)
    file_a.write_bytes(b"fake-video-payload")
    file_b.write_bytes(b"fake-video-payload")

    digest_a = compute_source_digest(file_a, root_dir=mount_a)
    digest_b = compute_source_digest(file_b, root_dir=mount_b)
    assert digest_a == digest_b
    assert digest_a != compute_source_digest(file_a)

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"fake-video-payload")
    with pytest.raises(Wan22LatentCacheError, match="outside root_dir"):
        compute_source_digest(outside, root_dir=mount_a)

    escape_link = mount_a / "clips" / "link.mp4"
    escape_link.symlink_to(outside)
    with pytest.raises(Wan22LatentCacheError, match="outside root_dir"):
        compute_source_digest(escape_link, root_dir=mount_a)

    with pytest.raises(Wan22LatentCacheError, match="does not exist"):
        compute_source_digest(mount_a / "missing.mp4", root_dir=mount_a)


def test_intra_build_overwrite_and_reclamation_ordering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "intra_cache"
    s_v1 = _make_sample("dup", channels=8, hr_hw=(8, 8))
    s_v2 = _make_sample("dup", channels=8, hr_hw=(8, 8))
    s_v2.z_lr.fill_(1.5)

    with Wan22LatentCacheWriter(cache_dir, spec) as writer:
        e1 = writer.write_entry(s_v1)
        with pytest.raises(Wan22LatentCacheError, match="Duplicate sample_id"):
            writer.write_entry(s_v2)
        e2 = writer.write_entry(s_v2, allow_overwrite_entry=True)
        assert e1.file != e2.file
        assert (cache_dir / e1.file).is_file()
        assert (cache_dir / e2.file).is_file()

    assert not (cache_dir / e1.file).exists()
    assert (cache_dir / e2.file).is_file()
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    torch.testing.assert_close(reader.read("dup").z_lr, torch.full_like(s_v2.z_lr, 1.5, dtype=torch.bfloat16))

    def _boom_reclaim(paths: Any) -> None:
        raise RuntimeError("reclaim failure")

    monkeypatch.setattr(cache_mod, "_unlink_paths_best_effort", _boom_reclaim)
    with pytest.raises(RuntimeError, match="reclaim failure"):
        with Wan22LatentCacheWriter(cache_dir, spec, overwrite=True) as writer:
            writer.write_entry(_make_sample("published-before-reclaim", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    reopened = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    assert reopened.sample_ids() == ("published-before-reclaim",)
    assert reopened.validate_all() == 1


def test_git_worktree_detached_head_and_symlink_entries_dir(tmp_path: Path) -> None:
    detached_sha = "4" * 40
    detached_repo = tmp_path / "detached"
    (detached_repo / ".git").mkdir(parents=True)
    (detached_repo / ".git" / "HEAD").write_text(f"{detached_sha}\n", encoding="utf-8")
    assert resolve_vae_revision(detached_repo) == detached_sha

    wt_sha = "5" * 40
    common_git = tmp_path / "main_repo" / ".git"
    wt_git = common_git / "worktrees" / "wt1"
    (common_git / "refs" / "heads").mkdir(parents=True)
    wt_git.mkdir(parents=True)
    (common_git / "refs" / "heads" / "feat").write_text(f"{wt_sha}\n", encoding="utf-8")
    (wt_git / "HEAD").write_text("ref: refs/heads/feat\n", encoding="utf-8")
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    wt_dir = tmp_path / "linked_wt"
    wt_dir.mkdir()
    (wt_dir / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    assert resolve_vae_revision(wt_dir) == wt_sha

    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    sym_cache = tmp_path / "sym_entries_cache"
    sym_cache.mkdir()
    empty_target = tmp_path / "empty_target"
    empty_target.mkdir()
    (sym_cache / ENTRIES_DIRNAME).symlink_to(empty_target)
    with pytest.raises(Wan22LatentCacheError, match="non-symlink directory"):
        Wan22LatentCacheWriter(sym_cache, spec, overwrite=False)
    with pytest.raises(Wan22LatentCacheError, match="non-symlink directory"):
        Wan22LatentCacheWriter(sym_cache, spec, overwrite=True)


def test_corrupted_shard_metadata_keys_and_missing_sample(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "meta_corrupt"
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 8))])
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)

    with pytest.raises(Wan22LatentCacheError, match="not found"):
        reader.read("unknown-id")

    shard_path = cache_dir / reader.manifest["entries"]["s1"]["file"]
    save_file(
        {"z_lr": torch.zeros((8, 3, 4, 6), dtype=torch.bfloat16)},
        str(shard_path),
        metadata={"sample_id": "s1"},
    )
    with pytest.raises(Wan22LatentCacheError, match="Unexpected tensor keys"):
        reader.read("s1", verify_checksum=False)


def test_orig_hr_bounds_validation_write_manifest_and_read(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    too_large = _make_sample("too-large", channels=8, hr_hw=(8, 12), orig_hr_size=(129, 192))
    with pytest.raises(Wan22LatentCacheError, match="exceeds pixel bounds"):
        build_wan22_latent_cache(tmp_path / "too_large", spec, [too_large])

    excess_pad = _make_sample("excess-pad", channels=8, hr_hw=(8, 12), orig_hr_size=(96, 192))
    with pytest.raises(Wan22LatentCacheError, match="effective_spatial_multiple"):
        build_wan22_latent_cache(tmp_path / "excess_pad", spec, [excess_pad], require_patch_aligned=True)

    build_wan22_latent_cache(tmp_path / "excess_pad_relaxed", spec, [excess_pad], require_patch_aligned=False)
    with pytest.raises(Wan22LatentCacheError, match="effective_spatial_multiple"):
        Wan22LatentCacheReader.open(tmp_path / "excess_pad_relaxed", expected_spec=spec, require_patch_aligned=True)
    relaxed = Wan22LatentCacheReader.open(
        tmp_path / "excess_pad_relaxed", expected_spec=spec, require_patch_aligned=False
    )
    assert relaxed.read("excess-pad").orig_hr_height == 96

    good_dir = tmp_path / "tampered_orig"
    build_wan22_latent_cache(good_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 12), orig_hr_size=(120, 192))])
    manifest_path = good_dir / MANIFEST_FILENAME
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["entries"]["s1"]["orig_hr_width"] = 193
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="exceeds pixel bounds"):
        Wan22LatentCacheReader.open(good_dir, expected_spec=spec)


def test_prompt_mask_left_aligned_non_empty_and_on_disk_rank(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    def _sample_with_mask(mask: torch.Tensor) -> Any:
        return Wan22LatentCacheSample(
            sample_id="p1",
            z_lr=torch.zeros((8, 2, 4, 4)),
            z_hr=torch.zeros((8, 2, 8, 8)),
            prompt_embeds=torch.randn((mask.shape[-1], 16), dtype=torch.bfloat16),
            prompt_embeds_mask=mask,
        )

    with pytest.raises(Wan22LatentCacheError, match="at least one True"):
        build_wan22_latent_cache(
            tmp_path / "all_false", spec, [_sample_with_mask(torch.tensor([False, False, False], dtype=torch.bool))]
        )
    for bad_mask in (
        torch.tensor([False, True], dtype=torch.bool),
        torch.tensor([True, False, True], dtype=torch.bool),
    ):
        with pytest.raises(Wan22LatentCacheError, match="left-aligned"):
            build_wan22_latent_cache(tmp_path / f"bad_mask_{bad_mask.numel()}", spec, [_sample_with_mask(bad_mask)])

    good_dir = tmp_path / "prompt_rank"
    build_wan22_latent_cache(good_dir, spec, [_sample_with_mask(torch.tensor([True, True, False], dtype=torch.bool))])
    reader = Wan22LatentCacheReader.open(good_dir, expected_spec=spec)
    shard_path = good_dir / reader.manifest["entries"]["p1"]["file"]
    entry = reader._entries["p1"]
    valid_meta = cache_mod._expected_shard_metadata(
        entry.sample_id,
        spec,
        spec.digest(),
        orig_hr_height=entry.orig_hr_height,
        orig_hr_width=entry.orig_hr_width,
        orig_lr_height=entry.orig_lr_height,
        orig_lr_width=entry.orig_lr_width,
        source_digest=entry.source_digest,
    )

    save_file(
        {
            "z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16),
            "z_hr": torch.zeros((8, 2, 8, 8), dtype=torch.bfloat16),
            "prompt_embeds": torch.randn((1, 3, 16), dtype=torch.bfloat16),
            "prompt_embeds_mask": torch.tensor([True, True, False], dtype=torch.bool),
        },
        str(shard_path),
        metadata=valid_meta,
    )
    with pytest.raises(Wan22LatentCacheError, match="2D on disk"):
        reader.read("p1", verify_checksum=False)

    save_file(
        {
            "z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16),
            "z_hr": torch.zeros((8, 2, 8, 8), dtype=torch.bfloat16),
            "prompt_embeds": torch.randn((3, 16), dtype=torch.bfloat16),
            "prompt_embeds_mask": torch.tensor([[True, True, False]], dtype=torch.bool),
        },
        str(shard_path),
        metadata=valid_meta,
    )
    with pytest.raises(Wan22LatentCacheError, match="1D on disk"):
        reader.read("p1", verify_checksum=False)


def test_offline_item_collation_with_embeds_padding_2_no_padding(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    s1 = Wan22LatentCacheSample(
        sample_id="b0",
        z_lr=torch.randn((8, 2, 4, 6)),
        z_hr=torch.randn((8, 2, 8, 12)),
        prompt_embeds=torch.randn((5, 16), dtype=torch.bfloat16),
        prompt_embeds_mask=torch.tensor([True, True, True, False, False], dtype=torch.bool),
    )
    s2 = Wan22LatentCacheSample(
        sample_id="b1",
        z_lr=torch.randn((8, 2, 4, 6)),
        z_hr=torch.randn((8, 2, 8, 12)),
        prompt_embeds=torch.randn((5, 16), dtype=torch.bfloat16),
        prompt_embeds_mask=torch.tensor([True, True, True, True, True], dtype=torch.bool),
    )
    cache_dir = tmp_path / "collate_cache"
    build_wan22_latent_cache(cache_dir, spec, [s1, s2], verify_all=True)
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    items = [reader.read("b0").to_offline_item(), reader.read("b1").to_offline_item()]

    batch_z_lr = torch.stack([it["z_lr"] for it in items], dim=0)
    batch_z_hr = torch.stack([it["z_hr"] for it in items], dim=0)
    batch_embeds = torch.stack([it["prompt_embeds"] for it in items], dim=0)
    batch_mask = torch.stack([it["prompt_embeds_mask"] for it in items], dim=0)
    assert batch_z_lr.shape == (2, 8, 2, 4, 6)
    assert batch_z_hr.shape == (2, 8, 2, 8, 12)
    assert batch_embeds.shape == (2, 5, 16)
    assert batch_mask.shape == (2, 5)
    assert batch_mask.dtype == torch.bool

    jagged = torch.nested.as_nested_tensor(
        [batch_embeds[i, batch_mask[i], :] for i in range(batch_embeds.shape[0])], layout=torch.jagged
    )
    assert jagged.is_nested
    assert jagged[0].shape == (3, 16)
    assert jagged[1].shape == (5, 16)
    torch.testing.assert_close(jagged[0], s1.prompt_embeds[:3], rtol=0, atol=0)
    torch.testing.assert_close(jagged[1], s2.prompt_embeds[:5], rtol=0, atol=0)

    try:
        from tensordict import TensorDict
    except ImportError:
        TensorDict = None
    if TensorDict is not None:
        padding_path = Path(__file__).resolve().parents[2] / "verl_omni/workers/utils/padding.py"
        if padding_path.is_file():
            pad_spec = importlib.util.spec_from_file_location("verl_omni_padding_under_test", padding_path)
            assert pad_spec is not None and pad_spec.loader is not None
            pad_mod = importlib.util.module_from_spec(pad_spec)
            pad_spec.loader.exec_module(pad_mod)
            td = TensorDict(
                {
                    "z_lr": batch_z_lr,
                    "z_hr": batch_z_hr,
                    "prompt_embeds": batch_embeds,
                    "prompt_embeds_mask": batch_mask,
                },
                batch_size=[2],
            )
            packed = pad_mod.embeds_padding_2_no_padding(td)
            assert packed["prompt_embeds"].is_nested
            assert packed["prompt_embeds"][0].shape == (3, 16)
            assert packed["prompt_embeds"][1].shape == (5, 16)


def test_writer_and_reader_symlink_and_non_dir_defenses(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    file_as_cache = tmp_path / "file_as_cache"
    file_as_cache.write_text("not a dir", encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="not a directory"):
        Wan22LatentCacheWriter(file_as_cache, spec, overwrite=True)

    file_as_entries = tmp_path / "file_as_entries"
    file_as_entries.mkdir()
    (file_as_entries / ENTRIES_DIRNAME).write_text("not a dir", encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="non-symlink directory"):
        Wan22LatentCacheWriter(file_as_entries, spec, overwrite=True)

    cache_dir = tmp_path / "valid_cache"
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 8))])

    sym_manifest_dir = tmp_path / "sym_manifest_cache"
    sym_manifest_dir.mkdir()
    (sym_manifest_dir / MANIFEST_FILENAME).symlink_to(cache_dir / MANIFEST_FILENAME)
    with pytest.raises(Wan22LatentCacheError, match="Symlink cache manifest"):
        Wan22LatentCacheReader.open(sym_manifest_dir, expected_spec=spec)

    sym_entries_read = tmp_path / "sym_entries_read"
    sym_entries_read.mkdir()
    (sym_entries_read / MANIFEST_FILENAME).write_text(
        (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"), encoding="utf-8"
    )
    (sym_entries_read / ENTRIES_DIRNAME).symlink_to(cache_dir / ENTRIES_DIRNAME)
    with pytest.raises(Wan22LatentCacheError, match="Symlink cache entries directory"):
        Wan22LatentCacheReader.open(sym_entries_read, expected_spec=spec)

    sub_target = tmp_path / "outside_dir"
    sub_target.mkdir()
    save_file({"z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16)}, str(sub_target / "foo.safetensors"))
    (cache_dir / ENTRIES_DIRNAME / "sub").symlink_to(sub_target)
    manifest_path = cache_dir / MANIFEST_FILENAME
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["entries"]["s1"]["file"] = f"{ENTRIES_DIRNAME}/sub/foo.safetensors"
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="escapes|Symlink"):
        Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)


def test_direct_finalize_mid_write_and_intra_build_abort_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    direct_dir = tmp_path / "direct_finalize_fail"
    writer = Wan22LatentCacheWriter(direct_dir, spec)
    e1 = writer.write_entry(_make_sample("s1", channels=8, hr_hw=(8, 8)))
    assert (direct_dir / e1.file).is_file()

    def _fail_json(target: Path, payload: Any, **kwargs: Any) -> None:
        raise OSError("direct finalize error")

    monkeypatch.setattr(cache_mod, "_atomic_write_json", _fail_json)
    with pytest.raises(OSError, match="direct finalize error"):
        writer.finalize()
    monkeypatch.undo()
    assert not (direct_dir / e1.file).exists()
    with pytest.raises(Wan22LatentCacheError, match="aborted"):
        writer.write_entry(_make_sample("s2", channels=8, hr_hw=(8, 8)))

    mid_write_dir = tmp_path / "mid_write_fail"
    w_mid = Wan22LatentCacheWriter(mid_write_dir, spec)

    def _fail_sha(path: Path) -> str:
        raise OSError("hash read failed")

    monkeypatch.setattr(cache_mod, "_sha256_file", _fail_sha)
    with pytest.raises(OSError, match="hash read failed"):
        w_mid.write_entry(_make_sample("s1", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()
    assert list((mid_write_dir / ENTRIES_DIRNAME).iterdir()) == []

    intra_abort_dir = tmp_path / "intra_abort"
    e_v1_path: Path | None = None
    e_v2_path: Path | None = None
    with pytest.raises(RuntimeError, match="abort both"):
        with Wan22LatentCacheWriter(intra_abort_dir, spec) as w_intra:
            e_v1 = w_intra.write_entry(_make_sample("dup", channels=8, hr_hw=(8, 8)))
            e_v2 = w_intra.write_entry(_make_sample("dup", channels=8, hr_hw=(8, 8)), allow_overwrite_entry=True)
            e_v1_path = intra_abort_dir / e_v1.file
            e_v2_path = intra_abort_dir / e_v2.file
            assert e_v1_path.is_file() and e_v2_path.is_file()
            raise RuntimeError("abort both")
    assert e_v1_path is not None and not e_v1_path.exists()
    assert e_v2_path is not None and not e_v2_path.exists()
    assert list((intra_abort_dir / ENTRIES_DIRNAME).iterdir()) == []


def test_encoder_adapter_shape_and_stride_validation() -> None:
    mean, std = _make_norm_vectors(8)

    class _BadShapeVAE:
        def __init__(self, output: Any) -> None:
            self.config = types.SimpleNamespace(latents_mean=mean.tolist(), latents_std=std.tolist())
            self._output = output

        def encode(self, x: torch.Tensor) -> Any:
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(mean=self._output))

    good_video = torch.randn((3, 5, 32, 64), dtype=torch.float32)

    adapter_bad_shape = Wan22LatentEncoderAdapter(_BadShapeVAE(torch.zeros((1, 8, 2, 3, 4), dtype=torch.float32)))
    with pytest.raises(Wan22LatentCacheError, match="output shape"):
        adapter_bad_shape.encode_video(good_video, normalize=True)
    with pytest.raises(Wan22LatentCacheError, match="output shape"):
        adapter_bad_shape.encode_video(good_video, normalize=False)

    adapter_int_out = Wan22LatentEncoderAdapter(_BadShapeVAE(torch.zeros((1, 8, 2, 2, 4), dtype=torch.int64)))
    with pytest.raises(Wan22LatentCacheError, match="floating-point"):
        adapter_int_out.encode_video(good_video, normalize=False)

    with pytest.raises(Wan22LatentCacheError, match="divisible by spatial_stride"):
        adapter_bad_shape.encode_video(torch.randn((3, 5, 30, 64), dtype=torch.float32))
    with pytest.raises(Wan22LatentCacheError, match="strictly positive"):
        adapter_bad_shape.encode_video(torch.randn((0, 3, 5, 32, 64), dtype=torch.float32))


def test_manifest_strictness_and_corrupted_shards_without_checksum(tmp_path: Path) -> None:
    paired_spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "strict_manifest"
    s1 = _make_sample("s1", channels=8, t_v=2, lr_hw=(4, 4), hr_hw=(8, 8), with_prompt=True)
    build_wan22_latent_cache(cache_dir, paired_spec, [s1])
    manifest_path = cache_dir / MANIFEST_FILENAME
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for mutator in (
        lambda m: m["entries"]["s1"].__setitem__("has_prompt_embeds", "false"),
        lambda m: m["entries"]["s1"].__setitem__("metadata", []),
        lambda m: m["entries"]["s1"].__setitem__("z_lr_shape", [4, 2, 4, 4]),
        lambda m: m["entries"]["s1"].__setitem__("z_hr_shape", [8, 3, 8, 8]),
        lambda m: m["entries"]["s1"].__setitem__("z_hr_shape", [8, 2, 7, 8]),
    ):
        bad_m = json.loads(json.dumps(orig_manifest))
        mutator(bad_m)
        manifest_path.write_text(json.dumps(bad_m), encoding="utf-8")
        with pytest.raises(Wan22LatentCacheError):
            Wan22LatentCacheReader.open(cache_dir, expected_spec=paired_spec)

    manifest_path.write_text(json.dumps(orig_manifest), encoding="utf-8")
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=paired_spec)
    entry = reader._entries["s1"]
    shard_path = cache_dir / entry.file
    valid_meta = cache_mod._expected_shard_metadata(
        entry.sample_id,
        paired_spec,
        paired_spec.digest(),
        orig_hr_height=entry.orig_hr_height,
        orig_hr_width=entry.orig_hr_width,
        orig_lr_height=entry.orig_lr_height,
        orig_lr_width=entry.orig_lr_width,
        source_digest=entry.source_digest,
    )
    base_tensors = {
        "z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16),
        "z_hr": torch.zeros((8, 2, 8, 8), dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros((5, 16), dtype=torch.bfloat16),
        "prompt_embeds_mask": torch.tensor([True, True, True, True, False], dtype=torch.bool),
    }

    bad_shard_payloads: list[dict[str, torch.Tensor]] = [
        {**base_tensors, "extra": torch.zeros((1,), dtype=torch.bfloat16)},
        {k: v for k, v in base_tensors.items() if k != "prompt_embeds_mask"},
        {**base_tensors, "prompt_embeds_mask": torch.tensor([True, True], dtype=torch.bool)},
        {**base_tensors, "prompt_embeds_mask": torch.tensor([False, True, True, False, False], dtype=torch.bool)},
        {**base_tensors, "prompt_embeds_mask": torch.zeros((5,), dtype=torch.bool)},
        {**base_tensors, "z_lr": torch.full((8, 2, 4, 4), float("nan"), dtype=torch.bfloat16)},
        {**base_tensors, "z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.float32)},
        {**base_tensors, "z_lr": torch.zeros((8, 2, 4, 5), dtype=torch.bfloat16)},
    ]
    for payload in bad_shard_payloads:
        save_file(payload, str(shard_path), metadata=valid_meta)
        with pytest.raises(Wan22LatentCacheError):
            reader.read("s1", verify_checksum=False)

    lr_spec = _make_spec(latent_channels=8, cache_mode="lr_only", storage_dtype="bfloat16")
    lr_dir = tmp_path / "lr_corrupt"
    build_wan22_latent_cache(lr_dir, lr_spec, [_make_sample("lr1", channels=8, t_v=2, lr_hw=(4, 4), hr_hw=None)])
    lr_reader = Wan22LatentCacheReader.open(lr_dir, expected_spec=lr_spec)
    lr_entry = lr_reader._entries["lr1"]
    lr_meta = cache_mod._expected_shard_metadata(
        lr_entry.sample_id,
        lr_spec,
        lr_spec.digest(),
        orig_hr_height=None,
        orig_hr_width=None,
        orig_lr_height=None,
        orig_lr_width=None,
        source_digest=lr_entry.source_digest,
    )
    save_file(
        {
            "z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16),
            "z_hr": torch.zeros((8, 2, 8, 8), dtype=torch.bfloat16),
        },
        str(lr_dir / lr_entry.file),
        metadata=lr_meta,
    )
    with pytest.raises(Wan22LatentCacheError, match="Unexpected tensor keys"):
        lr_reader.read("lr1", verify_checksum=False)


def test_subnormal_std_5d_1080p_padding_unreadable_source_and_bad_git_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mean, std = _make_norm_vectors(8)
    subnormal_std = std.clone()
    subnormal_std[0] = 1e-40
    with pytest.raises(Wan22LatentCacheError, match="non-finite inverse scale"):
        compute_latent_norm_digest(mean, subnormal_std, latent_channels=8)
    with pytest.raises(Wan22LatentCacheError, match="non-finite inverse scale"):
        normalize_wan22_latents(torch.zeros((8, 2, 4, 4)), mean, subnormal_std)

    video_5d_1080p = torch.randn((1, 3, 17, 1080, 1920), dtype=torch.float32)
    padded_5d, orig_hw = pad_video_to_multiple(video_5d_1080p, multiple=32, mode="replicate")
    assert orig_hw == (1080, 1920)
    assert padded_5d.shape == (1, 3, 17, 1088, 1920)
    torch.testing.assert_close(crop_video_to_size(padded_5d, 1080, 1920), video_5d_1080p, rtol=0, atol=0)

    src_file = tmp_path / "video.mp4"
    src_file.write_bytes(b"abc")

    def _fail_read(path: Path) -> str:
        raise OSError("permission denied")

    monkeypatch.setattr(cache_mod, "_sha256_file", _fail_read)
    with pytest.raises(Wan22LatentCacheError, match="Failed to read source file"):
        compute_source_digest(src_file)
    monkeypatch.undo()

    bad_git = tmp_path / "bad_git"
    (bad_git / ".git").mkdir(parents=True)
    (bad_git / ".git" / "HEAD").write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(Wan22LatentCacheError, match="Failed to read Git revision"):
        resolve_vae_revision(bad_git)

    with pytest.raises(Wan22LatentCacheError, match="Could not resolve VAE revision"):
        resolve_vae_revision(src_file)


def test_untrusted_old_manifest_never_deletes_unrelated_files_and_rejects_symlink_manifest(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "untrusted_gc"
    (cache_dir / ENTRIES_DIRNAME).mkdir(parents=True)
    unrelated = cache_dir / ENTRIES_DIRNAME / "other.safetensors"
    save_file({"z_lr": torch.zeros((8, 2, 4, 4), dtype=torch.bfloat16)}, str(unrelated))

    crafted_manifest = cache_dir / MANIFEST_FILENAME
    crafted_manifest.write_text(
        json.dumps({"entries": {"x": {"file": f"{ENTRIES_DIRNAME}/other.safetensors"}}}), encoding="utf-8"
    )
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("fresh", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert unrelated.is_file()
    assert Wan22LatentCacheReader.open(cache_dir, expected_spec=spec).sample_ids() == ("fresh",)

    crafted_manifest.write_bytes(b"\xff\xfe\xfd")
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("after-corrupt", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert unrelated.is_file()
    assert Wan22LatentCacheReader.open(cache_dir, expected_spec=spec).sample_ids() == ("after-corrupt",)

    sym_dir = tmp_path / "sym_writer_manifest"
    sym_dir.mkdir()
    target_manifest = tmp_path / "real_manifest.json"
    target_manifest.write_text("{}", encoding="utf-8")
    (sym_dir / MANIFEST_FILENAME).symlink_to(target_manifest)
    with pytest.raises(Wan22LatentCacheError, match="Symlink cache manifest"):
        Wan22LatentCacheWriter(sym_dir, spec, overwrite=False)
    with pytest.raises(Wan22LatentCacheError, match="Symlink cache manifest"):
        Wan22LatentCacheWriter(sym_dir, spec, overwrite=True)


def test_concurrent_overwrite_false_writers_do_not_clobber(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "locked_cache"

    with Wan22LatentCacheWriter(cache_dir, spec, overwrite=False) as writer_a:
        with pytest.raises(Wan22LatentCacheError, match="already holds the lock"):
            Wan22LatentCacheWriter(cache_dir, spec, overwrite=False)
        with pytest.raises(Wan22LatentCacheError, match="already holds the lock"):
            Wan22LatentCacheWriter(cache_dir, spec, overwrite=True)
        writer_a.write_entry(_make_sample("from-a", channels=8, hr_hw=(8, 8)))
        with pytest.raises(Wan22LatentCacheError, match="already holds the lock"):
            Wan22LatentCacheWriter(cache_dir, spec, overwrite=True)

    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    assert reader.sample_ids() == ("from-a",)
    assert reader.validate_all() == 1

    fallback_dir = tmp_path / "no_flock_race"
    monkeypatch.setattr(cache_mod, "fcntl", None)
    w1 = Wan22LatentCacheWriter(fallback_dir, spec, overwrite=False)
    w2 = Wan22LatentCacheWriter(fallback_dir, spec, overwrite=False)
    e1 = w1.write_entry(_make_sample("winner", channels=8, hr_hw=(8, 8)))
    e2 = w2.write_entry(_make_sample("loser", channels=8, hr_hw=(8, 8)))
    w1.finalize()
    with pytest.raises(Wan22LatentCacheError, match="already exists"):
        w2.finalize()
    monkeypatch.undo()

    assert (fallback_dir / e1.file).is_file()
    assert not (fallback_dir / e2.file).exists()
    reopened = Wan22LatentCacheReader.open(fallback_dir, expected_spec=spec)
    assert reopened.sample_ids() == ("winner",)
    assert reopened.validate_all() == 1


def test_post_replace_keyboard_interrupt_preserves_published_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    link_dir = tmp_path / "post_link_interrupt"
    real_link = os.link

    def _interrupt_after_manifest_link(src: Any, dst: Any) -> None:
        real_link(src, dst)
        if Path(dst).name == MANIFEST_FILENAME:
            raise KeyboardInterrupt("interrupted right after os.link")

    monkeypatch.setattr(os, "link", _interrupt_after_manifest_link)
    with pytest.raises(KeyboardInterrupt, match="interrupted right after os.link"):
        with Wan22LatentCacheWriter(link_dir, spec, overwrite=False) as writer:
            writer.write_entry(_make_sample("survives-link", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    link_reader = Wan22LatentCacheReader.open(link_dir, expected_spec=spec)
    assert link_reader.sample_ids() == ("survives-link",)
    assert link_reader.validate_all() == 1

    replace_dir = tmp_path / "post_replace_overwrite_interrupt"
    build_wan22_latent_cache(replace_dir, spec, [_make_sample("old-gen", channels=8, hr_hw=(8, 8))])
    real_replace = os.replace

    def _interrupt_after_manifest_replace(src: Any, dst: Any) -> None:
        real_replace(src, dst)
        if Path(dst).name == MANIFEST_FILENAME:
            raise KeyboardInterrupt("interrupted right after os.replace")

    monkeypatch.setattr(os, "replace", _interrupt_after_manifest_replace)
    with pytest.raises(KeyboardInterrupt, match="interrupted right after os.replace"):
        with Wan22LatentCacheWriter(replace_dir, spec, overwrite=True) as writer:
            writer.write_entry(_make_sample("survives-replace", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    reader = Wan22LatentCacheReader.open(replace_dir, expected_spec=spec)
    assert reader.sample_ids() == ("survives-replace",)
    assert reader.validate_all() == 1

    eio_dir = tmp_path / "lstat_eio_uncertain"
    build_wan22_latent_cache(eio_dir, spec, [_make_sample("prior", channels=8, hr_hw=(8, 8))])
    real_lstat = os.lstat
    hit_manifest_replace = False

    def _lstat_eio_after_replace(path: Any, *args: Any, **kwargs: Any) -> Any:
        if hit_manifest_replace and Path(path).name == MANIFEST_FILENAME:
            raise OSError(errno.EIO, "lstat io error")
        return real_lstat(path, *args, **kwargs)

    def _replace_flag_then_fail(src: Any, dst: Any) -> None:
        nonlocal hit_manifest_replace
        real_replace(src, dst)
        if Path(dst).name == MANIFEST_FILENAME:
            hit_manifest_replace = True
            raise OSError(errno.EIO, "transient io error after replace")

    monkeypatch.setattr(os, "replace", _replace_flag_then_fail)
    monkeypatch.setattr(os, "lstat", _lstat_eio_after_replace)
    uncertain_writer: Any = None
    with pytest.raises(OSError, match="transient io error"):
        with Wan22LatentCacheWriter(eio_dir, spec, overwrite=True) as writer:
            uncertain_writer = writer
            writer.write_entry(_make_sample("uncertain-new", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    assert uncertain_writer._publish_uncertain is True
    with pytest.raises(Wan22LatentCacheError, match="uncertain manifest publication"):
        uncertain_writer.write_entry(_make_sample("after-uncertain", channels=8, hr_hw=(8, 8)))
    with pytest.raises(Wan22LatentCacheError, match="uncertain manifest publication"):
        uncertain_writer.finalize()
    eio_reader = Wan22LatentCacheReader.open(eio_dir, expected_spec=spec)
    assert eio_reader.sample_ids() == ("uncertain-new",)
    assert eio_reader.validate_all() == 1

    cache_dir2 = tmp_path / "post_replace_fsync_interrupt"

    def _interrupt_dir_fsync(dir_path: Path) -> None:
        if dir_path == cache_dir2:
            raise KeyboardInterrupt("interrupted during dir fsync")

    monkeypatch.setattr(cache_mod, "_fsync_dir", _interrupt_dir_fsync)
    with pytest.raises(KeyboardInterrupt, match="interrupted during dir fsync"):
        with Wan22LatentCacheWriter(cache_dir2, spec) as writer:
            writer.write_entry(_make_sample("survives-fsync", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    reader2 = Wan22LatentCacheReader.open(cache_dir2, expected_spec=spec)
    assert reader2.sample_ids() == ("survives-fsync",)
    assert reader2.validate_all() == 1


def test_empty_build_rejected_by_default_and_preserves_prior_cache(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "empty_guard"
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("existing", channels=8, hr_hw=(8, 8))], verify_all=True)
    prior_manifest = (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")

    with pytest.raises(Wan22LatentCacheError, match="empty latent cache build"):
        build_wan22_latent_cache(cache_dir, spec, [], overwrite=True, verify_all=True)

    assert (cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8") == prior_manifest
    assert Wan22LatentCacheReader.open(cache_dir, expected_spec=spec).validate_all() == 1

    empty_dir = tmp_path / "explicit_empty"
    build_wan22_latent_cache(empty_dir, spec, [], allow_empty=True, verify_all=True)
    assert len(Wan22LatentCacheReader.open(empty_dir, expected_spec=spec)) == 0


def test_encoder_adapter_direct_tensor_autocast_eval_mode_and_norm_aliasing() -> None:
    channels = 8
    mean, std = _make_norm_vectors(channels)

    class _DirectTensorVAE:
        def __init__(self, *, training: bool = False, force_dtype: torch.dtype | None = None) -> None:
            self.config = types.SimpleNamespace(latents_mean=mean, latents_std=std)
            self.training = training
            self._force_dtype = force_dtype
            self.autocast_states: list[bool] = []
            self.weight = torch.randn((channels, 3), dtype=torch.float32)

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            self.autocast_states.append(torch.is_autocast_enabled("cpu"))
            sliced = x[:, :, ::4, ::16, ::16]
            proj = torch.einsum("oc,bcthw->bothw", self.weight.to(x.dtype), sliced)
            return proj if self._force_dtype is None else proj.to(self._force_dtype)

    video = torch.randn((3, 5, 32, 64), dtype=torch.float32)
    vae = _DirectTensorVAE(training=False)
    adapter = Wan22LatentEncoderAdapter(vae, encode_dtype="float32", storage_dtype="float32")
    ref = adapter.encode_video(video)
    assert ref.shape == (channels, 2, 2, 4)
    assert ref.dtype == torch.float32
    assert vae.autocast_states == [False]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        under_autocast = adapter.encode_video(video)
    assert vae.autocast_states == [False, False]
    torch.testing.assert_close(under_autocast, ref, rtol=0, atol=0)

    mean.add_(10.0)
    std.mul_(5.0)
    after_mutation = adapter.encode_video(video)
    torch.testing.assert_close(after_mutation, ref, rtol=0, atol=0)

    train_adapter = Wan22LatentEncoderAdapter(_DirectTensorVAE(training=True))
    with pytest.raises(Wan22LatentCacheError, match=r"eval\(\) mode"):
        train_adapter.encode_video(video)

    wrong_dtype_adapter = Wan22LatentEncoderAdapter(_DirectTensorVAE(force_dtype=torch.bfloat16))
    with pytest.raises(Wan22LatentCacheError, match="output dtype"):
        wrong_dtype_adapter.encode_video(video)


def test_collate_wan22_latent_batch_variable_prompts_and_errors(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    s1 = Wan22LatentCacheSample(
        sample_id="v1",
        z_lr=torch.randn((8, 2, 4, 6)),
        z_hr=torch.randn((8, 2, 8, 12)),
        prompt_embeds=torch.randn((3, 16), dtype=torch.bfloat16),
        prompt_embeds_mask=torch.tensor([True, True, False], dtype=torch.bool),
        orig_hr_height=120,
        orig_hr_width=192,
        orig_lr_height=60,
        orig_lr_width=96,
    )
    s2 = Wan22LatentCacheSample(
        sample_id="v2",
        z_lr=torch.randn((8, 2, 4, 6)),
        z_hr=torch.randn((8, 2, 8, 12)),
        prompt_embeds=torch.randn((5, 16), dtype=torch.bfloat16),
        prompt_embeds_mask=torch.tensor([True, True, True, True, True], dtype=torch.bool),
        orig_hr_height=128,
        orig_hr_width=184,
        orig_lr_height=64,
        orig_lr_width=92,
    )
    cache_dir = tmp_path / "var_prompt_cache"
    build_wan22_latent_cache(cache_dir, spec, [s1, s2], verify_all=True)
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    items = [reader.read("v1").to_offline_item(), reader.read("v2").to_offline_item()]

    batch = collate_wan22_latent_batch(items)
    assert batch["sample_id"] == ["v1", "v2"]
    assert batch["z_lr"].shape == (2, 8, 2, 4, 6)
    assert batch["z_hr"].shape == (2, 8, 2, 8, 12)
    assert batch["prompt_embeds"].shape == (2, 5, 16)
    assert batch["prompt_embeds_mask"].shape == (2, 5)
    assert batch["prompt_embeds_mask"].dtype == torch.bool
    torch.testing.assert_close(batch["prompt_embeds"][0, 3:], torch.zeros((2, 16), dtype=torch.bfloat16))
    assert torch.equal(batch["prompt_embeds_mask"][0], torch.tensor([True, True, False, False, False]))
    assert torch.equal(batch["orig_hr_height"], torch.tensor([120, 128], dtype=torch.int64))
    assert torch.equal(batch["orig_lr_width"], torch.tensor([96, 92], dtype=torch.int64))

    jagged = torch.nested.as_nested_tensor(
        [batch["prompt_embeds"][i, batch["prompt_embeds_mask"][i], :] for i in range(2)], layout=torch.jagged
    )
    assert jagged[0].shape == (2, 16)
    assert jagged[1].shape == (5, 16)

    try:
        from tensordict import TensorDict
    except ImportError:
        TensorDict = None
    if TensorDict is not None:
        padding_path = Path(__file__).resolve().parents[2] / "verl_omni/workers/utils/padding.py"
        if padding_path.is_file():
            pad_spec = importlib.util.spec_from_file_location("verl_omni_padding_varlen", padding_path)
            assert pad_spec is not None and pad_spec.loader is not None
            pad_mod = importlib.util.module_from_spec(pad_spec)
            pad_spec.loader.exec_module(pad_mod)
            td = TensorDict(
                {
                    "z_lr": batch["z_lr"],
                    "z_hr": batch["z_hr"],
                    "prompt_embeds": batch["prompt_embeds"],
                    "prompt_embeds_mask": batch["prompt_embeds_mask"],
                },
                batch_size=[2],
            )
            packed = pad_mod.embeds_padding_2_no_padding(td)
            assert packed["prompt_embeds"].is_nested
            assert packed["prompt_embeds"][0].shape == (2, 16)
            assert packed["prompt_embeds"][1].shape == (5, 16)

    no_prompt_item = {k: v for k, v in items[1].items() if not k.startswith("prompt_embeds")}
    with pytest.raises(Wan22LatentCacheError, match="mixed batch"):
        collate_wan22_latent_batch([items[0], no_prompt_item])

    no_orig_hr = {k: v for k, v in items[1].items() if not k.startswith("orig_hr_")}
    with pytest.raises(Wan22LatentCacheError, match="mixed batch"):
        collate_wan22_latent_batch([items[0], no_orig_hr])

    bad_shape_item = {**items[1], "z_lr": torch.zeros((8, 2, 4, 8), dtype=torch.bfloat16)}
    with pytest.raises(Wan22LatentCacheError, match="shape/dtype"):
        collate_wan22_latent_batch([items[0], bad_shape_item])

    mismatched_tv_items = [
        {
            "sample_id": "bad-tv",
            "z_lr": torch.zeros((8, 2, 4, 6), dtype=torch.bfloat16),
            "z_hr": torch.zeros((8, 3, 8, 12), dtype=torch.bfloat16),
        }
    ]
    with pytest.raises(Wan22LatentCacheError, match=r"\[C, T_v\]"):
        collate_wan22_latent_batch(mismatched_tv_items)

    int_latent_items = [{"sample_id": "int-z", "z_lr": torch.zeros((8, 2, 4, 6), dtype=torch.int64)}]
    with pytest.raises(Wan22LatentCacheError, match="floating-point"):
        collate_wan22_latent_batch(int_latent_items)


def test_orig_lr_bounds_require_lr_patch_aligned_and_p2_hardening(tmp_path: Path) -> None:
    lr_aligned_spec = _make_spec(latent_channels=8, cache_mode="lr_only", require_lr_patch_aligned=True)
    odd_lr = _make_sample("odd-720p", channels=8, lr_hw=(45, 80), hr_hw=None, orig_hr_size=None)
    with pytest.raises(Wan22LatentCacheError, match="z_lr spatial dims"):
        build_wan22_latent_cache(tmp_path / "odd_lr_blocked", lr_aligned_spec, [odd_lr])

    lr_unaligned_spec = _make_spec(latent_channels=8, cache_mode="lr_only", require_lr_patch_aligned=False)
    build_wan22_latent_cache(tmp_path / "odd_lr_ok", lr_unaligned_spec, [odd_lr], verify_all=True)

    bad_orig_lr = _make_sample(
        "bad-orig-lr", channels=8, lr_hw=(4, 6), hr_hw=None, orig_hr_size=None, orig_lr_size=(65, 96)
    )
    with pytest.raises(Wan22LatentCacheError, match="orig_lr size"):
        build_wan22_latent_cache(tmp_path / "bad_orig_lr", lr_unaligned_spec, [bad_orig_lr])

    meta_dir = tmp_path / "meta_isolation"
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    build_wan22_latent_cache(
        meta_dir, spec, [_make_sample("m1", channels=8, hr_hw=(8, 8), metadata={"nested": {"a": 1}})]
    )
    reader = Wan22LatentCacheReader.open(meta_dir, expected_spec=spec)
    rec = reader.read("m1")
    assert rec.entry is not None
    rec.entry.metadata["nested"]["a"] = 999
    assert reader.read("m1").entry.metadata["nested"]["a"] == 1

    with pytest.raises(Wan22LatentCacheError, match="schema_version"):
        _make_spec(schema_version=1.0)

    manifest_path = meta_dir / MANIFEST_FILENAME
    orig_m = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad_sv = json.loads(json.dumps(orig_m))
    bad_sv["schema_version"] = 1.0
    manifest_path.write_text(json.dumps(bad_sv), encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="schema_version"):
        Wan22LatentCacheReader.open(meta_dir, expected_spec=spec)

    bad_sha = json.loads(json.dumps(orig_m))
    bad_sha["entries"]["m1"]["sha256"] = "not-a-valid-sha256"
    manifest_path.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(Wan22LatentCacheError, match="64-char lowercase hex"):
        Wan22LatentCacheReader.open(meta_dir, expected_spec=spec)

    mean, std = _make_norm_vectors(8)
    huge_latents = torch.full((8, 2, 2, 2), 1e38, dtype=torch.float32)
    tiny_std = torch.full((8,), 1e-20, dtype=torch.float32)
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        normalize_wan22_latents(huge_latents, mean, tiny_std)
    big_std = torch.full((8,), 1e20, dtype=torch.float32)
    with pytest.raises(Wan22LatentCacheError, match="non-finite"):
        denormalize_wan22_latents(huge_latents, mean, big_std)


def test_two_thread_overwrite_false_race_without_fcntl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "threaded_race"
    monkeypatch.setattr(cache_mod, "fcntl", None)

    w1 = Wan22LatentCacheWriter(cache_dir, spec, overwrite=False)
    w2 = Wan22LatentCacheWriter(cache_dir, spec, overwrite=False)
    w1.write_entry(_make_sample("thread-a", channels=8, hr_hw=(8, 8)))
    w2.write_entry(_make_sample("thread-b", channels=8, hr_hw=(8, 8)))

    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def _run_finalize(writer: Any, label: str) -> None:
        barrier.wait()
        try:
            writer.finalize()
            with lock:
                outcomes.append(f"ok:{label}")
        except Wan22LatentCacheError:
            with lock:
                outcomes.append(f"err:{label}")

    t1 = threading.Thread(target=_run_finalize, args=(w1, "a"))
    t2 = threading.Thread(target=_run_finalize, args=(w2, "b"))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    monkeypatch.undo()

    ok_results = [item for item in outcomes if item.startswith("ok:")]
    err_results = [item for item in outcomes if item.startswith("err:")]
    assert len(ok_results) == 1
    assert len(err_results) == 1

    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    assert reader.validate_all() == 1
    expected_winner = "thread-a" if ok_results[0] == "ok:a" else "thread-b"
    assert reader.sample_ids() == (expected_winner,)


def test_strict_whole_manifest_and_sha256_gc_verification(tmp_path: Path) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    sha_dir = tmp_path / "gc_wrong_sha"
    build_wan22_latent_cache(sha_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 8))])
    manifest_path = sha_dir / MANIFEST_FILENAME
    m_sha = json.loads(manifest_path.read_text(encoding="utf-8"))
    shard_sha = sha_dir / m_sha["entries"]["s1"]["file"]
    m_sha["entries"]["s1"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(m_sha), encoding="utf-8")
    build_wan22_latent_cache(sha_dir, spec, [_make_sample("new1", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert shard_sha.is_file()

    ch_dir = tmp_path / "gc_wrong_channels"
    build_wan22_latent_cache(ch_dir, spec, [_make_sample("s1", channels=8, hr_hw=(8, 8))])
    m_ch_path = ch_dir / MANIFEST_FILENAME
    m_ch = json.loads(m_ch_path.read_text(encoding="utf-8"))
    shard_ch = ch_dir / m_ch["entries"]["s1"]["file"]
    m_ch["entries"]["s1"]["z_lr_shape"][0] = 4
    m_ch_path.write_text(json.dumps(m_ch), encoding="utf-8")
    build_wan22_latent_cache(ch_dir, spec, [_make_sample("new2", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert shard_ch.is_file()

    sib_dir = tmp_path / "gc_corrupt_sibling"
    build_wan22_latent_cache(
        sib_dir,
        spec,
        [_make_sample("good-sib", channels=8, hr_hw=(8, 8)), _make_sample("bad-sib", channels=8, hr_hw=(8, 8))],
    )
    m_sib_path = sib_dir / MANIFEST_FILENAME
    m_sib = json.loads(m_sib_path.read_text(encoding="utf-8"))
    good_sib_shard = sib_dir / m_sib["entries"]["good-sib"]["file"]
    m_sib["entries"]["bad-sib"]["file"] = f"{ENTRIES_DIRNAME}/not-writer-named.safetensors"
    m_sib_path.write_text(json.dumps(m_sib), encoding="utf-8")
    build_wan22_latent_cache(sib_dir, spec, [_make_sample("new3", channels=8, hr_hw=(8, 8))], overwrite=True)
    assert good_sib_shard.is_file()


def test_forked_child_pid_guard_and_lock_base_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "fork_guard"
    real_getpid = os.getpid
    parent_pid = real_getpid()

    writer = Wan22LatentCacheWriter(cache_dir, spec, overwrite=False)
    e1 = writer.write_entry(_make_sample("parent-entry", channels=8, hr_hw=(8, 8)))
    staged_path = cache_dir / e1.file
    assert staged_path.is_file()

    dup_fd = os.dup(writer._lock_fd)
    child_view = object.__new__(Wan22LatentCacheWriter)
    child_view.__dict__.update(writer.__dict__)
    child_view._lock_fd = dup_fd
    child_view._staged_files = list(writer._staged_files)

    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 99999)
    with pytest.raises(Wan22LatentCacheError, match="forked child process"):
        child_view.write_entry(_make_sample("child-entry", channels=8, hr_hw=(8, 8)))
    with pytest.raises(Wan22LatentCacheError, match="forked child process"):
        child_view.finalize()
    child_view.close()
    monkeypatch.undo()

    assert staged_path.is_file()
    with pytest.raises(Wan22LatentCacheError, match="already holds the lock"):
        Wan22LatentCacheWriter(cache_dir, spec, overwrite=True)

    writer.finalize()
    assert Wan22LatentCacheReader.open(cache_dir, expected_spec=spec).validate_all() == 1

    if cache_mod.fcntl is not None:
        closed_fds: list[int] = []
        real_close = os.close

        def _track_close(fd: int) -> None:
            closed_fds.append(fd)
            real_close(fd)

        def _interrupt_flock(fd: int, op: int) -> None:
            raise KeyboardInterrupt("flock interrupted")

        monkeypatch.setattr(cache_mod.fcntl, "flock", _interrupt_flock)
        monkeypatch.setattr(os, "close", _track_close)
        with pytest.raises(KeyboardInterrupt, match="flock interrupted"):
            Wan22LatentCacheWriter(tmp_path / "flock_interrupt", spec)
        monkeypatch.undo()
        assert len(closed_fds) == 1


def test_fsync_dir_eio_preserves_old_shards_and_benign_errno_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")
    cache_dir = tmp_path / "fsync_eio"
    build_wan22_latent_cache(cache_dir, spec, [_make_sample("old1", channels=8, hr_hw=(8, 8))])
    old_manifest = json.loads((cache_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    old_shard = cache_dir / old_manifest["entries"]["old1"]["file"]
    assert old_shard.is_file()

    def _eio_fsync(dir_path: Path) -> None:
        if dir_path == cache_dir:
            raise OSError(errno.EIO, "io error")

    monkeypatch.setattr(cache_mod, "_fsync_dir", _eio_fsync)
    with pytest.raises(OSError, match="io error"):
        with Wan22LatentCacheWriter(cache_dir, spec, overwrite=True) as writer:
            writer.write_entry(_make_sample("new1", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()

    assert old_shard.is_file()
    reader = Wan22LatentCacheReader.open(cache_dir, expected_spec=spec)
    assert reader.sample_ids() == ("new1",)
    assert reader.validate_all() == 1

    real_fsync = os.fsync

    def _einval_fsync(fd: int) -> None:
        raise OSError(errno.EINVAL, "not supported")

    monkeypatch.setattr(os, "fsync", _einval_fsync)
    assert cache_mod._fsync_dir(cache_dir) is False
    monkeypatch.setattr(os, "fsync", real_fsync)

    einval_gc_dir = tmp_path / "fsync_einval_skips_gc"
    build_wan22_latent_cache(einval_gc_dir, spec, [_make_sample("old-einval", channels=8, hr_hw=(8, 8))])
    old_einval_m = json.loads((einval_gc_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    old_einval_shard = einval_gc_dir / old_einval_m["entries"]["old-einval"]["file"]
    monkeypatch.setattr(cache_mod, "_fsync_dir", lambda _p: False)
    build_wan22_latent_cache(
        einval_gc_dir, spec, [_make_sample("new-einval", channels=8, hr_hw=(8, 8))], overwrite=True
    )
    monkeypatch.undo()
    assert old_einval_shard.is_file()
    assert Wan22LatentCacheReader.open(einval_gc_dir, expected_spec=spec).sample_ids() == ("new-einval",)

    eacces_dir = tmp_path / "fsync_eacces"
    build_wan22_latent_cache(eacces_dir, spec, [_make_sample("old-eacces", channels=8, hr_hw=(8, 8))])
    old_eacces_m = json.loads((eacces_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    old_eacces_shard = eacces_dir / old_eacces_m["entries"]["old-eacces"]["file"]

    def _eacces_fsync(fd: int) -> None:
        raise OSError(errno.EACCES, "permission denied")

    real_fsync_dir = cache_mod._fsync_dir

    def _eacces_on_cache_dir(dir_path: Path) -> bool:
        if dir_path == eacces_dir:
            monkeypatch.setattr(os, "fsync", _eacces_fsync)
            try:
                return real_fsync_dir(dir_path)
            finally:
                monkeypatch.setattr(os, "fsync", real_fsync)
        return real_fsync_dir(dir_path)

    monkeypatch.setattr(cache_mod, "_fsync_dir", _eacces_on_cache_dir)
    with pytest.raises(OSError, match="permission denied"):
        with Wan22LatentCacheWriter(eacces_dir, spec, overwrite=True) as writer:
            writer.write_entry(_make_sample("new-eacces", channels=8, hr_hw=(8, 8)))
    monkeypatch.undo()
    assert old_eacces_shard.is_file()


def test_double_interrupt_in_publish_outcome_and_child_close_with_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _make_spec(latent_channels=8, cache_mode="paired", storage_dtype="bfloat16")

    dbl_dir = tmp_path / "double_interrupt"
    staged_file: Path | None = None

    def _fail_write_json(target: Path, payload: Any, **kwargs: Any) -> None:
        raise OSError(errno.EIO, "first failure")

    def _interrupt_outcome(manifest_path: Path, prev_inode: int | None, *, overwrite: bool) -> str:
        raise KeyboardInterrupt("second interrupt during outcome check")

    monkeypatch.setattr(cache_mod, "_atomic_write_json", _fail_write_json)
    monkeypatch.setattr(cache_mod, "_check_publish_outcome", _interrupt_outcome)
    with pytest.raises(KeyboardInterrupt, match="second interrupt"):
        with Wan22LatentCacheWriter(dbl_dir, spec, overwrite=False) as writer:
            entry = writer.write_entry(_make_sample("protected", channels=8, hr_hw=(8, 8)))
            staged_file = dbl_dir / entry.file
    monkeypatch.undo()
    assert staged_file is not None and staged_file.is_file()

    fork_exit_dir = tmp_path / "fork_close_exit"
    real_getpid = os.getpid
    parent_pid = real_getpid()
    parent_writer = Wan22LatentCacheWriter(fork_exit_dir, spec, overwrite=False)
    parent_entry = parent_writer.write_entry(_make_sample("p-entry", channels=8, hr_hw=(8, 8)))
    parent_shard = fork_exit_dir / parent_entry.file

    dup_fd = os.dup(parent_writer._lock_fd)
    child_writer = object.__new__(Wan22LatentCacheWriter)
    child_writer.__dict__.update(parent_writer.__dict__)
    child_writer._lock_fd = dup_fd
    child_writer._staged_files = list(parent_writer._staged_files)

    monkeypatch.setattr(os, "getpid", lambda: parent_pid + 12345)
    with child_writer:
        child_writer.close()
    monkeypatch.undo()

    assert child_writer._lock_owner_pid == parent_pid
    assert parent_shard.is_file()
    with pytest.raises(Wan22LatentCacheError, match="already holds the lock"):
        Wan22LatentCacheWriter(fork_exit_dir, spec, overwrite=True)

    parent_writer.finalize()
    assert Wan22LatentCacheReader.open(fork_exit_dir, expected_spec=spec).validate_all() == 1
