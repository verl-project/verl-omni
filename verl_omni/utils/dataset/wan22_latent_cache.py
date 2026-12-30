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
"""Standalone offline paired-latent cache for Wan2.2 Stage 3 video super-resolution.

Stores precomputed Wan2.2 VAE latents using atomic safetensors shards (no pickle)
and a canonical JSON manifest bound to the VAE model identity, revision, latent
normalization constants, degradation specification, and alignment contract:

- ``z_lr``: 4D floating-point tensor ``[C, T_v, H_lr, W_lr]``.
- ``z_hr``: optional 4D floating-point tensor ``[C, T_v, H_hr, W_hr]`` (required in
  ``"paired"`` mode, forbidden in ``"lr_only"`` mode).
- ``prompt_embeds`` / ``prompt_embeds_mask``: optional precomputed text conditioning
  stored and returned as unbatched ``[L, D]`` / ``[L]`` bool tensors so standard
  batch collation yields 3D ``[B, L, D]`` / 2D ``[B, L]`` bool tensors alongside
  5D ``[B, C, T_v, H, W]`` latents.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

CACHE_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
ENTRIES_DIRNAME = "entries"
_LOCK_FILENAME = ".wan22_latent_cache.lock"

WAN22_LATENT_CHANNELS = 48
WAN22_TEMPORAL_STRIDE = 4
WAN22_SPATIAL_STRIDE = 16
WAN22_PATCH_SPATIAL_STRIDE = 2

VALID_CACHE_MODES: tuple[str, ...] = ("paired", "lr_only")
VALID_STORAGE_DTYPES: tuple[str, ...] = ("bfloat16", "float16", "float32")
VALID_ENCODE_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "ENTRIES_DIRNAME",
    "MANIFEST_FILENAME",
    "VALID_CACHE_MODES",
    "VALID_ENCODE_DTYPES",
    "VALID_STORAGE_DTYPES",
    "WAN22_LATENT_CHANNELS",
    "WAN22_PATCH_SPATIAL_STRIDE",
    "WAN22_SPATIAL_STRIDE",
    "WAN22_TEMPORAL_STRIDE",
    "Wan22LatentCacheEntry",
    "Wan22LatentCacheError",
    "Wan22LatentCacheReader",
    "Wan22LatentCacheRecord",
    "Wan22LatentCacheSample",
    "Wan22LatentCacheSpec",
    "Wan22LatentCacheWriter",
    "Wan22LatentEncoderAdapter",
    "build_wan22_latent_cache",
    "collate_wan22_latent_batch",
    "compute_degradation_digest",
    "compute_latent_norm_digest",
    "compute_source_digest",
    "crop_video_to_size",
    "denormalize_wan22_latents",
    "normalize_wan22_latents",
    "pad_video_to_multiple",
    "resolve_vae_revision",
    "validate_wan22_frame_count",
]


class Wan22LatentCacheError(RuntimeError):
    """Raised on Wan2.2 latent cache contract, integrity, or alignment failures."""


def _canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Wan22LatentCacheError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _validate_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise Wan22LatentCacheError(f"{field_name} must be a positive integer, got {value!r}")
    return value


def _validate_schema_version(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != CACHE_SCHEMA_VERSION:
        raise Wan22LatentCacheError(f"Unsupported schema_version={value!r}; expected {CACHE_SCHEMA_VERSION}")
    return value


def _validate_sha256_hex(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise Wan22LatentCacheError(f"{field_name} must be a 64-char lowercase hex SHA-256 string, got {value!r}")
    return value


def _validate_optional_hw(height: Any, width: Any, *, prefix: str) -> tuple[int | None, int | None]:
    if (height is None) != (width is None):
        raise Wan22LatentCacheError(f"{prefix}_height and {prefix}_width must either both be set or both be None")
    if height is None:
        return None, None
    return _validate_positive_int(height, f"{prefix}_height"), _validate_positive_int(width, f"{prefix}_width")


def _normalize_dtype_name(dtype: str | torch.dtype, *, allowed: Sequence[str], field_name: str) -> str:
    if isinstance(dtype, torch.dtype):
        dtype_to_str = {val: key for key, val in _STR_TO_DTYPE.items()}
        name = dtype_to_str.get(dtype)
        if name is None or name not in allowed:
            raise Wan22LatentCacheError(
                f"{field_name} got unsupported torch.dtype {dtype!r}; expected one of {allowed}"
            )
        return name
    if not isinstance(dtype, str) or dtype not in allowed:
        raise Wan22LatentCacheError(f"{field_name} must be one of {allowed}, got {dtype!r}")
    return dtype


def _normalize_json_value(value: Any, *, field_name: str) -> Any:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Wan22LatentCacheError(f"{field_name} contains non-finite float: {value!r}")
        return value
    if isinstance(value, Mapping):
        bad_keys = [type(key).__name__ for key in value if not isinstance(key, str)]
        if bad_keys:
            raise Wan22LatentCacheError(f"{field_name} mapping keys must be strings, got {bad_keys}")
        return {key: _normalize_json_value(value[key], field_name=f"{field_name}.{key}") for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [_normalize_json_value(item, field_name=f"{field_name}[{idx}]") for idx, item in enumerate(value)]
    raise Wan22LatentCacheError(f"{field_name} contains unsupported type {type(value).__name__!r}")


def _coerce_norm_vector(
    values: torch.Tensor | Sequence[float],
    *,
    name: str,
    expected_channels: int | None = None,
    require_positive: bool = False,
) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise Wan22LatentCacheError(f"{name} must be a real numeric tensor, got dtype {values.dtype}")
        if values.ndim != 1:
            raise Wan22LatentCacheError(f"{name} must be 1D, got shape {tuple(values.shape)}")
        vec = values.detach().to(device="cpu", dtype=torch.float32).clone().contiguous()
    elif isinstance(values, Sequence) and not isinstance(values, str | bytes | bytearray):
        if not values:
            raise Wan22LatentCacheError(f"{name} must be non-empty")
        for idx, item in enumerate(values):
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise Wan22LatentCacheError(f"{name}[{idx}] must be a real number, got {type(item).__name__}")
        vec = torch.tensor(list(values), dtype=torch.float32)
    else:
        raise Wan22LatentCacheError(f"{name} must be a 1D tensor or numeric sequence, got {type(values).__name__}")

    if vec.numel() == 0:
        raise Wan22LatentCacheError(f"{name} must be non-empty")
    if expected_channels is not None and vec.shape[0] != expected_channels:
        raise Wan22LatentCacheError(f"{name} length {vec.shape[0]} != expected latent_channels {expected_channels}")
    if not bool(torch.isfinite(vec).all().item()):
        raise Wan22LatentCacheError(f"{name} contains non-finite values")
    if require_positive:
        if not bool((vec > 0).all().item()):
            raise Wan22LatentCacheError(f"{name} values must be strictly positive")
        if not bool(torch.isfinite(1.0 / vec).all().item()):
            raise Wan22LatentCacheError(f"{name} produces non-finite inverse scale")
    return vec


def compute_latent_norm_digest(
    latents_mean: torch.Tensor | Sequence[float],
    latents_std: torch.Tensor | Sequence[float],
    *,
    latent_channels: int = WAN22_LATENT_CHANNELS,
) -> str:
    """Compute a deterministic SHA-256 digest binding Wan2.2 fp32 latent normalization vectors."""
    channels = _validate_positive_int(latent_channels, "latent_channels")
    mean_vec = _coerce_norm_vector(latents_mean, name="latents_mean", expected_channels=channels)
    std_vec = _coerce_norm_vector(latents_std, name="latents_std", expected_channels=channels, require_positive=True)
    payload = (
        struct.pack("<I", channels)
        + struct.pack(f"<{channels}f", *mean_vec.tolist())
        + struct.pack(f"<{channels}f", *std_vec.tolist())
    )
    return _sha256_bytes(payload)


def _prepare_latent_norm_views(
    latents: torch.Tensor,
    latents_mean: torch.Tensor | Sequence[float],
    latents_std: torch.Tensor | Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(latents, torch.Tensor):
        raise Wan22LatentCacheError(f"latents must be a torch.Tensor, got {type(latents).__name__}")
    if not latents.is_floating_point():
        raise Wan22LatentCacheError(f"latents must be floating-point, got dtype {latents.dtype}")
    if latents.ndim not in (4, 5):
        raise Wan22LatentCacheError(
            f"latents must be 4D [C, T, H, W] or 5D [B, C, T, H, W], got {tuple(latents.shape)}"
        )
    if not bool(torch.isfinite(latents).all().item()):
        raise Wan22LatentCacheError("latents contains non-finite values")
    channels = int(latents.shape[0] if latents.ndim == 4 else latents.shape[1])
    mean_vec = _coerce_norm_vector(latents_mean, name="latents_mean", expected_channels=channels)
    std_vec = _coerce_norm_vector(latents_std, name="latents_std", expected_channels=channels, require_positive=True)
    view_shape = (channels, 1, 1, 1) if latents.ndim == 4 else (1, channels, 1, 1, 1)
    mean = mean_vec.to(device=latents.device, dtype=torch.float32).view(view_shape)
    inv_std = (1.0 / std_vec.to(device=latents.device, dtype=torch.float32)).view(view_shape)
    if not bool(torch.isfinite(inv_std).all().item()):
        raise Wan22LatentCacheError("latents_std produces non-finite inverse scale")
    return mean, inv_std


def normalize_wan22_latents(
    latents: torch.Tensor,
    latents_mean: torch.Tensor | Sequence[float],
    latents_std: torch.Tensor | Sequence[float],
) -> torch.Tensor:
    """Normalize raw Wan2.2 VAE latents in float32 via ``(latents.float() - mean) * (1.0 / std)``."""
    mean, inv_std = _prepare_latent_norm_views(latents, latents_mean, latents_std)
    out = (latents.float() - mean) * inv_std
    if not bool(torch.isfinite(out).all().item()):
        raise Wan22LatentCacheError("Normalized latents contain non-finite values")
    return out


def denormalize_wan22_latents(
    latents: torch.Tensor,
    latents_mean: torch.Tensor | Sequence[float],
    latents_std: torch.Tensor | Sequence[float],
) -> torch.Tensor:
    """Invert Wan2.2 latent normalization in float32 via ``latents.float() / (1.0 / std) + mean``."""
    mean, inv_std = _prepare_latent_norm_views(latents, latents_mean, latents_std)
    out = latents.float() / inv_std + mean
    if not bool(torch.isfinite(out).all().item()):
        raise Wan22LatentCacheError("Denormalized latents contain non-finite values")
    return out


def pad_video_to_multiple(
    video: torch.Tensor,
    multiple: int = WAN22_SPATIAL_STRIDE * WAN22_PATCH_SPATIAL_STRIDE,
    mode: str = "replicate",
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad spatial ``(H, W)`` dimensions of a 4D/5D video tensor to a multiple and return ``(orig_h, orig_w)``."""
    if not isinstance(video, torch.Tensor):
        raise Wan22LatentCacheError(f"video must be a torch.Tensor, got {type(video).__name__}")
    if video.ndim not in (4, 5):
        raise Wan22LatentCacheError(f"video must be 4D [C, T, H, W] or 5D [B, C, T, H, W], got {tuple(video.shape)}")
    mult = _validate_positive_int(multiple, "multiple")
    orig_h, orig_w = int(video.shape[-2]), int(video.shape[-1])
    if orig_h <= 0 or orig_w <= 0:
        raise Wan22LatentCacheError(f"video spatial dimensions must be positive, got {(orig_h, orig_w)}")
    pad_h = (mult - (orig_h % mult)) % mult
    pad_w = (mult - (orig_w % mult)) % mult
    if pad_h == 0 and pad_w == 0:
        return video, (orig_h, orig_w)
    pad_spec = (0, pad_w, 0, pad_h) if video.ndim == 4 else (0, pad_w, 0, pad_h, 0, 0)
    try:
        padded = F.pad(video, pad_spec, mode=mode)
    except Exception as exc:
        raise Wan22LatentCacheError(
            f"Failed to pad video of shape {tuple(video.shape)} with mode={mode!r}: {exc}"
        ) from exc
    return padded, (orig_h, orig_w)


def crop_video_to_size(video: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Crop spatial ``(H, W)`` dimensions of a 4D/5D video tensor back to ``(height, width)``."""
    if not isinstance(video, torch.Tensor):
        raise Wan22LatentCacheError(f"video must be a torch.Tensor, got {type(video).__name__}")
    if video.ndim not in (4, 5):
        raise Wan22LatentCacheError(f"video must be 4D [C, T, H, W] or 5D [B, C, T, H, W], got {tuple(video.shape)}")
    target_h = _validate_positive_int(height, "height")
    target_w = _validate_positive_int(width, "width")
    cur_h, cur_w = int(video.shape[-2]), int(video.shape[-1])
    if target_h > cur_h or target_w > cur_w:
        raise Wan22LatentCacheError(f"Crop target {(target_h, target_w)} exceeds video spatial size {(cur_h, cur_w)}")
    return video[..., :target_h, :target_w].contiguous()


def validate_wan22_frame_count(num_frames: int, temporal_stride: int = WAN22_TEMPORAL_STRIDE) -> int:
    """Validate ``(num_frames - 1) % temporal_stride == 0`` and return latent temporal length ``T_v``."""
    frames = _validate_positive_int(num_frames, "num_frames")
    stride = _validate_positive_int(temporal_stride, "temporal_stride")
    if (frames - 1) % stride != 0:
        raise Wan22LatentCacheError(
            f"num_frames={frames} violates Wan2.2 temporal alignment (num_frames - 1) % {stride} == 0"
        )
    return 1 + (frames - 1) // stride


def compute_degradation_digest(degradation_spec: Mapping[str, Any]) -> str:
    """Compute a deterministic canonical JSON SHA-256 digest of a degradation specification."""
    if not isinstance(degradation_spec, Mapping):
        raise Wan22LatentCacheError(f"degradation_spec must be a mapping, got {type(degradation_spec).__name__}")
    normalized = _normalize_json_value(degradation_spec, field_name="degradation_spec")
    return _sha256_bytes(_canonical_json(normalized).encode("utf-8"))


def compute_source_digest(source_path: str | Path, *, root_dir: str | Path | None = None) -> str:
    """Compute a deterministic SHA-256 digest over source file bytes and normalized path."""
    path = Path(source_path)
    if not path.is_file():
        raise Wan22LatentCacheError(f"Source file does not exist or is not a regular file: {path}")
    resolved_src = path.resolve()
    if root_dir is not None:
        root = Path(root_dir).resolve()
        if not root.is_dir():
            raise Wan22LatentCacheError(f"root_dir does not exist or is not a directory: {root}")
        try:
            norm_path = resolved_src.relative_to(root).as_posix()
        except ValueError as exc:
            raise Wan22LatentCacheError(f"Source path {resolved_src} is outside root_dir {root}") from exc
    else:
        norm_path = resolved_src.as_posix()
    try:
        file_hash = _sha256_file(resolved_src)
    except OSError as exc:
        raise Wan22LatentCacheError(f"Failed to read source file {resolved_src}: {exc}") from exc
    return _sha256_bytes(_canonical_json({"path": norm_path, "sha256": file_hash}).encode("utf-8"))


def _extract_hf_snapshot_revision(path: Path) -> str | None:
    parts = path.parts
    if len(parts) < 3 or parts[-2] != "snapshots":
        return None
    candidate = parts[-1]
    if not re.fullmatch(r"[0-9a-fA-F]{40}", candidate):
        return None
    hub_repo_dir = path.parent.parent
    is_hf_hub_dir = (
        hub_repo_dir.name.startswith(("models--", "datasets--", "spaces--"))
        or (hub_repo_dir / "refs").is_dir()
        or (hub_repo_dir / "blobs").is_dir()
    )
    return candidate if is_hf_hub_dir else None


def _resolve_git_dir(model_dir: Path) -> Path | None:
    git_entry = model_dir / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return None
        raw_gitdir = text.split(":", 1)[1].strip()
        git_dir = Path(raw_gitdir)
        return git_dir if git_dir.is_absolute() else (model_dir / git_dir).resolve()
    return git_entry if git_entry.is_dir() else None


def _resolve_git_common_dir(git_dir: Path) -> Path:
    commondir_file = git_dir / "commondir"
    if not commondir_file.is_file():
        return git_dir
    raw_common = commondir_file.read_text(encoding="utf-8").strip()
    if not raw_common:
        return git_dir
    common_dir = Path(raw_common)
    return common_dir if common_dir.is_absolute() else (git_dir / common_dir).resolve()


def _lookup_git_ref(base_dir: Path, ref_name: str) -> str | None:
    sha_pattern = r"[0-9a-fA-F]{7,40}"
    ref_path = base_dir / ref_name
    if ref_path.is_file():
        sha = ref_path.read_text(encoding="utf-8").strip()
        return sha if re.fullmatch(sha_pattern, sha) else None
    packed_refs = base_dir / "packed-refs"
    if not packed_refs.is_file():
        return None
    for line in packed_refs.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "^")):
            continue
        parts = stripped.split()
        if len(parts) == 2 and parts[1] == ref_name and re.fullmatch(sha_pattern, parts[0]):
            return parts[0]
    return None


def _read_git_head_revision(model_dir: Path) -> str | None:
    try:
        git_dir = _resolve_git_dir(model_dir)
        if git_dir is None:
            return None
        head_path = git_dir / "HEAD"
        if not head_path.is_file():
            return None
        head = head_path.read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head if re.fullmatch(r"[0-9a-fA-F]{7,40}", head) else None
        ref_name = head.split(":", 1)[1].strip()
        common_dir = _resolve_git_common_dir(git_dir)
        if common_dir != git_dir:
            sha = _lookup_git_ref(common_dir, ref_name)
            if sha is not None:
                return sha
        return _lookup_git_ref(git_dir, ref_name)
    except (OSError, UnicodeDecodeError) as exc:
        raise Wan22LatentCacheError(f"Failed to read Git revision metadata under {model_dir}: {exc}") from exc


def resolve_vae_revision(model_path_or_id: str | Path, explicit_revision: str | None = None) -> str:
    """Resolve a VAE revision from an explicit override, HF Hub snapshot leaf, or local Git HEAD."""
    if explicit_revision is not None:
        return _validate_non_empty_str(explicit_revision, "explicit_revision")
    path = Path(model_path_or_id)
    if path.is_dir():
        for candidate in (path, path.resolve()):
            snap_rev = _extract_hf_snapshot_revision(candidate)
            if snap_rev is not None:
                return snap_rev
            git_rev = _read_git_head_revision(candidate)
            if git_rev is not None:
                return git_rev
    raise Wan22LatentCacheError(
        f"Could not resolve VAE revision for {model_path_or_id!r}. "
        "Pass explicit_revision or load from a Hugging Face Hub snapshots/<40-hex> directory or Git checkout."
    )


@dataclass(frozen=True)
class Wan22LatentCacheSpec:
    """Identity, normalization, degradation, and alignment contract for a Wan2.2 latent cache."""

    vae_model_id: str
    vae_revision: str
    latent_norm_digest: str
    degradation_digest: str
    cache_mode: str = "paired"
    vae_encode_dtype: str = "float32"
    storage_dtype: str = "bfloat16"
    latent_channels: int = WAN22_LATENT_CHANNELS
    temporal_stride: int = WAN22_TEMPORAL_STRIDE
    spatial_stride: int = WAN22_SPATIAL_STRIDE
    patch_spatial_stride: int = WAN22_PATCH_SPATIAL_STRIDE
    require_lr_patch_aligned: bool = False
    text_mode: str = "text_free"
    prompt_cache_digest: str | None = None
    schema_version: int = CACHE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.vae_model_id, "vae_model_id")
        _validate_non_empty_str(self.vae_revision, "vae_revision")
        _validate_non_empty_str(self.latent_norm_digest, "latent_norm_digest")
        _validate_non_empty_str(self.degradation_digest, "degradation_digest")
        if self.cache_mode not in VALID_CACHE_MODES:
            raise Wan22LatentCacheError(f"cache_mode must be one of {VALID_CACHE_MODES}, got {self.cache_mode!r}")
        encode_dtype = _normalize_dtype_name(
            self.vae_encode_dtype, allowed=VALID_ENCODE_DTYPES, field_name="vae_encode_dtype"
        )
        storage_dtype = _normalize_dtype_name(
            self.storage_dtype, allowed=VALID_STORAGE_DTYPES, field_name="storage_dtype"
        )
        object.__setattr__(self, "vae_encode_dtype", encode_dtype)
        object.__setattr__(self, "storage_dtype", storage_dtype)
        _validate_positive_int(self.latent_channels, "latent_channels")
        _validate_positive_int(self.temporal_stride, "temporal_stride")
        _validate_positive_int(self.spatial_stride, "spatial_stride")
        _validate_positive_int(self.patch_spatial_stride, "patch_spatial_stride")
        if not isinstance(self.require_lr_patch_aligned, bool):
            raise Wan22LatentCacheError(
                f"require_lr_patch_aligned must be bool, got {type(self.require_lr_patch_aligned).__name__}"
            )
        _validate_non_empty_str(self.text_mode, "text_mode")
        if self.prompt_cache_digest is not None:
            _validate_non_empty_str(self.prompt_cache_digest, "prompt_cache_digest")
        _validate_schema_version(self.schema_version)

    @property
    def storage_torch_dtype(self) -> torch.dtype:
        """Return the ``torch.dtype`` used for on-disk latent storage."""
        return _STR_TO_DTYPE[self.storage_dtype]

    @property
    def encode_torch_dtype(self) -> torch.dtype:
        """Return the ``torch.dtype`` used during VAE encoding."""
        return _STR_TO_DTYPE[self.vae_encode_dtype]

    @property
    def effective_spatial_multiple(self) -> int:
        """Return the pixel spatial multiple required by VAE and DiT patch strides."""
        return self.spatial_stride * self.patch_spatial_stride

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cache specification to a canonical JSON-compatible dictionary."""
        return {
            "schema_version": self.schema_version,
            "vae_model_id": self.vae_model_id,
            "vae_revision": self.vae_revision,
            "latent_norm_digest": self.latent_norm_digest,
            "degradation_digest": self.degradation_digest,
            "cache_mode": self.cache_mode,
            "vae_encode_dtype": self.vae_encode_dtype,
            "storage_dtype": self.storage_dtype,
            "latent_channels": self.latent_channels,
            "temporal_stride": self.temporal_stride,
            "spatial_stride": self.spatial_stride,
            "patch_spatial_stride": self.patch_spatial_stride,
            "require_lr_patch_aligned": self.require_lr_patch_aligned,
            "text_mode": self.text_mode,
            "prompt_cache_digest": self.prompt_cache_digest,
        }

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonicalized specification."""
        return _sha256_bytes(_canonical_json(self.to_dict()).encode("utf-8"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Wan22LatentCacheSpec:
        """Deserialize and validate a cache specification from a manifest mapping."""
        if not isinstance(data, Mapping):
            raise Wan22LatentCacheError(f"Cache spec must be a mapping, got {type(data).__name__}")
        required = (
            "schema_version",
            "vae_model_id",
            "vae_revision",
            "latent_norm_digest",
            "degradation_digest",
            "cache_mode",
            "vae_encode_dtype",
            "storage_dtype",
            "latent_channels",
            "temporal_stride",
            "spatial_stride",
            "patch_spatial_stride",
            "text_mode",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise Wan22LatentCacheError(f"Cache spec missing required fields: {missing}")
        return cls(
            schema_version=data["schema_version"],
            vae_model_id=data["vae_model_id"],
            vae_revision=data["vae_revision"],
            latent_norm_digest=data["latent_norm_digest"],
            degradation_digest=data["degradation_digest"],
            cache_mode=data["cache_mode"],
            vae_encode_dtype=data["vae_encode_dtype"],
            storage_dtype=data["storage_dtype"],
            latent_channels=data["latent_channels"],
            temporal_stride=data["temporal_stride"],
            spatial_stride=data["spatial_stride"],
            patch_spatial_stride=data["patch_spatial_stride"],
            require_lr_patch_aligned=data.get("require_lr_patch_aligned", False),
            text_mode=data["text_mode"],
            prompt_cache_digest=data.get("prompt_cache_digest"),
        )

    def validate_matches(self, expected: Wan22LatentCacheSpec) -> None:
        """Raise ``Wan22LatentCacheError`` with field-level details if two specs differ."""
        left = self.to_dict()
        right = expected.to_dict()
        mismatches = [
            f"{key}: cache={left[key]!r} vs expected={right[key]!r}" for key in sorted(left) if left[key] != right[key]
        ]
        if mismatches:
            raise Wan22LatentCacheError("Wan2.2 latent cache spec mismatch: " + "; ".join(mismatches))


@dataclass(frozen=True)
class Wan22LatentCacheSample:
    """Single sample payload accepted by ``Wan22LatentCacheWriter``."""

    sample_id: str
    z_lr: torch.Tensor
    z_hr: torch.Tensor | None = None
    prompt_embeds: torch.Tensor | None = None
    prompt_embeds_mask: torch.Tensor | None = None
    orig_hr_height: int | None = None
    orig_hr_width: int | None = None
    orig_lr_height: int | None = None
    orig_lr_width: int | None = None
    source_digest: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.sample_id, "sample_id")
        _validate_optional_hw(self.orig_hr_height, self.orig_hr_width, prefix="orig_hr")
        _validate_optional_hw(self.orig_lr_height, self.orig_lr_width, prefix="orig_lr")
        if self.source_digest is not None:
            _validate_non_empty_str(self.source_digest, "source_digest")
        if self.metadata is not None:
            if not isinstance(self.metadata, Mapping):
                raise Wan22LatentCacheError(f"metadata must be a mapping, got {type(self.metadata).__name__}")
            normalized = _normalize_json_value(self.metadata, field_name="metadata")
            object.__setattr__(self, "metadata", normalized)


@dataclass(frozen=True)
class Wan22LatentCacheEntry:
    """Manifest metadata record describing one persisted latent shard."""

    sample_id: str
    file: str
    sha256: str
    z_lr_shape: tuple[int, int, int, int]
    z_hr_shape: tuple[int, int, int, int] | None = None
    has_prompt_embeds: bool = False
    prompt_embeds_shape: tuple[int, int] | None = None
    prompt_embeds_dtype: str | None = None
    orig_hr_height: int | None = None
    orig_hr_width: int | None = None
    orig_lr_height: int | None = None
    orig_lr_width: int | None = None
    source_digest: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entry record to a JSON-compatible manifest dictionary."""
        return {
            "file": self.file,
            "sha256": self.sha256,
            "z_lr_shape": list(self.z_lr_shape),
            "z_hr_shape": list(self.z_hr_shape) if self.z_hr_shape is not None else None,
            "has_prompt_embeds": self.has_prompt_embeds,
            "prompt_embeds_shape": list(self.prompt_embeds_shape) if self.prompt_embeds_shape is not None else None,
            "prompt_embeds_dtype": self.prompt_embeds_dtype,
            "orig_hr_height": self.orig_hr_height,
            "orig_hr_width": self.orig_hr_width,
            "orig_lr_height": self.orig_lr_height,
            "orig_lr_width": self.orig_lr_width,
            "source_digest": self.source_digest,
            "metadata": copy.deepcopy(self.metadata),
        }

    def copy(self) -> Wan22LatentCacheEntry:
        """Return a defensive copy with isolated metadata."""
        return Wan22LatentCacheEntry(
            sample_id=self.sample_id,
            file=self.file,
            sha256=self.sha256,
            z_lr_shape=self.z_lr_shape,
            z_hr_shape=self.z_hr_shape,
            has_prompt_embeds=self.has_prompt_embeds,
            prompt_embeds_shape=self.prompt_embeds_shape,
            prompt_embeds_dtype=self.prompt_embeds_dtype,
            orig_hr_height=self.orig_hr_height,
            orig_hr_width=self.orig_hr_width,
            orig_lr_height=self.orig_lr_height,
            orig_lr_width=self.orig_lr_width,
            source_digest=self.source_digest,
            metadata=copy.deepcopy(self.metadata),
        )

    @classmethod
    def from_dict(cls, sample_id: str, data: Mapping[str, Any]) -> Wan22LatentCacheEntry:
        """Deserialize and validate a manifest entry record."""
        _validate_non_empty_str(sample_id, "sample_id")
        if not isinstance(data, Mapping):
            raise Wan22LatentCacheError(f"Manifest entry for {sample_id!r} must be a mapping")
        for key in ("file", "sha256", "z_lr_shape"):
            if key not in data:
                raise Wan22LatentCacheError(f"Manifest entry {sample_id!r} missing required key {key!r}")
        file_rel = _validate_relative_entry_path(data["file"])
        sha256 = _validate_sha256_hex(data["sha256"], "sha256")
        z_lr_shape = _parse_int_tuple(data["z_lr_shape"], length=4, field_name=f"{sample_id}.z_lr_shape")
        raw_hr_shape = data.get("z_hr_shape")
        z_hr_shape = (
            None
            if raw_hr_shape is None
            else _parse_int_tuple(raw_hr_shape, length=4, field_name=f"{sample_id}.z_hr_shape")
        )
        has_prompt, prompt_shape, prompt_dtype = _parse_entry_prompt_fields(sample_id, data)
        orig_hr_h, orig_hr_w = _validate_optional_hw(
            data.get("orig_hr_height"), data.get("orig_hr_width"), prefix="orig_hr"
        )
        orig_lr_h, orig_lr_w = _validate_optional_hw(
            data.get("orig_lr_height"), data.get("orig_lr_width"), prefix="orig_lr"
        )
        source_digest = data.get("source_digest")
        if source_digest is not None:
            _validate_non_empty_str(source_digest, "source_digest")
        raw_meta = data.get("metadata")
        if raw_meta is None:
            meta: dict[str, Any] = {}
        elif not isinstance(raw_meta, Mapping):
            raise Wan22LatentCacheError(f"Manifest entry {sample_id!r} metadata must be a mapping")
        else:
            meta = _normalize_json_value(raw_meta, field_name=f"{sample_id}.metadata")
        return cls(
            sample_id=sample_id,
            file=file_rel,
            sha256=sha256,
            z_lr_shape=z_lr_shape,
            z_hr_shape=z_hr_shape,
            has_prompt_embeds=has_prompt,
            prompt_embeds_shape=prompt_shape,
            prompt_embeds_dtype=prompt_dtype,
            orig_hr_height=orig_hr_h,
            orig_hr_width=orig_hr_w,
            orig_lr_height=orig_lr_h,
            orig_lr_width=orig_lr_w,
            source_digest=source_digest,
            metadata=meta,
        )


def _parse_entry_prompt_fields(
    sample_id: str, data: Mapping[str, Any]
) -> tuple[bool, tuple[int, int] | None, str | None]:
    raw_has_prompt = data.get("has_prompt_embeds", False)
    if not isinstance(raw_has_prompt, bool):
        raise Wan22LatentCacheError(
            f"Manifest entry {sample_id!r} has_prompt_embeds must be bool, got {type(raw_has_prompt).__name__}"
        )
    raw_prompt_shape = data.get("prompt_embeds_shape")
    prompt_shape = (
        None
        if raw_prompt_shape is None
        else _parse_int_tuple(raw_prompt_shape, length=2, field_name=f"{sample_id}.prompt_embeds_shape")
    )
    prompt_dtype = data.get("prompt_embeds_dtype")
    if raw_has_prompt:
        if prompt_shape is None or prompt_dtype is None:
            raise Wan22LatentCacheError(f"Manifest entry {sample_id!r} missing prompt_embeds shape/dtype")
        prompt_dtype = _normalize_dtype_name(
            prompt_dtype, allowed=VALID_STORAGE_DTYPES, field_name=f"{sample_id}.prompt_embeds_dtype"
        )
    elif prompt_shape is not None or prompt_dtype is not None:
        raise Wan22LatentCacheError(f"Manifest entry {sample_id!r} has unexpected prompt metadata")
    return raw_has_prompt, prompt_shape, prompt_dtype


@dataclass(frozen=True)
class Wan22LatentCacheRecord:
    """Validated per-sample record returned by ``Wan22LatentCacheReader.read``."""

    sample_id: str
    z_lr: torch.Tensor
    z_hr: torch.Tensor | None = None
    prompt_embeds: torch.Tensor | None = None
    prompt_embeds_mask: torch.Tensor | None = None
    orig_hr_height: int | None = None
    orig_hr_width: int | None = None
    orig_lr_height: int | None = None
    orig_lr_width: int | None = None
    source_digest: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    entry: Wan22LatentCacheEntry | None = None

    def to_offline_item(self) -> dict[str, Any]:
        """Return unbatched per-sample tensors ready for ``collate_wan22_latent_batch`` and ``TensorDict`` collation."""
        item: dict[str, Any] = {
            "sample_id": self.sample_id,
            "z_lr": self.z_lr,
        }
        if self.z_hr is not None:
            item["z_hr"] = self.z_hr
        if self.prompt_embeds is not None:
            item["prompt_embeds"] = self.prompt_embeds
            item["prompt_embeds_mask"] = self.prompt_embeds_mask
        if self.orig_hr_height is not None and self.orig_hr_width is not None:
            item["orig_hr_height"] = self.orig_hr_height
            item["orig_hr_width"] = self.orig_hr_width
        if self.orig_lr_height is not None and self.orig_lr_width is not None:
            item["orig_lr_height"] = self.orig_lr_height
            item["orig_lr_width"] = self.orig_lr_width
        return item


class Wan22LatentEncoderAdapter:
    """Duck-typed wrapper around an ``AutoencoderKLWan``-compatible VAE encoder."""

    def __init__(
        self,
        vae: Any,
        *,
        encode_dtype: str | torch.dtype = "float32",
        storage_dtype: str | torch.dtype = "bfloat16",
        temporal_stride: int = WAN22_TEMPORAL_STRIDE,
        spatial_stride: int = WAN22_SPATIAL_STRIDE,
        patch_spatial_stride: int = WAN22_PATCH_SPATIAL_STRIDE,
        device: str | torch.device | None = None,
    ) -> None:
        self._vae = vae
        self.encode_dtype = _normalize_dtype_name(encode_dtype, allowed=VALID_ENCODE_DTYPES, field_name="encode_dtype")
        self.storage_dtype = _normalize_dtype_name(
            storage_dtype, allowed=VALID_STORAGE_DTYPES, field_name="storage_dtype"
        )
        self.temporal_stride = _validate_positive_int(temporal_stride, "temporal_stride")
        self.spatial_stride = _validate_positive_int(spatial_stride, "spatial_stride")
        self.patch_spatial_stride = _validate_positive_int(patch_spatial_stride, "patch_spatial_stride")
        self._device = torch.device(device) if device is not None else None

        config = getattr(vae, "config", None)
        if config is None or not hasattr(config, "latents_mean") or not hasattr(config, "latents_std"):
            raise Wan22LatentCacheError("VAE must expose config.latents_mean and config.latents_std")
        mean_vec = _coerce_norm_vector(config.latents_mean, name="vae.config.latents_mean")
        std_vec = _coerce_norm_vector(
            config.latents_std,
            name="vae.config.latents_std",
            expected_channels=int(mean_vec.shape[0]),
            require_positive=True,
        )
        self.latent_channels = int(mean_vec.shape[0])
        self.latents_mean = mean_vec
        self.latents_std = std_vec
        self.latent_norm_digest = compute_latent_norm_digest(
            self.latents_mean, self.latents_std, latent_channels=self.latent_channels
        )

    def _resolve_device(self, video: torch.Tensor) -> torch.device:
        if self._device is not None:
            return self._device
        vae_device = getattr(self._vae, "device", None)
        if isinstance(vae_device, torch.device | str):
            return torch.device(vae_device)
        params_fn = getattr(self._vae, "parameters", None)
        if callable(params_fn):
            first = next(iter(params_fn()), None)
            if isinstance(first, torch.Tensor):
                return first.device
        return video.device

    def _extract_raw_latents(self, raw_out: Any) -> torch.Tensor:
        dist = getattr(raw_out, "latent_dist", raw_out)
        if isinstance(dist, torch.Tensor):
            latents = dist
        elif callable(getattr(dist, "mode", None)):
            latents = dist.mode()
        elif hasattr(dist, "mean"):
            latents = dist.mean
        else:
            raise Wan22LatentCacheError("VAE encode output must expose Tensor, latent_dist.mode(), or latent_dist.mean")
        if not isinstance(latents, torch.Tensor) or not latents.is_floating_point():
            raise Wan22LatentCacheError(
                f"VAE encode output must be a floating-point Tensor, got {type(latents).__name__}"
            )
        return latents

    @torch.inference_mode()
    def encode_video(
        self,
        video: torch.Tensor,
        *,
        normalize: bool = True,
        cast_to_storage: bool = True,
    ) -> torch.Tensor:
        """Encode a 4D ``[C, T, H, W]`` or 5D ``[B, C, T, H, W]`` video into normalized Wan2.2 latents."""
        if bool(getattr(self._vae, "training", False)):
            raise Wan22LatentCacheError("VAE must be in eval() mode during offline latent encoding")
        if not isinstance(video, torch.Tensor):
            raise Wan22LatentCacheError(f"video must be a torch.Tensor, got {type(video).__name__}")
        if video.ndim not in (4, 5):
            raise Wan22LatentCacheError(
                f"video must be 4D [C, T, H, W] or 5D [B, C, T, H, W], got {tuple(video.shape)}"
            )
        if not video.is_floating_point():
            raise Wan22LatentCacheError(f"video must be floating-point, got dtype {video.dtype}")
        if any(dim <= 0 for dim in video.shape):
            raise Wan22LatentCacheError(f"video dimensions must be strictly positive, got {tuple(video.shape)}")
        if not bool(torch.isfinite(video).all().item()):
            raise Wan22LatentCacheError("video contains non-finite values")

        squeezed = video.ndim == 4
        batch_video = video.unsqueeze(0) if squeezed else video
        batch_size, _channels, num_frames, height, width = (int(d) for d in batch_video.shape)
        expected_t_v = validate_wan22_frame_count(num_frames, temporal_stride=self.temporal_stride)
        if height % self.spatial_stride != 0 or width % self.spatial_stride != 0:
            raise Wan22LatentCacheError(
                f"video spatial dims {(height, width)} must be divisible by spatial_stride={self.spatial_stride}"
            )

        target_device = self._resolve_device(batch_video)
        expected_encode_dtype = _STR_TO_DTYPE[self.encode_dtype]
        encoded_in = batch_video.to(device=target_device, dtype=expected_encode_dtype)
        with torch.autocast(device_type=target_device.type, enabled=False):
            latents = self._extract_raw_latents(self._vae.encode(encoded_in))

        if latents.dtype != expected_encode_dtype:
            raise Wan22LatentCacheError(
                f"VAE encode output dtype {latents.dtype} != expected encode_dtype {expected_encode_dtype}"
            )
        expected_shape = (
            batch_size,
            self.latent_channels,
            expected_t_v,
            height // self.spatial_stride,
            width // self.spatial_stride,
        )
        if tuple(latents.shape) != expected_shape:
            raise Wan22LatentCacheError(f"VAE encode output shape {tuple(latents.shape)} != expected {expected_shape}")

        if normalize:
            latents = normalize_wan22_latents(latents, self.latents_mean, self.latents_std)
        if squeezed:
            latents = latents[0]
        latents = latents.detach().to(device="cpu")
        if cast_to_storage:
            latents = latents.to(dtype=_STR_TO_DTYPE[self.storage_dtype])
        if not bool(torch.isfinite(latents).all().item()):
            raise Wan22LatentCacheError("Encoded latents contain non-finite values after normalization/cast")
        return latents.contiguous()

    def build_spec(
        self,
        *,
        vae_model_id: str,
        degradation_digest: str,
        vae_revision: str | None = None,
        cache_mode: str = "paired",
        require_lr_patch_aligned: bool = False,
        text_mode: str = "text_free",
        prompt_cache_digest: str | None = None,
    ) -> Wan22LatentCacheSpec:
        """Construct a ``Wan22LatentCacheSpec`` bound to this adapter's VAE constants and dtypes."""
        resolved_rev = resolve_vae_revision(vae_model_id, explicit_revision=vae_revision)
        return Wan22LatentCacheSpec(
            vae_model_id=vae_model_id,
            vae_revision=resolved_rev,
            latent_norm_digest=self.latent_norm_digest,
            degradation_digest=degradation_digest,
            cache_mode=cache_mode,
            vae_encode_dtype=self.encode_dtype,
            storage_dtype=self.storage_dtype,
            latent_channels=self.latent_channels,
            temporal_stride=self.temporal_stride,
            spatial_stride=self.spatial_stride,
            patch_spatial_stride=self.patch_spatial_stride,
            require_lr_patch_aligned=require_lr_patch_aligned,
            text_mode=text_mode,
            prompt_cache_digest=prompt_cache_digest,
        )


def _parse_int_tuple(raw: Any, *, length: int, field_name: str) -> tuple[int, ...]:
    if not isinstance(raw, list | tuple) or len(raw) != length:
        raise Wan22LatentCacheError(f"{field_name} must be a {length}-element integer sequence, got {raw!r}")
    return tuple(_validate_positive_int(item, f"{field_name}[{idx}]") for idx, item in enumerate(raw))


def _validate_relative_entry_path(rel_path: Any) -> str:
    if (
        not isinstance(rel_path, str)
        or not rel_path
        or "\x00" in rel_path
        or "\\" in rel_path
        or rel_path.endswith("/")
    ):
        raise Wan22LatentCacheError(f"Invalid entry path in manifest: {rel_path!r}")
    win = PureWindowsPath(rel_path)
    if win.is_absolute() or win.drive:
        raise Wan22LatentCacheError(f"Entry path escapes cache directory: {rel_path!r}")
    raw_segments = rel_path.split("/")
    if any(seg in ("", ".", "..") for seg in raw_segments):
        raise Wan22LatentCacheError(f"Entry path contains invalid segment: {rel_path!r}")
    pure = PurePosixPath(rel_path)
    if not pure.parts or pure.is_absolute() or ".." in pure.parts:
        raise Wan22LatentCacheError(f"Entry path escapes cache directory: {rel_path!r}")
    return rel_path


def _has_symlink_component(root: Path, rel_path: str) -> bool:
    current = root
    for part in PurePosixPath(rel_path).parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _resolve_entry_path(
    cache_dir: Path,
    rel_path: str,
    *,
    resolved_root: Path | None = None,
    require_under_entries: bool = False,
) -> Path:
    _validate_relative_entry_path(rel_path)
    root = cache_dir.resolve() if resolved_root is None else resolved_root
    raw_path = root / rel_path
    resolved_entry = raw_path.resolve()
    try:
        resolved_entry.relative_to(root)
    except ValueError as exc:
        raise Wan22LatentCacheError(f"Entry path escapes cache directory: {rel_path!r}") from exc
    if require_under_entries:
        if _has_symlink_component(root, rel_path):
            raise Wan22LatentCacheError(f"Symlink entry shard is not allowed: {rel_path!r}")
        entries_root = (root / ENTRIES_DIRNAME).resolve()
        try:
            rel_to_entries = resolved_entry.relative_to(entries_root)
        except ValueError as exc:
            raise Wan22LatentCacheError(f"Entry path must reside under {ENTRIES_DIRNAME}/: {rel_path!r}") from exc
        if not rel_to_entries.parts or resolved_entry.suffix != ".safetensors":
            raise Wan22LatentCacheError(
                f"Entry path must be a .safetensors shard under {ENTRIES_DIRNAME}/: {rel_path!r}"
            )
    return resolved_entry


def _squeeze_optional_batch(tensor: torch.Tensor, *, expected_ndim: int, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise Wan22LatentCacheError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim == expected_ndim + 1:
        if tensor.shape[0] != 1:
            raise Wan22LatentCacheError(f"{name} batch dimension must be 1, got shape {tuple(tensor.shape)}")
        return tensor[0]
    if tensor.ndim != expected_ndim:
        raise Wan22LatentCacheError(
            f"{name} must have {expected_ndim} (or {expected_ndim + 1} with batch=1) dims, got {tuple(tensor.shape)}"
        )
    return tensor


def _validate_latent_tensor(
    tensor: Any,
    *,
    name: str,
    spec: Wan22LatentCacheSpec,
    target_dtype: torch.dtype | None = None,
    require_exact_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise Wan22LatentCacheError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise Wan22LatentCacheError(f"{name} must be floating-point, got dtype {tensor.dtype}")
    if tensor.ndim != 4:
        raise Wan22LatentCacheError(f"{name} must be 4D [C, T_v, H, W], got shape {tuple(tensor.shape)}")
    if any(dim <= 0 for dim in tensor.shape):
        raise Wan22LatentCacheError(f"{name} dimensions must be positive, got shape {tuple(tensor.shape)}")
    if tensor.shape[0] != spec.latent_channels:
        raise Wan22LatentCacheError(f"{name} channels {tensor.shape[0]} != spec.latent_channels {spec.latent_channels}")
    if require_exact_dtype is not None and tensor.dtype != require_exact_dtype:
        raise Wan22LatentCacheError(f"{name} dtype {tensor.dtype} != expected {require_exact_dtype}")
    if not bool(torch.isfinite(tensor).all().item()):
        raise Wan22LatentCacheError(f"{name} contains non-finite (NaN/Inf) values")
    out = tensor.detach().to(device="cpu")
    if target_dtype is not None and out.dtype != target_dtype:
        out = out.to(dtype=target_dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise Wan22LatentCacheError(f"{name} became non-finite after casting to {target_dtype}")
    return out.contiguous()


def _validate_orig_size_bounds(
    orig_height: int | None,
    orig_width: int | None,
    latent_shape: tuple[int, int, int, int] | None,
    *,
    spec: Wan22LatentCacheSpec,
    require_patch_aligned: bool,
    label: str,
) -> None:
    if orig_height is None or orig_width is None or latent_shape is None:
        return
    padded_h = latent_shape[2] * spec.spatial_stride
    padded_w = latent_shape[3] * spec.spatial_stride
    if orig_height > padded_h or orig_width > padded_w:
        raise Wan22LatentCacheError(
            f"{label} size {(orig_height, orig_width)} exceeds pixel bounds {(padded_h, padded_w)}"
        )
    if require_patch_aligned:
        multiple = spec.effective_spatial_multiple
        if (padded_h - orig_height) >= multiple or (padded_w - orig_width) >= multiple:
            raise Wan22LatentCacheError(
                f"{label} size {(orig_height, orig_width)} pad delta against {(padded_h, padded_w)} "
                f"must be < effective_spatial_multiple={multiple}"
            )


def _validate_latent_shapes(
    z_lr_shape: tuple[int, int, int, int],
    z_hr_shape: tuple[int, int, int, int] | None,
    *,
    spec: Wan22LatentCacheSpec,
    require_patch_aligned: bool,
    orig_hr_height: int | None = None,
    orig_hr_width: int | None = None,
    orig_lr_height: int | None = None,
    orig_lr_width: int | None = None,
    context: str = "",
) -> None:
    prefix = f"{context}: " if context else ""
    if z_lr_shape[0] != spec.latent_channels:
        raise Wan22LatentCacheError(
            f"{prefix}z_lr channels {z_lr_shape[0]} != spec.latent_channels {spec.latent_channels}"
        )
    if spec.require_lr_patch_aligned:
        stride = spec.patch_spatial_stride
        if z_lr_shape[2] % stride != 0 or z_lr_shape[3] % stride != 0:
            raise Wan22LatentCacheError(
                f"{prefix}z_lr spatial dims {z_lr_shape[2:]} must be divisible by patch_spatial_stride={stride}"
            )
    _validate_orig_size_bounds(
        orig_lr_height,
        orig_lr_width,
        z_lr_shape,
        spec=spec,
        require_patch_aligned=spec.require_lr_patch_aligned,
        label=f"{prefix}orig_lr",
    )
    if spec.cache_mode == "paired":
        if z_hr_shape is None:
            raise Wan22LatentCacheError(f"{prefix}z_hr is required when cache_mode='paired'")
        if z_hr_shape[:2] != z_lr_shape[:2]:
            raise Wan22LatentCacheError(f"{prefix}z_hr [C, T_v]={z_hr_shape[:2]} != z_lr [C, T_v]={z_lr_shape[:2]}")
        if require_patch_aligned:
            stride = spec.patch_spatial_stride
            if z_hr_shape[2] % stride != 0 or z_hr_shape[3] % stride != 0:
                raise Wan22LatentCacheError(
                    f"{prefix}z_hr spatial dims {z_hr_shape[2:]} must be divisible by patch_spatial_stride={stride}"
                )
        _validate_orig_size_bounds(
            orig_hr_height,
            orig_hr_width,
            z_hr_shape,
            spec=spec,
            require_patch_aligned=require_patch_aligned,
            label=f"{prefix}orig_hr",
        )
    elif z_hr_shape is not None:
        raise Wan22LatentCacheError(f"{prefix}z_hr must be None when cache_mode='lr_only'")


def _validate_manifest_entry(
    entry: Wan22LatentCacheEntry,
    spec: Wan22LatentCacheSpec,
    *,
    require_patch_aligned: bool,
) -> None:
    _validate_latent_shapes(
        entry.z_lr_shape,
        entry.z_hr_shape,
        spec=spec,
        require_patch_aligned=require_patch_aligned,
        orig_hr_height=entry.orig_hr_height,
        orig_hr_width=entry.orig_hr_width,
        orig_lr_height=entry.orig_lr_height,
        orig_lr_width=entry.orig_lr_width,
        context=f"Manifest entry {entry.sample_id!r}",
    )


def _extract_prompt_rank(
    tensor: torch.Tensor,
    *,
    expected_ndim: int,
    allow_batch_dim: bool,
    name: str,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise Wan22LatentCacheError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    cpu_tensor = tensor.detach().to(device="cpu")
    if allow_batch_dim:
        return _squeeze_optional_batch(cpu_tensor, expected_ndim=expected_ndim, name=name)
    if cpu_tensor.ndim != expected_ndim:
        raise Wan22LatentCacheError(f"{name} must be {expected_ndim}D on disk, got {tuple(cpu_tensor.shape)}")
    return cpu_tensor


def _prepare_prompt_tensors(
    prompt_embeds: torch.Tensor | None,
    prompt_embeds_mask: torch.Tensor | None,
    *,
    allow_batch_dim: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if prompt_embeds is None:
        if prompt_embeds_mask is not None:
            raise Wan22LatentCacheError("prompt_embeds_mask cannot be provided without prompt_embeds")
        return None, None
    embeds = _extract_prompt_rank(prompt_embeds, expected_ndim=2, allow_batch_dim=allow_batch_dim, name="prompt_embeds")
    if not embeds.is_floating_point():
        raise Wan22LatentCacheError(f"prompt_embeds must be floating-point, got dtype {embeds.dtype}")
    _normalize_dtype_name(embeds.dtype, allowed=VALID_STORAGE_DTYPES, field_name="prompt_embeds.dtype")
    if embeds.shape[0] <= 0 or embeds.shape[1] <= 0:
        raise Wan22LatentCacheError(f"prompt_embeds shape must be positive, got {tuple(embeds.shape)}")
    if not bool(torch.isfinite(embeds).all().item()):
        raise Wan22LatentCacheError("prompt_embeds contains non-finite (NaN/Inf) values")

    if prompt_embeds_mask is None:
        if not allow_batch_dim:
            raise Wan22LatentCacheError("prompt_embeds_mask is required on disk alongside prompt_embeds")
        mask = torch.ones((embeds.shape[0],), dtype=torch.bool)
    else:
        mask = _extract_prompt_rank(
            prompt_embeds_mask, expected_ndim=1, allow_batch_dim=allow_batch_dim, name="prompt_embeds_mask"
        )
        if mask.dtype != torch.bool:
            raise Wan22LatentCacheError(f"prompt_embeds_mask must have dtype torch.bool, got {mask.dtype}")
        if mask.shape[0] != embeds.shape[0]:
            raise Wan22LatentCacheError(
                f"prompt_embeds_mask length {mask.shape[0]} != prompt_embeds length {embeds.shape[0]}"
            )
    if not bool(mask.any().item()):
        raise Wan22LatentCacheError("prompt_embeds_mask must contain at least one True entry")
    if mask.shape[0] > 1 and bool((~mask[:-1] & mask[1:]).any().item()):
        raise Wan22LatentCacheError("prompt_embeds_mask must be left-aligned (True prefix followed by False padding)")
    return embeds.contiguous(), mask.contiguous()


def _fsync_dir(dir_path: Path) -> bool:
    benign = {
        errno.EINVAL,
        errno.EBADF,
        errno.EROFS,
        getattr(errno, "ENOTSUP", -1),
        getattr(errno, "EOPNOTSUPP", -1),
    }
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(str(dir_path), flags)
    except OSError as exc:
        if exc.errno in benign:
            return False
        raise
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in benign:
            return False
        raise
    finally:
        os.close(fd)
    return True


def _atomic_write_bytes(target: Path, data: bytes, *, overwrite: bool = True) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    if not overwrite:
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
        return

    replace_attempted = False
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_attempted = True
        os.replace(tmp_name, target)
    except BaseException:
        if not (replace_attempted and not os.path.exists(tmp_name)) and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(target: Path, payload: Mapping[str, Any], *, overwrite: bool = True) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    _atomic_write_bytes(target, encoded, overwrite=overwrite)


def _atomic_save_safetensors(target: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    replace_attempted = False
    try:
        save_file(tensors, tmp_name, metadata=metadata)
        with open(tmp_name, "rb") as sync_handle:
            os.fsync(sync_handle.fileno())
        replace_attempted = True
        os.replace(tmp_name, target)
        _fsync_dir(target.parent)
    except BaseException:
        if not (replace_attempted and not os.path.exists(tmp_name)) and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _acquire_cache_lock(cache_dir: Path) -> int | None:
    lock_path = cache_dir / _LOCK_FILENAME
    if lock_path.is_symlink():
        raise Wan22LatentCacheError(f"Symlink cache lock file is not allowed: {lock_path}")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except OSError as exc:
        raise Wan22LatentCacheError(f"Failed to open cache lock file {lock_path}: {exc}") from exc
    if fcntl is None:
        return fd
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise Wan22LatentCacheError(f"Another writer already holds the lock on cache directory {cache_dir}") from exc
    except BaseException:
        os.close(fd)
        raise
    return fd


def _release_cache_lock(fd: int | None, *, unlock: bool = True) -> None:
    if fd is None:
        return
    if unlock:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
    try:
        os.close(fd)
    except OSError:
        pass


def _is_writer_shard_name(rel_path: str, sample_id: str) -> bool:
    expected_prefix = f"{ENTRIES_DIRNAME}/{_sha256_text(sample_id)}-"
    if not rel_path.startswith(expected_prefix):
        return False
    suffix = rel_path.removeprefix(expected_prefix)
    return bool(re.fullmatch(r"[0-9a-f]{32}-[1-9][0-9]*\.safetensors", suffix))


def _shard_matches_old_manifest(candidate: Path, *, sample_id: str, spec_digest: str, expected_sha256: str) -> bool:
    if not candidate.is_file() or candidate.is_symlink():
        return False
    try:
        if _sha256_file(candidate) != expected_sha256:
            return False
        with safe_open(str(candidate), framework="pt", device="cpu") as handle:
            meta = dict(handle.metadata() or {})
    except Exception:
        return False
    return (
        meta.get("schema_version") == str(CACHE_SCHEMA_VERSION)
        and meta.get("sample_id") == sample_id
        and meta.get("spec_digest") == spec_digest
    )


def _parse_trusted_old_manifest(manifest_path: Path) -> tuple[str, list[Wan22LatentCacheEntry]] | None:
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        _validate_schema_version(data.get("schema_version"))
        old_spec = Wan22LatentCacheSpec.from_dict(data.get("spec"))
        spec_digest = data.get("spec_digest")
        if not isinstance(spec_digest, str) or spec_digest != old_spec.digest():
            return None
        entries = data.get("entries")
        if not isinstance(entries, dict):
            return None
        parsed_entries: list[Wan22LatentCacheEntry] = []
        for sample_id, raw_entry in entries.items():
            entry = Wan22LatentCacheEntry.from_dict(sample_id, raw_entry)
            _validate_manifest_entry(entry, old_spec, require_patch_aligned=False)
            if not _is_writer_shard_name(entry.file, sample_id):
                return None
            parsed_entries.append(entry)
    except Wan22LatentCacheError:
        return None
    return spec_digest, parsed_entries


def _read_verified_old_shards(
    cache_dir: Path,
    manifest_path: Path,
    *,
    resolved_root: Path,
    entries_root: Path,
    manifest_resolved: Path,
    new_resolved: set[Path],
) -> set[Path]:
    parsed = _parse_trusted_old_manifest(manifest_path)
    if parsed is None:
        return set()
    spec_digest, entries = parsed
    verified: set[Path] = set()
    for entry in entries:
        candidate = _is_reclaimable_shard(
            cache_dir,
            entry.file,
            resolved_root=resolved_root,
            entries_root=entries_root,
            manifest_resolved=manifest_resolved,
            new_resolved=new_resolved,
        )
        if candidate is not None and _shard_matches_old_manifest(
            candidate,
            sample_id=entry.sample_id,
            spec_digest=spec_digest,
            expected_sha256=entry.sha256,
        ):
            verified.add(candidate)
    return verified


def _check_publish_outcome(manifest_path: Path, prev_inode: int | None, *, overwrite: bool) -> str:
    try:
        st = os.lstat(manifest_path)
    except FileNotFoundError:
        return "not_committed" if (not overwrite or prev_inode is None) else "uncertain"
    except OSError:
        return "uncertain"
    if overwrite:
        return "not_committed" if prev_inode is not None and st.st_ino == prev_inode else "committed"
    return "uncertain"


def _unlink_paths_best_effort(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            if path.is_file() and not path.is_symlink():
                path.unlink(missing_ok=True)
        except OSError:
            continue


def _is_reclaimable_shard(
    cache_dir: Path,
    rel_path: str,
    *,
    resolved_root: Path,
    entries_root: Path,
    manifest_resolved: Path,
    new_resolved: set[Path],
) -> Path | None:
    try:
        candidate = _resolve_entry_path(cache_dir, rel_path, resolved_root=resolved_root)
    except Wan22LatentCacheError:
        return None
    if _has_symlink_component(resolved_root, rel_path):
        return None
    try:
        rel_to_entries = candidate.relative_to(entries_root)
    except ValueError:
        return None
    if not rel_to_entries.parts or candidate.suffix != ".safetensors":
        return None
    if candidate == manifest_resolved or candidate in new_resolved:
        return None
    return candidate


def _cache_dir_has_existing_content(cache_dir: Path) -> bool:
    for child in cache_dir.iterdir():
        if child.name == _LOCK_FILENAME and not child.is_symlink() and child.is_file():
            continue
        if child.name == ENTRIES_DIRNAME and not child.is_symlink() and child.is_dir() and not any(child.iterdir()):
            continue
        return True
    return False


def _expected_shard_metadata(
    sample_id: str,
    spec: Wan22LatentCacheSpec,
    spec_digest: str,
    *,
    orig_hr_height: int | None,
    orig_hr_width: int | None,
    orig_lr_height: int | None,
    orig_lr_width: int | None,
    source_digest: str | None,
) -> dict[str, str]:
    return {
        "schema_version": str(CACHE_SCHEMA_VERSION),
        "sample_id": sample_id,
        "spec_digest": spec_digest,
        "vae_model_id": spec.vae_model_id,
        "vae_revision": spec.vae_revision,
        "latent_norm_digest": spec.latent_norm_digest,
        "degradation_digest": spec.degradation_digest,
        "cache_mode": spec.cache_mode,
        "vae_encode_dtype": spec.vae_encode_dtype,
        "storage_dtype": spec.storage_dtype,
        "require_lr_patch_aligned": "true" if spec.require_lr_patch_aligned else "false",
        "text_mode": spec.text_mode,
        "prompt_cache_digest": spec.prompt_cache_digest or "",
        "orig_hr_height": "" if orig_hr_height is None else str(orig_hr_height),
        "orig_hr_width": "" if orig_hr_width is None else str(orig_hr_width),
        "orig_lr_height": "" if orig_lr_height is None else str(orig_lr_height),
        "orig_lr_width": "" if orig_lr_width is None else str(orig_lr_width),
        "source_digest": source_digest or "",
    }


class Wan22LatentCacheWriter:
    """Hardened atomic writer for Wan2.2 Stage 3 offline paired-latent caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        spec: Wan22LatentCacheSpec,
        *,
        overwrite: bool = False,
        require_patch_aligned: bool = True,
        allow_empty: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._spec_dict = spec.to_dict()
        self.spec = Wan22LatentCacheSpec.from_dict(self._spec_dict)
        self._spec_digest = self.spec.digest()
        self._overwrite = overwrite
        self._allow_empty = allow_empty
        self.require_patch_aligned = require_patch_aligned
        self._build_id = uuid.uuid4().hex
        self._write_seq = 0
        self._staged_files: list[Path] = []
        self._superseded_intra_build: set[str] = set()
        self._entries: dict[str, Wan22LatentCacheEntry] = {}
        self._finalized = False
        self._aborted = False
        self._publish_started = False
        self._publish_uncertain = False
        self._lock_fd: int | None = None
        self._lock_owner_pid: int | None = None

        self._validate_target_paths()
        if not overwrite and self.cache_dir.exists() and _cache_dir_has_existing_content(self.cache_dir):
            raise Wan22LatentCacheError(
                f"Cache directory {self.cache_dir} already exists and is non-empty; pass overwrite=True to replace"
            )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock_fd = _acquire_cache_lock(self.cache_dir)
        self._lock_owner_pid = os.getpid()
        try:
            self._validate_target_paths()
            if not overwrite and _cache_dir_has_existing_content(self.cache_dir):
                raise Wan22LatentCacheError(
                    f"Cache directory {self.cache_dir} already exists and is non-empty; pass overwrite=True to replace"
                )
            (self.cache_dir / ENTRIES_DIRNAME).mkdir(parents=True, exist_ok=True)
        except BaseException:
            self._release_lock()
            raise

    def _is_forked_child(self) -> bool:
        return self._lock_owner_pid is not None and os.getpid() != self._lock_owner_pid

    def _validate_target_paths(self) -> None:
        if (self.cache_dir.exists() or self.cache_dir.is_symlink()) and not self.cache_dir.is_dir():
            raise Wan22LatentCacheError(f"Cache path {self.cache_dir} exists and is not a directory")
        manifest_path = self.cache_dir / MANIFEST_FILENAME
        if manifest_path.is_symlink():
            raise Wan22LatentCacheError(f"Symlink cache manifest is not allowed: {manifest_path}")
        entries_dir = self.cache_dir / ENTRIES_DIRNAME
        if entries_dir.is_symlink() or (entries_dir.exists() and not entries_dir.is_dir()):
            raise Wan22LatentCacheError(f"Cache entries path {entries_dir} must be a non-symlink directory")

    def _release_lock(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is None:
            return
        unlock = self._lock_owner_pid is None or os.getpid() == self._lock_owner_pid
        _release_cache_lock(fd, unlock=unlock)

    def close(self) -> None:
        """Abort any unpublished staged build and release the cache directory lock."""
        if self._is_forked_child():
            self._aborted = True
            self._staged_files.clear()
            self._release_lock()
            return
        if not self._finalized and not self._aborted and not self._publish_uncertain:
            self._cleanup_staged_files()
        else:
            self._release_lock()

    def __del__(self) -> None:
        self._release_lock()

    def __enter__(self) -> Wan22LatentCacheWriter:
        return self

    def _cleanup_staged_files(self) -> None:
        if self._is_forked_child():
            self._aborted = True
            self._entries.clear()
            self._superseded_intra_build.clear()
            self._staged_files.clear()
            self._release_lock()
            return
        self._aborted = True
        self._entries.clear()
        self._superseded_intra_build.clear()
        _unlink_paths_best_effort(self._staged_files)
        self._staged_files.clear()
        self._release_lock()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._is_forked_child():
            self._aborted = True
            self._staged_files.clear()
            self._release_lock()
            return
        if self._aborted or self._finalized or self._publish_uncertain:
            self._release_lock()
            return
        if exc_type is None:
            try:
                self.finalize(allow_empty=self._allow_empty)
            except BaseException:
                if not self._finalized and not self._publish_uncertain:
                    self._cleanup_staged_files()
                else:
                    self._release_lock()
                raise
        else:
            self._cleanup_staged_files()

    def write_entry(
        self,
        sample: Wan22LatentCacheSample,
        *,
        allow_overwrite_entry: bool = False,
    ) -> Wan22LatentCacheEntry:
        """Validate and atomically write a single sample shard."""
        if self._is_forked_child():
            raise Wan22LatentCacheError("Wan22LatentCacheWriter cannot be used from a forked child process")
        if self._aborted:
            raise Wan22LatentCacheError("Cannot write entries after cache build has been aborted")
        if self._publish_uncertain:
            raise Wan22LatentCacheError("Cannot write entries after an uncertain manifest publication state")
        if self._finalized:
            raise Wan22LatentCacheError("Cannot write entries after cache has been finalized")
        if not isinstance(sample, Wan22LatentCacheSample):
            raise Wan22LatentCacheError(f"sample must be Wan22LatentCacheSample, got {type(sample).__name__}")
        if sample.sample_id in self._entries and not allow_overwrite_entry:
            raise Wan22LatentCacheError(f"Duplicate sample_id in cache build: {sample.sample_id!r}")

        storage_dtype = self.spec.storage_torch_dtype
        z_lr = _validate_latent_tensor(sample.z_lr, name="z_lr", spec=self.spec, target_dtype=storage_dtype)
        z_hr = (
            None
            if sample.z_hr is None
            else _validate_latent_tensor(sample.z_hr, name="z_hr", spec=self.spec, target_dtype=storage_dtype)
        )
        z_lr_shape = (int(z_lr.shape[0]), int(z_lr.shape[1]), int(z_lr.shape[2]), int(z_lr.shape[3]))
        z_hr_shape = (
            None if z_hr is None else (int(z_hr.shape[0]), int(z_hr.shape[1]), int(z_hr.shape[2]), int(z_hr.shape[3]))
        )
        _validate_latent_shapes(
            z_lr_shape,
            z_hr_shape,
            spec=self.spec,
            require_patch_aligned=self.require_patch_aligned,
            orig_hr_height=sample.orig_hr_height,
            orig_hr_width=sample.orig_hr_width,
            orig_lr_height=sample.orig_lr_height,
            orig_lr_width=sample.orig_lr_width,
        )
        prompt_embeds, prompt_embeds_mask = _prepare_prompt_tensors(sample.prompt_embeds, sample.prompt_embeds_mask)

        tensors: dict[str, torch.Tensor] = {"z_lr": z_lr}
        if z_hr is not None:
            tensors["z_hr"] = z_hr
        if prompt_embeds is not None and prompt_embeds_mask is not None:
            tensors["prompt_embeds"] = prompt_embeds
            tensors["prompt_embeds_mask"] = prompt_embeds_mask

        metadata = _expected_shard_metadata(
            sample.sample_id,
            self.spec,
            self._spec_digest,
            orig_hr_height=sample.orig_hr_height,
            orig_hr_width=sample.orig_hr_width,
            orig_lr_height=sample.orig_lr_height,
            orig_lr_width=sample.orig_lr_width,
            source_digest=sample.source_digest,
        )

        self._write_seq += 1
        rel_path = f"{ENTRIES_DIRNAME}/{_sha256_text(sample.sample_id)}-{self._build_id}-{self._write_seq}.safetensors"
        entry_path = _resolve_entry_path(self.cache_dir, rel_path, require_under_entries=True)
        try:
            _atomic_save_safetensors(entry_path, tensors, metadata)
            self._staged_files.append(entry_path)
            file_sha256 = _sha256_file(entry_path)
            entry = Wan22LatentCacheEntry(
                sample_id=sample.sample_id,
                file=rel_path,
                sha256=file_sha256,
                z_lr_shape=z_lr_shape,
                z_hr_shape=z_hr_shape,
                has_prompt_embeds=prompt_embeds is not None,
                prompt_embeds_shape=None
                if prompt_embeds is None
                else (int(prompt_embeds.shape[0]), int(prompt_embeds.shape[1])),
                prompt_embeds_dtype=(
                    None
                    if prompt_embeds is None
                    else _normalize_dtype_name(
                        prompt_embeds.dtype, allowed=VALID_STORAGE_DTYPES, field_name="prompt_embeds"
                    )
                ),
                orig_hr_height=sample.orig_hr_height,
                orig_hr_width=sample.orig_hr_width,
                orig_lr_height=sample.orig_lr_height,
                orig_lr_width=sample.orig_lr_width,
                source_digest=sample.source_digest,
                metadata=copy.deepcopy(dict(sample.metadata or {})),
            )
        except BaseException:
            if entry_path in self._staged_files:
                self._staged_files.remove(entry_path)
            _unlink_paths_best_effort((entry_path,))
            raise
        previous = self._entries.get(sample.sample_id)
        if previous is not None:
            self._superseded_intra_build.add(previous.file)
        self._entries[sample.sample_id] = entry
        return entry.copy()

    def _collect_reclaimable_shards(
        self,
        manifest_path: Path,
        new_files: set[str],
    ) -> list[Path]:
        resolved_root = self.cache_dir.resolve()
        entries_root = (resolved_root / ENTRIES_DIRNAME).resolve()
        manifest_resolved = manifest_path.resolve()
        new_resolved: set[Path] = set()
        for rel_path in new_files:
            try:
                new_resolved.add(_resolve_entry_path(self.cache_dir, rel_path, resolved_root=resolved_root))
            except Wan22LatentCacheError:
                continue
        reclaimable: set[Path] = set()
        if self._overwrite:
            reclaimable.update(
                _read_verified_old_shards(
                    self.cache_dir,
                    manifest_path,
                    resolved_root=resolved_root,
                    entries_root=entries_root,
                    manifest_resolved=manifest_resolved,
                    new_resolved=new_resolved,
                )
            )
        for rel_path in self._superseded_intra_build - new_files:
            candidate = _is_reclaimable_shard(
                self.cache_dir,
                rel_path,
                resolved_root=resolved_root,
                entries_root=entries_root,
                manifest_resolved=manifest_resolved,
                new_resolved=new_resolved,
            )
            if candidate is not None:
                reclaimable.add(candidate)
        return sorted(reclaimable)

    def _handle_publish_failure(self, manifest_path: Path, prev_inode: int | None) -> None:
        if self._finalized:
            self._publish_uncertain = False
            self._release_lock()
            return
        outcome = _check_publish_outcome(manifest_path, prev_inode, overwrite=self._overwrite)
        if outcome == "not_committed":
            self._publish_uncertain = False
            self._cleanup_staged_files()
        elif outcome == "committed":
            self._finalized = True
            self._publish_uncertain = False
            self._staged_files.clear()
            self._release_lock()
        else:
            self._publish_uncertain = True
            self._staged_files.clear()
            self._release_lock()

    def finalize(self, *, allow_empty: bool = False) -> Path:
        """Atomically publish ``manifest.json``, seal this build, and reclaim verified superseded shards."""
        manifest_path = self.cache_dir / MANIFEST_FILENAME
        if self._is_forked_child():
            raise Wan22LatentCacheError("Wan22LatentCacheWriter cannot be finalized from a forked child process")
        if self._aborted:
            raise Wan22LatentCacheError("Cannot finalize cache build after it has been aborted")
        if self._publish_uncertain:
            raise Wan22LatentCacheError("Cannot finalize cache build after an uncertain manifest publication state")
        if self._finalized:
            return manifest_path
        if manifest_path.is_symlink():
            self._cleanup_staged_files()
            raise Wan22LatentCacheError(f"Symlink cache manifest is not allowed: {manifest_path}")
        if not self._entries and not (allow_empty or self._allow_empty):
            raise Wan22LatentCacheError("Cannot finalize an empty latent cache build; pass allow_empty=True to allow")
        if not self._overwrite and manifest_path.exists():
            self._cleanup_staged_files()
            raise Wan22LatentCacheError(
                f"Cache manifest {manifest_path} already exists; refusing to overwrite with overwrite=False"
            )

        new_files = {entry.file for entry in self._entries.values()}
        reclaimable = self._collect_reclaimable_shards(manifest_path, new_files)
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "spec_digest": self._spec_digest,
            "spec": copy.deepcopy(self._spec_dict),
            "entries": {sample_id: entry.to_dict() for sample_id, entry in self._entries.items()},
        }
        try:
            prev_inode: int | None = os.lstat(manifest_path).st_ino
        except FileNotFoundError:
            prev_inode = None
        except OSError:
            prev_inode = None

        self._publish_started = True
        self._publish_uncertain = True
        try:
            _atomic_write_json(manifest_path, manifest, overwrite=self._overwrite)
            self._finalized = True
            self._publish_uncertain = False
            self._staged_files.clear()
        except FileExistsError as exc:
            self._publish_uncertain = False
            self._cleanup_staged_files()
            raise Wan22LatentCacheError(
                f"Cache manifest {manifest_path} already exists; refusing to overwrite with overwrite=False"
            ) from exc
        except BaseException:
            self._handle_publish_failure(manifest_path, prev_inode)
            raise

        try:
            if _fsync_dir(self.cache_dir):
                _unlink_paths_best_effort(reclaimable)
        finally:
            self._release_lock()
        return manifest_path


class Wan22LatentCacheReader:
    """Strictly validated reader for Wan2.2 Stage 3 offline paired-latent caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        expected_spec: Wan22LatentCacheSpec | None = None,
        *,
        require_patch_aligned: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._resolved_root = self.cache_dir.resolve()
        self.require_patch_aligned = require_patch_aligned

        manifest_path = self.cache_dir / MANIFEST_FILENAME
        if manifest_path.is_symlink():
            raise Wan22LatentCacheError(f"Symlink cache manifest is not allowed: {manifest_path}")
        if not manifest_path.is_file():
            raise Wan22LatentCacheError(f"Cache manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise Wan22LatentCacheError(f"Failed to parse cache manifest {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise Wan22LatentCacheError(f"Cache manifest must be a JSON object: {manifest_path}")

        _validate_schema_version(manifest.get("schema_version"))
        if "spec" not in manifest or "spec_digest" not in manifest or "entries" not in manifest:
            raise Wan22LatentCacheError(
                "Cache manifest missing required top-level keys ('spec', 'spec_digest', 'entries')"
            )

        actual_spec = Wan22LatentCacheSpec.from_dict(manifest["spec"])
        recomputed_digest = actual_spec.digest()
        if manifest["spec_digest"] != recomputed_digest:
            raise Wan22LatentCacheError(
                f"Manifest spec_digest {manifest['spec_digest']!r} != computed digest {recomputed_digest!r}"
            )
        if expected_spec is not None:
            actual_spec.validate_matches(expected_spec)

        raw_entries = manifest["entries"]
        if not isinstance(raw_entries, dict):
            raise Wan22LatentCacheError("Manifest 'entries' must be a JSON object")

        entries_dir = self.cache_dir / ENTRIES_DIRNAME
        if entries_dir.is_symlink():
            raise Wan22LatentCacheError(f"Symlink cache entries directory is not allowed: {entries_dir}")

        parsed_entries: dict[str, Wan22LatentCacheEntry] = {}
        for sample_id, raw_entry in raw_entries.items():
            entry = Wan22LatentCacheEntry.from_dict(sample_id, raw_entry)
            _resolve_entry_path(
                self.cache_dir, entry.file, resolved_root=self._resolved_root, require_under_entries=True
            )
            _validate_manifest_entry(entry, actual_spec, require_patch_aligned=require_patch_aligned)
            parsed_entries[sample_id] = entry

        self.manifest = manifest
        self.spec = actual_spec
        self._spec_digest = recomputed_digest
        self._entries = parsed_entries

    @classmethod
    def open(
        cls,
        cache_dir: str | Path,
        expected_spec: Wan22LatentCacheSpec | None = None,
        *,
        require_patch_aligned: bool = True,
    ) -> Wan22LatentCacheReader:
        """Open a cache directory and strictly validate its manifest against ``expected_spec``."""
        return cls(cache_dir, expected_spec=expected_spec, require_patch_aligned=require_patch_aligned)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and sample_id in self._entries

    def sample_ids(self) -> tuple[str, ...]:
        """Return all sample IDs registered in the cache manifest."""
        return tuple(self._entries.keys())

    def _verify_shard_metadata(self, entry: Wan22LatentCacheEntry, metadata: Mapping[str, str]) -> None:
        expected = _expected_shard_metadata(
            entry.sample_id,
            self.spec,
            self._spec_digest,
            orig_hr_height=entry.orig_hr_height,
            orig_hr_width=entry.orig_hr_width,
            orig_lr_height=entry.orig_lr_height,
            orig_lr_width=entry.orig_lr_width,
            source_digest=entry.source_digest,
        )
        mismatches = [
            f"{key}: shard={metadata.get(key)!r} vs expected={val!r}"
            for key, val in expected.items()
            if metadata.get(key) != val
        ]
        if mismatches:
            raise Wan22LatentCacheError(
                f"Shard metadata mismatch for sample {entry.sample_id!r}: " + "; ".join(mismatches)
            )

    def _load_shard_tensors(
        self,
        entry: Wan22LatentCacheEntry,
        *,
        verify_checksum: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        entry_path = _resolve_entry_path(
            self.cache_dir, entry.file, resolved_root=self._resolved_root, require_under_entries=True
        )
        if not entry_path.is_file():
            raise Wan22LatentCacheError(f"Cache shard missing for sample {entry.sample_id!r}: {entry_path}")
        if verify_checksum:
            actual_sha256 = _sha256_file(entry_path)
            if actual_sha256 != entry.sha256:
                raise Wan22LatentCacheError(
                    f"Checksum mismatch for sample {entry.sample_id!r}: file={actual_sha256} vs manifest={entry.sha256}"
                )

        expected_keys = {"z_lr"}
        if self.spec.cache_mode == "paired":
            expected_keys.add("z_hr")
        if entry.has_prompt_embeds:
            expected_keys.update({"prompt_embeds", "prompt_embeds_mask"})

        try:
            with safe_open(str(entry_path), framework="pt", device="cpu") as handle:
                metadata = dict(handle.metadata() or {})
                keys = set(handle.keys())
                if keys != expected_keys:
                    raise Wan22LatentCacheError(
                        f"Unexpected tensor keys in shard for {entry.sample_id!r}: "
                        f"got={sorted(keys)} vs expected={sorted(expected_keys)}"
                    )
                self._verify_shard_metadata(entry, metadata)
                z_lr = handle.get_tensor("z_lr")
                z_hr = handle.get_tensor("z_hr") if "z_hr" in keys else None
                prompt_embeds = handle.get_tensor("prompt_embeds") if "prompt_embeds" in keys else None
                prompt_mask = handle.get_tensor("prompt_embeds_mask") if "prompt_embeds_mask" in keys else None
        except Wan22LatentCacheError:
            raise
        except Exception as exc:
            raise Wan22LatentCacheError(f"Failed to read safetensors shard for {entry.sample_id!r}: {exc}") from exc
        return z_lr, z_hr, prompt_embeds, prompt_mask

    def read(
        self,
        sample_id: str,
        *,
        verify_checksum: bool = True,
        dtype: str | torch.dtype | None = None,
    ) -> Wan22LatentCacheRecord:
        """Read, verify, and return a detached ``Wan22LatentCacheRecord`` for ``sample_id``.

        When ``dtype`` is specified, casts ``z_lr`` and ``z_hr`` only while preserving
        ``prompt_embeds`` and ``prompt_embeds_mask`` in their stored dtypes.
        """
        if sample_id not in self._entries:
            raise Wan22LatentCacheError(f"Sample ID not found in latent cache: {sample_id!r}")
        entry = self._entries[sample_id]
        z_lr, z_hr, prompt_embeds, prompt_mask = self._load_shard_tensors(entry, verify_checksum=verify_checksum)

        storage_dtype = self.spec.storage_torch_dtype
        out_dtype = (
            None
            if dtype is None
            else _STR_TO_DTYPE[_normalize_dtype_name(dtype, allowed=VALID_STORAGE_DTYPES, field_name="dtype")]
        )
        z_lr = _validate_latent_tensor(
            z_lr, name="z_lr", spec=self.spec, target_dtype=out_dtype, require_exact_dtype=storage_dtype
        )
        z_lr_shape = (int(z_lr.shape[0]), int(z_lr.shape[1]), int(z_lr.shape[2]), int(z_lr.shape[3]))
        if z_lr_shape != entry.z_lr_shape:
            raise Wan22LatentCacheError(f"z_lr shape {z_lr_shape} != manifest {entry.z_lr_shape}")

        z_hr_shape: tuple[int, int, int, int] | None = None
        if z_hr is not None:
            z_hr = _validate_latent_tensor(
                z_hr, name="z_hr", spec=self.spec, target_dtype=out_dtype, require_exact_dtype=storage_dtype
            )
            z_hr_shape = (int(z_hr.shape[0]), int(z_hr.shape[1]), int(z_hr.shape[2]), int(z_hr.shape[3]))
            if z_hr_shape != entry.z_hr_shape:
                raise Wan22LatentCacheError(f"z_hr shape {z_hr_shape} != manifest {entry.z_hr_shape}")
        _validate_latent_shapes(
            z_lr_shape,
            z_hr_shape,
            spec=self.spec,
            require_patch_aligned=self.require_patch_aligned,
            orig_hr_height=entry.orig_hr_height,
            orig_hr_width=entry.orig_hr_width,
            orig_lr_height=entry.orig_lr_height,
            orig_lr_width=entry.orig_lr_width,
        )

        out_prompt_embeds: torch.Tensor | None = None
        out_prompt_mask: torch.Tensor | None = None
        if prompt_embeds is not None:
            validated_embeds, validated_mask = _prepare_prompt_tensors(
                prompt_embeds, prompt_mask, allow_batch_dim=False
            )
            assert validated_embeds is not None and validated_mask is not None
            if tuple(validated_embeds.shape) != entry.prompt_embeds_shape:
                raise Wan22LatentCacheError(
                    f"prompt_embeds shape {tuple(validated_embeds.shape)} != manifest {entry.prompt_embeds_shape}"
                )
            expected_prompt_dtype = _STR_TO_DTYPE[entry.prompt_embeds_dtype or self.spec.storage_dtype]
            if validated_embeds.dtype != expected_prompt_dtype:
                raise Wan22LatentCacheError(
                    f"prompt_embeds dtype {validated_embeds.dtype} != manifest {expected_prompt_dtype}"
                )
            out_prompt_embeds = validated_embeds.contiguous().clone()
            out_prompt_mask = validated_mask.contiguous().clone()

        entry_copy = entry.copy()
        return Wan22LatentCacheRecord(
            sample_id=sample_id,
            z_lr=z_lr.clone(),
            z_hr=None if z_hr is None else z_hr.clone(),
            prompt_embeds=out_prompt_embeds,
            prompt_embeds_mask=out_prompt_mask,
            orig_hr_height=entry.orig_hr_height,
            orig_hr_width=entry.orig_hr_width,
            orig_lr_height=entry.orig_lr_height,
            orig_lr_width=entry.orig_lr_width,
            source_digest=entry.source_digest,
            metadata=copy.deepcopy(entry.metadata),
            entry=entry_copy,
        )

    def validate_all(self, *, verify_checksum: bool = True) -> int:
        """Read and verify every entry registered in the manifest, returning the entry count."""
        for sample_id in self._entries:
            self.read(sample_id, verify_checksum=verify_checksum)
        return len(self._entries)


def _stack_uniform_latents(items: Sequence[Mapping[str, Any]], key: str) -> torch.Tensor:
    tensors: list[torch.Tensor] = []
    ref_shape: tuple[int, ...] | None = None
    ref_dtype: torch.dtype | None = None
    for idx, item in enumerate(items):
        tensor = item.get(key)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
            raise Wan22LatentCacheError(f"Batch item {idx} field {key!r} must be a 4D torch.Tensor")
        if not tensor.is_floating_point():
            raise Wan22LatentCacheError(f"Batch item {idx} field {key!r} must be floating-point, got {tensor.dtype}")
        if any(dim <= 0 for dim in tensor.shape):
            raise Wan22LatentCacheError(
                f"Batch item {idx} field {key!r} dimensions must be positive, got {tuple(tensor.shape)}"
            )
        if ref_shape is None:
            ref_shape = tuple(tensor.shape)
            ref_dtype = tensor.dtype
        elif tuple(tensor.shape) != ref_shape or tensor.dtype != ref_dtype:
            raise Wan22LatentCacheError(
                f"Batch item {idx} field {key!r} shape/dtype ({tuple(tensor.shape)}, {tensor.dtype}) "
                f"!= expected ({ref_shape}, {ref_dtype})"
            )
        tensors.append(tensor)
    return torch.stack(tensors, dim=0)


def _collate_optional_prompts(
    items: Sequence[Mapping[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    has_embeds = [item.get("prompt_embeds") is not None for item in items]
    if not any(has_embeds):
        if any(item.get("prompt_embeds_mask") is not None for item in items):
            raise Wan22LatentCacheError("Batch contains prompt_embeds_mask without prompt_embeds")
        return None
    if not all(has_embeds):
        raise Wan22LatentCacheError("Cannot collate mixed batch with both prompt-present and prompt-missing items")

    embeds_list: list[torch.Tensor] = []
    masks_list: list[torch.Tensor] = []
    ref_dim: int | None = None
    ref_dtype: torch.dtype | None = None
    max_len = 0
    for idx, item in enumerate(items):
        embeds, mask = _prepare_prompt_tensors(
            item.get("prompt_embeds"), item.get("prompt_embeds_mask"), allow_batch_dim=False
        )
        assert embeds is not None and mask is not None
        if ref_dim is None:
            ref_dim = int(embeds.shape[1])
            ref_dtype = embeds.dtype
        elif int(embeds.shape[1]) != ref_dim or embeds.dtype != ref_dtype:
            raise Wan22LatentCacheError(
                f"Batch item {idx} prompt_embeds width/dtype ({embeds.shape[1]}, {embeds.dtype}) "
                f"!= expected ({ref_dim}, {ref_dtype})"
            )
        max_len = max(max_len, int(embeds.shape[0]))
        embeds_list.append(embeds)
        masks_list.append(mask)

    assert ref_dim is not None and ref_dtype is not None
    batch_size = len(items)
    padded_embeds = torch.zeros((batch_size, max_len, ref_dim), dtype=ref_dtype)
    padded_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for idx, (embeds, mask) in enumerate(zip(embeds_list, masks_list, strict=True)):
        seq_len = int(embeds.shape[0])
        padded_embeds[idx, :seq_len] = embeds
        padded_mask[idx, :seq_len] = mask
    return padded_embeds, padded_mask


def _collate_optional_hw_pair(
    items: Sequence[Mapping[str, Any]], height_key: str, width_key: str
) -> tuple[torch.Tensor, torch.Tensor] | None:
    has_h = [item.get(height_key) is not None for item in items]
    has_w = [item.get(width_key) is not None for item in items]
    if has_h != has_w:
        raise Wan22LatentCacheError(f"Batch items must provide both {height_key} and {width_key} together")
    if not any(has_h):
        return None
    if not all(has_h):
        raise Wan22LatentCacheError(f"Cannot collate mixed batch with optional {height_key}/{width_key} fields")
    heights = [_validate_positive_int(item[height_key], height_key) for item in items]
    widths = [_validate_positive_int(item[width_key], width_key) for item in items]
    return torch.tensor(heights, dtype=torch.int64), torch.tensor(widths, dtype=torch.int64)


def collate_wan22_latent_batch(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate per-sample ``to_offline_item()`` dicts into a uniform batch with right-padded prompts."""
    if not isinstance(items, Sequence) or isinstance(items, str | bytes | bytearray) or not items:
        raise Wan22LatentCacheError("items must be a non-empty sequence of offline sample dicts")
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise Wan22LatentCacheError(f"Batch item {idx} must be a mapping, got {type(item).__name__}")

    sample_ids = [
        _validate_non_empty_str(item.get("sample_id"), f"items[{idx}].sample_id") for idx, item in enumerate(items)
    ]
    batch: dict[str, Any] = {
        "sample_id": sample_ids,
        "z_lr": _stack_uniform_latents(items, "z_lr"),
    }

    has_hr = [item.get("z_hr") is not None for item in items]
    if any(has_hr):
        if not all(has_hr):
            raise Wan22LatentCacheError("Cannot collate mixed batch with both paired and lr_only items")
        batch["z_hr"] = _stack_uniform_latents(items, "z_hr")
        if batch["z_hr"].shape[1:3] != batch["z_lr"].shape[1:3]:
            raise Wan22LatentCacheError(
                f"Batch z_hr [C, T_v]={tuple(batch['z_hr'].shape[1:3])} != "
                f"z_lr [C, T_v]={tuple(batch['z_lr'].shape[1:3])}"
            )

    prompt_pair = _collate_optional_prompts(items)
    if prompt_pair is not None:
        batch["prompt_embeds"], batch["prompt_embeds_mask"] = prompt_pair

    hr_hw = _collate_optional_hw_pair(items, "orig_hr_height", "orig_hr_width")
    if hr_hw is not None:
        batch["orig_hr_height"], batch["orig_hr_width"] = hr_hw

    lr_hw = _collate_optional_hw_pair(items, "orig_lr_height", "orig_lr_width")
    if lr_hw is not None:
        batch["orig_lr_height"], batch["orig_lr_width"] = lr_hw

    return batch


def build_wan22_latent_cache(
    cache_dir: str | Path,
    spec: Wan22LatentCacheSpec,
    samples: Iterable[Wan22LatentCacheSample],
    *,
    overwrite: bool = False,
    require_patch_aligned: bool = True,
    allow_empty: bool = False,
    verify_all: bool = False,
) -> Path:
    """Write an iterable of ``Wan22LatentCacheSample`` items into a validated offline latent cache."""
    written = 0
    with Wan22LatentCacheWriter(
        cache_dir,
        spec,
        overwrite=overwrite,
        require_patch_aligned=require_patch_aligned,
        allow_empty=allow_empty,
    ) as writer:
        for sample in samples:
            writer.write_entry(sample)
            written += 1
        manifest_path = writer.finalize(allow_empty=allow_empty)

    if verify_all:
        reader = Wan22LatentCacheReader.open(
            cache_dir,
            expected_spec=spec,
            require_patch_aligned=require_patch_aligned,
        )
        validated = reader.validate_all(verify_checksum=True)
        if validated != written:
            raise Wan22LatentCacheError(f"Validated {validated} entries, expected {written}")
    return manifest_path
