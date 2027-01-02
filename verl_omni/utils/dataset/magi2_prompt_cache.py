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
"""Standalone offline prompt-embedding cache for MAGI-2 (Qwen3.5-27B).

Stores precomputed text-encoder embeddings using the per-sample MAGI-2 tensor contract:

- ``prompt_embeds``: BF16 tensor of shape ``[1, L, 5120]`` (configurable ``dtype`` and
  ``hidden_size`` for lightweight CPU tests).
- ``prompt_embeds_mask``: boolean tensor of shape ``[1, L]`` with ``True`` for valid
  feature rows and ``False`` for right padding.

Each cached entry is written atomically as a safetensors shard (no pickle) and bound
to ``sample_id``, ``model_id``, ``encoder_revision``, ``tokenizer_revision``,
``config_digest``, ``feature_layer``, ``hidden_size``, ``dtype``, ``input_ids``,
``attention_mask``, ``prompt_start``, optional ``prompt_template_digest``, optional
``prompt_sha256``, and optional ``reference_digest``.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol, runtime_checkable

import torch
from safetensors import safe_open
from safetensors.torch import save_file

CACHE_SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
ENTRIES_DIRNAME = "entries"
EXPECTED_TENSOR_KEYS = frozenset({"prompt_embeds", "prompt_embeds_mask", "input_ids", "attention_mask"})

# Defaults matching vllm-omni@3c4fb11 vllm_omni/diffusion/models/magi2/text_encoder.py
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-27B"
MAGI2_FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
MAGI2_FEATURE_DIM = 5120
MAGI2_MAX_PROMPT_TOKENS = 16384
MAGI2_DEFAULT_DTYPE = "bfloat16"

DEFAULT_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "processor_config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "chat_template.json",
    "chat_template.jinja",
)

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_DTYPE_TO_STR: dict[torch.dtype, str] = {v: k for k, v in _STR_TO_DTYPE.items()}

__all__ = [
    "BatchedCachedPromptEmbeddings",
    "CACHE_SCHEMA_VERSION",
    "CachedPromptEmbedding",
    "DEFAULT_CONFIG_FILES",
    "DEFAULT_MODEL_ID",
    "EncodedPrompt",
    "MAGI2_DEFAULT_DTYPE",
    "MAGI2_FEATURE_DIM",
    "MAGI2_FEATURE_LAYER",
    "MAGI2_MAX_PROMPT_TOKENS",
    "MAGI2_PROMPT_TEMPLATE_DIGEST",
    "MANIFEST_FILENAME",
    "Magi2PromptEncoderProtocol",
    "Magi2TextEncoderAdapter",
    "PromptCacheCorruptionError",
    "PromptCacheError",
    "PromptCacheMismatchError",
    "PromptCacheMissingError",
    "PromptCacheSample",
    "PromptEmbeddingCacheReader",
    "PromptEmbeddingCacheWriter",
    "PromptEncoderSpec",
    "build_prompt_embeds_mask",
    "build_spec_from_model_dir",
    "compute_config_digest",
    "compute_prompt_template_digest",
    "compute_reference_digest",
    "produce_prompt_embedding_cache",
    "resolve_model_revision",
    "sha256_file",
    "sha256_text",
]


class PromptCacheError(ValueError):
    """Base error for MAGI-2 offline prompt cache failures."""


class PromptCacheMissingError(PromptCacheError):
    """Raised when a requested sample ID is absent from the cache manifest."""


class PromptCacheMismatchError(PromptCacheError):
    """Raised when cache metadata or tensor bindings do not match the caller's expectations."""


class PromptCacheCorruptionError(PromptCacheError):
    """Raised when cache manifest or shard files are missing, malformed, or corrupted."""


def _canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    """Return the SHA-256 hex digest of UTF-8 text."""
    return _sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_prompt_template_digest(
    *,
    # Verbatim conditioning text defaults from vllm_omni/diffusion/models/magi2/text_encoder.py
    rules: str = (
        "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
        "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
        "请结合参考素材理解后面的 User Prompt。\n\n"
    ),
    user_prompt_label: str = "User Prompt:",
    user_prompt_marker: str = "User Prompt:\n",
    audio_placeholder: str = "[音频素材]",
) -> str:
    """Hash the verbatim MAGI-2 prompt conditioning template constants."""
    payload = {
        "rules": rules,
        "user_prompt_label": user_prompt_label,
        "user_prompt_marker": user_prompt_marker,
        "audio_placeholder": audio_placeholder,
    }
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))


MAGI2_PROMPT_TEMPLATE_DIGEST = compute_prompt_template_digest()


_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


def _extract_hf_snapshot_revision(path: Path) -> str | None:
    """Extract ``<rev>`` when ``path`` is a validated HF Hub ``snapshots/<sha>`` leaf directory."""
    parts = path.parts
    if len(parts) < 3 or parts[-2] != "snapshots":
        return None
    candidate = parts[-1]
    if not _HEX_SHA_RE.match(candidate):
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
    ref_path = base_dir / ref_name
    if ref_path.is_file():
        sha = ref_path.read_text(encoding="utf-8").strip()
        return sha if _HEX_SHA_RE.match(sha) else None
    packed_refs = base_dir / "packed-refs"
    if not packed_refs.is_file():
        return None
    for line in packed_refs.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "^")):
            continue
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref_name and _HEX_SHA_RE.match(parts[0]):
            return parts[0]
    return None


def _read_git_head_revision(model_dir: Path) -> str | None:
    """Resolve a git commit SHA from ``model_dir/.git/HEAD`` (including linked worktrees)."""
    git_dir = _resolve_git_dir(model_dir)
    if git_dir is None:
        return None
    head_path = git_dir / "HEAD"
    if not head_path.is_file():
        return None
    head = head_path.read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head if _HEX_SHA_RE.match(head) else None
    ref_name = head.split(":", 1)[1].strip()
    common_dir = _resolve_git_common_dir(git_dir)
    if common_dir != git_dir:
        sha = _lookup_git_ref(common_dir, ref_name)
        if sha is not None:
            return sha
    return _lookup_git_ref(git_dir, ref_name)


def resolve_model_revision(
    model_source: str | Path,
    *,
    fallback_revision: str | None = None,
    allow_hub_lookup: bool = False,
) -> str:
    """Resolve the loaded model revision / commit hash without hardcoding a pin.

    Resolution order:
    1. If ``model_source`` is an existing local path (or symlink resolving into a
       Hugging Face cache ``snapshots/<rev>`` layout), return ``<rev>``.
    2. If ``model_source`` is a local git checkout containing ``.git/HEAD``,
       resolve the commit SHA (detached HEAD, loose ref, or ``packed-refs``).
    3. If ``fallback_revision`` is provided, return it.
    4. If ``allow_hub_lookup=True`` and ``model_source`` is not an existing local path,
       query ``huggingface_hub.HfApi().model_info(str(model_source)).sha``.
    5. Otherwise raise ``PromptCacheError``.
    """
    path = Path(model_source)
    if path.exists():
        for candidate in (path, path.resolve()):
            snap_rev = _extract_hf_snapshot_revision(candidate)
            if snap_rev is not None:
                return snap_rev
            git_rev = _read_git_head_revision(candidate)
            if git_rev is not None:
                return git_rev

    if fallback_revision is not None:
        return _validate_non_empty_str(fallback_revision, "fallback_revision")
    if allow_hub_lookup and not path.exists():
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(str(model_source))
            if getattr(info, "sha", None):
                return str(info.sha)
        except Exception as exc:
            raise PromptCacheError(
                f"Failed to resolve revision for {model_source!r} from Hugging Face Hub: {exc}"
            ) from exc

    raise PromptCacheError(
        f"Could not resolve model revision for {model_source!r}. "
        "Pass an explicit revision, load from a Hugging Face snapshots/<rev> directory "
        "or git checkout, or set allow_hub_lookup=True."
    )


def compute_config_digest(
    config_source: Mapping[str, Any] | str | Path,
    *,
    filenames: Sequence[str] = DEFAULT_CONFIG_FILES,
) -> str:
    """Compute a deterministic SHA-256 digest of encoder/tokenizer config metadata.

    Args:
        config_source: A JSON-serializable mapping, a config file path, or a model
            directory containing standard Hugging Face config/tokenizer JSON files.
        filenames: Relative filenames to include when ``config_source`` is a directory.

    Returns:
        Lowercase SHA-256 hex digest string.
    """
    if isinstance(config_source, Mapping):
        return _sha256_bytes(_canonical_json(dict(config_source)).encode("utf-8"))

    path = Path(config_source)
    if not path.exists():
        raise FileNotFoundError(f"Config source does not exist: {path}")
    if path.is_file():
        return sha256_file(path)

    file_hashes: dict[str, str] = {}
    for name in sorted(set(filenames)):
        candidate = path / name
        if candidate.is_file():
            file_hashes[name] = sha256_file(candidate)
    if not file_hashes:
        raise FileNotFoundError(f"No config files found under {path} matching {sorted(set(filenames))}")
    return _sha256_bytes(_canonical_json(file_hashes).encode("utf-8"))


def _is_path_key(key: str | None) -> bool:
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    path_keys = frozenset(
        {
            "path",
            "file",
            "filepath",
            "file_path",
            "image",
            "image_path",
            "video",
            "video_path",
            "audio",
            "audio_path",
            "media",
            "media_path",
            "uri",
            "source",
            "paths",
            "files",
            "images",
            "videos",
            "audios",
        }
    )
    return lowered in path_keys or lowered.endswith(("_path", "_file", "_paths", "_files"))


def _looks_like_explicit_path(value: str) -> bool:
    return value.startswith(("/", "./", "../", "~")) or "/" in value or os.sep in value


def _try_file_reference_record(value: str | Path, *, key: str | None = None) -> dict[str, str] | None:
    if isinstance(value, str):
        if not value or "\x00" in value or len(value) > 4096 or "://" in value:
            return None
        if isinstance(key, str) and key.lower() == "audio" and value == "track":
            return None
        if not (_is_path_key(key) or _looks_like_explicit_path(value)):
            return None
        path = Path(value)
    else:
        path = value
    try:
        path = path.expanduser()
        if not path.is_file():
            return None
        digest = sha256_file(path)
    except (OSError, RuntimeError):
        return None
    return {"__file_path__": str(path), "__sha256__": digest}


def _try_pil_image_record(value: Any) -> dict[str, Any] | None:
    pil_image_mod = sys.modules.get("PIL.Image")
    image_cls = getattr(pil_image_mod, "Image", None)
    if image_cls is None or not isinstance(value, image_cls):
        return None
    info = getattr(value, "info", None)
    has_transparency = isinstance(info, Mapping) and "transparency" in info
    needs_rgba = value.mode in ("P", "PA") or getattr(value, "palette", None) is not None or has_transparency
    try:
        if needs_rgba:
            decoded = value.convert("RGBA")
            decoded_mode = decoded.mode
            pixel_bytes = decoded.tobytes()
        else:
            decoded_mode = value.mode
            pixel_bytes = value.tobytes()
    except (ValueError, OSError) as exc:
        raise PromptCacheError(f"Failed to read PIL image pixels: {exc}") from exc
    return {
        "__pil_image__": {
            "mode": value.mode,
            "decoded_mode": decoded_mode,
            "size": list(value.size),
            "sha256": _sha256_bytes(pixel_bytes),
        }
    }


def _normalize_reference_mapping(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    bad_types = [type(k).__name__ for k in mapping if not isinstance(k, str)]
    if bad_types:
        raise PromptCacheError(f"Reference mapping keys must be strings, got {bad_types}")
    return {k: _normalize_reference_value(mapping[k], key=k) for k in sorted(mapping.keys())}


def _normalize_reference_value(value: Any, *, key: str | None = None) -> Any:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PromptCacheError(f"Non-finite float reference value for key {key!r}: {value!r}")
        return value
    if isinstance(value, str | Path):
        record = _try_file_reference_record(value, key=key)
        return record if record is not None else str(value)
    if isinstance(value, bytes | bytearray | memoryview):
        return {"__bytes_sha256__": _sha256_bytes(bytes(value))}
    if (pil_record := _try_pil_image_record(value)) is not None:
        return pil_record
    if isinstance(value, Mapping):
        return _normalize_reference_mapping(value)
    if isinstance(value, list | tuple):
        return [_normalize_reference_value(item, key=key) for item in value]
    raise PromptCacheError(f"Unsupported reference value type {type(value).__name__!r} for key {key!r}")


def compute_reference_digest(groups: Sequence[Mapping[str, Any]] | None) -> str:
    """Compute a deterministic SHA-256 digest for reference-media group descriptors."""
    if groups is None:
        return _sha256_bytes(b"[]")
    if not isinstance(groups, Sequence) or isinstance(groups, str | bytes | bytearray | memoryview):
        raise PromptCacheError(f"groups must be a sequence of mappings, got {type(groups).__name__}")
    if not groups:
        return _sha256_bytes(b"[]")
    normalized: list[dict[str, Any]] = []
    for idx, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise PromptCacheError(f"groups[{idx}] must be a mapping, got {type(group).__name__}")
        normalized.append(_normalize_reference_mapping(group))
    try:
        encoded = _canonical_json(normalized).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PromptCacheError(f"Failed to serialize reference descriptors: {exc}") from exc
    return _sha256_bytes(encoded)


def _normalize_dtype_name(dtype: str | torch.dtype) -> str:
    if isinstance(dtype, torch.dtype):
        if dtype not in _DTYPE_TO_STR:
            raise PromptCacheError(f"Unsupported embedding dtype: {dtype}")
        return _DTYPE_TO_STR[dtype]
    if dtype not in _STR_TO_DTYPE:
        raise PromptCacheError(f"Unsupported embedding dtype string {dtype!r}; expected one of {sorted(_STR_TO_DTYPE)}")
    return dtype


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PromptCacheError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _entry_filename(sample_id: str, build_id: str, seq: int) -> str:
    return f"{ENTRIES_DIRNAME}/{sha256_text(sample_id)}-{build_id}-{seq}.safetensors"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(target, encoded)


def _atomic_save_safetensors(
    target: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=metadata)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_prompt_embeds_mask(
    length: int,
    *,
    pad_to_length: int | None = None,
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """Build a ``[1, L]`` boolean validity mask for MAGI-2 prompt embeddings.

    Args:
        length: Number of valid prompt-embedding rows.
        pad_to_length: Optional padded sequence length (must be ``>= length``).
        dtype: Output dtype (defaults to ``torch.bool``).

    Returns:
        Tensor of shape ``[1, pad_to_length or length]`` with ``True`` / ``1`` for valid
        rows and ``False`` / ``0`` for right padding.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise PromptCacheError(f"length must be a positive integer, got {length!r}")
    total = length if pad_to_length is None else pad_to_length
    if isinstance(total, bool) or not isinstance(total, int) or total < length:
        raise PromptCacheMismatchError(
            f"pad_to_length ({pad_to_length!r}) must be an integer >= sequence length ({length})"
        )
    mask = torch.zeros((1, total), dtype=dtype)
    mask[0, :length] = True if dtype == torch.bool else 1
    return mask


@dataclass(frozen=True)
class PromptEncoderSpec:
    """Identity and contract binding for a MAGI-2 prompt encoder cache."""

    encoder_revision: str
    tokenizer_revision: str
    config_digest: str
    model_id: str = DEFAULT_MODEL_ID
    feature_layer: int = MAGI2_FEATURE_LAYER
    hidden_size: int = MAGI2_FEATURE_DIM
    dtype: str = MAGI2_DEFAULT_DTYPE
    prompt_template_digest: str | None = MAGI2_PROMPT_TEMPLATE_DIGEST
    sdpa_backend: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.model_id, "model_id")
        _validate_non_empty_str(self.encoder_revision, "encoder_revision")
        _validate_non_empty_str(self.tokenizer_revision, "tokenizer_revision")
        _validate_non_empty_str(self.config_digest, "config_digest")
        if isinstance(self.feature_layer, bool) or not isinstance(self.feature_layer, int) or self.feature_layer < 0:
            raise PromptCacheError(f"feature_layer must be a non-negative integer, got {self.feature_layer!r}")
        if isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int) or self.hidden_size <= 0:
            raise PromptCacheError(f"hidden_size must be a positive integer, got {self.hidden_size!r}")
        normalized_dtype = _normalize_dtype_name(self.dtype)
        object.__setattr__(self, "dtype", normalized_dtype)
        if self.prompt_template_digest is not None:
            _validate_non_empty_str(self.prompt_template_digest, "prompt_template_digest")
        if self.sdpa_backend is not None:
            _validate_non_empty_str(self.sdpa_backend, "sdpa_backend")
        if not isinstance(self.extra, Mapping):
            raise PromptCacheError(f"extra must be a mapping, got {type(self.extra).__name__}")
        normalized_extra = json.loads(_canonical_json(copy.deepcopy(dict(self.extra))))
        object.__setattr__(self, "extra", normalized_extra)

    @property
    def torch_dtype(self) -> torch.dtype:
        """Return the ``torch.dtype`` corresponding to ``self.dtype``."""
        return _STR_TO_DTYPE[self.dtype]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the binding spec to a JSON-compatible dictionary."""
        return {
            "model_id": self.model_id,
            "encoder_revision": self.encoder_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "config_digest": self.config_digest,
            "feature_layer": self.feature_layer,
            "hidden_size": self.hidden_size,
            "dtype": self.dtype,
            "prompt_template_digest": self.prompt_template_digest,
            "sdpa_backend": self.sdpa_backend,
            "extra": copy.deepcopy(self.extra),
        }

    def digest(self) -> str:
        """Return the SHA-256 hex digest of the canonicalized binding spec."""
        return _sha256_bytes(_canonical_json(self.to_dict()).encode("utf-8"))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PromptEncoderSpec:
        """Deserialize and validate a binding spec from a manifest dictionary."""
        if not isinstance(data, Mapping):
            raise PromptCacheCorruptionError(f"Cache binding spec must be a mapping, got {type(data).__name__}")
        required = (
            "model_id",
            "encoder_revision",
            "tokenizer_revision",
            "config_digest",
            "feature_layer",
            "hidden_size",
            "dtype",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise PromptCacheCorruptionError(f"Cache binding spec is missing required fields: {missing}")
        return cls(
            model_id=data["model_id"],
            encoder_revision=data["encoder_revision"],
            tokenizer_revision=data["tokenizer_revision"],
            config_digest=data["config_digest"],
            feature_layer=data["feature_layer"],
            hidden_size=data["hidden_size"],
            dtype=data["dtype"],
            prompt_template_digest=data.get("prompt_template_digest"),
            sdpa_backend=data.get("sdpa_backend"),
            extra=data.get("extra", {}),
        )

    def validate_matches(self, other: PromptEncoderSpec) -> None:
        """Raise ``PromptCacheMismatchError`` with field-level detail if specs differ."""
        left = self.to_dict()
        right = other.to_dict()
        mismatches: list[str] = []
        for key in sorted(left.keys()):
            if left[key] != right[key]:
                mismatches.append(f"{key}: cache={left[key]!r} vs expected={right[key]!r}")
        if mismatches:
            raise PromptCacheMismatchError("Prompt embedding cache spec mismatch: " + "; ".join(mismatches))


def build_spec_from_model_dir(
    model_dir: str | Path,
    *,
    encoder_revision: str | None = None,
    tokenizer_revision: str | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    feature_layer: int = MAGI2_FEATURE_LAYER,
    hidden_size: int = MAGI2_FEATURE_DIM,
    dtype: str | torch.dtype = MAGI2_DEFAULT_DTYPE,
    prompt_template_digest: str | None = MAGI2_PROMPT_TEMPLATE_DIGEST,
    sdpa_backend: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> PromptEncoderSpec:
    """Build a ``PromptEncoderSpec`` hashing config/tokenizer files from ``model_dir``.

    When ``encoder_revision`` or ``tokenizer_revision`` is omitted, resolves the
    commit hash dynamically from ``model_dir`` (HF ``snapshots/<rev>`` or ``.git/HEAD``).
    """
    resolved_encoder_rev = encoder_revision if encoder_revision is not None else resolve_model_revision(model_dir)
    resolved_tokenizer_rev = tokenizer_revision if tokenizer_revision is not None else resolved_encoder_rev
    return PromptEncoderSpec(
        model_id=model_id,
        encoder_revision=resolved_encoder_rev,
        tokenizer_revision=resolved_tokenizer_rev,
        config_digest=compute_config_digest(model_dir),
        feature_layer=feature_layer,
        hidden_size=hidden_size,
        dtype=_normalize_dtype_name(dtype),
        prompt_template_digest=prompt_template_digest,
        sdpa_backend=sdpa_backend,
        extra=dict(extra or {}),
    )


@dataclass(frozen=True)
class PromptCacheSample:
    """Single prompt sample passed to ``produce_prompt_embedding_cache``."""

    sample_id: str
    prompt: str
    groups: list[dict[str, Any]] | None = None
    reference_digest: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.sample_id, "sample_id")
        if not isinstance(self.prompt, str):
            raise PromptCacheError(f"prompt must be a str, got {type(self.prompt).__name__}")
        if self.reference_digest is None and self.groups:
            object.__setattr__(self, "reference_digest", compute_reference_digest(self.groups))


@dataclass(frozen=True)
class EncodedPrompt:
    """Single unbatched or batch-1 encoder output accepted by ``PromptEmbeddingCacheWriter``."""

    prompt_embeds: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_start: int
    prompt_embeds_mask: torch.Tensor | None = None
    prompt_sha256: str | None = None
    reference_digest: str | None = None


@dataclass(frozen=True)
class CachedPromptEmbedding:
    """Validated per-sample cache record for MAGI-2 prompt-embedding conditioning."""

    sample_id: str
    prompt_embeds: torch.Tensor  # [1, L, D]
    prompt_embeds_mask: torch.Tensor  # [1, L] bool
    input_ids: torch.Tensor  # [1, T] int64
    attention_mask: torch.Tensor  # [1, T] bool or int64
    prompt_start: int
    metadata: dict[str, str]

    def to_training_dict(self) -> dict[str, torch.Tensor]:
        """Return the ``prompt_embeds`` and ``prompt_embeds_mask`` training fields."""
        return {
            "prompt_embeds": self.prompt_embeds,
            "prompt_embeds_mask": self.prompt_embeds_mask,
        }


@dataclass(frozen=True)
class BatchedCachedPromptEmbeddings:
    """Validated right-padded batch of cached prompt embeddings."""

    sample_ids: tuple[str, ...]
    prompt_embeds: torch.Tensor  # [B, max_L, D]
    prompt_embeds_mask: torch.Tensor  # [B, max_L] bool
    input_ids: tuple[torch.Tensor, ...]
    attention_mask: tuple[torch.Tensor, ...]
    prompt_starts: tuple[int, ...]

    def to_training_dict(self) -> dict[str, torch.Tensor]:
        """Return the ``prompt_embeds`` and ``prompt_embeds_mask`` training fields."""
        return {
            "prompt_embeds": self.prompt_embeds,
            "prompt_embeds_mask": self.prompt_embeds_mask,
        }


@runtime_checkable
class Magi2PromptEncoderProtocol(Protocol):
    """Minimal encoder interface consumed by ``produce_prompt_embedding_cache``."""

    def encode_with_inputs(
        self,
        prompt: str,
        groups: list[dict[str, Any]] | None = None,
    ) -> EncodedPrompt:
        """Encode ``prompt`` (and optional reference ``groups``) returning embeddings and token bindings."""
        ...


def _resolve_reference_sdpa_backend(encoder: Any) -> Any:
    sdpa_ctx = getattr(encoder, "_reference_sdpa_backend", None)
    if sdpa_ctx is not None:
        return sdpa_ctx
    for cls in type(encoder).__mro__:
        encoder_module = inspect.getmodule(cls)
        if encoder_module is not None:
            sdpa_ctx = getattr(encoder_module, "_reference_sdpa_backend", None)
            if sdpa_ctx is not None:
                return sdpa_ctx
    return None


class Magi2TextEncoderAdapter:
    """Adapter exposing vLLM-Omni's ``Magi2TextEncoder`` via ``Magi2PromptEncoderProtocol``.

    Calls ``build_inputs()`` once so reference videos are decoded only once while capturing
    ``input_ids``, ``attention_mask``, ``prompt_start``, and the BF16 ``[L, 5120]`` suffix
    features from ``encode_prepared()``.
    """

    def __init__(self, encoder: Any) -> None:
        self._encoder = encoder

    @torch.inference_mode()
    def encode_with_inputs(
        self,
        prompt: str,
        groups: list[dict[str, Any]] | None = None,
    ) -> EncodedPrompt:
        """Run ``encoder`` once and return embeddings plus exact token/mask bindings."""
        ref_digest = compute_reference_digest(groups) if groups else None
        inputs, prompt_start = self._encoder.build_inputs(prompt, groups or [])
        input_ids = inputs["input_ids"].detach().to(device="cpu", dtype=torch.int64).clone()
        attention_mask = inputs["attention_mask"].detach().to(device="cpu").clone()
        device = self._encoder.device
        device_inputs = {
            key: value if key.startswith("pixel_values") else value.to(device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        sdpa_ctx = _resolve_reference_sdpa_backend(self._encoder)
        ctx = nullcontext() if sdpa_ctx is None else sdpa_ctx(device)
        with ctx:
            embeds, positions = self._encoder._embed(device_inputs)
        if positions is None:
            positions = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        features = {
            "inputs_embeds": embeds.contiguous(),
            "position_ids": positions.contiguous(),
            "attention_mask": device_inputs["attention_mask"].contiguous(),
            "prompt_start": prompt_start,
        }
        prompt_embeds = self._encoder.encode_prepared(features)
        prompt_embeds_mask = torch.ones((prompt_embeds.shape[0],), dtype=torch.bool)
        return EncodedPrompt(
            prompt_embeds=prompt_embeds,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=prompt_start,
            prompt_embeds_mask=prompt_embeds_mask,
            prompt_sha256=sha256_text(prompt),
            reference_digest=ref_digest,
        )


def _squeeze_single_sample(tensor: torch.Tensor, *, expected_ndim: int, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise PromptCacheError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim == expected_ndim + 1:
        if tensor.shape[0] != 1:
            raise PromptCacheError(
                f"{name} with batch dimension must have batch size 1, got shape {tuple(tensor.shape)}"
            )
        return tensor[0]
    if tensor.ndim != expected_ndim:
        raise PromptCacheError(
            f"{name} must have {expected_ndim} (or {expected_ndim + 1} with batch=1) dims, got {tuple(tensor.shape)}"
        )
    return tensor


def _normalize_input_ids_1d(value: torch.Tensor | Sequence[int], *, name: str = "input_ids") -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise PromptCacheMismatchError(f"{name} must have integer dtype, got {value.dtype}")
        t = _squeeze_single_sample(value.detach().to(device="cpu"), expected_ndim=1, name=name)
        return t.to(dtype=torch.int64).contiguous()
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            raise PromptCacheMismatchError(f"{name} sequence must contain only ints")
        return torch.tensor(list(value), dtype=torch.int64)
    raise PromptCacheMismatchError(f"{name} must be a Tensor or int sequence, got {type(value).__name__}")


def _normalize_attention_mask_1d(
    value: torch.Tensor | Sequence[int] | Sequence[bool],
    *,
    name: str = "attention_mask",
    preserve_dtype: bool = False,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            raise PromptCacheMismatchError(f"{name} must be bool or integer tensor, got {value.dtype}")
        t = _squeeze_single_sample(value.detach().to(device="cpu"), expected_ndim=1, name=name)
        if t.dtype == torch.bool:
            return t.contiguous()
        t_int = t.to(dtype=torch.int64).contiguous()
        if t_int.numel() > 0 and not bool(((t_int == 0) | (t_int == 1)).all().item()):
            raise PromptCacheMismatchError(f"{name} integer values must be strictly 0 or 1")
        return t_int if preserve_dtype else t_int.to(dtype=torch.bool)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if any(not isinstance(item, bool | int) for item in value):
            raise PromptCacheMismatchError(f"{name} sequence must contain only bool or 0/1 ints")
        if any(not isinstance(item, bool) and item not in (0, 1) for item in value):
            raise PromptCacheMismatchError(f"{name} integer values must be strictly 0 or 1")
        if preserve_dtype and value and all(isinstance(item, bool) for item in value):
            return torch.tensor(list(value), dtype=torch.bool)
        if preserve_dtype:
            return torch.tensor([int(item) for item in value], dtype=torch.int64)
        return torch.tensor([bool(item) for item in value], dtype=torch.bool)
    raise PromptCacheMismatchError(f"{name} must be a Tensor or bool/int sequence, got {type(value).__name__}")


def _validate_prompt_embeds(
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor,
    spec: PromptEncoderSpec,
    max_prompt_tokens: int | None,
    error_cls: type[PromptCacheError],
) -> int:
    if prompt_embeds.ndim != 2:
        raise error_cls(f"prompt_embeds must be 2D [L, D], got shape {tuple(prompt_embeds.shape)}")
    seq_len, hidden_size = prompt_embeds.shape
    if hidden_size != spec.hidden_size:
        raise error_cls(f"prompt_embeds hidden_size {hidden_size} != expected {spec.hidden_size}")
    if prompt_embeds.dtype != spec.torch_dtype:
        raise error_cls(f"prompt_embeds dtype {prompt_embeds.dtype} != expected {spec.torch_dtype}")
    if seq_len <= 0:
        raise error_cls("prompt_embeds sequence length must be positive")
    if max_prompt_tokens is not None and seq_len > max_prompt_tokens:
        raise error_cls(f"prompt_embeds length {seq_len} exceeds max_prompt_tokens={max_prompt_tokens}")
    if not bool(torch.isfinite(prompt_embeds).all().item()):
        raise error_cls("prompt_embeds contains non-finite (NaN/Inf) values")

    if prompt_embeds_mask.ndim != 1 or prompt_embeds_mask.shape[0] != seq_len:
        raise error_cls(f"prompt_embeds_mask shape {tuple(prompt_embeds_mask.shape)} != expected ({seq_len},)")
    if prompt_embeds_mask.dtype != torch.bool:
        raise error_cls(f"prompt_embeds_mask dtype {prompt_embeds_mask.dtype} != expected torch.bool")
    return seq_len


def _validate_input_tensors(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_start: int,
    seq_len: int,
    error_cls: type[PromptCacheError],
) -> None:
    if input_ids.ndim != 1 or input_ids.dtype != torch.int64:
        raise error_cls(f"input_ids must be 1D torch.int64, got shape={tuple(input_ids.shape)} dtype={input_ids.dtype}")
    input_len = input_ids.shape[0]
    if input_len <= 0:
        raise error_cls("input_ids must be non-empty")

    if attention_mask.ndim != 1 or attention_mask.shape[0] != input_len:
        raise error_cls(f"attention_mask shape {tuple(attention_mask.shape)} != input_ids shape ({input_len},)")
    if attention_mask.dtype not in (torch.bool, torch.int64):
        raise error_cls(f"attention_mask must be torch.bool or torch.int64, got {attention_mask.dtype}")
    if attention_mask.dtype == torch.int64 and not bool(((attention_mask == 0) | (attention_mask == 1)).all().item()):
        raise error_cls("attention_mask int64 values must be strictly 0 or 1")

    if isinstance(prompt_start, bool) or not isinstance(prompt_start, int):
        raise error_cls(f"prompt_start must be an int, got {prompt_start!r}")
    if prompt_start < 0 or prompt_start >= input_len:
        raise error_cls(f"prompt_start={prompt_start} out of range for input_len={input_len}")
    if seq_len > input_len - prompt_start:
        raise error_cls(
            f"prompt_embeds length {seq_len} exceeds input tail length {input_len - prompt_start} "
            f"(input_len={input_len}, prompt_start={prompt_start})"
        )


def _validate_entry_tensors(
    *,
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_start: int,
    spec: PromptEncoderSpec,
    max_prompt_tokens: int | None = MAGI2_MAX_PROMPT_TOKENS,
    error_cls: type[PromptCacheError] = PromptCacheCorruptionError,
) -> None:
    seq_len = _validate_prompt_embeds(prompt_embeds, prompt_embeds_mask, spec, max_prompt_tokens, error_cls)
    _validate_input_tensors(input_ids, attention_mask, prompt_start, seq_len, error_cls)


def _validate_relative_entry_path(rel_path: str) -> str:
    if (
        not isinstance(rel_path, str)
        or not rel_path
        or rel_path == "."
        or "\x00" in rel_path
        or "\\" in rel_path
        or rel_path.endswith("/")
    ):
        raise PromptCacheCorruptionError(f"Invalid entry path in manifest: {rel_path!r}")
    win = PureWindowsPath(rel_path)
    if win.is_absolute() or win.drive:
        raise PromptCacheCorruptionError(f"Entry path escapes cache directory: {rel_path!r}")
    pure = PurePosixPath(rel_path)
    if not pure.parts:
        raise PromptCacheCorruptionError(f"Invalid entry path in manifest: {rel_path!r}")
    if pure.is_absolute() or ".." in pure.parts:
        raise PromptCacheCorruptionError(f"Entry path escapes cache directory: {rel_path!r}")
    return rel_path


def _resolve_entry_path(cache_dir: Path, rel_path: str, *, resolved_root: Path | None = None) -> Path:
    _validate_relative_entry_path(rel_path)
    root = cache_dir.resolve() if resolved_root is None else resolved_root
    resolved_entry = (root / rel_path).resolve()
    try:
        resolved_entry.relative_to(root)
    except ValueError as exc:
        raise PromptCacheCorruptionError(f"Entry path escapes cache directory: {rel_path!r}") from exc
    return resolved_entry


def _verify_shard_metadata(
    sample_id: str,
    metadata: Mapping[str, str],
    record: Mapping[str, Any],
    spec: PromptEncoderSpec,
    spec_digest: str,
) -> None:
    expected_meta = {
        "schema_version": str(CACHE_SCHEMA_VERSION),
        "sample_id": sample_id,
        "spec_digest": spec_digest,
        "model_id": spec.model_id,
        "encoder_revision": spec.encoder_revision,
        "tokenizer_revision": spec.tokenizer_revision,
        "config_digest": spec.config_digest,
        "feature_layer": str(spec.feature_layer),
        "hidden_size": str(spec.hidden_size),
        "dtype": spec.dtype,
        "prompt_template_digest": spec.prompt_template_digest or "",
        "prompt_start": str(record["prompt_start"]),
        "prompt_sha256": str(record.get("prompt_sha256", "")),
        "reference_digest": str(record.get("reference_digest", "")),
    }
    mismatches = [
        f"{key}: shard={metadata.get(key)!r} vs expected={value!r}"
        for key, value in expected_meta.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise PromptCacheMismatchError(f"Shard metadata mismatch for sample {sample_id!r}: " + "; ".join(mismatches))


def _read_referenced_entry_files(manifest_path: Path) -> set[str]:
    if not manifest_path.is_file():
        return set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    entries = data.get("entries") if isinstance(data, Mapping) else None
    if not isinstance(entries, Mapping):
        return set()
    return {
        record["file"]
        for record in entries.values()
        if isinstance(record, Mapping) and isinstance(record.get("file"), str)
    }


def _unlink_paths_best_effort(paths: Iterable[Path]) -> None:
    for path in paths:
        try:
            if path.is_file():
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
    except PromptCacheError:
        return None
    if (resolved_root / rel_path).is_symlink():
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
    children = list(cache_dir.iterdir())
    if not children:
        return False
    if len(children) == 1:
        only_child = children[0]
        if (
            only_child.name == ENTRIES_DIRNAME
            and not only_child.is_symlink()
            and only_child.is_dir()
            and not any(only_child.iterdir())
        ):
            return False
    return True


class PromptEmbeddingCacheWriter:
    """Atomic writer for MAGI-2 offline prompt-embedding caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        spec: PromptEncoderSpec,
        *,
        overwrite: bool = False,
        max_prompt_tokens: int | None = MAGI2_MAX_PROMPT_TOKENS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._binding_dict = spec.to_dict()
        self.spec = PromptEncoderSpec.from_dict(self._binding_dict)
        self.max_prompt_tokens = max_prompt_tokens
        self._spec_digest = _sha256_bytes(_canonical_json(self._binding_dict).encode("utf-8"))
        self._build_id = uuid.uuid4().hex
        self._write_seq = 0
        self._staged_files: list[Path] = []
        self._superseded_intra_build: set[str] = set()
        self._entries: dict[str, dict[str, Any]] = {}
        self._finalized = False
        self._aborted = False

        if not overwrite and self.cache_dir.exists() and _cache_dir_has_existing_content(self.cache_dir):
            raise PromptCacheError(
                f"Cache directory {self.cache_dir} already exists and is non-empty; pass overwrite=True to replace"
            )
        (self.cache_dir / ENTRIES_DIRNAME).mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> PromptEmbeddingCacheWriter:
        return self

    def _cleanup_staged_files(self) -> None:
        self._aborted = True
        self._entries.clear()
        self._superseded_intra_build.clear()
        _unlink_paths_best_effort(self._staged_files)
        self._staged_files.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not self._finalized:
            try:
                self.finalize()
            except BaseException:
                if not self._finalized:
                    self._cleanup_staged_files()
                raise
        elif exc_type is not None and not self._finalized:
            self._cleanup_staged_files()

    def write_entry(
        self,
        sample_id: str,
        encoded: EncodedPrompt,
        *,
        prompt: str | None = None,
        reference_digest: str | None = None,
        allow_overwrite_entry: bool = False,
    ) -> dict[str, Any]:
        """Validate and atomically write a single sample shard."""
        if self._aborted:
            raise PromptCacheError("Cannot write entries after cache build has been aborted")
        if self._finalized:
            raise PromptCacheError("Cannot write entries after cache has been finalized")
        _validate_non_empty_str(sample_id, "sample_id")
        if sample_id in self._entries and not allow_overwrite_entry:
            raise PromptCacheError(f"Duplicate sample_id in cache build: {sample_id!r}")

        prompt_embeds = _squeeze_single_sample(
            encoded.prompt_embeds.detach().to(device="cpu"), expected_ndim=2, name="prompt_embeds"
        ).contiguous()
        input_ids = _normalize_input_ids_1d(encoded.input_ids, name="input_ids")
        attention_mask = _normalize_attention_mask_1d(
            encoded.attention_mask, name="attention_mask", preserve_dtype=True
        )
        if encoded.prompt_embeds_mask is None:
            prompt_embeds_mask = torch.ones((prompt_embeds.shape[0],), dtype=torch.bool)
        else:
            prompt_embeds_mask = _squeeze_single_sample(
                encoded.prompt_embeds_mask.detach().to(device="cpu"),
                expected_ndim=1,
                name="prompt_embeds_mask",
            ).contiguous()

        _validate_entry_tensors(
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=encoded.prompt_start,
            spec=self.spec,
            max_prompt_tokens=self.max_prompt_tokens,
            error_cls=PromptCacheError,
        )

        prompt_sha256 = encoded.prompt_sha256
        if prompt is not None:
            computed = sha256_text(prompt)
            if prompt_sha256 is not None and prompt_sha256 != computed:
                raise PromptCacheMismatchError(
                    f"prompt_sha256 mismatch for {sample_id!r}: encoded={prompt_sha256} vs prompt={computed}"
                )
            prompt_sha256 = computed

        if (
            reference_digest is not None
            and encoded.reference_digest is not None
            and reference_digest != encoded.reference_digest
        ):
            raise PromptCacheMismatchError(
                f"reference_digest mismatch for {sample_id!r}: "
                f"encoded={encoded.reference_digest} vs expected={reference_digest}"
            )
        ref_digest = reference_digest if reference_digest is not None else encoded.reference_digest

        metadata: dict[str, str] = {
            "schema_version": str(CACHE_SCHEMA_VERSION),
            "sample_id": sample_id,
            "spec_digest": self._spec_digest,
            "model_id": self.spec.model_id,
            "encoder_revision": self.spec.encoder_revision,
            "tokenizer_revision": self.spec.tokenizer_revision,
            "config_digest": self.spec.config_digest,
            "feature_layer": str(self.spec.feature_layer),
            "hidden_size": str(self.spec.hidden_size),
            "dtype": self.spec.dtype,
            "prompt_template_digest": self.spec.prompt_template_digest or "",
            "prompt_start": str(encoded.prompt_start),
            "prompt_sha256": prompt_sha256 or "",
            "reference_digest": ref_digest or "",
        }
        tensors = {
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_embeds_mask,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        self._write_seq += 1
        rel_path = _entry_filename(sample_id, self._build_id, self._write_seq)
        entry_path = _resolve_entry_path(self.cache_dir, rel_path)
        try:
            _atomic_save_safetensors(entry_path, tensors, metadata)
        finally:
            if entry_path.exists():
                self._staged_files.append(entry_path)
        file_sha256 = sha256_file(entry_path)

        record = {
            "file": rel_path,
            "sha256": file_sha256,
            "seq_len": int(prompt_embeds.shape[0]),
            "input_len": int(input_ids.shape[0]),
            "hidden_size": int(prompt_embeds.shape[1]),
            "dtype": self.spec.dtype,
            "attention_mask_dtype": str(attention_mask.dtype).removeprefix("torch."),
            "prompt_start": int(encoded.prompt_start),
            "prompt_sha256": prompt_sha256 or "",
            "reference_digest": ref_digest or "",
        }
        previous = self._entries.get(sample_id)
        if previous is not None:
            self._superseded_intra_build.add(previous["file"])
        self._entries[sample_id] = record
        return dict(record)

    def finalize(self) -> Path:
        """Atomically write ``manifest.json``, seal this build, and remove superseded shards.

        When ``overwrite=True``, superseded shards from the previous build are unlinked
        after the new manifest is published. Readers opened prior to publication must
        reopen afterward, or callers serving live readers should publish to versioned
        cache directories.
        """
        manifest_path = self.cache_dir / MANIFEST_FILENAME
        if self._aborted:
            raise PromptCacheError("Cannot finalize cache build after it has been aborted")
        if self._finalized:
            return manifest_path
        old_files = _read_referenced_entry_files(manifest_path)
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "spec_digest": self._spec_digest,
            "binding": copy.deepcopy(self._binding_dict),
            "entries": self._entries,
        }
        _atomic_write_json(manifest_path, manifest)
        self._finalized = True
        self._staged_files.clear()

        new_files = {record["file"] for record in self._entries.values()}
        superseded = (old_files | self._superseded_intra_build) - new_files
        resolved_root = self.cache_dir.resolve()
        entries_root = (resolved_root / ENTRIES_DIRNAME).resolve()
        manifest_resolved = manifest_path.resolve()
        new_resolved = set()
        for rel_path in new_files:
            try:
                new_resolved.add(_resolve_entry_path(self.cache_dir, rel_path, resolved_root=resolved_root))
            except PromptCacheError:
                continue
        paths_to_remove: list[Path] = []
        for rel_path in superseded:
            candidate = _is_reclaimable_shard(
                self.cache_dir,
                rel_path,
                resolved_root=resolved_root,
                entries_root=entries_root,
                manifest_resolved=manifest_resolved,
                new_resolved=new_resolved,
            )
            if candidate is not None:
                paths_to_remove.append(candidate)
        _unlink_paths_best_effort(paths_to_remove)
        return manifest_path


class PromptEmbeddingCacheReader:
    """Strictly validated reader for MAGI-2 offline prompt-embedding caches."""

    def __init__(
        self,
        cache_dir: str | Path,
        manifest: dict[str, Any],
        spec: PromptEncoderSpec,
        *,
        max_prompt_tokens: int | None = MAGI2_MAX_PROMPT_TOKENS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._resolved_root = self.cache_dir.resolve()
        self.manifest = manifest
        self.spec = spec
        self._spec_digest = spec.digest()
        self._entries: dict[str, dict[str, Any]] = manifest["entries"]
        self.max_prompt_tokens = max_prompt_tokens

    @classmethod
    def open(
        cls,
        cache_dir: str | Path,
        expected_spec: PromptEncoderSpec,
        *,
        max_prompt_tokens: int | None = MAGI2_MAX_PROMPT_TOKENS,
    ) -> PromptEmbeddingCacheReader:
        """Open a cache directory and strictly validate its manifest against ``expected_spec``."""
        root = Path(cache_dir)
        manifest_path = root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise PromptCacheCorruptionError(f"Cache manifest not found: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PromptCacheCorruptionError(f"Failed to parse cache manifest {manifest_path}: {exc}") from exc

        if not isinstance(manifest, dict):
            raise PromptCacheCorruptionError(f"Cache manifest must be a JSON object: {manifest_path}")
        schema_version = manifest.get("schema_version")
        if schema_version != CACHE_SCHEMA_VERSION:
            raise PromptCacheMismatchError(
                f"Unsupported cache schema_version={schema_version!r}; expected {CACHE_SCHEMA_VERSION}"
            )
        if "binding" not in manifest or "spec_digest" not in manifest or "entries" not in manifest:
            raise PromptCacheCorruptionError("Cache manifest missing required top-level keys")

        actual_spec = PromptEncoderSpec.from_dict(manifest["binding"])
        recomputed_digest = actual_spec.digest()
        if manifest["spec_digest"] != recomputed_digest:
            raise PromptCacheCorruptionError(
                f"Manifest spec_digest {manifest['spec_digest']!r} does not match binding digest {recomputed_digest!r}"
            )
        actual_spec.validate_matches(expected_spec)

        entries = manifest["entries"]
        if not isinstance(entries, dict):
            raise PromptCacheCorruptionError("Manifest 'entries' must be a JSON object")
        required_entry_keys = ("file", "sha256", "seq_len", "input_len", "hidden_size", "dtype", "prompt_start")
        for sample_id, record in entries.items():
            if not isinstance(sample_id, str) or not isinstance(record, Mapping):
                raise PromptCacheCorruptionError(f"Malformed manifest entry for {sample_id!r}")
            missing = [key for key in required_entry_keys if key not in record]
            if missing:
                raise PromptCacheCorruptionError(f"Manifest entry {sample_id!r} missing keys: {missing}")
            _validate_relative_entry_path(record["file"])

        return cls(root, manifest, expected_spec, max_prompt_tokens=max_prompt_tokens)

    @property
    def sample_ids(self) -> tuple[str, ...]:
        """Return all sample IDs registered in the cache manifest."""
        return tuple(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and sample_id in self._entries

    def _verify_shard_metadata(self, sample_id: str, metadata: Mapping[str, str], record: Mapping[str, Any]) -> None:
        _verify_shard_metadata(sample_id, metadata, record, self.spec, self._spec_digest)

    def _load_validated_shard(
        self,
        sample_id: str,
        record: Mapping[str, Any],
        *,
        verify_checksum: bool,
    ) -> tuple[dict[str, str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        entry_path = _resolve_entry_path(self.cache_dir, record["file"], resolved_root=self._resolved_root)
        if not entry_path.is_file():
            raise PromptCacheCorruptionError(f"Cache shard missing for sample {sample_id!r}: {entry_path}")

        if verify_checksum:
            actual_sha256 = sha256_file(entry_path)
            if actual_sha256 != record["sha256"]:
                raise PromptCacheCorruptionError(
                    f"Checksum mismatch for sample {sample_id!r}: file={actual_sha256} vs manifest={record['sha256']}"
                )

        if record["dtype"] != self.spec.dtype:
            raise PromptCacheMismatchError(
                f"Manifest entry dtype mismatch for {sample_id!r}: {record['dtype']} != {self.spec.dtype}"
            )
        if record["hidden_size"] != self.spec.hidden_size:
            raise PromptCacheMismatchError(
                f"Manifest entry hidden_size mismatch for {sample_id!r}: "
                f"{record['hidden_size']} != {self.spec.hidden_size}"
            )

        try:
            with safe_open(str(entry_path), framework="pt", device="cpu") as handle:
                metadata = dict(handle.metadata() or {})
                keys = frozenset(handle.keys())
                if keys != EXPECTED_TENSOR_KEYS:
                    raise PromptCacheCorruptionError(
                        f"Unexpected tensor keys in shard for {sample_id!r}: "
                        f"got={sorted(keys)} vs expected={sorted(EXPECTED_TENSOR_KEYS)}"
                    )
                self._verify_shard_metadata(sample_id, metadata, record)
                prompt_embeds = handle.get_tensor("prompt_embeds")
                prompt_embeds_mask = handle.get_tensor("prompt_embeds_mask")
                input_ids = handle.get_tensor("input_ids")
                attention_mask = handle.get_tensor("attention_mask")
        except PromptCacheError:
            raise
        except Exception as exc:
            raise PromptCacheCorruptionError(
                f"Failed to read safetensors shard for sample {sample_id!r}: {exc}"
            ) from exc

        _validate_entry_tensors(
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=int(record["prompt_start"]),
            spec=self.spec,
            max_prompt_tokens=self.max_prompt_tokens,
            error_cls=PromptCacheCorruptionError,
        )
        if prompt_embeds.shape[0] != record["seq_len"]:
            raise PromptCacheCorruptionError(
                f"seq_len mismatch for {sample_id!r}: shard={prompt_embeds.shape[0]} vs manifest={record['seq_len']}"
            )
        if input_ids.shape[0] != record["input_len"]:
            raise PromptCacheCorruptionError(
                f"input_len mismatch for {sample_id!r}: shard={input_ids.shape[0]} vs manifest={record['input_len']}"
            )
        return metadata, prompt_embeds, prompt_embeds_mask, input_ids, attention_mask

    @staticmethod
    def _verify_caller_bindings(
        sample_id: str,
        metadata: Mapping[str, str],
        prompt_start: int,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        expected_input_ids: torch.Tensor | Sequence[int] | None,
        expected_attention_mask: torch.Tensor | Sequence[int] | Sequence[bool] | None,
        expected_prompt: str | None,
        expected_prompt_sha256: str | None,
        expected_prompt_start: int | None,
        expected_reference_digest: str | None,
    ) -> None:
        if expected_prompt is not None:
            prompt_hash = sha256_text(expected_prompt)
            if metadata["prompt_sha256"] != prompt_hash:
                raise PromptCacheMismatchError(
                    f"prompt_sha256 mismatch for {sample_id!r}: "
                    f"cache={metadata['prompt_sha256']!r} vs expected={prompt_hash!r}"
                )
        if expected_prompt_sha256 is not None and metadata["prompt_sha256"] != expected_prompt_sha256:
            raise PromptCacheMismatchError(
                f"prompt_sha256 mismatch for {sample_id!r}: "
                f"cache={metadata['prompt_sha256']!r} vs expected={expected_prompt_sha256!r}"
            )
        if expected_reference_digest is not None and metadata["reference_digest"] != expected_reference_digest:
            raise PromptCacheMismatchError(
                f"reference_digest mismatch for {sample_id!r}: "
                f"cache={metadata['reference_digest']!r} vs expected={expected_reference_digest!r}"
            )
        if expected_prompt_start is not None and prompt_start != expected_prompt_start:
            raise PromptCacheMismatchError(
                f"prompt_start mismatch for {sample_id!r}: cache={prompt_start} vs expected={expected_prompt_start}"
            )
        if expected_input_ids is not None:
            exp_ids = _normalize_input_ids_1d(expected_input_ids, name="expected_input_ids")
            if exp_ids.shape != input_ids.shape or not torch.equal(exp_ids, input_ids):
                raise PromptCacheMismatchError(
                    f"input_ids mismatch for {sample_id!r}: "
                    f"cache shape={tuple(input_ids.shape)} vs expected shape={tuple(exp_ids.shape)}"
                )
        if expected_attention_mask is not None:
            exp_mask = _normalize_attention_mask_1d(
                expected_attention_mask, name="expected_attention_mask", preserve_dtype=False
            )
            cached_mask_bool = attention_mask.to(dtype=torch.bool)
            if exp_mask.shape != cached_mask_bool.shape or not torch.equal(exp_mask, cached_mask_bool):
                raise PromptCacheMismatchError(
                    f"attention_mask mismatch for {sample_id!r}: "
                    f"cache shape={tuple(cached_mask_bool.shape)} vs expected shape={tuple(exp_mask.shape)}"
                )

    @staticmethod
    def _pad_prompt_tensors(
        sample_id: str,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        pad_to_length: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pad_to_length is None:
            return prompt_embeds, prompt_embeds_mask
        seq_len = prompt_embeds.shape[0]
        if isinstance(pad_to_length, bool) or not isinstance(pad_to_length, int) or pad_to_length < seq_len:
            raise PromptCacheMismatchError(
                f"pad_to_length ({pad_to_length!r}) must be an integer >= sequence length ({seq_len}) "
                f"for sample {sample_id!r}"
            )
        if pad_to_length == seq_len:
            return prompt_embeds, prompt_embeds_mask
        pad_rows = pad_to_length - seq_len
        embed_pad = torch.zeros((pad_rows, prompt_embeds.shape[1]), dtype=prompt_embeds.dtype)
        mask_pad = torch.zeros((pad_rows,), dtype=torch.bool)
        return (
            torch.cat([prompt_embeds, embed_pad], dim=0),
            torch.cat([prompt_embeds_mask, mask_pad], dim=0),
        )

    def read(
        self,
        sample_id: str,
        *,
        expected_input_ids: torch.Tensor | Sequence[int] | None = None,
        expected_attention_mask: torch.Tensor | Sequence[int] | Sequence[bool] | None = None,
        expected_prompt: str | None = None,
        expected_prompt_sha256: str | None = None,
        expected_prompt_start: int | None = None,
        expected_reference_digest: str | None = None,
        verify_checksum: bool = True,
        pad_to_length: int | None = None,
        device: str | torch.device | None = None,
    ) -> CachedPromptEmbedding:
        """Read and strictly validate a cached prompt embedding entry.

        Returns detached tensors: ``prompt_embeds`` as ``[1, L, D]`` and
        ``prompt_embeds_mask`` as ``[1, L]`` bool.
        """
        if sample_id not in self._entries:
            raise PromptCacheMissingError(f"Sample ID not found in prompt cache: {sample_id!r}")
        record = self._entries[sample_id]
        metadata, prompt_embeds, prompt_embeds_mask, input_ids, attention_mask = self._load_validated_shard(
            sample_id, record, verify_checksum=verify_checksum
        )
        prompt_start = int(record["prompt_start"])
        self._verify_caller_bindings(
            sample_id,
            metadata,
            prompt_start,
            input_ids,
            attention_mask,
            expected_input_ids=expected_input_ids,
            expected_attention_mask=expected_attention_mask,
            expected_prompt=expected_prompt,
            expected_prompt_sha256=expected_prompt_sha256,
            expected_prompt_start=expected_prompt_start,
            expected_reference_digest=expected_reference_digest,
        )
        prompt_embeds, prompt_embeds_mask = self._pad_prompt_tensors(
            sample_id, prompt_embeds, prompt_embeds_mask, pad_to_length
        )

        out_embeds = prompt_embeds.unsqueeze(0).contiguous()
        out_embeds_mask = prompt_embeds_mask.unsqueeze(0).contiguous()
        out_input_ids = input_ids.unsqueeze(0).contiguous()
        out_attention_mask = attention_mask.unsqueeze(0).contiguous()

        if device is not None:
            out_embeds = out_embeds.to(device=device)
            out_embeds_mask = out_embeds_mask.to(device=device)
            out_input_ids = out_input_ids.to(device=device)
            out_attention_mask = out_attention_mask.to(device=device)

        return CachedPromptEmbedding(
            sample_id=sample_id,
            prompt_embeds=out_embeds,
            prompt_embeds_mask=out_embeds_mask,
            input_ids=out_input_ids,
            attention_mask=out_attention_mask,
            prompt_start=prompt_start,
            metadata=metadata,
        )

    def read_batch(
        self,
        sample_ids: Sequence[str],
        *,
        expected_input_ids: Sequence[torch.Tensor | Sequence[int]] | None = None,
        expected_attention_mask: Sequence[torch.Tensor | Sequence[int] | Sequence[bool]] | None = None,
        expected_prompts: Sequence[str] | None = None,
        expected_prompt_sha256s: Sequence[str] | None = None,
        expected_prompt_starts: Sequence[int] | None = None,
        expected_reference_digests: Sequence[str] | None = None,
        verify_checksum: bool = True,
        pad_to_length: int | None = None,
        device: str | torch.device | None = None,
    ) -> BatchedCachedPromptEmbeddings:
        """Read, validate, and right-pad a batch of cached prompt embeddings."""
        if not sample_ids:
            raise PromptCacheError("sample_ids must be non-empty")
        batch_size = len(sample_ids)
        for name, seq in (
            ("expected_input_ids", expected_input_ids),
            ("expected_attention_mask", expected_attention_mask),
            ("expected_prompts", expected_prompts),
            ("expected_prompt_sha256s", expected_prompt_sha256s),
            ("expected_prompt_starts", expected_prompt_starts),
            ("expected_reference_digests", expected_reference_digests),
        ):
            if seq is not None and len(seq) != batch_size:
                raise PromptCacheMismatchError(f"{name} length {len(seq)} != sample_ids length {batch_size}")

        items: list[CachedPromptEmbedding] = []
        for idx, sample_id in enumerate(sample_ids):
            items.append(
                self.read(
                    sample_id,
                    expected_input_ids=None if expected_input_ids is None else expected_input_ids[idx],
                    expected_attention_mask=None if expected_attention_mask is None else expected_attention_mask[idx],
                    expected_prompt=None if expected_prompts is None else expected_prompts[idx],
                    expected_prompt_sha256=None if expected_prompt_sha256s is None else expected_prompt_sha256s[idx],
                    expected_prompt_start=None if expected_prompt_starts is None else expected_prompt_starts[idx],
                    expected_reference_digest=(
                        None if expected_reference_digests is None else expected_reference_digests[idx]
                    ),
                    verify_checksum=verify_checksum,
                    device="cpu",
                )
            )

        max_len = max(item.prompt_embeds.shape[1] for item in items)
        target_len = max_len if pad_to_length is None else pad_to_length
        if isinstance(target_len, bool) or not isinstance(target_len, int) or target_len < max_len:
            raise PromptCacheMismatchError(
                f"pad_to_length ({pad_to_length!r}) must be an integer >= max batch length ({max_len})"
            )

        batched_embeds = torch.zeros((batch_size, target_len, self.spec.hidden_size), dtype=self.spec.torch_dtype)
        batched_mask = torch.zeros((batch_size, target_len), dtype=torch.bool)
        for idx, item in enumerate(items):
            seq_len = item.prompt_embeds.shape[1]
            batched_embeds[idx, :seq_len] = item.prompt_embeds[0]
            batched_mask[idx, :seq_len] = item.prompt_embeds_mask[0]

        if device is not None:
            batched_embeds = batched_embeds.to(device=device)
            batched_mask = batched_mask.to(device=device)
            batched_input_ids = tuple(item.input_ids.to(device=device) for item in items)
            batched_attention_mask = tuple(item.attention_mask.to(device=device) for item in items)
        else:
            batched_input_ids = tuple(item.input_ids for item in items)
            batched_attention_mask = tuple(item.attention_mask for item in items)

        return BatchedCachedPromptEmbeddings(
            sample_ids=tuple(sample_ids),
            prompt_embeds=batched_embeds,
            prompt_embeds_mask=batched_mask,
            input_ids=batched_input_ids,
            attention_mask=batched_attention_mask,
            prompt_starts=tuple(item.prompt_start for item in items),
        )

    def validate_all(self, *, verify_checksum: bool = True) -> int:
        """Read and verify every entry in the manifest, returning the entry count."""
        for sample_id in self._entries:
            self.read(sample_id, verify_checksum=verify_checksum)
        return len(self._entries)


def _verify_written_shard(
    cache_dir: Path,
    spec: PromptEncoderSpec,
    spec_digest: str,
    sample: PromptCacheSample,
    encoded: EncodedPrompt,
    record: Mapping[str, Any],
    max_prompt_tokens: int | None,
) -> None:
    entry_path = _resolve_entry_path(cache_dir, record["file"])
    actual_sha256 = sha256_file(entry_path)
    if actual_sha256 != record["sha256"]:
        raise PromptCacheCorruptionError(
            f"Round-trip checksum mismatch for sample {sample.sample_id!r}: "
            f"file={actual_sha256} vs record={record['sha256']}"
        )

    with safe_open(str(entry_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        keys = frozenset(handle.keys())
        if keys != EXPECTED_TENSOR_KEYS:
            raise PromptCacheCorruptionError(
                f"Unexpected tensor keys in shard for {sample.sample_id!r}: "
                f"got={sorted(keys)} vs expected={sorted(EXPECTED_TENSOR_KEYS)}"
            )
        _verify_shard_metadata(sample.sample_id, metadata, record, spec, spec_digest)
        loaded_embeds = handle.get_tensor("prompt_embeds")
        loaded_mask = handle.get_tensor("prompt_embeds_mask")
        loaded_ids = handle.get_tensor("input_ids")
        loaded_attn = handle.get_tensor("attention_mask")

    _validate_entry_tensors(
        prompt_embeds=loaded_embeds,
        prompt_embeds_mask=loaded_mask,
        input_ids=loaded_ids,
        attention_mask=loaded_attn,
        prompt_start=encoded.prompt_start,
        spec=spec,
        max_prompt_tokens=max_prompt_tokens,
        error_cls=PromptCacheCorruptionError,
    )

    exp_embeds = _squeeze_single_sample(
        encoded.prompt_embeds.detach().to(device="cpu"), expected_ndim=2, name="prompt_embeds"
    ).contiguous()
    exp_mask = (
        torch.ones((exp_embeds.shape[0],), dtype=torch.bool)
        if encoded.prompt_embeds_mask is None
        else _squeeze_single_sample(
            encoded.prompt_embeds_mask.detach().to(device="cpu"),
            expected_ndim=1,
            name="prompt_embeds_mask",
        ).contiguous()
    )
    exp_ids = _normalize_input_ids_1d(encoded.input_ids, name="input_ids")
    exp_attn = _normalize_attention_mask_1d(encoded.attention_mask, name="attention_mask", preserve_dtype=True)

    torch.testing.assert_close(loaded_embeds, exp_embeds, rtol=0, atol=0)
    torch.testing.assert_close(loaded_mask, exp_mask, rtol=0, atol=0)
    torch.testing.assert_close(loaded_ids, exp_ids, rtol=0, atol=0)
    torch.testing.assert_close(loaded_attn, exp_attn, rtol=0, atol=0)

    expected_prompt_sha = sha256_text(sample.prompt)
    expected_ref = sample.reference_digest if sample.reference_digest is not None else (encoded.reference_digest or "")
    if metadata["prompt_start"] != str(encoded.prompt_start):
        raise PromptCacheCorruptionError(
            f"Round-trip prompt_start mismatch for sample {sample.sample_id!r}: "
            f"shard={metadata['prompt_start']!r} vs expected={str(encoded.prompt_start)!r}"
        )
    if metadata["prompt_sha256"] != expected_prompt_sha:
        raise PromptCacheCorruptionError(
            f"Round-trip prompt_sha256 mismatch for sample {sample.sample_id!r}: "
            f"shard={metadata['prompt_sha256']!r} vs expected={expected_prompt_sha!r}"
        )
    if metadata["reference_digest"] != expected_ref:
        raise PromptCacheCorruptionError(
            f"Round-trip reference_digest mismatch for sample {sample.sample_id!r}: "
            f"shard={metadata['reference_digest']!r} vs expected={expected_ref!r}"
        )


def produce_prompt_embedding_cache(
    cache_dir: str | Path,
    spec: PromptEncoderSpec,
    samples: Iterable[PromptCacheSample],
    encoder: Magi2PromptEncoderProtocol,
    *,
    overwrite: bool = False,
    max_prompt_tokens: int | None = MAGI2_MAX_PROMPT_TOKENS,
    verify_roundtrip: bool = False,
) -> Path:
    """Encode ``samples`` with ``encoder`` and write a validated offline prompt cache.

    Args:
        cache_dir: Destination directory for ``manifest.json`` and ``entries/*.safetensors``.
        spec: Encoder/tokenizer revision and contract specification.
        samples: Iterable of ``PromptCacheSample`` items.
        encoder: Encoder implementing ``encode_with_inputs(prompt, groups=...)``.
        overwrite: Allow writing into an existing non-empty ``cache_dir``.
        max_prompt_tokens: Optional upper bound on cached prompt feature length.
        verify_roundtrip: If ``True``, verify each shard immediately after writing with
            exact ``rtol=0, atol=0`` equality without retaining prior outputs, then reopen
            the finalized manifest and confirm entry count.

    Returns:
        Path to the written ``manifest.json``.
    """
    written_count = 0
    with PromptEmbeddingCacheWriter(
        cache_dir,
        spec,
        overwrite=overwrite,
        max_prompt_tokens=max_prompt_tokens,
    ) as writer:
        for sample in samples:
            encoded = encoder.encode_with_inputs(sample.prompt, sample.groups)
            record = writer.write_entry(
                sample.sample_id,
                encoded,
                prompt=sample.prompt,
                reference_digest=sample.reference_digest,
            )
            written_count += 1
            if verify_roundtrip:
                _verify_written_shard(
                    writer.cache_dir,
                    writer.spec,
                    writer._spec_digest,
                    sample,
                    encoded,
                    record,
                    max_prompt_tokens,
                )
            del encoded
        manifest_path = writer.finalize()

    if verify_roundtrip:
        reader = PromptEmbeddingCacheReader.open(cache_dir, writer.spec, max_prompt_tokens=max_prompt_tokens)
        if len(reader) != written_count:
            raise PromptCacheCorruptionError(
                f"Round-trip entry count mismatch: manifest has {len(reader)} entries, wrote {written_count}"
            )

    return manifest_path
