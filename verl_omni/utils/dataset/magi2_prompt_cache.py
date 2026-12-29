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

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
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
MAGI2_NUM_DECODER_LAYERS = 64
MAGI2_FEATURE_DIM = 5120
MAGI2_MAX_PROMPT_TOKENS = 16384
MAGI2_DEFAULT_DTYPE = "bfloat16"

# Verbatim conditioning text constants from vllm_omni/diffusion/models/magi2/text_encoder.py
MAGI2_PROMPT_RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
MAGI2_USER_PROMPT_LABEL = "User Prompt:"
MAGI2_USER_PROMPT_MARKER = "User Prompt:\n"
MAGI2_AUDIO_PLACEHOLDER = "[音频素材]"

DEFAULT_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "special_tokens_map.json",
    "chat_template.json",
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
    "ENTRIES_DIRNAME",
    "EncodedPrompt",
    "MAGI2_AUDIO_PLACEHOLDER",
    "MAGI2_DEFAULT_DTYPE",
    "MAGI2_FEATURE_DIM",
    "MAGI2_FEATURE_LAYER",
    "MAGI2_MAX_PROMPT_TOKENS",
    "MAGI2_NUM_DECODER_LAYERS",
    "MAGI2_PROMPT_RULES",
    "MAGI2_PROMPT_TEMPLATE_DIGEST",
    "MAGI2_USER_PROMPT_LABEL",
    "MAGI2_USER_PROMPT_MARKER",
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
    rules: str = MAGI2_PROMPT_RULES,
    user_prompt_label: str = MAGI2_USER_PROMPT_LABEL,
    user_prompt_marker: str = MAGI2_USER_PROMPT_MARKER,
    audio_placeholder: str = MAGI2_AUDIO_PLACEHOLDER,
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
    """Extract ``<rev>`` when ``path`` lives inside a HF ``snapshots/<rev>`` directory."""
    parts = path.parts
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] == "snapshots" and idx + 1 < len(parts):
            candidate = parts[idx + 1]
            if candidate and candidate not in (".", ".."):
                return candidate
    return None


def _read_git_head_revision(model_dir: Path) -> str | None:
    """Resolve a git commit SHA from ``model_dir/.git/HEAD`` without shelling out."""
    git_entry = model_dir / ".git"
    if git_entry.is_file():
        text = git_entry.read_text(encoding="utf-8").strip()
        if not text.startswith("gitdir:"):
            return None
        raw_gitdir = text.split(":", 1)[1].strip()
        git_dir = Path(raw_gitdir)
        if not git_dir.is_absolute():
            git_dir = (model_dir / git_dir).resolve()
    elif git_entry.is_dir():
        git_dir = git_entry
    else:
        return None

    head_path = git_dir / "HEAD"
    if not head_path.is_file():
        return None
    head = head_path.read_text(encoding="utf-8").strip()
    if head.startswith("ref:"):
        ref_name = head.split(":", 1)[1].strip()
        ref_path = git_dir / ref_name
        if ref_path.is_file():
            sha = ref_path.read_text(encoding="utf-8").strip()
            return sha if _HEX_SHA_RE.match(sha) else None
        packed_refs = git_dir / "packed-refs"
        if packed_refs.is_file():
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith(("#", "^")):
                    continue
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref_name and _HEX_SHA_RE.match(parts[0]):
                    return parts[0]
        return None
    return head if _HEX_SHA_RE.match(head) else None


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
    elif allow_hub_lookup:
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(str(model_source))
            if getattr(info, "sha", None):
                return str(info.sha)
        except Exception as exc:
            raise PromptCacheError(
                f"Failed to resolve revision for {model_source!r} from Hugging Face Hub: {exc}"
            ) from exc

    if fallback_revision is not None:
        return _validate_non_empty_str(fallback_revision, "fallback_revision")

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


def compute_reference_digest(groups: Sequence[Mapping[str, Any]] | None) -> str:
    """Compute a deterministic SHA-256 digest for reference-media group descriptors."""
    if not groups:
        return _sha256_bytes(b"[]")
    normalized: list[dict[str, Any]] = []
    for group in groups:
        entry: dict[str, Any] = {}
        for key in sorted(group.keys()):
            value = group[key]
            if isinstance(value, Path):
                entry[key] = str(value)
            else:
                entry[key] = value
        normalized.append(entry)
    return _sha256_bytes(_canonical_json(normalized).encode("utf-8"))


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


def _entry_filename(sample_id: str) -> str:
    return f"{ENTRIES_DIRNAME}/{sha256_text(sample_id)}.safetensors"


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
        # Ensure extra is canonically JSON-serializable and copied.
        normalized_extra = json.loads(_canonical_json(dict(self.extra)))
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
            "extra": dict(self.extra),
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
        inputs, prompt_start = self._encoder.build_inputs(prompt, groups or [])
        input_ids = inputs["input_ids"].detach().to(device="cpu", dtype=torch.int64).clone()
        attention_mask = inputs["attention_mask"].detach().to(device="cpu").clone()
        device = self._encoder.device
        device_inputs = {
            key: value if key.startswith("pixel_values") else value.to(device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        sdpa_ctx = getattr(self._encoder, "_reference_sdpa_backend", None)
        if sdpa_ctx is None:
            from contextlib import nullcontext

            ctx = nullcontext()
        else:
            ctx = sdpa_ctx(device)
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
        ref_digest = compute_reference_digest(groups) if groups else None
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


def _resolve_entry_path(cache_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path or Path(rel_path).is_absolute():
        raise PromptCacheCorruptionError(f"Invalid entry path in manifest: {rel_path!r}")
    resolved_root = cache_dir.resolve()
    resolved_entry = (resolved_root / rel_path).resolve()
    try:
        resolved_entry.relative_to(resolved_root)
    except ValueError as exc:
        raise PromptCacheCorruptionError(f"Entry path escapes cache directory: {rel_path!r}") from exc
    return resolved_entry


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
        self.spec = spec
        self.max_prompt_tokens = max_prompt_tokens
        self._spec_digest = spec.digest()
        self._entries: dict[str, dict[str, Any]] = {}
        self._finalized = False

        if self.cache_dir.exists():
            if any(self.cache_dir.iterdir()) and not overwrite:
                raise PromptCacheError(
                    f"Cache directory {self.cache_dir} already exists and is non-empty; pass overwrite=True to replace"
                )
        (self.cache_dir / ENTRIES_DIRNAME).mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> PromptEmbeddingCacheWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()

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

        rel_path = _entry_filename(sample_id)
        entry_path = _resolve_entry_path(self.cache_dir, rel_path)
        _atomic_save_safetensors(entry_path, tensors, metadata)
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
        self._entries[sample_id] = record
        return dict(record)

    def finalize(self) -> Path:
        """Atomically write ``manifest.json`` and seal this cache build."""
        if self._finalized:
            return self.cache_dir / MANIFEST_FILENAME
        manifest = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "spec_digest": self._spec_digest,
            "binding": self.spec.to_dict(),
            "entries": self._entries,
        }
        manifest_path = self.cache_dir / MANIFEST_FILENAME
        _atomic_write_json(manifest_path, manifest)
        self._finalized = True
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
            _resolve_entry_path(root, record["file"])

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
        expected_meta = {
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
            raise PromptCacheMismatchError(
                f"Shard metadata mismatch for sample {sample_id!r}: " + "; ".join(mismatches)
            )

    def _load_validated_shard(
        self,
        sample_id: str,
        record: Mapping[str, Any],
        *,
        verify_checksum: bool,
    ) -> tuple[dict[str, str], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        entry_path = _resolve_entry_path(self.cache_dir, record["file"])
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
                prompt_embeds = handle.get_tensor("prompt_embeds").detach().clone()
                prompt_embeds_mask = handle.get_tensor("prompt_embeds_mask").detach().clone()
                input_ids = handle.get_tensor("input_ids").detach().clone()
                attention_mask = handle.get_tensor("attention_mask").detach().clone()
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

        Returns cloned detached tensors: ``prompt_embeds`` as ``[1, L, D]`` and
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

        return BatchedCachedPromptEmbeddings(
            sample_ids=tuple(sample_ids),
            prompt_embeds=batched_embeds,
            prompt_embeds_mask=batched_mask,
            input_ids=tuple(item.input_ids for item in items),
            attention_mask=tuple(item.attention_mask for item in items),
            prompt_starts=tuple(item.prompt_start for item in items),
        )

    def validate_all(self, *, verify_checksum: bool = True) -> int:
        """Read and verify every entry in the manifest, returning the entry count."""
        for sample_id in self._entries:
            self.read(sample_id, verify_checksum=verify_checksum)
        return len(self._entries)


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
        verify_roundtrip: If ``True``, reopen the written cache and verify exact
            ``rtol=0, atol=0`` equality against the encoded tensors before returning.

    Returns:
        Path to the written ``manifest.json``.
    """
    expected_records: list[tuple[PromptCacheSample, EncodedPrompt]] = []
    with PromptEmbeddingCacheWriter(
        cache_dir,
        spec,
        overwrite=overwrite,
        max_prompt_tokens=max_prompt_tokens,
    ) as writer:
        for sample in samples:
            encoded = encoder.encode_with_inputs(sample.prompt, sample.groups)
            writer.write_entry(
                sample.sample_id,
                encoded,
                prompt=sample.prompt,
                reference_digest=sample.reference_digest,
            )
            if verify_roundtrip:
                expected_records.append((sample, encoded))
        manifest_path = writer.finalize()

    if verify_roundtrip:
        reader = PromptEmbeddingCacheReader.open(cache_dir, spec, max_prompt_tokens=max_prompt_tokens)
        for sample, encoded in expected_records:
            loaded = reader.read(
                sample.sample_id,
                expected_input_ids=encoded.input_ids,
                expected_attention_mask=encoded.attention_mask,
                expected_prompt=sample.prompt,
                expected_prompt_start=encoded.prompt_start,
                expected_reference_digest=sample.reference_digest,
            )
            exp_embeds = _squeeze_single_sample(
                encoded.prompt_embeds.detach().to(device="cpu"), expected_ndim=2, name="prompt_embeds"
            ).unsqueeze(0)
            torch.testing.assert_close(loaded.prompt_embeds, exp_embeds, rtol=0, atol=0)
            if encoded.prompt_embeds_mask is not None:
                exp_mask = _squeeze_single_sample(
                    encoded.prompt_embeds_mask.detach().to(device="cpu"),
                    expected_ndim=1,
                    name="prompt_embeds_mask",
                ).unsqueeze(0)
                if not torch.equal(loaded.prompt_embeds_mask, exp_mask):
                    raise PromptCacheCorruptionError(
                        f"Round-trip prompt_embeds_mask mismatch for sample {sample.sample_id!r}"
                    )

    return manifest_path
