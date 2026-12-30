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
"""Offline MAGI-2 prompt-cache dataset backed by ``magi2_prompt_cache``."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from verl_omni.utils.dataset.magi2_prompt_cache import (
    MAGI2_MAX_PROMPT_TOKENS,
    MANIFEST_FILENAME,
    PromptCacheCorruptionError,
    PromptEmbeddingCacheReader,
    PromptEncoderSpec,
    build_spec_from_model_dir,
)

__all__ = ["Magi2PromptCacheDataset", "magi2_prompt_cache_collate_fn"]

_SIDECAR_CANDIDATES = ("samples_meta.jsonl", "metadata.jsonl")


def _cfg_get(config: DictConfig | Mapping[str, Any] | None, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    return config.get(key, default)


def _resolve_cache_dirs(data_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> list[Path]:
    raw_paths = [data_files] if isinstance(data_files, str | os.PathLike) else list(data_files)
    if not raw_paths:
        raise ValueError("Magi2PromptCacheDataset requires at least one cache directory or manifest.json path.")
    cache_dirs: list[Path] = []
    for raw in raw_paths:
        path = Path(os.path.expanduser(str(raw)))
        if path.is_file() and path.name == MANIFEST_FILENAME:
            cache_dirs.append(path.parent)
        elif path.is_dir():
            cache_dirs.append(path)
        else:
            raise ValueError(
                f"Magi2PromptCacheDataset expects a magi2_prompt_cache directory or {MANIFEST_FILENAME!r}, got {path}."
            )
    return cache_dirs


def _read_manifest_spec(cache_dir: Path) -> PromptEncoderSpec:
    manifest_path = cache_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise PromptCacheCorruptionError(f"Cache manifest not found: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromptCacheCorruptionError(f"Failed to parse cache manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping) or "binding" not in manifest:
        raise PromptCacheCorruptionError(f"Cache manifest missing 'binding' section: {manifest_path}")
    return PromptEncoderSpec.from_dict(manifest["binding"])


def _load_sidecar_metadata(cache_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for filename in _SIDECAR_CANDIDATES:
        candidate = cache_dir / filename
        if not candidate.is_file():
            continue
        with candidate.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                sample_id = str(row.get("sample_id") or row.get("uid") or "")
                if sample_id:
                    meta[sample_id] = row
        break
    return meta


def _open_expected_spec(
    cache_dirs: list[Path],
    config: DictConfig | Mapping[str, Any] | None,
) -> PromptEncoderSpec:
    expected_spec = _cfg_get(config, "prompt_cache_expected_spec", None)
    if isinstance(expected_spec, PromptEncoderSpec):
        return expected_spec
    if isinstance(expected_spec, Mapping):
        return PromptEncoderSpec.from_dict(expected_spec)

    encoder_model_dir = _cfg_get(config, "prompt_cache_model_dir", None)
    if encoder_model_dir:
        first_spec = _read_manifest_spec(cache_dirs[0])
        return build_spec_from_model_dir(
            encoder_model_dir,
            model_id=first_spec.model_id,
            feature_layer=first_spec.feature_layer,
            hidden_size=first_spec.hidden_size,
            dtype=first_spec.dtype,
            prompt_template_digest=first_spec.prompt_template_digest,
            sdpa_backend=first_spec.sdpa_backend,
            extra=first_spec.extra,
        )
    return _read_manifest_spec(cache_dirs[0])


class Magi2PromptCacheDataset(Dataset):
    """Dataset wrapping :class:`PromptEmbeddingCacheReader` for offline MAGI-2 distillation.

    Compatible with ``verl_omni.utils.dataset.rl_dataset.create_rl_dataset`` via
    ``data.custom_cls.{path,name,collate_fn}`` when ``load_tokenizer=false``.
    """

    def __init__(
        self,
        data_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        tokenizer: Any = None,
        processor: Any = None,
        config: DictConfig | Mapping[str, Any] | None = None,
        max_samples: int = -1,
    ) -> None:
        del tokenizer, processor
        self.config = config
        self.verify_checksum = bool(_cfg_get(config, "verify_cache_checksum", True))
        max_prompt_tokens = _cfg_get(config, "max_prompt_tokens", MAGI2_MAX_PROMPT_TOKENS)
        cache_dirs = _resolve_cache_dirs(data_files)
        self.spec = _open_expected_spec(cache_dirs, config)

        self.readers: list[PromptEmbeddingCacheReader] = []
        self._sidecars: list[dict[str, dict[str, Any]]] = []
        self._index: list[tuple[int, str]] = []
        for cache_dir in cache_dirs:
            reader = PromptEmbeddingCacheReader.open(cache_dir, self.spec, max_prompt_tokens=max_prompt_tokens)
            sidecar = _load_sidecar_metadata(cache_dir)
            reader_idx = len(self.readers)
            self.readers.append(reader)
            self._sidecars.append(sidecar)
            for sample_id in reader.sample_ids:
                if sidecar.get(sample_id, {}).get("is_negative_only", False):
                    continue
                self._index.append((reader_idx, sample_id))

        if not self._index:
            raise ValueError(f"No training entries found in MAGI-2 prompt cache(s): {cache_dirs!r}.")
        if max_samples is not None and int(max_samples) > 0:
            self._index = self._index[: int(max_samples)]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        reader_idx, sample_id = self._index[index]
        reader = self.readers[reader_idx]
        sidecar = self._sidecars[reader_idx].get(sample_id, {})

        cached = reader.read(sample_id, verify_checksum=self.verify_checksum)
        item: dict[str, Any] = {
            "prompt_embeds": cached.prompt_embeds.squeeze(0),
            "prompt_embeds_mask": cached.prompt_embeds_mask.squeeze(0),
            "uid": sample_id,
            "raw_prompt": str(sidecar.get("prompt", "") or ""),
        }

        neg_id = sidecar.get("negative_sample_id")
        if neg_id:
            neg_cached = reader.read(str(neg_id), verify_checksum=self.verify_checksum)
            item["negative_prompt_embeds"] = neg_cached.prompt_embeds.squeeze(0)
            item["negative_prompt_embeds_mask"] = neg_cached.prompt_embeds_mask.squeeze(0)

        for key, out_key, dtype in (
            ("width", "clip_width", torch.int64),
            ("height", "clip_height", torch.int64),
            ("seconds", "clip_seconds", torch.float32),
        ):
            val = sidecar.get(key)
            if val is not None:
                item[out_key] = torch.tensor(float(val) if dtype == torch.float32 else int(val), dtype=dtype)
        return item


def _pad_sequence_batch(
    tensors: list[torch.Tensor],
    masks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = len(tensors)
    hidden = tensors[0].shape[1]
    dtype = tensors[0].dtype
    for tensor in tensors:
        if tensor.shape[1] != hidden:
            raise ValueError(f"Mismatched prompt embedding widths in batch: {tensor.shape[1]} vs {hidden}.")
    max_len = max(tensor.shape[0] for tensor in tensors)
    padded = torch.zeros((batch_size, max_len, hidden), dtype=dtype)
    padded_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    for i, (tensor, mask) in enumerate(zip(tensors, masks, strict=True)):
        length = tensor.shape[0]
        padded[i, :length] = tensor.to(dtype=dtype)
        padded_mask[i, :length] = mask.bool()
    return padded, padded_mask


def magi2_prompt_cache_collate_fn(features: list[dict[str, Any]]) -> dict[str, Any]:
    """Right-pad variable-length cached MAGI-2 prompt embeddings into a single batch dict."""
    if not features:
        raise ValueError("magi2_prompt_cache_collate_fn received an empty batch.")

    prompt_embeds, prompt_mask = _pad_sequence_batch(
        [f["prompt_embeds"] for f in features],
        [f["prompt_embeds_mask"] for f in features],
    )
    batch: dict[str, Any] = {
        "prompt_embeds": prompt_embeds,
        "prompt_embeds_mask": prompt_mask,
        "uid": np.array([f["uid"] for f in features], dtype=object),
        "raw_prompt": np.array([f.get("raw_prompt", "") for f in features], dtype=object),
    }

    has_neg = ["negative_prompt_embeds" in f for f in features]
    if any(has_neg):
        if not all(has_neg):
            raise ValueError("Either all or none of the samples in a batch must provide negative_prompt_embeds.")
        neg_embeds, neg_mask = _pad_sequence_batch(
            [f["negative_prompt_embeds"] for f in features],
            [f["negative_prompt_embeds_mask"] for f in features],
        )
        batch["negative_prompt_embeds"] = neg_embeds
        batch["negative_prompt_embeds_mask"] = neg_mask

    for scalar_key in ("clip_width", "clip_height", "clip_seconds"):
        present = [scalar_key in f for f in features]
        if any(present):
            if not all(present):
                raise ValueError(f"Either all or none of the samples in a batch must provide {scalar_key!r}.")
            batch[scalar_key] = torch.stack([f[scalar_key] for f in features], dim=0)

    return batch
