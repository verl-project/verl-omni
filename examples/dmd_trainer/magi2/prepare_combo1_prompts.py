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
"""Build deduplicated Combo 1 train/val prompt JSONLs for MAGI-2 DMD2 distillation.

Combo 1 merges open T2AV / audio-video prompt corpora into a prompt-only distillation
pool with deterministic SHA-256 text deduplication and zero train/eval overlap:

- Train pool (default 40k total):
  * ``zjwfufu/SMD-H3-T2VA-100K`` (28k)
  * ``JavisVerse/TAVGBench_clean`` or local ``OmniNFT VGGSound 20K`` (12k)
  * optional ``wxli318/Omni-R2V`` (0 by default; pass ``--omni-r2v-count 6000``)
- Fixed-seed validation pool (default 96 total, evenly covering 540p 4s/6s & 720p 8s/10s):
  * ``NJU-LINK/T2AV-Compass`` (48)
  * ``JavisVerse/JavisBench`` (48, e.g. ``JavisBench-mini``)
  * optional ``dorni/Verse-Bench`` (0 by default; pass ``--verse-bench-count 32``)

Every source can be loaded from Hugging Face Hub or from local ``.jsonl`` / ``.json`` /
``.parquet`` files via ``--source-override name=/path/to/file`` for air-gapped clusters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verl_omni.pipelines.magi2_dmd2.sequence import MAGI2_SIZES_BY_RESOLUTION

_PROMPT_KEYS: tuple[str, ...] = (
    "prompt",
    "caption",
    "text",
    "video_caption",
    "av_caption",
    "description",
    "rewritten_prompt",
    "query",
)
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_TRAIN_BUCKETS: tuple[tuple[str, str, float, float], ...] = (
    ("540p", "16:9", 4.0, 0.50),
    ("540p", "16:9", 6.0, 0.30),
    ("540p", "9:16", 4.0, 0.10),
    ("540p", "1:1", 4.0, 0.10),
)
DEFAULT_VAL_BUCKETS: tuple[tuple[str, str, float], ...] = (
    ("540p", "16:9", 4.0),
    ("540p", "16:9", 6.0),
    ("720p", "16:9", 8.0),
    ("720p", "16:9", 10.0),
)


@dataclass(frozen=True)
class SourceSpec:
    """Dataset source descriptor for Hugging Face Hub or local files."""

    name: str
    hf_repo: str
    split: str
    target_count: int
    config_name: str | None = None
    prompt_field: str | None = None


def normalize_prompt_text(text: str) -> str:
    """Collapse whitespace and trim a prompt string without altering semantics."""
    return _WHITESPACE_RE.sub(" ", text.strip())


def prompt_sha256(text: str) -> str:
    """Return a canonical SHA-256 hex digest for case- and whitespace-normalized text."""
    return hashlib.sha256(normalize_prompt_text(text).lower().encode("utf-8")).hexdigest()


def extract_prompt_text(row: dict[str, Any], preferred_field: str | None = None) -> str | None:
    """Extract a non-empty prompt string from common T2AV dataset schemas."""
    candidate_keys = (preferred_field,) + _PROMPT_KEYS if preferred_field else _PROMPT_KEYS
    for key in candidate_keys:
        if not key or key not in row:
            continue
        value = row[key]
        if isinstance(value, str):
            cleaned = normalize_prompt_text(value)
            if cleaned:
                return cleaned
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            # Chat-style prompt list [{"role": "user", "content": "..."}]
            for msg in value:
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    cleaned = normalize_prompt_text(msg["content"])
                    if cleaned:
                        return cleaned
    return None


def _iter_local_rows(path: Path) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)
        return
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            yield from payload
            return
        raise ValueError(f"Expected JSON list in {path}, got {type(payload).__name__}.")
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        yield from table.to_pylist()
        return
    raise ValueError(f"Unsupported local prompt file format {path.suffix!r} for {path}.")


def load_source_prompts(
    spec: SourceSpec,
    *,
    local_override: Path | None = None,
    min_chars: int = 8,
    max_chars: int = 2000,
) -> list[str]:
    """Load and clean prompt strings from a local file or Hugging Face dataset."""
    if spec.target_count <= 0:
        return []
    if local_override is not None:
        rows: Iterable[dict[str, Any]] = _iter_local_rows(local_override)
    else:
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": spec.split}
        if spec.config_name:
            kwargs["name"] = spec.config_name
        rows = load_dataset(spec.hf_repo, **kwargs)

    prompts: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = extract_prompt_text(row, preferred_field=spec.prompt_field)
        if text is None:
            continue
        if len(text) < min_chars or len(text) > max_chars:
            continue
        prompts.append(text)
    return prompts


def _sample_unique_from_source(
    prompts: Sequence[str],
    *,
    target_count: int,
    seen_hashes: set[str],
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Deterministically shuffle and take up to ``target_count`` unseen prompts."""
    if target_count <= 0 or not prompts:
        return []
    indices = list(range(len(prompts)))
    rng.shuffle(indices)
    selected: list[tuple[str, str]] = []
    for idx in indices:
        text = prompts[idx]
        digest = prompt_sha256(text)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        selected.append((text, digest))
        if len(selected) >= target_count:
            break
    return selected


def _assign_train_bucket(
    rng: random.Random,
    buckets: Sequence[tuple[str, str, float, float]],
) -> tuple[str, str, int, int, float]:
    weights = [weight for _, _, _, weight in buckets]
    resolution, aspect_ratio, seconds, _ = rng.choices(buckets, weights=weights, k=1)[0]
    width, height = MAGI2_SIZES_BY_RESOLUTION[resolution][aspect_ratio]
    return resolution, aspect_ratio, width, height, seconds


def build_combo1_splits(
    *,
    train_sources: Sequence[SourceSpec],
    val_sources: Sequence[SourceSpec],
    local_overrides: dict[str, Path] | None = None,
    seed: int = 42,
    train_buckets: Sequence[tuple[str, str, float, float]] = DEFAULT_TRAIN_BUCKETS,
    val_buckets: Sequence[tuple[str, str, float]] = DEFAULT_VAL_BUCKETS,
    min_chars: int = 8,
    max_chars: int = 2000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deduplicated Combo 1 validation and training records with zero train/val leakage.

    Validation prompts are reserved FIRST so their SHA-256 hashes are strictly excluded
    from the training pool.
    """
    overrides = local_overrides or {}
    rng = random.Random(seed)
    seen_hashes: set[str] = set()

    val_records: list[dict[str, Any]] = []
    val_counts: Counter[str] = Counter()
    for spec in val_sources:
        if spec.target_count <= 0:
            continue
        raw = load_source_prompts(
            spec,
            local_override=overrides.get(spec.name),
            min_chars=min_chars,
            max_chars=max_chars,
        )
        chosen = _sample_unique_from_source(raw, target_count=spec.target_count, seen_hashes=seen_hashes, rng=rng)
        for text, digest in chosen:
            idx = len(val_records)
            resolution, aspect_ratio, seconds = val_buckets[idx % len(val_buckets)]
            width, height = MAGI2_SIZES_BY_RESOLUTION[resolution][aspect_ratio]
            val_records.append(
                {
                    "sample_id": f"val_{idx:05d}",
                    "prompt": text,
                    "prompt_sha256": digest,
                    "source": spec.name,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "width": width,
                    "height": height,
                    "seconds": seconds,
                }
            )
            val_counts[spec.name] += 1

    train_records: list[dict[str, Any]] = []
    train_counts: Counter[str] = Counter()
    for spec in train_sources:
        if spec.target_count <= 0:
            continue
        raw = load_source_prompts(
            spec,
            local_override=overrides.get(spec.name),
            min_chars=min_chars,
            max_chars=max_chars,
        )
        chosen = _sample_unique_from_source(raw, target_count=spec.target_count, seen_hashes=seen_hashes, rng=rng)
        for text, digest in chosen:
            resolution, aspect_ratio, width, height, seconds = _assign_train_bucket(rng, train_buckets)
            idx = len(train_records)
            train_records.append(
                {
                    "sample_id": f"train_{idx:06d}",
                    "prompt": text,
                    "prompt_sha256": digest,
                    "source": spec.name,
                    "resolution": resolution,
                    "aspect_ratio": aspect_ratio,
                    "width": width,
                    "height": height,
                    "seconds": seconds,
                }
            )
            train_counts[spec.name] += 1

    rng.shuffle(train_records)
    for idx, row in enumerate(train_records):
        row["sample_id"] = f"train_{idx:06d}"

    summary = {
        "seed": seed,
        "train_total": len(train_records),
        "val_total": len(val_records),
        "train_by_source": dict(train_counts),
        "val_by_source": dict(val_counts),
        "train_buckets": dict(Counter(f"{r['resolution']}_{r['aspect_ratio']}_{r['seconds']}s" for r in train_records)),
        "val_buckets": dict(Counter(f"{r['resolution']}_{r['aspect_ratio']}_{r['seconds']}s" for r in val_records)),
    }
    return train_records, val_records, summary


def _parse_overrides(entries: Sequence[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"--source-override expects NAME=PATH, got {entry!r}.")
        name, raw_path = entry.split("=", maxsplit=1)
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Override file for source {name!r} not found: {path}")
        result[name.strip()] = path
    return result


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Combo 1 prompt JSONLs for MAGI-2 DMD2 distillation.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for train/val JSONL outputs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling and bucket-assignment seed.")
    parser.add_argument("--smd-count", type=int, default=28_000, help="Target prompts from SMD-H3-T2VA-100K.")
    parser.add_argument(
        "--tavg-count", type=int, default=12_000, help="Target prompts from TAVGBench_clean / VGGSound."
    )
    parser.add_argument("--omni-r2v-count", type=int, default=0, help="Optional prompts from wxli318/Omni-R2V.")
    parser.add_argument("--compass-count", type=int, default=48, help="Validation prompts from T2AV-Compass.")
    parser.add_argument("--javisbench-count", type=int, default=48, help="Validation prompts from JavisBench.")
    parser.add_argument(
        "--verse-bench-count", type=int, default=0, help="Optional validation prompts from Verse-Bench."
    )
    parser.add_argument(
        "--source-override",
        action="append",
        default=[],
        help="Map source name to a local .jsonl/.json/.parquet file (NAME=PATH). Repeatable.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    train_sources = (
        SourceSpec("smd_h3_t2va", "zjwfufu/SMD-H3-T2VA-100K", "train", args.smd_count),
        SourceSpec("tavgbench_clean", "JavisVerse/TAVGBench_clean", "train", args.tavg_count),
        SourceSpec("omni_r2v", "wxli318/Omni-R2V", "train", args.omni_r2v_count),
    )
    val_sources = (
        SourceSpec("t2av_compass", "NJU-LINK/T2AV-Compass", "test", args.compass_count),
        SourceSpec("javisbench", "JavisVerse/JavisBench", "test", args.javisbench_count),
        SourceSpec("verse_bench", "dorni/Verse-Bench", "test", args.verse_bench_count),
    )
    overrides = _parse_overrides(args.source_override)
    train_rows, val_rows, summary = build_combo1_splits(
        train_sources=train_sources,
        val_sources=val_sources,
        local_overrides=overrides,
        seed=args.seed,
    )
    out_dir = args.output_dir.expanduser().resolve()
    _write_jsonl(out_dir / "train_prompts.jsonl", train_rows)
    _write_jsonl(out_dir / "val_prompts.jsonl", val_rows)
    (out_dir / "combo1_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
