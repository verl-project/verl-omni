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
"""Build an offline MAGI-2 (Qwen3.5-27B) prompt-embedding cache backed by ``magi2_prompt_cache``.

Wraps :func:`verl_omni.utils.dataset.magi2_prompt_cache.produce_prompt_embedding_cache`
and writes a ``samples_meta.jsonl`` sidecar so :class:`Magi2PromptCacheDataset`
preserves per-sample clip geometry (``width``, ``height``, ``seconds``) and optional
shared negative-prompt links (``negative_sample_id``) when teacher CFG is enabled.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from verl_omni.utils.dataset.magi2_prompt_cache import (
    MAGI2_MAX_PROMPT_TOKENS,
    EncodedPrompt,
    Magi2PromptEncoderProtocol,
    Magi2TextEncoderAdapter,
    PromptCacheSample,
    PromptEncoderSpec,
    build_spec_from_model_dir,
    produce_prompt_embedding_cache,
)

SHARED_NEGATIVE_SAMPLE_ID = "__shared_negative__"


class Magi2Qwen35TextEncoderAdapter:
    """Adapter exposing ``vllm_omni``'s ``Magi2Qwen35TextEncoder`` via ``Magi2PromptEncoderProtocol``."""

    def __init__(self, encoder: Any) -> None:
        self._encoder = encoder

    @torch.inference_mode()
    def encode_with_inputs(
        self,
        prompt: str,
        groups: list[dict[str, Any]] | None = None,
    ) -> EncodedPrompt:
        if groups:
            raise ValueError("Magi2Qwen35TextEncoderAdapter only supports text-only prompts (groups must be empty).")
        inputs = self._encoder._tokenize(prompt)
        input_ids = inputs["input_ids"][0].detach().to(device="cpu", dtype=torch.int64).clone()
        attention_mask = inputs["attention_mask"][0].detach().to(device="cpu", dtype=torch.int64).clone()
        device = next(self._encoder.text_model.parameters()).device
        device_inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        outputs = self._encoder.text_model(
            input_ids=device_inputs["input_ids"],
            attention_mask=device_inputs["attention_mask"],
            output_hidden_states=True,
            return_dict=True,
        )
        skip_layer = int(getattr(self._encoder, "skip_layer", 2))
        hidden = outputs.last_hidden_state if skip_layer == 0 else outputs.hidden_states[-(skip_layer + 1)]
        prompt_embeds = hidden[0].detach().cpu().contiguous()
        prompt_embeds_mask = torch.ones((prompt_embeds.shape[0],), dtype=torch.bool)
        return EncodedPrompt(
            prompt_embeds=prompt_embeds,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_start=0,
            prompt_embeds_mask=prompt_embeds_mask,
        )


def load_magi2_text_encoder(
    model_dir: Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> Magi2PromptEncoderProtocol:
    """Instantiate the MAGI-2 Qwen3.5-27B text encoder from ``vllm_omni``."""
    try:
        from vllm_omni.diffusion.models.magi2.text_encoder import Magi2TextEncoder

        raw = Magi2TextEncoder(str(model_dir), device=device, dtype=dtype)
        return Magi2TextEncoderAdapter(raw)
    except ImportError:
        from vllm_omni.diffusion.models.magi2.conditioning import Magi2Qwen35TextEncoder

        raw = Magi2Qwen35TextEncoder(str(model_dir), dtype=dtype).to(device)
        return Magi2Qwen35TextEncoderAdapter(raw)


def load_prompt_records(jsonl_path: Path, *, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Read prompt records from a JSONL file produced by ``prepare_combo1_prompts.py``."""
    records: list[dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            prompt = str(row.get("prompt") or "").strip()
            if not prompt:
                continue
            sample_id = str(row.get("sample_id") or f"sample_{idx:06d}")
            row["sample_id"] = sample_id
            row["prompt"] = prompt
            records.append(row)
            if max_samples is not None and len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"No valid prompt entries found in {jsonl_path}.")
    return records


def build_cache_from_records(
    records: Sequence[dict[str, Any]],
    *,
    output_dir: Path,
    encoder: Magi2PromptEncoderProtocol,
    spec: PromptEncoderSpec,
    negative_prompt: str | None = None,
    max_prompt_tokens: int = MAGI2_MAX_PROMPT_TOKENS,
    overwrite: bool = False,
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    """Encode prompt records into a checksummed cache directory with ``samples_meta.jsonl``."""
    samples: list[PromptCacheSample] = []
    sidecar_rows: list[dict[str, Any]] = []

    has_negative = negative_prompt is not None
    if has_negative:
        samples.append(PromptCacheSample(sample_id=SHARED_NEGATIVE_SAMPLE_ID, prompt=negative_prompt))
        sidecar_rows.append(
            {
                "sample_id": SHARED_NEGATIVE_SAMPLE_ID,
                "prompt": negative_prompt,
                "is_negative_only": True,
            }
        )

    for row in records:
        sample_id = str(row["sample_id"])
        prompt = str(row["prompt"])
        samples.append(PromptCacheSample(sample_id=sample_id, prompt=prompt))
        meta_row: dict[str, Any] = {
            "sample_id": sample_id,
            "prompt": prompt,
        }
        if has_negative:
            meta_row["negative_sample_id"] = SHARED_NEGATIVE_SAMPLE_ID
        for key in ("width", "height", "seconds", "resolution", "aspect_ratio", "source"):
            if key in row and row[key] is not None:
                meta_row[key] = row[key]
        sidecar_rows.append(meta_row)

    out_dir = output_dir.expanduser().resolve()
    manifest_path = produce_prompt_embedding_cache(
        cache_dir=out_dir,
        spec=spec,
        samples=samples,
        encoder=encoder,
        overwrite=overwrite,
        max_prompt_tokens=max_prompt_tokens,
        verify_roundtrip=verify_roundtrip,
    )

    sidecar_path = out_dir / "samples_meta.jsonl"
    with sidecar_path.open("w", encoding="utf-8") as handle:
        for row in sidecar_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "output_dir": str(out_dir),
        "num_train_samples": len(records),
        "total_cached_entries": len(samples),
        "has_shared_negative": has_negative,
        "manifest_path": str(manifest_path),
        "sidecar_path": str(sidecar_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline MAGI-2 (Qwen3.5-27B) prompt-embedding cache.")
    parser.add_argument("--prompts-jsonl", type=Path, required=True, help="Input prompt JSONL file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination prompt-cache directory.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to MAGI-2 Qwen3.5-27B text_encoder dir.")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device for text encoding.")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--max-prompt-tokens", type=int, default=MAGI2_MAX_PROMPT_TOKENS)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of prompts.")
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default=None,
        help="Optional shared negative prompt to cache once when training with teacher_guidance_scale > 1.0.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing non-empty output directory.")
    parser.add_argument("--no-verify-roundtrip", action="store_true", help="Skip post-write reader roundtrip check.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model_dir = args.model_dir.expanduser().resolve()
    records = load_prompt_records(args.prompts_jsonl.expanduser().resolve(), max_samples=args.max_samples)
    encoder = load_magi2_text_encoder(model_dir, device=args.device, dtype=dtype_map[args.dtype])
    spec = build_spec_from_model_dir(model_dir, dtype=args.dtype)
    summary = build_cache_from_records(
        records,
        output_dir=args.output_dir,
        encoder=encoder,
        spec=spec,
        negative_prompt=args.negative_prompt,
        max_prompt_tokens=args.max_prompt_tokens,
        overwrite=args.overwrite,
        verify_roundtrip=not args.no_verify_roundtrip,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
