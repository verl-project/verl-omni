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
"""CPU-only CLI to export a MAGI-2 FSDP2 LoRA checkpoint for vLLM-Omni inference."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from verl_omni.pipelines.magi2_dmd2.lora_export import MAGI2_VLLM_LORA_PREFIX, export_magi2_fsdp_lora_for_vllm


def verify_exported_vllm_lora(export_dir: Path) -> dict[str, Any]:
    """Verify exported adapter_config.json and adapter_model.safetensors match vLLM-Omni's prefix."""
    config_path = export_dir / "adapter_config.json"
    weights_path = export_dir / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {export_dir}.")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    with safe_open(weights_path, framework="pt", device="cpu") as archive:
        keys = sorted(archive.keys())
    if not keys:
        raise ValueError(f"Exported LoRA weights are empty: {weights_path}")
    bad = [key for key in keys if not key.startswith(MAGI2_VLLM_LORA_PREFIX)]
    if bad:
        raise ValueError(f"Exported keys missing vLLM-Omni prefix {MAGI2_VLLM_LORA_PREFIX!r}: {bad[:5]}")
    return {
        "verified": True,
        "num_tensors": len(keys),
        "rank": cfg.get("r"),
        "lora_alpha": cfg.get("lora_alpha"),
        "target_modules": cfg.get("target_modules"),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MAGI-2 FSDP2 LoRA checkpoint for vLLM-Omni.")
    parser.add_argument("--input-dir", type=Path, required=True, help="FSDP2 actor checkpoint directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for vLLM-Omni LoRA.")
    parser.add_argument(
        "--adapter-name",
        type=str,
        default="ema",
        help="Adapter to export ('ema' recommended for inference; 'default' for live student).",
    )
    parser.add_argument("--base-model-name-or-path", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=("bfloat16", "float16", "float32", "keep"))
    parser.add_argument("--verify", action="store_true", help="Run post-export vLLM-Omni key-prefix verification.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "keep": None,
    }
    summary = export_magi2_fsdp_lora_for_vllm(
        args.input_dir,
        args.output_dir,
        adapter_name=args.adapter_name,
        base_model_name_or_path=args.base_model_name_or_path,
        dtype=dtype_map[args.dtype],
    )
    if args.verify:
        summary["verification"] = verify_exported_vllm_lora(Path(summary["output_dir"]))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
