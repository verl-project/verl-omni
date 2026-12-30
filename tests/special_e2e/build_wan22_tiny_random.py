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
"""Build a tiny random Wan checkpoint for offline smoke tests."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

try:
    from tests.special_e2e.checkpoint_publish import is_json_object_file, publish_checkpoint_atomically
except ImportError:
    from checkpoint_publish import is_json_object_file, publish_checkpoint_atomically

DEFAULT_OUTPUT_DIR = os.path.expanduser("~/.cache/models/tiny-random/Wan2.2-TI2V-5B-Diffusers")
_METADATA_FILE = "tiny_checkpoint_metadata.json"
_FORMAT_VERSION = 1
_REQUIRED_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "vae/config.json",
)
_WEIGHT_COMPONENTS = ("text_encoder", "transformer", "vae")


def _build_tokenizer() -> T5TokenizerFast:
    return T5TokenizerFast(
        vocab=[
            ("<pad>", 0.0),
            ("</s>", 0.0),
            ("<unk>", 0.0),
            ("▁a", -1.0),
            ("▁video", -1.0),
            ("▁test", -1.0),
            ("▁red", -1.0),
            ("▁blue", -1.0),
            ("▁circle", -1.0),
            ("▁square", -1.0),
        ],
        extra_ids=0,
        model_max_length=256,
    )


def _write_model_index(output_dir: str) -> None:
    model_index = {
        "_class_name": "WanPipeline",
        "_diffusers_version": "0.35.0.dev0",
        "boundary_ratio": None,
        "expand_timesteps": True,
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "transformer_2": [None, None],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    with open(os.path.join(output_dir, "model_index.json"), "w", encoding="utf-8") as f:
        json.dump(model_index, f, indent=2, sort_keys=True)


def _checkpoint_is_current(output_dir: str | Path) -> bool:
    try:
        metadata = json.loads((Path(output_dir) / _METADATA_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return metadata == {"format_version": _FORMAT_VERSION}


def _checkpoint_has_required_components(output_dir: str | Path) -> bool:
    checkpoint_dir = Path(output_dir)
    if not is_json_object_file(checkpoint_dir / "model_index.json"):
        return False
    if not all((checkpoint_dir / relative_path).is_file() for relative_path in _REQUIRED_FILES):
        return False
    return all(any((checkpoint_dir / component).glob("*.safetensors")) for component in _WEIGHT_COMPONENTS)


def _verify_checkpoint_load(output_dir: str, dtype: torch.dtype) -> None:
    """Reload every persisted component to detect incomplete or corrupt caches."""
    pipeline = WanPipeline.from_pretrained(output_dir, dtype=dtype, local_files_only=True)
    del pipeline


def build(
    output_dir: str,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    verify_load: bool = False,
    force: bool = True,
) -> str:
    output_dir = os.path.expanduser(output_dir)

    torch.manual_seed(seed)
    tokenizer = _build_tokenizer()
    text_encoder = UMT5EncoderModel(
        UMT5Config(
            vocab_size=len(tokenizer),
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=2,
            num_heads=2,
            dropout_rate=0.0,
        )
    )
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=2,
        rope_max_seq_len=256,
    )
    vae = AutoencoderKLWan(
        base_dim=32,
        decoder_base_dim=32,
        z_dim=4,
        dim_mult=[1, 2, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
        in_channels=3,
        out_channels=3,
        scale_factor_temporal=4,
        scale_factor_spatial=8,
    )

    def _populate(staging_dir: Path) -> None:
        staging = str(staging_dir)
        tokenizer.save_pretrained(os.path.join(staging, "tokenizer"))
        text_encoder.to(dtype).save_pretrained(os.path.join(staging, "text_encoder"))
        transformer.to(dtype).save_pretrained(os.path.join(staging, "transformer"))
        vae.to(dtype).save_pretrained(os.path.join(staging, "vae"))
        UniPCMultistepScheduler().save_pretrained(os.path.join(staging, "scheduler"))
        _write_model_index(staging)
        with open(os.path.join(staging, _METADATA_FILE), "w", encoding="utf-8") as f:
            json.dump({"format_version": _FORMAT_VERSION}, f, indent=2, sort_keys=True)
        if verify_load:
            _verify_checkpoint_load(staging, dtype)

    publish_checkpoint_atomically(
        output_dir,
        _populate,
        is_complete=lambda path: _checkpoint_is_current(path) and _checkpoint_has_required_components(path),
        force=force,
        publish_last=("model_index.json", _METADATA_FILE),
    )
    return output_dir


def ensure_tiny_wan_checkpoint(
    output_dir: str,
    *,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> str:
    output_dir = os.path.expanduser(output_dir)
    reload_failed = False
    if _checkpoint_is_current(output_dir) and _checkpoint_has_required_components(output_dir):
        try:
            _verify_checkpoint_load(output_dir, dtype)
        except Exception as error:
            reload_failed = True
            print(f"Cached Wan checkpoint failed reload validation and will be rebuilt: {error}")
        else:
            return output_dir

    return build(output_dir, seed=seed, dtype=dtype, verify_load=True, force=reload_failed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a tiny random Wan checkpoint offline.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument(
        "--verify-load",
        action="store_true",
        help="Accepted for compatibility; checkpoints are always reloaded and verified.",
    )
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    output_dir = ensure_tiny_wan_checkpoint(args.output_dir, seed=args.seed, dtype=dtype)
    print(output_dir)


if __name__ == "__main__":
    main()
