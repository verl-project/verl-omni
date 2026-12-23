#!/usr/bin/env python3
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
"""Build offline synthetic tiny-random Cosmos3 checkpoints for CI and GPU smoke tests.

Supports both Cosmos3 backbone layouts:
- ``edge``: Nemotron dense ``relu2`` MLP (no ``gate_proj``), ``Cosmos3OmniPipeline``,
  ``qk_norm_for_text=False``, ``use_und_k_norm_for_gen=True``.
- ``qwen3``: Qwen3-VL ``silu`` gated MLP, ``Cosmos3OmniDiffusersPipeline``,
  ``qk_norm_for_text=True``, ``use_und_k_norm_for_gen=False``.

Every generated checkpoint ships a real Karras ``UniPCMultistepScheduler`` config
(``use_karras_sigmas=True``, ``sigma_max=200.0``) on disk and puts ``chat_template.jinja``
exclusively under ``text_tokenizer/`` to mirror published Cosmos3 checkpoints.

Usage:
    python tests/special_e2e/build_cosmos3_tiny_random.py \
        --variant edge --output-dir ~/models/tiny-random/cosmos3-edge
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer, UniPCMultistepScheduler
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer
from transformers import Qwen2TokenizerFast

try:
    from tests.special_e2e.checkpoint_publish import is_json_object_file, publish_checkpoint_atomically
except ImportError:
    from checkpoint_publish import is_json_object_file, publish_checkpoint_atomically

DEFAULT_OUTPUT_DIR = os.path.expanduser("~/models/tiny-random/cosmos3-edge")
_CHECKPOINT_METADATA_FILE = "tiny_checkpoint_metadata.json"
_FORMAT_VERSION = 1

_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' }}"
    "{{ message['content'] }}"
    "{{ '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n' }}"
    "{% endif %}"
)

_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
]


def _build_tiny_text_tokenizer(*, vocab_size: int = 256) -> Qwen2TokenizerFast:
    """Build a small self-contained BPE tokenizer with Cosmos3 special tokens."""
    tokenizer = Tokenizer(BPE(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, special_tokens=_SPECIAL_TOKENS)
    tokenizer.train_from_iterator(
        [
            "You are a helpful assistant who will generate images from a give prompt.",
            "You are a helpful assistant who will generate videos from a give prompt.",
            "A red circle on a white background. This image is of 64x64 resolution.",
            "A blue square moving slowly across a dark frame. The video is 0.2 seconds long and is of 24 FPS.",
            "Change the background color to blue and keep the foreground object steady.",
            " ".join(str(i) for i in range(128)),
        ],
        trainer=trainer,
    )
    return Qwen2TokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        model_max_length=2048,
        chat_template=_CHAT_TEMPLATE,
    )


def _variant_spec(variant: str, *, base_fps: int) -> dict[str, Any]:
    if variant == "edge":
        return {
            "pipeline_class": "Cosmos3OmniPipeline",
            "backbone_type": "cosmos3_edge_nemotron_dense",
            "hidden_act": "relu2",
            "qk_norm_for_text": False,
            "use_und_k_norm_for_gen": True,
            "default_use_system_prompt": False,
            "use_native_flow_schedule": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100_000_000.0,
            "base_fps": int(base_fps),
        }
    if variant == "qwen3":
        return {
            "pipeline_class": "Cosmos3OmniDiffusersPipeline",
            "backbone_type": None,
            "hidden_act": "silu",
            "qk_norm_for_text": True,
            "use_und_k_norm_for_gen": False,
            "default_use_system_prompt": True,
            "use_native_flow_schedule": False,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5_000_000.0,
            "base_fps": int(base_fps),
        }
    raise ValueError(f"Unsupported Cosmos3 tiny variant={variant!r}; expected 'edge' or 'qwen3'.")


def _save_text_tokenizer(tokenizer: Qwen2TokenizerFast, tokenizer_dir: Path) -> None:
    """Save tokenizer into ``text_tokenizer/`` with an explicit ``chat_template.jinja`` file."""
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tokenizer_dir))
    (tokenizer_dir / "chat_template.jinja").write_text(_CHAT_TEMPLATE, encoding="utf-8")


def _write_karras_unipc_scheduler(scheduler_dir: Path) -> None:
    """Write a real Karras UniPC ``scheduler_config.json`` (``sigma_max=200.0``) to disk."""
    scheduler_dir.mkdir(parents=True, exist_ok=True)
    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=1000,
        prediction_type="flow_prediction",
        use_karras_sigmas=True,
    )
    scheduler.save_pretrained(str(scheduler_dir))
    config_path = scheduler_dir / "scheduler_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["use_karras_sigmas"] = True
    config["sigma_max"] = 200.0
    config["sigma_min"] = 0.002
    config["prediction_type"] = "flow_prediction"
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")


def _augment_transformer_config(
    config_path: Path,
    *,
    spec: dict[str, Any],
    mrope_section: list[int],
) -> None:
    """Add vLLM-Omni structural metadata keys onto Diffusers' saved ``transformer/config.json``."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if spec["backbone_type"] is not None:
        config["backbone_type"] = spec["backbone_type"]
    config["qk_norm_for_diffusion"] = True
    config["qk_norm_for_text"] = spec["qk_norm_for_text"]
    config["use_und_k_norm_for_gen"] = spec["use_und_k_norm_for_gen"]
    config["position_embedding_type"] = "unified_3d_mrope"
    config["unified_3d_mrope_reset_spatial_ids"] = True
    config["joint_attn_implementation"] = "two_way"
    config["temporal_compression_factor"] = 4
    config["rope_scaling"] = {"rope_type": "default", "mrope_section": list(mrope_section)}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")


def _write_model_index(output_dir: Path, spec: dict[str, Any]) -> None:
    model_index = {
        "_class_name": spec["pipeline_class"],
        "_diffusers_version": "0.43.0",
        "default_use_system_prompt": spec["default_use_system_prompt"],
        "enable_safety_checker": False,
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_tokenizer": ["transformers", "Qwen2TokenizerFast"],
        "transformer": ["diffusers", "Cosmos3OmniTransformer"],
        "use_native_flow_schedule": spec["use_native_flow_schedule"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    (output_dir / "model_index.json").write_text(
        json.dumps(model_index, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _metadata_payload(
    *,
    variant: str,
    hidden_size: int,
    num_layers: int,
    base_fps: int,
    seed: int,
    dtype_name: str,
) -> dict[str, Any]:
    return {
        "format_version": _FORMAT_VERSION,
        "variant": variant,
        "hidden_size": int(hidden_size),
        "num_layers": int(num_layers),
        "base_fps": int(base_fps),
        "seed": int(seed),
        "dtype": dtype_name,
        "chat_template": _CHAT_TEMPLATE,
    }


def _has_weight_file(component_dir: Path) -> bool:
    if not component_dir.is_dir():
        return False
    return any(path.is_file() for pattern in ("*.safetensors", "*.bin") for path in component_dir.glob(pattern))


def _checkpoint_is_current(output_dir: Path, expected: dict[str, Any]) -> bool:
    if not is_json_object_file(output_dir / "model_index.json"):
        return False
    if not is_json_object_file(output_dir / "transformer" / "config.json") or not _has_weight_file(
        output_dir / "transformer"
    ):
        return False
    if not is_json_object_file(output_dir / "vae" / "config.json") or not _has_weight_file(output_dir / "vae"):
        return False
    if not is_json_object_file(output_dir / "scheduler" / "scheduler_config.json"):
        return False
    tokenizer_dir = output_dir / "text_tokenizer"
    chat_template_path = tokenizer_dir / "chat_template.jinja"
    if not is_json_object_file(tokenizer_dir / "tokenizer_config.json"):
        return False
    if not (tokenizer_dir / "tokenizer.json").is_file() or not chat_template_path.is_file():
        return False
    metadata_path = output_dir / _CHECKPOINT_METADATA_FILE
    if not is_json_object_file(metadata_path):
        return False
    try:
        if not chat_template_path.read_text(encoding="utf-8").strip():
            return False
        return json.loads(metadata_path.read_text(encoding="utf-8")) == expected
    except (OSError, ValueError):
        return False


def build(
    output_dir: str | Path,
    *,
    variant: str = "edge",
    hidden_size: int = 64,
    num_layers: int = 2,
    base_fps: int = 24,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    force: bool = True,
) -> str:
    """Construct and save an offline tiny-random Cosmos3 checkpoint."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}.")
    if base_fps <= 0:
        raise ValueError(f"base_fps must be positive, got {base_fps}.")

    root = Path(output_dir).expanduser()
    spec = _variant_spec(variant, base_fps=base_fps)

    tokenizer = _build_tiny_text_tokenizer(vocab_size=256)
    num_attention_heads = 4
    num_key_value_heads = 2
    head_dim = hidden_size // num_attention_heads
    if hidden_size % num_attention_heads != 0 or head_dim < 16 or head_dim % 2 != 0:
        raise ValueError(
            f"hidden_size must be divisible by {num_attention_heads} with even head_dim >= 16, got {hidden_size}."
        )
    half = head_dim // 2
    spatial_section = half // 4
    temporal_section = half - 2 * spatial_section
    mrope_section = [temporal_section, spatial_section, spatial_section]

    torch.manual_seed(seed)
    transformer = Cosmos3OmniTransformer(
        attention_bias=False,
        head_dim=head_dim,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        base_fps=spec["base_fps"],
        enable_fps_modulation=True,
        latent_channel=48,
        unified_3d_mrope_reset_spatial_ids=True,
        unified_3d_mrope_temporal_modality_margin=15000,
        latent_patch_size=2,
        num_attention_heads=num_attention_heads,
        num_hidden_layers=num_layers,
        num_key_value_heads=num_key_value_heads,
        patch_latent_dim=48 * 2 * 2,
        rms_norm_eps=spec["rms_norm_eps"],
        rope_scaling={"rope_type": "default", "mrope_section": mrope_section},
        rope_theta=spec["rope_theta"],
        action_gen=False,
        sound_gen=False,
        timestep_scale=0.001,
        vocab_size=len(tokenizer),
        hidden_act=spec["hidden_act"],
        qk_norm_for_text=spec["qk_norm_for_text"],
        use_und_k_norm_for_gen=spec["use_und_k_norm_for_gen"],
        rope_axes_dim=tuple(mrope_section),
    )

    torch.manual_seed(seed + 1)
    # patch_size=2 maps 3 RGB channels -> 12 channels before WanEncoder3d (x8 spatial) => 16x spatial, 4x temporal.
    vae = AutoencoderKLWan(
        base_dim=8,
        z_dim=48,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        in_channels=12,
        out_channels=12,
        patch_size=2,
        scale_factor_spatial=16,
        scale_factor_temporal=4,
        latents_mean=[0.0] * 48,
        latents_std=[1.0] * 48,
    )

    dtype_name = str(dtype).replace("torch.", "")
    metadata = _metadata_payload(
        variant=variant,
        hidden_size=hidden_size,
        num_layers=num_layers,
        base_fps=base_fps,
        seed=seed,
        dtype_name=dtype_name,
    )

    def _populate(staging_dir: Path) -> None:
        transformer_dir = staging_dir / "transformer"
        transformer.to(dtype).save_pretrained(str(transformer_dir))
        _augment_transformer_config(transformer_dir / "config.json", spec=spec, mrope_section=mrope_section)

        vae.to(dtype).save_pretrained(str(staging_dir / "vae"))
        _save_text_tokenizer(tokenizer, staging_dir / "text_tokenizer")
        _write_karras_unipc_scheduler(staging_dir / "scheduler")
        _write_model_index(staging_dir, spec)
        (staging_dir / _CHECKPOINT_METADATA_FILE).write_text(
            json.dumps(metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        # Invalidate stale completion metadata right before in-place replacement so an
        # interrupted rebuild cannot leave the previous config's marker authorizing reuse.
        existing_metadata = root / _CHECKPOINT_METADATA_FILE
        if existing_metadata.is_file() and (force or not _checkpoint_is_current(root, metadata)):
            existing_metadata.unlink(missing_ok=True)

    publish_checkpoint_atomically(
        root,
        _populate,
        is_complete=lambda path: _checkpoint_is_current(path, metadata),
        force=force,
        publish_last=("model_index.json", _CHECKPOINT_METADATA_FILE),
    )
    return str(root)


def ensure_tiny_cosmos3_checkpoint(
    output_dir: str | Path,
    *,
    variant: str = "edge",
    hidden_size: int = 64,
    num_layers: int = 2,
    base_fps: int = 24,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    skip_if_exists: bool = True,
) -> str:
    """Build the tiny Cosmos3 checkpoint only if absent or out of date."""
    root = Path(output_dir).expanduser()
    dtype_name = str(dtype).replace("torch.", "")
    expected = _metadata_payload(
        variant=variant,
        hidden_size=hidden_size,
        num_layers=num_layers,
        base_fps=base_fps,
        seed=seed,
        dtype_name=dtype_name,
    )
    if skip_if_exists and _checkpoint_is_current(root, expected):
        return str(root)
    return build(
        root,
        variant=variant,
        hidden_size=hidden_size,
        num_layers=num_layers,
        base_fps=base_fps,
        seed=seed,
        dtype=dtype,
        force=not skip_if_exists,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an offline tiny-random Cosmos3 checkpoint.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--variant", choices=("edge", "qwen3"), default="edge")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--base-fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--force", action="store_true", help="Rebuild even if checkpoint metadata is current.")
    args = parser.parse_args()

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    target = Path(args.output_dir).expanduser()
    built = ensure_tiny_cosmos3_checkpoint(
        target,
        variant=args.variant,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        base_fps=args.base_fps,
        seed=args.seed,
        dtype=dtype,
        skip_if_exists=not args.force,
    )
    print(f"Tiny Cosmos3 ({args.variant}) checkpoint ready at {built}")


if __name__ == "__main__":
    main()
