#!/usr/bin/env python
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
"""Build a tiny random MiniCPM-o 4.5 checkpoint for e2e smoke tests.

Two variants share one shrink of the thinker towers: ``thinker`` (the default)
keeps the stage layout of the GSPO smoke, and ``talker`` additionally builds and
saves the TTS stage with a shrunk ``tts_config`` for the talker OPD smoke.

MiniCPM-o 4.5 has no transformers-native implementation: every load goes through
the checkpoint's remote code, and the verl-omni training path additionally
requires the checkpoint's real processor/tokenizer (the prompt-parity module is
vocabulary-coupled to it). So unlike ``build_qwen3_omni_tiny_random.py`` this
builder starts from the source checkpoint's small files — remote code, configs,
tokenizer (~12 MB, never weights) — shrinks ``config.json``, and
random-initializes weights through the remote ``MiniCPMO`` class with verl-omni's
transformers-5 compatibility patches.

Config invariants the shrink must keep (both the HF remote code and vLLM-Omni's
vendored MiniCPMOConfig read these formulas):

* ``hidden_size % 128 == 0`` — the resampler uses ``num_heads = hidden_size // 128``
* ``num_attention_heads * head_dim == hidden_size`` — Qwen3 text stack
* audio ``encoder_ffn_dim % 4 == 0`` — the audio projector input is ``ffn // 4``
* audio ``d_model % encoder_attention_heads == 0``
* vision ``hidden_size`` / ``patch_size`` / ``image_size`` stay at the source
  values — SigLIP's learned position table and 2D position ids are sized by them
* ``version == "4.5"`` — vLLM-Omni's pipeline routing predicate for MiniCPMO
  checkpoints; also keep ``stream_input`` and the slice/query/audio-pool keys

The talker variant adds (``_validate_tiny_talker_config``):

* ``tts_config.hidden_size % num_attention_heads == 0`` and
  ``num_attention_heads % num_key_value_heads == 0`` — Llama talker backbone
* ``tts_config.llm_dim == hidden_size`` — both the remote ``MiniCPMTTS`` and
  vLLM-Omni's talker build ``projector_semantic(llm_dim -> hidden_size)`` over
  the thinker's hidden states
* ``num_vq == 1`` and ``num_text_tokens >= vocab_size`` — the adapter rejects
  the multi-codebook layout, and ``emb_text`` indexes every replayed thinker token

``--with-ref-audio`` also copies the checkpoint's bundled ``assets/HT_ref_audio.wav``
(~190 KB): the duplex runtime embeds it in every audio session and refuses to open
one without it, so a duplex smoke's checkpoint must carry it.

Usage:
    python tests/special_e2e/build_minicpmo_tiny_random.py \
        --output-dir ~/models/tiny-random/MiniCPM-o-4_5
    python tests/special_e2e/build_minicpmo_tiny_random.py --variant talker \
        --output-dir ~/models/tiny-random/MiniCPM-o-4_5-talker
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import torch

try:
    from tests.special_e2e.checkpoint_publish import is_json_object_file, publish_checkpoint_atomically
except ImportError:
    from checkpoint_publish import is_json_object_file, publish_checkpoint_atomically

VARIANTS = ("thinker", "talker")
_SHARD_FILE_RE = re.compile(r"model-\d+-of-\d+\.safetensors")
DEFAULT_OUTPUT_DIRS = {
    "thinker": os.path.expanduser("~/models/tiny-random/MiniCPM-o-4_5"),
    "talker": os.path.expanduser("~/models/tiny-random/MiniCPM-o-4_5-talker"),
}
DEFAULT_SOURCE_MODEL = "openbmb/MiniCPM-o-4_5"
DEFAULT_SOURCE_REVISION = "503e754207c94da6bb26850b4469f367c9ea3582"

# Remote code + config + tokenizer files; weights are never fetched.
_SOURCE_FILES = (
    "configuration_minicpmo.py",
    "modeling_minicpmo.py",
    "modeling_navit_siglip.py",
    "processing_minicpmo.py",
    "tokenization_minicpmo_fast.py",
    "utils.py",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
# The duplex runtime's bundled reference clip; only a duplex checkpoint needs it.
_REF_AUDIO_FILE = "assets/HT_ref_audio.wav"

# Tiny overrides applied on top of the source config.json. Sub-dicts merge into
# the source section; every touched key must exist there (an upstream rename
# must fail the build, not silently keep the production size).
_TINY_OVERRIDES: dict[str, dict | bool] = {
    # Qwen3 text stack (top-level keys).
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_window_layers": 2,
    # Whisper encoder-only tower.
    "audio_config": {"d_model": 256, "encoder_layers": 2, "encoder_attention_heads": 4, "encoder_ffn_dim": 1024},
    # SigLIP tower: shrink depth/MLP only (see module docstring for the rest).
    "vision_config": {"num_hidden_layers": 2, "intermediate_size": 1152},
    # The thinker smoke trains the thinker only; no TTS stage is built or saved.
    "init_tts": False,
}

# Talker variant on top of ``_TINY_OVERRIDES``: the TTS stage is built and saved,
# shrunk to the tiny thinker. ``num_audio_tokens`` (6562), ``num_vq`` and
# ``num_text_tokens`` stay at the source values: the codec table is the policy
# vocabulary the engine samples from, and the text table must cover the thinker.
_TINY_TALKER_OVERRIDES: dict[str, dict | bool] = {
    "init_tts": True,
    "tts_config": {
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "llm_dim": 256,
    },
}

# Transformers 5 drops config keys that have no default in the remote
# ``MiniCPMTTSConfig``; ``MiniCPMTTS.__init__`` reads the first three
# unconditionally, and the talker adapter reads ``tts_proj_layer`` at forward
# time. The training loader (``MiniCPMOWithTTS.from_pretrained`` in
# verl_omni/pipelines/minicpm/talker_training_adapter.py) restores the same keys
# with the same values, so a checkpoint built here loads there unchanged.
_TTS_RESTORED_DEFAULTS = {"top_p": 0.85, "top_k": 25, "repetition_penalty": 1.05, "tts_proj_layer": -1}


def _overrides_for(variant: str) -> dict[str, dict | bool]:
    """The override table for ``variant``; the talker table layers on the thinker's."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown MiniCPM-o tiny variant {variant!r}; expected one of {VARIANTS}.")
    if variant == "thinker":
        return _TINY_OVERRIDES
    return {**_TINY_OVERRIDES, **_TINY_TALKER_OVERRIDES}


def _shrink_config(source_config: dict, variant: str = "thinker") -> dict:
    """Return a deep copy of ``source_config`` with the ``variant`` tiny overrides applied."""
    config = json.loads(json.dumps(source_config))
    for key, value in _overrides_for(variant).items():
        if key not in config:
            raise KeyError(f"Source MiniCPM-o config has no {key!r}; the checkpoint layout changed upstream.")
        if isinstance(value, dict):
            for sub_key in value:
                if sub_key not in config[key]:
                    raise KeyError(
                        f"Source config[{key!r}] has no {sub_key!r}; the checkpoint layout changed upstream."
                    )
            config[key].update(value)
        else:
            config[key] = value
    _validate_tiny_config(config)
    return config


def _validate_tiny_config(config: dict) -> None:
    """Fail fast on the cross-field invariants the tiny config must satisfy."""
    hidden_size = config["hidden_size"]
    if hidden_size % 128:
        raise ValueError(f"hidden_size {hidden_size} must be a multiple of 128 (resampler num_heads formula).")
    if config["num_attention_heads"] * config["head_dim"] != hidden_size:
        raise ValueError("num_attention_heads * head_dim must equal hidden_size (Qwen3 text stack).")
    audio = config["audio_config"]
    if audio["encoder_ffn_dim"] % 4:
        raise ValueError("audio encoder_ffn_dim must be a multiple of 4 (projector input is ffn // 4).")
    if audio["d_model"] % audio["encoder_attention_heads"]:
        raise ValueError("audio d_model must be divisible by encoder_attention_heads.")
    vision = config["vision_config"]
    if vision["image_size"] % vision["patch_size"]:
        raise ValueError("vision image_size must be divisible by patch_size.")
    if config["init_tts"]:
        _validate_tiny_talker_config(config)


def _validate_tiny_talker_config(config: dict) -> None:
    """Fail fast on the talker invariants the shrunk ``tts_config`` must satisfy."""
    tts = config["tts_config"]
    if tts["hidden_size"] % tts["num_attention_heads"]:
        raise ValueError("tts_config hidden_size must be divisible by num_attention_heads (Llama talker backbone).")
    if tts["num_attention_heads"] % tts["num_key_value_heads"]:
        raise ValueError("tts_config num_attention_heads must be divisible by num_key_value_heads (Llama GQA).")
    if tts["llm_dim"] != config["hidden_size"]:
        raise ValueError(
            f"tts_config llm_dim ({tts['llm_dim']}) must equal hidden_size ({config['hidden_size']}): "
            "projector_semantic consumes the thinker hidden states."
        )
    if tts["num_vq"] != 1:
        raise ValueError(f"tts_config num_vq must be 1 (the talker adapter layout), got {tts['num_vq']}.")
    if tts["num_text_tokens"] < config["vocab_size"]:
        raise ValueError(
            f"tts_config num_text_tokens ({tts['num_text_tokens']}) must cover vocab_size ({config['vocab_size']}): "
            "emb_text indexes every replayed thinker token."
        )


def _source_files(with_ref_audio: bool) -> list[str]:
    """The source files a build copies: the pinned set, plus the reference clip on request."""
    return [*_SOURCE_FILES, *([_REF_AUDIO_FILE] if with_ref_audio else [])]


def _source_dir(source_model: str, required: list[str]) -> str:
    """Resolve ``source_model`` to a local directory holding every file in ``required``.

    Uses a local path or the Hugging Face cache when possible and otherwise
    downloads only the pinned small files (never weights). A partial cache —
    one predating a file the build now needs — triggers the same download.
    """
    local = os.path.expanduser(source_model)
    if os.path.isdir(local):
        return local
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    kwargs = {"allow_patterns": list(required)}
    if source_model == DEFAULT_SOURCE_MODEL:
        kwargs["revision"] = DEFAULT_SOURCE_REVISION
    try:
        cached = snapshot_download(source_model, local_files_only=True, **kwargs)
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and all(os.path.isfile(os.path.join(cached, name)) for name in required):
        return cached
    return snapshot_download(source_model, **kwargs)


def _copy_source_files(source_dir: str, output_dir: str, *, names: list[str]) -> None:
    """Copy the source ``names`` into ``output_dir``, creating subdirectories (idempotent)."""
    for name in names:
        source = os.path.join(source_dir, name)
        if not os.path.isfile(source):
            raise FileNotFoundError(f"{name} is missing from the MiniCPM-o source at {source_dir}.")
        destination = os.path.join(output_dir, name)
        os.makedirs(os.path.dirname(destination) or output_dir, exist_ok=True)
        shutil.copy2(source, destination)


def _build_model(output_dir: str, *, seed: int, dtype: torch.dtype, init_tts: bool = False) -> None:
    """Random-initialize and save the tiny MiniCPMO weights through its remote code."""
    from transformers import AutoConfig
    from transformers.models.auto.auto_factory import get_class_from_dynamic_module

    from verl_omni.models.transformers.minicpm_o import (
        patch_minicpm_auto_model_init,
        patch_minicpm_siglip_flash_attn_support,
    )

    config = AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
    # Same training-path invariants the stage adapters set before from_pretrained.
    config.init_tts = init_tts
    config.use_cache = False
    config.stream_input = False
    if init_tts:
        for key, value in _TTS_RESTORED_DEFAULTS.items():
            if not hasattr(config.tts_config, key):
                setattr(config.tts_config, key, value)
    patch_minicpm_auto_model_init(output_dir, config=config)
    patch_minicpm_siglip_flash_attn_support(output_dir, config=config)
    model_cls = get_class_from_dynamic_module(config.auto_map["AutoModel"], output_dir, trust_remote_code=True)

    torch.manual_seed(seed)
    model = model_cls(config).to(dtype)
    model.save_pretrained(output_dir)


def _finalize_sidecar_files(source_dir: str, output_dir: str, shrunk_config: dict) -> None:
    """Restore the shrunk config.json and source generation_config after ``save_pretrained``.

    ``save_pretrained`` re-serializes config.json from the config object, which
    drops the private per-tower keys the source checkpoint ships; the smoke runs
    against the exact JSON this builder wrote, so it is restored verbatim.
    """
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(shrunk_config, handle, indent=2, sort_keys=True)
    shutil.copy2(os.path.join(source_dir, "generation_config.json"), os.path.join(output_dir, "generation_config.json"))


def _saved_tensor_names(output_dir: str) -> list[str]:
    """The weight names ``save_pretrained`` wrote, from the shard index or the single file."""
    from safetensors import safe_open

    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, encoding="utf-8") as handle:
            weight_map = json.load(handle).get("weight_map")
        if not isinstance(weight_map, dict) or not all(
            isinstance(name, str) and isinstance(shard, str) for name, shard in weight_map.items()
        ):
            raise ValueError(f"{index_path}: weight_map must map tensor names to shard files")
        return sorted(weight_map)
    with safe_open(os.path.join(output_dir, "model.safetensors"), framework="pt") as handle:
        return sorted(handle.keys())


def _drop_stale_shard_layout(output_dir: str) -> None:
    """Remove a previous sharded checkpoint's index and shards from a freshly published single file."""
    # ``from_pretrained`` prefers a shard index over ``model.safetensors``, so one left behind by an
    # earlier build would send the trainer to weights this build never wrote.
    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return
    os.remove(index_path)
    for name in os.listdir(output_dir):
        if _SHARD_FILE_RE.fullmatch(name):
            os.remove(os.path.join(output_dir, name))


def _validate_tts_tensors(tensor_names: list[str], init_tts: bool) -> None:
    """Check the saved weights carry the TTS stage exactly when the variant builds it.

    The talker adapter reaches the stage by attribute (``tts.emb_text``,
    ``tts.emb_code[0]``, ``tts.head_code[0]``, ``tts.projector_semantic`` and the
    bare ``tts.model`` Llama), so each must be present under its module path.
    """
    tts_tensors = [name for name in tensor_names if name.startswith("tts.")]
    if not init_tts:
        if tts_tensors:
            raise ValueError(f"The thinker checkpoint must not carry TTS weights, found {len(tts_tensors)} tensors.")
        return
    for prefix in ("tts.model.", "tts.emb_text.", "tts.emb_code.0.", "tts.head_code.0.", "tts.projector_semantic."):
        if not any(name.startswith(prefix) for name in tts_tensors):
            raise ValueError(f"The talker checkpoint is missing {prefix}* weights; the adapter cannot load the stage.")


def _validate_checkpoint(output_dir: str, *, init_tts: bool = False) -> None:
    """Load the finished checkpoint through the same entry points training uses."""
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    _validate_tts_tensors(_saved_tensor_names(output_dir), init_tts)

    config = AutoConfig.from_pretrained(output_dir, trust_remote_code=True)
    if config.vocab_size < 100_000:
        raise ValueError("The tiny checkpoint must keep the source tokenizer vocabulary.")
    tokenizer = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True)
    if len(tokenizer) != config.vocab_size:
        raise ValueError(f"Tokenizer size {len(tokenizer)} != config vocab_size {config.vocab_size}.")
    if getattr(tokenizer, "audio_start_id", None) is None:
        raise ValueError("The MiniCPM-o tokenizer wrapper attributes are missing; remote code did not load.")
    processor = AutoProcessor.from_pretrained(output_dir, trust_remote_code=True)
    if type(processor).__name__ != "MiniCPMOProcessor":
        raise ValueError(f"Expected the remote MiniCPMOProcessor, got {type(processor).__name__}.")


def _carries_tts_stage(output_dir: Path) -> bool:
    """Whether the saved weights carry every TTS module the talker adapter reaches.

    Fail-closed: an unreadable or malformed weight layout counts as absent, so a
    peer's half-published checkpoint is never mistaken for a talker build.
    """
    from safetensors import SafetensorError

    try:
        _validate_tts_tensors(_saved_tensor_names(str(output_dir)), init_tts=True)
    except (OSError, ValueError, KeyError, SafetensorError):
        return False
    return True


def _checkpoint_is_complete(output_dir: Path, variant: str = "thinker", *, with_ref_audio: bool = False) -> bool:
    """The no-``--force`` skip gate: the talker variant additionally needs the saved TTS stage, and a
    duplex build the bundled reference clip."""
    if not ((output_dir / "model.safetensors").is_file() and is_json_object_file(output_dir / "config.json")):
        return False
    if variant == "talker" and not _carries_tts_stage(output_dir):
        # A thinker checkpoint satisfies the base predicate but cannot train the talker.
        return False
    return not with_ref_audio or (output_dir / _REF_AUDIO_FILE).is_file()


def build(
    output_dir: str,
    *,
    source_model: str = DEFAULT_SOURCE_MODEL,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    force: bool = True,
    variant: str = "thinker",
    with_ref_audio: bool = False,
) -> str:
    """Construct and save the tiny MiniCPM-o 4.5 checkpoint of ``variant`` at ``output_dir``."""
    output_dir = os.path.expanduser(output_dir)
    source_files = _source_files(with_ref_audio)
    source_dir = _source_dir(source_model, source_files)

    def _populate(staging_dir: Path) -> None:
        staging = str(staging_dir)
        _copy_source_files(source_dir, staging, names=source_files)
        with open(os.path.join(staging, "config.json"), encoding="utf-8") as handle:
            source_config = json.load(handle)
        shrunk_config = _shrink_config(source_config, variant)
        with open(os.path.join(staging, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(shrunk_config, handle, indent=2, sort_keys=True)
        init_tts = bool(shrunk_config["init_tts"])
        _build_model(staging, seed=seed, dtype=dtype, init_tts=init_tts)
        _finalize_sidecar_files(source_dir, staging, shrunk_config)
        # Runs on the staged directory, before anything is published.
        _validate_checkpoint(staging, init_tts=init_tts)

    publish_checkpoint_atomically(
        output_dir,
        _populate,
        is_complete=lambda path: _checkpoint_is_complete(path, variant, with_ref_audio=with_ref_audio),
        force=force,
        publish_last=("config.json", "model.safetensors"),
    )
    _drop_stale_shard_layout(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a tiny MiniCPM-o 4.5 checkpoint (random weights).")
    parser.add_argument(
        "--variant", choices=VARIANTS, default="thinker", help="Which stages to build (default: thinker)."
    )
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--source-model", default=DEFAULT_SOURCE_MODEL, help="Hub repo id or a local MiniCPM-o 4.5 checkout."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--force", action="store_true", help="Rebuild even when output-dir already contains weights.")
    parser.add_argument(
        "--with-ref-audio",
        action="store_true",
        help="Also copy the bundled assets/HT_ref_audio.wav the duplex runtime embeds in every audio session.",
    )
    args = parser.parse_args()

    output_dir = os.path.expanduser(args.output_dir or DEFAULT_OUTPUT_DIRS[args.variant])
    if not args.force and _checkpoint_is_complete(Path(output_dir), args.variant, with_ref_audio=args.with_ref_audio):
        print(f"Tiny MiniCPM-o {args.variant} checkpoint already present at {output_dir}")
        return
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    output_dir = build(
        output_dir,
        source_model=args.source_model,
        seed=args.seed,
        dtype=dtype,
        force=args.force,
        variant=args.variant,
        with_ref_audio=args.with_ref_audio,
    )
    print(f"Tiny MiniCPM-o {args.variant} checkpoint ready at {output_dir}")


if __name__ == "__main__":
    main()
