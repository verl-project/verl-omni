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
"""Native BAGEL generation checkpoint layout, independent of FSDP shard recovery."""

from collections.abc import Iterable, Mapping
from dataclasses import asdict
from functools import partial
from math import isqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from ..base_model_merger import ExportPlan
from ..utils import (
    MANIFEST_NAME,
    read_json,
    release_mapped_tensors_on_error,
    verify_and_release_weights,
    weight_files,
    write_json,
    write_weights,
)

if TYPE_CHECKING:
    from verl_omni.model_merger.fsdp_model_merger import FSDPModelMerger

EMA = "ema.safetensors"
AE = "ae.safetensors"
INDEX = "model.safetensors.index.json"


def bagel_weight_files(root: Path) -> dict[str, Path]:
    """Check the two native weight files and optional combined Hugging Face index."""
    if {p.name for p in root.glob("*.safetensors")} != {EMA, AE}:
        raise ValueError("BAGEL requires exactly ema.safetensors and ae.safetensors")
    if any(p.name != INDEX for p in root.glob("*.safetensors.index.json")):
        raise ValueError("Unexpected BAGEL weight index")
    if (root / INDEX).exists():
        weight_files(root, "model.safetensors")
    with safe_open(root / AE, framework="pt") as ae:
        ae_keys = set(ae.keys())
    with safe_open(root / EMA, framework="pt") as archive:
        keys = archive.keys()
    if not ae_keys or ae_keys.intersection(keys):
        raise ValueError("Empty or ambiguous BAGEL autoencoder weights")
    if "language_model.lm_head.weight" not in keys or not all(
        any(key.startswith(prefix) for key in keys) for prefix in ("vit_model.", "connector.", "vit_pos_embed.")
    ):
        raise ValueError("BAGEL requires the base LM head and vision components")
    for name in ("tokenizer_config.json", "preprocessor_config.json", "vit_config.json", "llm_config.json"):
        read_json(root / name)
    if not (root / "tokenizer.json").is_file() and not all(
        (root / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        raise ValueError("Missing BAGEL tokenizer")
    return dict.fromkeys(keys, root / EMA)


def _validate_llm_config(config, training: dict, llm: dict) -> None:
    """Check the native inference config against the settings used by the generation actor."""
    # Only use defaults shared by the training and inference loaders.
    inference = {"rms_norm_eps": 1e-6, "max_position_embeddings": 32768, **llm}
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "rms_norm_eps",
        "rope_theta",
        "max_position_embeddings",
    ):
        if inference.get(key) != getattr(config, key):
            raise ValueError(f"BAGEL llm_config.json disagrees with training: {key}")
    if llm.get("tie_word_embeddings", False) != training.get("tie_word_embeddings", False):
        raise ValueError("BAGEL llm_config.json disagrees with training: tie_word_embeddings")
    if llm.get("hidden_act", "silu") != "silu":
        raise ValueError("BAGEL generation requires a SiLU activation")

    # Training implements unscaled RoPE. Transformers can override the flat theta
    # with either spelling of the nested inference settings.
    for key in ("rope_scaling", "rope_parameters"):
        rope = llm.get(key)
        if rope is None:
            continue
        if (
            not isinstance(rope, dict)
            or rope.get("rope_theta", config.rope_theta) != config.rope_theta
            or rope.get("type", "default") != "default"
            or rope.get("rope_type", "default") != "default"
        ):
            raise ValueError(f"BAGEL llm_config.json disagrees with training: {key}")


def bagel_schema(base: Path, actor_config: Path) -> tuple[dict[str, tuple[int, ...]], dict[str, str]]:
    """Require a complete generation actor, even if its base is also missing the same key."""
    from verl_omni.pipelines.bagel_flow_grpo.bagel_model import (
        GENERATION_PREFIXES,
        LANGUAGE_MODEL_PREFIX,
        BagelForTraining,
        BagelTrainingConfig,
    )

    keys = bagel_weight_files(base)
    root = read_json(base / "config.json")
    training = root.get("llm_config")
    if not root.get("visual_gen", True) or not isinstance(training, dict) or not training:
        raise ValueError("Expected a native BAGEL generation config")
    if not isinstance(root.get("vae_config", {}), dict):
        raise ValueError("Expected a BAGEL VAE config object")
    config = BagelTrainingConfig.from_model_path(str(base))
    _validate_llm_config(config, training, read_json(base / "llm_config.json"))
    with safe_open(base / EMA, framework="pt") as archive:
        # Both the training loader and vLLM-Omni infer the effective grid from the native table.
        pos_key = "latent_pos_embed.pos_embed"
        if pos_key not in keys:
            raise ValueError("Missing BAGEL latent position embedding")
        grid = archive.get_slice(pos_key).get_shape()
        if len(grid) != 2 or not grid[0] or isqrt(grid[0]) ** 2 != grid[0]:
            raise ValueError("Invalid BAGEL position grid")
        config.max_latent_size = isqrt(grid[0])
        expected = asdict(config)
        if read_json(actor_config) != expected:
            raise ValueError("Expected a matching BagelForTraining config; BagelForSFT export is unsupported")
        with torch.device("meta"):
            shapes = {key: tuple(t.shape) for key, t in BagelForTraining(config).state_dict().items()}
        # Derive the canonical native names from the actor, not from potentially misplaced base keys.
        names = {key: key if key.startswith(GENERATION_PREFIXES) else LANGUAGE_MODEL_PREFIX + key for key in shapes}
        prefixes = (LANGUAGE_MODEL_PREFIX, *GENERATION_PREFIXES)
        observed = {key for key in keys if key.startswith(prefixes)}
        if observed != set(names.values()):
            raise ValueError(f"Incompatible BAGEL base keys: {sorted(observed ^ set(names.values()))[:8]}")
        for key, shape in shapes.items():
            if tuple(archive.get_slice(names[key]).get_shape()) != shape:
                raise ValueError(f"Incompatible BAGEL base tensor: {names[key]}")
        if tuple(archive.get_slice("language_model.lm_head.weight").get_shape()) != shapes["embed_tokens.weight"]:
            raise ValueError("Incompatible BAGEL LM head")
    return shapes, names


def write_bagel_weights(
    root: Path, weights: Iterable[tuple[str, torch.Tensor]], budget: int, *, base: Path, names: dict[str, str]
) -> dict[str, dict]:
    """Pack bounded actor shards and the untouched base tensors into one native file."""

    def native_weights():
        for key, tensor in weights:
            if not tensor.is_floating_point():
                raise ValueError(f"Expected floating-point BAGEL generation weights: {key}")
            yield names[key], tensor

    with TemporaryDirectory(dir=root) as scratch, release_mapped_tensors_on_error():
        state: dict[str, torch.Tensor] = {}
        try:
            trained = write_weights(Path(scratch), native_weights(), budget)
            if trained.keys() != set(names.values()):
                raise ValueError("Incomplete BAGEL generation state")
            # File-backed views avoid collecting the reconstructed actor in anonymous memory.
            with safe_open(base / EMA, framework="pt") as archive:
                metadata = archive.metadata()
                state = {k: archive.get_tensor(k) for k in archive.keys() if k not in trained}
            for path in Path(scratch).glob("*.safetensors"):
                state.update(load_file(path))
            if (base / INDEX).is_file():
                index = read_json(base / INDEX)
                if index.get("metadata") is None:
                    index["metadata"] = {}
                if not isinstance(index["metadata"], dict):
                    raise ValueError("Expected a BAGEL index metadata object")
                with safe_open(base / AE, framework="pt") as ae:
                    total = sum(t.nbytes for t in state.values()) + sum(ae.get_tensor(k).nbytes for k in ae.keys())
                index["metadata"]["total_size"] = total
                write_json(root / INDEX, index)
            save_file(state, root / EMA, metadata=metadata)
            return verify_and_release_weights(root / EMA, state)
        finally:
            state.clear()


def plan_native_export(
    merger: "FSDPModelMerger",
    base: Path,
    model_root: Path,
    source_config_path: Path,
    lora_metadata: Mapping | None,
) -> ExportPlan:
    """Plan a generation actor export into the native BAGEL pipeline root."""
    shapes, names = bagel_schema(base, source_config_path)
    return ExportPlan(
        artifact_type="bagel_pipeline",
        weights_name=None,
        trained_weight_files={base / EMA, base / INDEX, base / MANIFEST_NAME},
        fp32_keys=frozenset(),
        weights=merger.iter_merged_weights(shapes, allow_lora=False),
        writer=partial(write_bagel_weights, base=base, names=names),
    )
