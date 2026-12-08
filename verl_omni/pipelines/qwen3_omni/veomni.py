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

"""Qwen3-Omni Thinker multimodal training on verl's VeOmni FSDP2/EP engine.

VeOmni owns model construction, sharding, optimization and checkpoint loading.
This adapter supplies prompt-only modality masks and converts fused expert
weights to the per-expert layout used by vLLM-Omni for full-weight updates.
"""

import inspect
import logging
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from tensordict import TensorDict

logger = logging.getLogger(__name__)

_MODEL_TYPE = "qwen3_omni_moe"
_MODALITY_TOKEN_ATTRS = {
    "image": "image_token_id",
    "video": "video_token_id",
    "audio": "audio_token_id",
}
_VEOMNI_PLACEHOLDER_IDS = {
    "image": -200,
    "video": -300,
    "audio": -400,
}
# Feature tensor each modality arrives under in verl's packed model inputs.
_MODALITY_TENSOR_KEYS = {
    "image": "pixel_values",
    "video": "pixel_values_videos",
    "audio": "input_features",
}


def patch_veomni_causal_mask_kwargs() -> bool:
    """Drop ``create_causal_mask`` kwargs the pinned Transformers no longer takes.

    veomni's generated ``qwen3_omni_moe`` modeling targets an older
    ``create_causal_mask`` signature that still accepted ``cache_position``.
    Transformers removed it, so the Thinker forward raises ``TypeError`` on every
    log-prob and training pass. Rebind the module-level symbol to a wrapper that
    removes only the obsolete ``cache_position`` argument.

    This shim is specific to VeOmni 0.1.12's generated GPU model: the masked
    signature was re-verified at Transformers 5.19.0, and end-to-end behavior
    was last validated at Transformers 5.14.1. It is not a general
    compatibility layer for other signatures.

    Returns True when the shim was installed, False when it is unnecessary.
    """

    from veomni.utils.device import IS_NPU_AVAILABLE

    # VeOmni 0.1.12's NPU modeling already omits cache_position.
    if IS_NPU_AVAILABLE:
        return False

    from transformers.masking_utils import create_causal_mask
    from veomni.models.transformers.qwen3_omni_moe.generated import (
        patched_modeling_qwen3_omni_moe_gpu as veomni_modeling,
    )

    supported = set(inspect.signature(create_causal_mask).parameters)
    if "cache_position" in supported:
        return False
    if getattr(veomni_modeling.create_causal_mask, "_verl_omni_kwarg_shim", False):
        return False

    def create_causal_mask_compat(**kwargs):
        kwargs.pop("cache_position", None)
        return create_causal_mask(**kwargs)

    create_causal_mask_compat._verl_omni_kwarg_shim = True
    veomni_modeling.create_causal_mask = create_causal_mask_compat
    logger.info("Patched VeOmni Qwen3-Omni create_causal_mask to omit cache_position.")
    return True


def _get_thinker_config(config: Any) -> Any:
    return getattr(config, "thinker_config", config)


def build_modality_masks(
    input_ids: torch.Tensor,
    config: Any,
    available: Iterable[str] = (),
    prompt_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build the placeholder masks veomni's Thinker forward asserts on.

    The generated forward pops ``image_mask`` / ``video_mask`` / ``audio_mask``
    and ``masked_scatter``s encoder outputs onto exactly those positions, so a
    modality whose feature tensor is in the batch needs a mask over its
    placeholder tokens and every other modality needs an all-false mask.

    Args:
        input_ids: packed token ids, shape ``(1, total_nnz)``.
        config: Qwen3-Omni config (top level or thinker level).
        available: modalities whose feature tensor is present in this batch.
        prompt_mask: optional ``(1, total_nnz)`` marker of the prompt region.
            Placeholder ids outside it were sampled by the policy and stay text.

    Returns:
        ``{"image_mask": ..., "video_mask": ..., "audio_mask": ...}``.
    """

    thinker_config = _get_thinker_config(config)
    available = set(available)
    masks: dict[str, torch.Tensor] = {}

    for modality, token_attr in _MODALITY_TOKEN_ATTRS.items():
        token_ids = {_VEOMNI_PLACEHOLDER_IDS[modality]}
        token_id = getattr(thinker_config, token_attr, None)
        if token_id is not None:
            token_ids.add(int(token_id))

        mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for candidate in token_ids:
            mask |= input_ids == candidate
        if prompt_mask is not None:
            mask &= prompt_mask

        if modality in available:
            if not bool(mask.any()):
                raise ValueError(
                    f"Batch carries {modality} features but no {modality} placeholder token "
                    f"({sorted(token_ids)}) — the processor and the model config disagree."
                )
            masks[f"{modality}_mask"] = mask
        else:
            if prompt_mask is not None and bool(mask.any()):
                raise ValueError(f"Prompt contains {modality} placeholder tokens but no {modality} features.")
            masks[f"{modality}_mask"] = torch.zeros_like(input_ids, dtype=torch.bool)

    return masks


def validate_thinker_only(module: torch.nn.Module, excluded_modules: Iterable[str]) -> None:
    """Reject speech-generation modules before constructing the optimizer.

    VeOmni 0.1.12 builds only the Thinker even for Instruct configs. Check the
    loaded graph as well, so a different modeling backend or future release
    cannot silently include speech-generation parameters in training.
    """
    excluded = set(excluded_modules)
    present = [name for name, _ in module.named_modules() if name.rsplit(".", 1)[-1] in excluded]
    if getattr(module, "has_talker", False) or present:
        raise ValueError(
            "Qwen3-Omni VeOmni requires a Thinker-only model before optimizer creation; "
            f"found has_talker={getattr(module, 'has_talker', False)}, speech modules={present}. "
            "Use VeOmni's Thinker-only modeling backend."
        )


def freeze_modality_towers(
    module: torch.nn.Module, *, freeze_vision: bool = True, freeze_audio: bool = True
) -> tuple[str, ...]:
    """Freeze selected encoder towers, leaving other trainability unchanged.

    The vision tower still runs in the forward pass for image inputs; freezing
    only keeps its parameters out of the optimizer. The adapter validates the
    Thinker-only graph separately before calling this helper.
    """

    thinker = getattr(module, "thinker", module)
    frozen: list[str] = []
    for tower_name, freeze in (("visual", freeze_vision), ("audio_tower", freeze_audio)):
        if not isinstance(freeze, bool):
            raise TypeError(f"Freeze setting for {tower_name} must be a bool, got {freeze!r}.")
        if not freeze:
            continue
        tower = getattr(thinker, tower_name, None)
        if tower is None:
            raise AttributeError(f"Qwen3-Omni Thinker is missing expected {tower_name!r} module")
        tower.requires_grad_(False)
        frozen.append(tower_name)
    return tuple(frozen)


def map_qwen3_omni_moe_param(
    name: str,
    tensor: torch.Tensor,
    expert_id_base: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Expand a fused expert stack into Hugging Face per-expert weights.

    Follows verl's ``default_moe_param_handler`` contract: dim 0 of *tensor* is a
    contiguous run of experts and ``expert_id_base`` is the global expert id of
    slice 0 (``ep_rank * experts_per_rank`` for a local shard, ``0`` for an
    already-global stack). verl also probes this handler with a single dummy row
    to enumerate its output slots, so it must stay valid for any leading dim.
    """

    if tensor.ndim != 3:
        raise ValueError(f"Expected a 3-D fused expert tensor for {name!r}, got shape={tuple(tensor.shape)}")

    if "gate_up_proj" in name:
        if tensor.shape[1] % 2:
            raise ValueError(f"gate_up_proj dimension 1 must be even, got shape={tuple(tensor.shape)}")
        gate, up = tensor.chunk(2, dim=1)
        projections = {
            name.replace("gate_up_proj", "gate_proj"): gate,
            name.replace("gate_up_proj", "up_proj"): up,
        }
    else:
        projections = {name: tensor}

    for projection_name, projection in projections.items():
        for local_expert_idx in range(tensor.shape[0]):
            global_expert_idx = expert_id_base + local_expert_idx
            expert_name = projection_name.replace(
                "mlp.experts.",
                f"mlp.experts.{global_expert_idx}.",
                1,
            )
            if not expert_name.endswith(".weight"):
                expert_name = f"{expert_name}.weight"
            yield expert_name, projection[local_expert_idx].contiguous()


def setup_backend(model_config, engine_config) -> None:
    """Validate the Thinker backend and install its optional integrations."""
    if model_config.hf_config.model_type != _MODEL_TYPE or model_config.model_stage != "thinker":
        raise NotImplementedError("The Qwen3-Omni VeOmni adapter supports the Thinker stage only.")
    if getattr(model_config, "trainer_type", "policy_gradient") != "policy_gradient":
        raise NotImplementedError(
            "Qwen3-Omni Thinker with VeOmni supports policy_gradient training only; "
            "direct_preference batches do not provide the required response boundaries."
        )
    if engine_config.ulysses_parallel_size != 1:
        raise NotImplementedError("Qwen3-Omni Thinker with VeOmni requires ulysses_parallel_size=1.")
    if not model_config.use_remove_padding:
        raise NotImplementedError("Qwen3-Omni Thinker with VeOmni requires use_remove_padding=True.")
    from verl_omni.utils.config import resolve_lora_config

    # A resolver ValueError means LoRA was requested in some spelling; its flat-key
    # hint is a dead end where the flat key is refused too.
    veomni_lora_error = (
        "Qwen3-Omni Thinker with VeOmni supports full-parameter training only; "
        "LoRA ranks and lora_adapter_path are not supported."
    )
    try:
        lora_settings = resolve_lora_config(model_config)
    except ValueError as e:
        raise NotImplementedError(veomni_lora_error) from e
    if lora_settings.enabled:
        raise NotImplementedError(veomni_lora_error)

    from verl.workers.engine.veomni.utils import MOE_PARAM_HANDERS

    patch_veomni_causal_mask_kwargs()
    MOE_PARAM_HANDERS[_MODEL_TYPE] = map_qwen3_omni_moe_param


def prepare_inputs(model_inputs: dict, micro_batch: TensorDict, model_config) -> dict:
    """Add masks for prompt placeholders, retaining response token embeddings."""
    features = model_inputs.get("input_features")
    if features is not None:
        feature_mask = model_inputs.get("feature_attention_mask")
        if features.ndim != 3 or feature_mask is None or feature_mask.shape != (features.shape[0], features.shape[2]):
            raise ValueError(
                "Qwen3-Omni VeOmni expects HF input_features (num_audios, mel_bins, frames) "
                "and feature_attention_mask (num_audios, frames)."
            )
        # Same packing as veomni.data.data_transform: discard padded mel frames,
        # keep clip order, and provide lengths to the generated audio encoder.
        feature_mask = feature_mask.to(device=features.device, dtype=torch.bool)
        lengths = feature_mask.sum(-1)
        model_inputs["input_features"] = features.transpose(1, 2)[feature_mask].contiguous()
        model_inputs["audio_feature_lengths"] = lengths[lengths > 0]
        model_inputs.pop("feature_attention_mask")
        if model_inputs["input_features"].shape[0] == 0:
            model_inputs.pop("input_features")
            model_inputs.pop("audio_feature_lengths")
    available = {modality for modality, key in _MODALITY_TENSOR_KEYS.items() if model_inputs.get(key) is not None}
    prompt_mask = _build_prompt_region_mask(micro_batch, model_inputs["input_ids"].size(-1))
    if prompt_mask is None:
        raise ValueError("Qwen3-Omni VeOmni requires jagged input_ids and response_mask to locate prompt placeholders.")
    model_inputs.update(
        build_modality_masks(model_inputs["input_ids"], model_config.hf_config, available, prompt_mask=prompt_mask)
    )
    return model_inputs


def _build_prompt_region_mask(
    micro_batch: TensorDict,
    packed_length: int,
) -> torch.Tensor | None:
    """Mark the prompt half of every packed sequence, ``(1, packed_length)``.

    Args:
        micro_batch: the packed batch. ``input_ids`` is jagged over
            ``prompt + response`` and ``response_mask`` is jagged over
            ``response`` alone, so their offsets give both lengths.
        packed_length: width of ``model_inputs["input_ids"]``, i.e. ``total_nnz``
            plus any right pad added after packing.

    Returns:
        The boolean mask, or ``None`` when the batch is not jagged or carries no
        ``response_mask`` (e.g. a pure-inference call), which the training adapter
        rejects because prompt placeholders cannot be located safely.
    """

    input_ids = micro_batch.get("input_ids", None)
    response_mask = micro_batch.get("response_mask", None)
    if input_ids is None or response_mask is None:
        return None
    if not input_ids.is_nested or not response_mask.is_nested:
        return None

    seq_offsets = input_ids.offsets().to(torch.long)
    response_offsets = response_mask.offsets().to(device=seq_offsets.device, dtype=torch.long)
    batch_size = seq_offsets.numel() - 1
    if batch_size < 1 or response_offsets.numel() - 1 != batch_size:
        return None

    # Absolute end of each prompt = sequence end - response length.
    prompt_ends = seq_offsets[1:] - response_offsets.diff()

    positions = torch.arange(packed_length, device=seq_offsets.device)
    # Which sequence each packed position belongs to. Positions in the trailing
    # pad land at ``batch_size`` and are dropped by ``in_batch``. Everything
    # stays in tensor-land so this costs no device sync.
    sequence_index = torch.searchsorted(seq_offsets[1:].contiguous(), positions, right=True)
    in_batch = sequence_index < batch_size
    return (in_batch & (positions < prompt_ends[sequence_index.clamp(max=batch_size - 1)])).unsqueeze(0)
