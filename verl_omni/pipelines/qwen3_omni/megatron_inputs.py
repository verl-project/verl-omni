# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Qwen3-Omni Thinker inputs at verl's Megatron packed THD model-call boundary."""

from copy import copy, deepcopy
from typing import Callable

import torch
from verl.workers.engine.megatron.models.util import (
    build_vlm_attn_mask_thd,
    get_thd_quant_align_size,
    postprocess_thd_engine,
    preprocess_thd_engine,
)
from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model

_MULTIMODAL_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "video_second_per_grid",
    "input_features",
    "feature_attention_mask",
    "audio_feature_lengths",
)


def prepare_qwen3_omni_megatron_config(model_config, engine_config):
    """Validate Thinker support and return an isolated Megatron config view."""
    if model_config.hf_config.model_type != "qwen3_omni_moe" or model_config.model_stage != "thinker":
        raise ValueError("The Omni Megatron engine currently supports Qwen3-Omni Thinker only.")
    if getattr(getattr(model_config, "mtp", None), "enable", False):
        raise ValueError("Qwen3-Omni Megatron does not support MTP because the Thinker constructs M-RoPE.")
    if not engine_config.use_remove_padding:
        raise ValueError(
            "Qwen3-Omni Megatron only supports use_remove_padding=true: set "
            "actor_rollout_ref.model.use_remove_padding=true and "
            "actor_rollout_ref.actor.megatron.use_remove_padding=true."
        )
    if engine_config.use_fused_kernels:
        raise ValueError("Qwen3-Omni Megatron requires use_fused_kernels=false.")
    if engine_config.pipeline_model_parallel_size != 1 or engine_config.context_parallel_size != 1:
        raise ValueError("Qwen3-Omni Megatron packed THD forward currently requires PP=CP=1.")
    if getattr(engine_config, "dynamic_context_parallel", False):
        raise ValueError("Qwen3-Omni Megatron packed THD forward does not support dynamic CP.")
    if getattr(getattr(engine_config, "router_replay", None), "mode", "disabled") != "disabled":
        raise ValueError("Qwen3-Omni Megatron packed THD forward does not support router replay.")
    # Upstream module construction reads text_config.hidden_size even for
    # policy models. Keep this compatibility view private to the engine;
    # the worker/rollout retain the original nested Omni configuration.
    model_config = copy(model_config)
    model_config.hf_config = deepcopy(model_config.hf_config)
    model_config.hf_config.text_config = model_config.hf_config.thinker_config.text_config
    return model_config


def qwen3_omni_forward_model_engine(
    model,
    input_ids: torch.Tensor,
    multi_modal_inputs: dict,
    *,
    logits_processor: Callable | None = None,
    logits_processor_args: dict | None = None,
    pad_token_id: int,
    local_cp_size: int | None = None,
    pad_to_length_bucket: int | None = None,
    cp_layout: str = "zigzag",
):
    """Follow verl's THD forward with the dense VLM inputs the Thinker scatters its embeddings into.

    The model receives ``[batch, seq]`` ids padded to ``packed_seq_params`` with their bool keep
    mask, ``position_ids=None`` so the Thinker builds M-RoPE from the grids, and every present
    ``_MULTIMODAL_KEYS`` entry. Logits-processor arguments are packed and the outputs unpacked
    with the same ``packed_seq_params`` and THD helpers as verl's ``gptmodel_forward_model_engine``.
    MTP, fused kernels, PP>1 and CP>1 are rejected by ``prepare_qwen3_omni_megatron_config``.
    """
    if multi_modal_inputs.get("video_grid_thw") is not None and multi_modal_inputs.get("video_second_per_grid") is None:
        raise ValueError("Qwen3-Omni video requires video_second_per_grid for temporal M-RoPE.")
    unwrapped_model = unwrap_model(model)
    post_process = unwrapped_model.post_process
    batch_size = input_ids.shape[0]
    thd_kwargs = dict(
        quant_align_size=get_thd_quant_align_size(unwrapped_model.config),
        local_cp_size=local_cp_size,
        pad_to_length_bucket=pad_to_length_bucket,
        cp_layout=cp_layout,
    )
    # Only the packing metadata is consumed: the Thinker needs [batch, seq] rows to scatter
    # vision/audio embeddings into, padded the way postprocess_thd_engine slices the logits.
    packed_seq_params = preprocess_thd_engine(input_ids, pre_process=False, **thd_kwargs)[1]
    input_ids_dense, attention_mask = build_vlm_attn_mask_thd(
        input_ids, pad_token_id, packed_seq_params=packed_seq_params
    )

    model_kwargs = {
        key: multi_modal_inputs[key].to(input_ids.device)
        for key in _MULTIMODAL_KEYS
        if key in multi_modal_inputs and multi_modal_inputs[key] is not None
    }
    output_orig = model(
        input_ids=input_ids_dense,
        attention_mask=attention_mask,
        position_ids=None,
        packed_seq_params=packed_seq_params,
        **model_kwargs,
    )

    if post_process and logits_processor is not None:
        processor_args = {
            key: preprocess_thd_engine(value, pre_process=True, need_roll=(key == "label"), **thd_kwargs)[0]
            for key, value in (logits_processor_args or {}).items()
            if key not in ("loss_mask", "response_attention_mask")
        }
        output_dict = logits_processor(output_orig, **processor_args)
        return {
            key: postprocess_thd_engine(
                value,
                packed_seq_params,
                input_ids,
                batch_size,
                post_process=post_process,
                local_cp_size=local_cp_size,
                cp_layout=cp_layout,
            )
            for key, value in output_dict.items()
        }
    return postprocess_thd_engine(
        output_orig,
        packed_seq_params,
        input_ids,
        batch_size,
        post_process=post_process,
        local_cp_size=local_cp_size,
        cp_layout=cp_layout,
    )
