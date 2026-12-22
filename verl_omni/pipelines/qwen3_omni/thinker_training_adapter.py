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
"""Qwen3-Omni Thinker training adapter.

Implements ``OmniModelBase`` for thinker-stage training of
Qwen3-Omni: sub-module stripping, forward redirection,
processor/tokenizer configuration, and LoRA key normalization for
vLLM-Omni weight sync.
"""

import json
import logging
import os
from typing import Any

import numpy as np
import torch

from verl_omni.pipelines.model_base import OmniModelBase

logger = logging.getLogger(__name__)


@OmniModelBase.register("Qwen3OmniMoeForConditionalGeneration", stage="thinker")
class Qwen3OmniThinkerAdapter(OmniModelBase):
    """Thinker-stage training adapter for Qwen3-Omni.

    Handles model setup that is required before verl's FSDP engine
    loads and wraps the model: sub-module stripping, forward redirection
    to the thinker component, and processor/tokenizer configuration.
    """

    supports_proximal_anchor_reuse = True

    @classmethod
    def setup_veomni(cls, model_config, engine_config) -> None:
        from .veomni import setup_backend

        setup_backend(model_config, engine_config)

    @classmethod
    def prepare_veomni_inputs(cls, model_inputs, micro_batch, model_config) -> dict:
        from .veomni import prepare_inputs

        return prepare_inputs(model_inputs, micro_batch, model_config)

    @classmethod
    def get_veomni_loss_module(cls, module: torch.nn.Module) -> torch.nn.Module:
        """The speech model delegates the forward and its loss to the Thinker."""
        return module.thinker

    @classmethod
    def configure_veomni_trainable_params(cls, module, model_config) -> None:
        from .veomni import freeze_modality_towers, validate_thinker_only

        validate_thinker_only(module, cls.get_strip_modules(model_config))
        overrides = getattr(model_config, "override_config", None) or {}
        frozen = freeze_modality_towers(
            module,
            freeze_vision=overrides.get("freeze_vision_tower", True),
            freeze_audio=overrides.get("freeze_audio_tower", True),
        )
        logger.info("Frozen Qwen3-Omni modality towers before optimizer creation: %s", frozen)

    @classmethod
    def get_strip_modules(cls, model_config) -> list[str]:
        return ["talker", "code2wav", "code_predictor"]

    @classmethod
    def prepare_megatron_config(cls, model_config, engine_config):
        """Validate the Thinker BSHD path and expose its nested text config."""
        experts_impl = (getattr(model_config, "override_config", None) or {}).get("experts_implementation")
        if experts_impl in {"ascend_grouped_mm", "grouped_mm", "frozen_grouped_mm"}:
            raise ValueError(f"{experts_impl} requires the FSDP or FSDP2 engine for Qwen3-Omni Thinker.")

        from .megatron_inputs import prepare_qwen3_omni_megatron_config

        return prepare_qwen3_omni_megatron_config(model_config, engine_config)

    @classmethod
    def get_megatron_forward(cls):
        """Select the direct Thinker BSHD forward without eager Megatron imports."""
        from .megatron_inputs import qwen3_omni_forward_model_engine

        return qwen3_omni_forward_model_engine

    @classmethod
    def register_true_on_policy_implementations(cls) -> dict[str, str]:
        from verl_omni.models.transformers.qwen3_omni import (
            register_hub_fa3_attention,
            register_vllm_fused_moe_experts,
        )

        return {
            "attn_implementation": register_hub_fa3_attention(),
            "experts_implementation": register_vllm_fused_moe_experts(),
        }

    @classmethod
    def configure_model(cls, module, model_config):
        """Strip non-training stages, redirect forward to thinker, and give the true on-policy actor exact M-RoPE.

        Args:
            module: The loaded Qwen3-Omni model before FSDP wrapping.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured module with talker/codec stripped and
            forward/embedding accessors redirected to thinker.
        """
        module = super().configure_model(module, model_config)
        overrides = getattr(model_config, "override_config", None) or {}
        if "freeze_vision_tower" in overrides or "freeze_audio_tower" in overrides:
            from .veomni import freeze_modality_towers

            freeze_modality_towers(
                module,
                freeze_vision=overrides.get("freeze_vision_tower", False),
                freeze_audio=overrides.get("freeze_audio_tower", False),
            )
        experts_impl = overrides.get("experts_implementation")
        if model_config.true_on_policy and experts_impl in {"ascend_grouped_mm", "grouped_mm", "frozen_grouped_mm"}:
            raise ValueError(f"true_on_policy is incompatible with experts_implementation={experts_impl!r}.")
        if experts_impl == "ascend_grouped_mm":
            from verl_omni.models.transformers.qwen3_omni import enable_ascend_grouped_mm, enable_ascend_rmsnorm_rope

            enable_ascend_grouped_mm(module.thinker.model)
            enable_ascend_rmsnorm_rope()
        elif experts_impl == "grouped_mm":
            from verl_omni.models.transformers.qwen3_omni import enable_grouped_mm

            enable_grouped_mm(module.thinker.model)
        elif experts_impl == "frozen_grouped_mm":
            from verl_omni.models.transformers.qwen3_omni import enable_frozen_grouped_mm

            enable_frozen_grouped_mm(module.thinker.model)
        module.forward = module.thinker.forward
        module.get_input_embeddings = module.thinker.get_input_embeddings
        module.set_input_embeddings = module.thinker.set_input_embeddings
        module._no_split_modules = ["Qwen3OmniMoeThinkerTextDecoderLayer"]
        if model_config.true_on_policy:
            from verl_omni.models.transformers.qwen3_omni import ExactMRotaryEmbedding

            module.thinker.model.rotary_emb = ExactMRotaryEmbedding.from_hf(module.thinker.model.rotary_emb)
        return module

    @classmethod
    def prepare_model_inputs(cls, model_inputs: dict[str, Any], micro_batch, model_config) -> dict[str, Any]:
        """Reject multimodal batches under true on-policy, which covers text-only prompts.

        Raises:
            ValueError: If ``true_on_policy`` is on and the batch carries image, video or audio features.
        """
        if model_config.true_on_policy:
            media_keys = sorted(model_inputs.keys() & {"pixel_values", "pixel_values_videos", "input_features"})
            if media_keys:
                raise ValueError(f"true_on_policy supports text-only prompts, got multimodal inputs {media_keys}.")
        return model_inputs

    @classmethod
    def configure_processor(cls, model_path: str, model_config) -> Any:
        """Load the Qwen3-Omni multimodal processor with RoPE + dedup helpers.

        Swaps ``processor.config`` to ``thinker_config`` (Qwen3-Omni nests
        multimodal settings under sub-configs). Binds ``get_rope_index`` and
        ``get_llm_pos_ids_for_vision`` (model methods the omni agent loop
        calls on the processor), and ``dedup_pad_tokens`` (collapses
        consecutive multimodal pad tokens before vLLM-Omni re-expands them).

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured processor with RoPE and dedup helpers bound.
        """
        import types

        from transformers import AutoConfig
        from transformers.models.qwen3_omni_moe import Qwen3OmniMoeThinkerForConditionalGeneration

        from verl_omni.pipelines.qwen3_omni.video_processor import Qwen3OmniVideoProcessor

        processor = Qwen3OmniVideoProcessor.from_pretrained(
            model_path, trust_remote_code=model_config.trust_remote_code
        )
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)

        processor.config = config.thinker_config
        processor.spatial_merge_size = config.thinker_config.vision_config.spatial_merge_size
        processor.config.vision_start_token_id = config.talker_config.vision_start_token_id

        model_cls = Qwen3OmniMoeThinkerForConditionalGeneration

        # Cast to int64: HF returns float32, FSDP would otherwise bf16-round positions.
        def _get_rope_index_long(self, *args, **kwargs):
            vision_position_ids, deltas = model_cls.get_rope_index(self, *args, **kwargs)
            return vision_position_ids.long(), deltas

        processor.get_rope_index = types.MethodType(_get_rope_index_long, processor)
        processor.get_llm_pos_ids_for_vision = types.MethodType(model_cls.get_llm_pos_ids_for_vision, processor)

        # Provide audio lengths to verl's generic V1 agent loop via get_rope_index_kwargs.
        def _get_rope_index_kwargs(multi_modal_inputs: dict) -> dict:
            result = {}
            seconds = multi_modal_inputs.get("video_second_per_grid")
            if seconds is not None:
                result["second_per_grids"] = seconds
            feature_attention_mask = multi_modal_inputs.get("feature_attention_mask")
            if feature_attention_mask is not None:
                result["audio_seqlens"] = feature_attention_mask.sum(-1)
            return result

        processor.get_rope_index_kwargs = _get_rope_index_kwargs

        # Collapse consecutive multimodal pad tokens before vLLM-Omni re-expands
        # them (token-IDs path still unfixed: https://github.com/vllm-project/vllm/issues/33672);
        # mirrors verl's qwen2_5_vl_dedup_image_tokens.
        def _dedup_pad_tokens(self, prompt_ids: list[int]) -> list[int]:
            tokenizer = getattr(self, "tokenizer", None)
            if tokenizer is None:
                return prompt_ids
            pad_ids: set[int] = set()
            for tok_attr in ("image_token", "video_token", "audio_token"):
                tok = getattr(self, tok_attr, None)
                if tok is None:
                    continue
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok)
                except Exception:
                    continue
                if tid is None or tid == getattr(tokenizer, "unk_token_id", None):
                    continue
                pad_ids.add(int(tid))
            if not pad_ids:
                return prompt_ids
            arr = np.asarray(prompt_ids, dtype=np.int64)
            if arr.size == 0:
                return prompt_ids
            is_pad = np.isin(arr, list(pad_ids))
            keep = np.ones(arr.size, dtype=bool)
            same_as_prev = is_pad[1:] & is_pad[:-1] & (arr[1:] == arr[:-1])
            keep[1:] &= ~same_as_prev
            return arr[keep].tolist()

        processor.dedup_pad_tokens = types.MethodType(_dedup_pad_tokens, processor)
        return processor

    @classmethod
    def configure_tokenizer(cls, model_path: str, model_config) -> Any:
        """Load the tokenizer with chat template from ``chat_template.json``.

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured tokenizer with ``chat_template`` loaded from
            ``chat_template.json``.
        """
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)
        chat_template_path = os.path.join(model_path, "chat_template.json")
        if not os.path.isfile(chat_template_path):
            raise FileNotFoundError(
                f"Qwen3-Omni chat template not found at {chat_template_path}. "
                f"Ensure the model checkpoint includes chat_template.json."
            )
        with open(chat_template_path) as f:
            tokenizer.chat_template = json.load(f)["chat_template"]
        return tokenizer
