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
"""Qwen3-TTS talker actor adapter."""

# TODO: Use native Transformers Qwen3-TTS support when it becomes available.

import logging
import os
import types
from collections.abc import Mapping
from typing import Any

import torch
from transformers import AutoModelForTextToWaveform
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.model_base import OmniModelBase
from verl_omni.pipelines.qwen3_tts.rollout_utils import QWEN3_TTS_REPLAY_KEY
from verl_omni.pipelines.qwen3_tts.talker_forward import (
    load_speaker_xvector,
    require_auto_language,
    tts_actor_logits,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _speaker_embedding(model, batch_size, device, dtype):
    return model._verl_tts_speaker_embedding.to(device=device, dtype=dtype).expand(batch_size, -1)


def _qwen3_tts_forward(
    self,
    input_ids=None,
    tts_text_ids=None,
    tts_audio_codes=None,
    tts_sample_offsets=None,
    tts_prompt_lens=None,
    tts_response_lens=None,
    **kwargs,
):
    from transformers.modeling_outputs import CausalLMOutputWithPast

    required_inputs = (input_ids, tts_text_ids, tts_audio_codes, tts_sample_offsets, tts_prompt_lens, tts_response_lens)
    if any(value is None for value in required_inputs):
        raise RuntimeError("Qwen3-TTS forward is missing exact rollout codec fields.")
    batch_size = tts_prompt_lens.shape[0]
    logger.info("Qwen3-TTS talker micro-batch packed %d samples (%d tokens)", batch_size, input_ids.shape[1])
    speaker = _speaker_embedding(self, batch_size, input_ids.device, next(self.talker.parameters()).dtype)
    return CausalLMOutputWithPast(
        logits=tts_actor_logits(
            self,
            input_ids,
            tts_text_ids,
            tts_audio_codes,
            tts_sample_offsets,
            tts_prompt_lens,
            tts_response_lens,
            speaker,
        )
    )


def _get_input_embeddings(self):
    return self.talker.model.codec_embedding


def _set_input_embeddings(self, value):
    self.talker.model.codec_embedding = value


@OmniModelBase.register("Qwen3TTSForConditionalGeneration", stage="talker")
class Qwen3TTSTalkerAdapter(OmniModelBase):
    auto_model_class = AutoModelForTextToWaveform

    @classmethod
    def register_auto_classes(cls) -> None:
        from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
        from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
        from transformers import AutoConfig, AutoModelForTextToWaveform

        AutoConfig.register("qwen3_tts", Qwen3TTSConfig, exist_ok=True)
        AutoModelForTextToWaveform.register(
            Qwen3TTSConfig,
            Qwen3TTSForConditionalGeneration,
            exist_ok=True,
        )

    @classmethod
    def get_strip_modules(cls, model_config):
        return ["speaker_encoder", "speech_tokenizer", "code2wav"]

    @classmethod
    def configure_model(cls, module, model_config):
        speaker_path = model_config.override_config.get("tts_spk_embed_path")
        if not speaker_path:
            raise ValueError("Qwen3-TTS GRPO requires tts_spk_embed_path for the validated non-streaming replay.")
        language = require_auto_language(model_config.override_config.get("tts_language"))
        module = super().configure_model(module, model_config)
        speaker_config = module.config.speaker_encoder_config
        if "dtype" in vars(speaker_config):
            # Transformers injects this runtime field, but the pinned speaker
            # config omits it from its defaults and cannot serialize its diff.
            delattr(speaker_config, "dtype")
        module.config.tts_spk_embed_path = speaker_path
        module.config.tts_language = language
        module._verl_tts_speaker_embedding = load_speaker_xvector(speaker_path)
        module.forward = types.MethodType(_qwen3_tts_forward, module)
        module.get_input_embeddings = types.MethodType(_get_input_embeddings, module)
        module.set_input_embeddings = types.MethodType(_set_input_embeddings, module)
        module._no_split_modules = ["Qwen3TTSTalkerDecoderLayer", "Qwen3TTSDecoderLayer"]
        trainable = 0
        for name, parameter in module.named_parameters():
            parameter.requires_grad_(name.startswith(("talker.model.", "talker.codec_head.")))
            trainable += int(parameter.requires_grad)
        logger.info("Qwen3-TTS talker adapter enabled %d trainable parameter tensors", trainable)
        return module

    @classmethod
    def configure_processor(cls, model_path: str, model_config) -> Any:
        return None

    @classmethod
    def configure_tokenizer(cls, model_path: str, model_config):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)
        tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Qwen3-TTS tokenizer must define either pad_token_id or eos_token_id.")
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model_config.hf_config.talker_config.tie_word_embeddings = False
        return tokenizer

    @classmethod
    def prepare_model_inputs(cls, model_inputs, micro_batch, model_config):
        """Validate the replay payloads and append the packed-sample fields the forward reads.

        Raises:
            RuntimeError: If ``extra_fields`` or the jagged ``input_ids``/``prompts``/``responses`` of the
                micro-batch are missing or disagree.
            TypeError: If ``extra_fields`` or a replay payload is not a mapping.
            ValueError: If a text or codec payload has an invalid shape.
        """
        del model_config
        sample_extra_fields = tu.get(micro_batch, "extra_fields")
        if sample_extra_fields is None:
            raise RuntimeError(f"Qwen3-TTS actor inputs require the {QWEN3_TTS_REPLAY_KEY!r} replay payload.")
        if not isinstance(sample_extra_fields, list) or any(
            not isinstance(item, Mapping) for item in sample_extra_fields
        ):
            raise TypeError("Qwen3-TTS actor extra_fields must be a list of mappings.")
        input_ids, prompts, responses = (micro_batch[key] for key in ("input_ids", "prompts", "responses"))
        if not (input_ids.is_nested and prompts.is_nested and responses.is_nested):
            raise RuntimeError(
                "Qwen3-TTS actor inputs must be packed: input_ids, prompts and responses have to be jagged."
            )
        sample_offsets = input_ids.offsets()
        if len(sample_extra_fields) != sample_offsets.numel() - 1:
            raise RuntimeError("Qwen3-TTS actor extra_fields do not match the actor batch size.")
        if any(QWEN3_TTS_REPLAY_KEY not in item for item in sample_extra_fields):
            raise RuntimeError(f"Qwen3-TTS actor inputs require the {QWEN3_TTS_REPLAY_KEY!r} replay payload.")

        fields = [item[QWEN3_TTS_REPLAY_KEY] for item in sample_extra_fields]
        if any(not isinstance(item, Mapping) for item in fields):
            raise TypeError(f"Qwen3-TTS {QWEN3_TTS_REPLAY_KEY!r} must be a list of mappings.")
        if any("text_ids" not in item or "audio_codes" not in item for item in fields):
            raise RuntimeError("Qwen3-TTS replay payloads must contain text_ids and audio_codes.")

        device = model_inputs["input_ids"].device
        texts = [torch.as_tensor(item["text_ids"], dtype=torch.long, device=device).reshape(-1) for item in fields]
        codes = [torch.as_tensor(item["audio_codes"], dtype=torch.long, device=device) for item in fields]
        if any(item.numel() < 3 for item in texts):
            raise ValueError("Qwen3-TTS actor text fields must contain at least three prefix tokens.")
        if any(item.ndim != 2 or item.shape[-1] != 16 for item in codes):
            raise ValueError("Qwen3-TTS codec codes must have shape (frames, 16).")
        if any(item.shape[0] == 0 for item in codes):
            raise ValueError("Qwen3-TTS actor codec fields must contain at least one frame.")
        prompt_lens = prompts.offsets().diff()
        response_lens = responses.offsets().diff()
        if not torch.equal(sample_offsets.diff(), prompt_lens + response_lens):
            raise RuntimeError("Qwen3-TTS actor input_ids do not match the packed prompt and response lengths.")
        if any(prompt_len < 1 for prompt_len in prompt_lens.tolist()):
            raise RuntimeError("Qwen3-TTS actor prompts must contain at least one token.")
        if response_lens.tolist() != [item.shape[0] for item in codes]:
            raise RuntimeError("Qwen3-TTS replay payload frame counts do not match the actor response lengths.")
        model_inputs.update(
            {
                "tts_text_ids": texts,
                "tts_audio_codes": codes,
                "tts_sample_offsets": sample_offsets,
                "tts_prompt_lens": prompt_lens,
                "tts_response_lens": response_lens,
            }
        )
        return model_inputs
