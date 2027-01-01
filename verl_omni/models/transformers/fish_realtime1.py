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

"""Train the Fish speech-conditioned text policy using the rollout encoder."""

from copy import deepcopy

from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel, Qwen3_5MoeTextRotaryEmbedding
from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig
from vllm_omni.model_executor.models.fish_realtime.audio_encoder import FishCausalAudioEncoder, precompute_freqs_cis


class FishTextRotaryEmbedding(Qwen3_5MoeTextRotaryEmbedding):
    def _apply(self, fn, recurse=True):
        def preserve_frequency(tensor):
            converted = fn(tensor)
            if converted.dtype != tensor.dtype:
                return tensor.to(device=converted.device)
            return converted

        return super()._apply(preserve_frequency, recurse=recurse)


class FishThinker(PreTrainedModel, GenerationMixin):
    """Preserve the checkpoint namespace so merged weights can be sent directly to vLLM-Omni."""

    config_class = FishOmniConfig
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _no_split_modules = ["Qwen3_5MoeDecoderLayer", "FishCausalAudioEncoder"]
    _keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    _is_stateful = True

    @classmethod
    def _can_set_experts_implementation(cls):
        return Qwen3_5MoeTextModel._can_set_experts_implementation()

    def __init__(self, config):
        config = deepcopy(config)
        super().__init__(config)
        if not config.is_thinker_only:
            raise ValueError("Expected a Fish Realtime1-Mini-Thinker checkpoint")
        text = config.text_config
        if text._attn_implementation is None:
            text._attn_implementation = config._attn_implementation
        if text._experts_implementation is None:
            text._experts_implementation = config._experts_implementation
        self.audio_encoder = FishCausalAudioEncoder(config.audio_encoder_config)
        self.model = nn.Module()
        self.model.language_model = Qwen3_5MoeTextModel(text)
        self.model.language_model.rotary_emb = FishTextRotaryEmbedding(text)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, FishCausalAudioEncoder) and module.pe_mode == "rope":
            module.freqs_cis = precompute_freqs_cis(
                module.max_source_positions, module.head_dim, base=getattr(module.config, "rope_base", 10000.0)
            ).to(module.conv2d1.weight.device)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def forward(
        self, input_ids, audio_frames=None, audio_lengths=None, attention_mask=None, position_ids=None, **kwargs
    ):
        embeddings = self.get_input_embeddings()(input_ids)
        mask = input_ids == self.config.audio_pad_token_id
        if audio_frames is not None:
            if audio_lengths is None:
                raise ValueError("Packed audio frames require audio_lengths")
            audio = self.audio_encoder(audio_frames.T.contiguous(), audio_lengths)
            if mask.sum() != audio.shape[0]:
                raise ValueError("Audio embeddings do not match expanded audio tokens")
            embeddings = embeddings.masked_scatter(mask.unsqueeze(-1), audio.to(embeddings))
        elif mask.any():
            raise ValueError("Missing audio for Fish prompt")
        elif self.audio_encoder.conv2d1.weight.requires_grad:
            frames = embeddings.new_zeros((self.audio_encoder.num_mel_bins, 1))
            audio = self.audio_encoder(frames, input_ids.new_ones(1))
            zero_audio_gradient = audio[:0].sum().to(embeddings)
            embeddings = embeddings + zero_audio_gradient
        outputs = self.model.language_model(
            inputs_embeds=embeddings, position_ids=position_ids, attention_mask=attention_mask, use_cache=False
        )
        return CausalLMOutputWithPast(logits=self.lm_head(outputs.last_hidden_state))
