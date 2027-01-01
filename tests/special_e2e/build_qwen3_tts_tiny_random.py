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
"""Build a tiny random 16-codebook Qwen3-TTS checkpoint fully offline."""

import argparse
import copy
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.trainers import BpeTrainer
from transformers import EncodecFeatureExtractor, Qwen2TokenizerFast

# The qwen3-tts pipeline wraps the rope registry before qwen_tts loads.
import verl_omni.pipelines.qwen3_tts  # noqa: F401

try:
    from tests.special_e2e.checkpoint_publish import publish_checkpoint_atomically
except ImportError:
    from checkpoint_publish import publish_checkpoint_atomically

_EXTRA_SPECIAL_TOKENS = {
    "image_token": "<|image_pad|>",
    "audio_token": "<|audio_pad|>",
    "video_token": "<|video_pad|>",
    "vision_bos_token": "<|vision_start|>",
    "vision_eos_token": "<|vision_end|>",
    "audio_bos_token": "<|audio_start|>",
    "audio_eos_token": "<|audio_end|>",
}

_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<tts_pad>",
    "<tts_text_bos>",
    "<tts_text_eod>",
    "<tts_text_bos_single>",
]

_CODEC_LANGUAGE_IDS = {
    "chinese": 2055,
    "english": 2050,
    "french": 2061,
    "german": 2053,
    "italian": 2070,
    "japanese": 2058,
    "korean": 2064,
    "portuguese": 2071,
    "russian": 2069,
    "spanish": 2054,
}

_GENERATION_CONFIG = {
    "do_sample": True,
    "repetition_penalty": 1.05,
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 50,
    "subtalker_dosample": True,
    "subtalker_temperature": 0.9,
    "subtalker_top_p": 1.0,
    "subtalker_top_k": 50,
    "max_new_tokens": 8192,
}

_PREPROCESSOR_CONFIG = {
    "padding_side": "left",
    "padding_value": 0.0,
    "processor_class": "Qwen3TTSProcessor",
    "return_attention_mask": True,
}

_SPEECH_TOKENIZER_CONFIGURATION = {
    "framework": "pytorch",
    "task": "feature-extraction",
    "allow_remote": True,
}

_SPEAKER_ENCODER_CONFIG = {
    "enc_dim": 128,
    "mel_dim": 128,
    "sample_rate": 24000,
    "enc_channels": [16, 16, 16, 16, 48],
    "enc_kernel_sizes": [5, 3, 3, 3, 1],
    "enc_dilations": [1, 2, 3, 4, 1],
    "enc_attention_channels": 8,
    "enc_res2net_scale": 4,
    "enc_se_channels": 8,
}


def _save_model(model, output_dir: Path) -> None:
    state_dict = {name: tensor.detach().cpu().contiguous().clone() for name, tensor in model.state_dict().items()}
    save_file(state_dict, output_dir / "model.safetensors", metadata={"format": "pt"})


def _scaled_mrope_section(section: list[int], head_dim: int) -> list[int]:
    target = head_dim // 2
    total = sum(section)
    scaled = [value * target // total for value in section]
    scaled[-1] += target - sum(scaled)
    return scaled


def _build_tiny_tokenizer(*, vocab_size: int = 2048) -> Qwen2TokenizerFast:
    """Train a tiny byte-level BPE tokenizer preserving Qwen3-TTS prompt framing."""
    backend = Tokenizer(BPE())
    backend.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=_SPECIAL_TOKENS,
        initial_alphabet=ByteLevelPreTokenizer.alphabet(),
    )
    corpus = [
        "assistant\n" * 16,
        "user\n" * 8,
        "system\n" * 8,
        "Please read this sentence at a calm and steady pace.",
        "A short speech sample checks the complete training path.",
        "Clear pronunciation makes this audio easy to inspect.",
        "The weather is pleasant and the morning train is on time.",
        "Four simple prompts are enough for one smoke-test batch.",
        "This second batch verifies another optimizer update.",
        "Generated speech is decoded before the reward is computed.",
        "The final checkpoint confirms that training completed.",
        "This is fixed validation sample one two three four.",
    ]
    backend.train_from_iterator(corpus, trainer=trainer)
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=backend,
        bos_token=None,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token=None,
        model_max_length=131072,
        extra_special_tokens=_EXTRA_SPECIAL_TOKENS,
    )
    prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    trailer_ids = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
    if len(prefix_ids) != 3 or len(trailer_ids) != 5:
        raise RuntimeError(
            f"Unexpected Qwen3-TTS prompt framing token lengths: prefix={len(prefix_ids)}, trailer={len(trailer_ids)}"
        )
    return tokenizer


def _build_tiny_model_config_dict(tokenizer: Qwen2TokenizerFast) -> dict:
    head_dim = 64
    hidden_size = 128
    # vllm-omni's Qwen3-TTS stage-0 pipeline hardcodes stop_token_ids=[2150],
    # so the tiny model keeps the canonical 12Hz codec control IDs inside [2048, 3072).
    talker_config = {
        "model_type": "qwen3_tts_talker",
        "code_predictor_config": {
            "model_type": "qwen3_tts_talker_code_predictor",
            "vocab_size": 2048,
            "hidden_size": hidden_size,
            "intermediate_size": 256,
            "head_dim": head_dim,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "num_code_groups": 16,
            "max_position_embeddings": 512,
            "layer_types": ["full_attention"],
            "pad_token_id": None,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "use_cache": True,
        },
        "hidden_size": hidden_size,
        "intermediate_size": 256,
        "head_dim": head_dim,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 2,
        "num_code_groups": 16,
        "vocab_size": 3072,
        "text_hidden_size": 16,
        "text_vocab_size": len(tokenizer),
        "max_position_embeddings": 2048,
        "position_id_per_seconds": 13,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "rope_scaling": {
            "interleaved": True,
            "mrope_section": _scaled_mrope_section([24, 20, 20], head_dim),
            "rope_type": "default",
            "type": "default",
        },
        "codec_pad_id": 2148,
        "codec_bos_id": 2149,
        "codec_eos_token_id": 2150,
        "codec_think_id": 2154,
        "codec_nothink_id": 2155,
        "codec_think_bos_id": 2156,
        "codec_think_eos_id": 2157,
        "codec_language_id": dict(_CODEC_LANGUAGE_IDS),
        "spk_id": {},
        "spk_is_dialect": {},
        "use_cache": True,
    }
    return {
        "architectures": ["Qwen3TTSForConditionalGeneration"],
        "model_type": "qwen3_tts",
        "dtype": "bfloat16",
        "talker_config": talker_config,
        "speaker_encoder_config": dict(_SPEAKER_ENCODER_CONFIG),
        "tokenizer_type": "qwen3_tts_tokenizer_12hz",
        "tts_model_size": "tiny",
        "tts_model_type": "base",
        "im_start_token_id": int(tokenizer.convert_tokens_to_ids("<|im_start|>")),
        "im_end_token_id": int(tokenizer.convert_tokens_to_ids("<|im_end|>")),
        "tts_pad_token_id": int(tokenizer.convert_tokens_to_ids("<tts_pad>")),
        "tts_bos_token_id": int(tokenizer.convert_tokens_to_ids("<tts_text_bos>")),
        "tts_eos_token_id": int(tokenizer.convert_tokens_to_ids("<tts_text_eod>")),
    }


def _build_tiny_speech_tokenizer_config_dict() -> dict:
    return {
        "architectures": ["Qwen3TTSTokenizerV2Model"],
        "model_type": "qwen3_tts_tokenizer_12hz",
        "dtype": "bfloat16",
        "input_sample_rate": 24000,
        "output_sample_rate": 24000,
        "encode_downsample_rate": 1920,
        "decode_upsample_rate": 1920,
        "encoder_valid_num_quantizers": 16,
        "decoder_config": {
            "codebook_dim": 32,
            "codebook_size": 2048,
            "decoder_dim": 32,
            "head_dim": 64,
            "hidden_act": "silu",
            "hidden_size": 128,
            "intermediate_size": 256,
            "latent_dim": 128,
            "layer_scale_initial_scale": 0.01,
            "max_position_embeddings": 2048,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_key_value_heads": 2,
            "num_quantizers": 16,
            "num_semantic_quantizers": 1,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000,
            "semantic_codebook_size": 2048,
            "sliding_window": 72,
            "upsample_rates": [8, 5, 4, 3],
            "upsampling_ratios": [2, 2],
            "vector_quantization_hidden_dimension": 16,
        },
        "encoder_config": {
            "model_type": "mimi",
            "audio_channels": 1,
            "codebook_dim": 16,
            "codebook_size": 2048,
            "compress": 2,
            "dilation_growth_rate": 2,
            "head_dim": 64,
            "hidden_act": "gelu",
            "hidden_size": 128,
            "intermediate_size": 256,
            "kernel_size": 7,
            "last_kernel_size": 3,
            "layer_scale_initial_scale": 0.01,
            "max_position_embeddings": 2048,
            "norm_eps": 1e-5,
            "num_attention_heads": 2,
            "num_filters": 4,
            "num_hidden_layers": 1,
            "num_key_value_heads": 2,
            "num_quantizers": 16,
            "num_residual_layers": 1,
            "num_semantic_quantizers": 1,
            "pad_mode": "constant",
            "residual_kernel_size": 3,
            "rope_theta": 10000.0,
            "sampling_rate": 24000,
            "sliding_window": 250,
            "trim_right_ratio": 1.0,
            "upsample_groups": 128,
            "upsampling_ratios": [8, 6, 5, 4],
            "use_cache": False,
            "use_causal_conv": True,
            "use_conv_shortcut": False,
            "use_streaming": False,
            "vector_quantization_hidden_dimension": 16,
        },
    }


def build(output_dir: Path, seed: int = 42) -> Path:
    """Build and atomically publish a tiny random 16-codebook Qwen3-TTS checkpoint offline."""
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

    torch.manual_seed(seed)

    text_tokenizer = _build_tiny_tokenizer()
    model_config_dict = _build_tiny_model_config_dict(text_tokenizer)
    model_config = Qwen3TTSConfig.from_dict(copy.deepcopy(model_config_dict))
    model = Qwen3TTSForConditionalGeneration(model_config).to(torch.bfloat16)

    speech_tokenizer_config_dict = _build_tiny_speech_tokenizer_config_dict()
    speech_tokenizer_config = Qwen3TTSTokenizerV2Config.from_dict(copy.deepcopy(speech_tokenizer_config_dict))
    speech_tokenizer = Qwen3TTSTokenizerV2Model(speech_tokenizer_config).to(torch.bfloat16)
    feature_extractor = EncodecFeatureExtractor(sampling_rate=24000)

    def _populate(staging_dir: Path) -> None:
        _save_model(model, staging_dir)
        # Write the raw dicts directly: Transformers 5 PretrainedConfig.to_dict() rewrites
        # rope_scaling to rope_parameters and injects model_type into speaker_encoder_config.
        (staging_dir / "config.json").write_text(json.dumps(model_config_dict, indent=2) + "\n", encoding="utf-8")
        text_tokenizer.save_pretrained(staging_dir)
        (staging_dir / "generation_config.json").write_text(
            json.dumps(_GENERATION_CONFIG, indent=2) + "\n", encoding="utf-8"
        )
        (staging_dir / "preprocessor_config.json").write_text(
            json.dumps(_PREPROCESSOR_CONFIG, indent=2) + "\n", encoding="utf-8"
        )

        tokenizer_output = staging_dir / "speech_tokenizer"
        tokenizer_output.mkdir(exist_ok=True)
        _save_model(speech_tokenizer, tokenizer_output)
        (tokenizer_output / "config.json").write_text(
            json.dumps(speech_tokenizer_config_dict, indent=2) + "\n", encoding="utf-8"
        )
        feature_extractor.save_pretrained(tokenizer_output)
        (tokenizer_output / "configuration.json").write_text(
            json.dumps(_SPEECH_TOKENIZER_CONFIGURATION) + "\n", encoding="utf-8"
        )

    return publish_checkpoint_atomically(
        output_dir,
        _populate,
        force=True,
        publish_last=("speech_tokenizer/config.json", "config.json"),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(build(args.output_dir, args.seed))


if __name__ == "__main__":
    main()
