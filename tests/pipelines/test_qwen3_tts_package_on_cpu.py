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
"""Check the pinned upstream qwen-tts TF5 source on the repository stack."""

import importlib.util
import json
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch


def _load_smoke_helper(filename: str):
    path = Path(__file__).parents[1] / f"special_e2e/{filename}.py"
    spec = importlib.util.spec_from_file_location(f"{filename}_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _tiny_tts_config():
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig

    predictor = {
        "vocab_size": 32,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "num_code_groups": 16,
        "layer_types": ["full_attention"],
        "pad_token_id": None,
    }
    talker = {
        "code_predictor_config": predictor,
        "vocab_size": 64,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 64,
        "num_code_groups": 16,
        "text_hidden_size": 8,
        "text_vocab_size": 80,
        "codec_eos_token_id": 50,
        "codec_nothink_id": 51,
        "codec_think_bos_id": 52,
        "codec_think_eos_id": 53,
        "codec_pad_id": 54,
        "codec_bos_id": 55,
        "spk_id": {},
        "codec_language_id": {},
        "rope_scaling": {
            "rope_type": "default",
            "type": "default",
            "mrope_section": [1, 1, 0],
            "interleaved": True,
        },
    }
    config = Qwen3TTSConfig(
        talker_config=talker,
        speaker_encoder_config={},
        tts_model_type="custom",
        tokenizer_type="12hz",
        tts_pad_token_id=60,
        tts_bos_token_id=61,
        tts_eos_token_id=62,
    )
    config.speaker_encoder_config.dtype = torch.float32
    return config


def test_smoke_speaker_dimension_matches_model_config(tmp_path):
    builder = _load_smoke_helper("create_dummy_qwen3_tts_grpo_data")
    model_config_path = tmp_path / "config.json"
    model_config_path.write_text(
        json.dumps(
            {
                "talker_config": {"hidden_size": 128},
                "speaker_encoder_config": {"enc_dim": 128},
            }
        ),
        encoding="utf-8",
    )

    assert builder._speaker_dimension(model_config_path) == 128

    model_config_path.write_text(
        json.dumps(
            {
                "talker_config": {"hidden_size": 128},
                "speaker_encoder_config": {"enc_dim": 1024},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="speaker encoder output must match"):
        builder._speaker_dimension(model_config_path)


def test_smoke_tiny_model_mrope_section_matches_head_dimension():
    builder = _load_smoke_helper("build_qwen3_tts_tiny_random")

    section = builder._scaled_mrope_section([24, 20, 20], head_dim=64)

    assert section == [12, 10, 10]
    assert sum(section) == 64 // 2


def test_qwen_tts_registers_and_runs_without_a_transformers_compatibility_layer(monkeypatch):
    import transformers
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from transformers import AutoConfig, AutoModelForTextToWaveform

    assert int(transformers.__version__.split(".", maxsplit=1)[0]) >= 5
    AutoConfig.register("qwen3_tts", Qwen3TTSConfig, exist_ok=True)
    AutoModelForTextToWaveform.register(
        Qwen3TTSConfig,
        Qwen3TTSForConditionalGeneration,
        exist_ok=True,
    )
    assert AutoConfig.for_model("qwen3_tts").__class__ is Qwen3TTSConfig
    assert AutoModelForTextToWaveform._model_mapping[Qwen3TTSConfig] is Qwen3TTSForConditionalGeneration

    config = _tiny_tts_config()
    model = Qwen3TTSForConditionalGeneration(config)
    output = model.talker(
        inputs_embeds=torch.randn(2, 5, 8),
        attention_mask=torch.ones(2, 5, dtype=torch.long),
        use_cache=False,
        output_hidden_states=False,
    )

    assert output.logits.shape == (2, 5, 64)

    import vllm_omni.platforms as platforms
    from vllm_omni.platforms.interface import UnspecifiedOmniPlatform

    monkeypatch.setattr(platforms, "_current_omni_platform", UnspecifiedOmniPlatform())
    from verl_omni.pipelines.qwen3_tts.talker_forward import (
        TalkerTokens,
        build_talker_batch,
        codec0_input_embeddings,
    )

    codes = torch.randint(1, 31, (3, 16), dtype=torch.long)
    batch = build_talker_batch(
        [torch.tensor([1, 2, 3])],
        [codes],
        TalkerTokens.from_config(model.config),
        sub_codebook_vocab=32,
    )
    embeddings = codec0_input_embeddings(model.talker, batch, torch.zeros(1, 8))
    assert embeddings.shape == (*batch.input_ids.shape[:2], 8)
    assert torch.isfinite(embeddings).all()

    from verl_omni.pipelines.qwen3_tts.talker_training_adapter import Qwen3TTSTalkerAdapter

    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        speaker_path = temp_path / "speaker.json"
        speaker_path.write_text(json.dumps([0.0] * 8), encoding="utf-8")
        configured = Qwen3TTSTalkerAdapter.configure_model(
            model,
            SimpleNamespace(
                use_remove_padding=True,
                override_config={"tts_spk_embed_path": str(speaker_path), "tts_language": "Auto"},
            ),
        )
        trainable_names = {name for name, parameter in configured.named_parameters() if parameter.requires_grad}
        assert trainable_names
        assert all(name.startswith(("talker.model.", "talker.codec_head.")) for name in trainable_names)
        assert any(not parameter.requires_grad for parameter in configured.parameters())
        assert configured.get_input_embeddings() is configured.talker.model.codec_embedding
        configured.config.save_pretrained(temp_path / "checkpoint_config")


@pytest.mark.parametrize("num_samples", [1, 3])
def test_packed_actor_logits_match_per_sample_forwards(tmp_path, num_samples):
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

    from verl_omni.pipelines.qwen3_tts.talker_training_adapter import Qwen3TTSTalkerAdapter

    torch.manual_seed(0)
    model = Qwen3TTSForConditionalGeneration(_tiny_tts_config()).eval()
    speaker_path = tmp_path / "speaker.json"
    speaker_path.write_text(json.dumps([0.1] * 8), encoding="utf-8")
    module = Qwen3TTSTalkerAdapter.configure_model(
        model,
        SimpleNamespace(
            use_remove_padding=True,
            override_config={"tts_spk_embed_path": str(speaker_path), "tts_language": "Auto"},
        ),
    )
    generator = torch.Generator().manual_seed(1)
    texts = [torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6, 7]), torch.tensor([8, 9, 10, 11, 12])]
    codes = [torch.randint(1, 31, (frames, 16), generator=generator) for frames in (3, 5, 4)]
    samples = list(zip(texts, codes, strict=True))[:num_samples]

    def actor_logits(batch):
        responses = [code[:, 0].tolist() for _, code in batch]
        # One prompt token per sample followed by its codec-0 response, then one static pad row.
        packed = [token for response in responses for token in (0, *response)] + [0]
        return module(
            input_ids=torch.tensor([packed]),
            tts_text_ids=[text for text, _ in batch],
            tts_audio_codes=[code for _, code in batch],
            tts_sample_offsets=torch.tensor(list(accumulate((1 + len(r) for r in responses), initial=0))),
            tts_prompt_lens=torch.ones(len(batch), dtype=torch.long),
            tts_response_lens=torch.tensor([len(r) for r in responses]),
        ).logits

    packed = actor_logits(samples)
    offsets = list(accumulate((1 + code.shape[0] for _, code in samples), initial=0))
    for index, sample in enumerate(samples):
        single = actor_logits([sample])
        response_len = sample[1].shape[0]
        torch.testing.assert_close(packed[0, offsets[index] : offsets[index] + response_len], single[0, :response_len])
    assert packed.shape == (1, offsets[-1] + 1, 64)
    assert packed[0, offsets[-1]].count_nonzero() == 0


def test_offline_qwen3_tts_builder_produces_loadable_16_codebook_checkpoint(tmp_path, monkeypatch):
    """Offline builder must satisfy qwen_tts, verl_omni, and vllm_omni contracts with zero Hub traffic."""
    import huggingface_hub
    import transformers.utils.hub as transformers_hub
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
    from transformers import AutoFeatureExtractor, AutoTokenizer
    from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import (
        Qwen3TTSConfig as VllmOmniQwen3TTSConfig,
    )
    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Config as VllmOmniTokenizerV2Config,
    )

    from verl_omni.pipelines.qwen3_tts.talker_forward import (
        TEXT_PROMPT_TRAILER_TOKENS,
        TalkerTokens,
        build_assistant_text,
        build_talker_batch,
        codec0_input_embeddings,
        codec0_logits,
        mask_codec0_logits,
    )
    from verl_omni.pipelines.qwen3_tts.talker_training_adapter import Qwen3TTSTalkerAdapter

    def _forbid_hub(*args, **kwargs):
        raise AssertionError("Offline Qwen3-TTS builder must not contact Hugging Face Hub.")

    for target, attr in (
        (huggingface_hub, "snapshot_download"),
        (huggingface_hub, "hf_hub_download"),
        (huggingface_hub.HfApi, "snapshot_download"),
        (huggingface_hub.HfApi, "hf_hub_download"),
        (transformers_hub, "snapshot_download"),
        (transformers_hub, "hf_hub_download"),
    ):
        monkeypatch.setattr(target, attr, _forbid_hub)

    builder = _load_smoke_helper("build_qwen3_tts_tiny_random")
    data_helper = _load_smoke_helper("create_dummy_qwen3_tts_grpo_data")
    output_dir = tmp_path / "tiny-random-qwen3-tts-16-codebooks"

    built_dir = builder.build(output_dir, seed=42)
    assert built_dir == output_dir

    raw_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert raw_config["architectures"] == ["Qwen3TTSForConditionalGeneration"]
    assert raw_config["talker_config"]["codec_eos_token_id"] == 2150
    assert raw_config["talker_config"]["spk_id"] == {}
    assert data_helper._speaker_dimension(output_dir / "config.json") == 128

    tokenizer = AutoTokenizer.from_pretrained(output_dir, trust_remote_code=True, use_fast=True)
    assert len(tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)) == 3
    assert len(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)) == (
        TEXT_PROMPT_TRAILER_TOKENS
    )
    sample_prompt = build_assistant_text("Please read this sentence at a calm and steady pace.")
    encoded = tokenizer.encode(sample_prompt, add_special_tokens=False)
    assert len(encoded) > 3 + TEXT_PROMPT_TRAILER_TOKENS

    vllm_model_cfg = VllmOmniQwen3TTSConfig.from_pretrained(output_dir, local_files_only=True)
    assert vllm_model_cfg.talker_config.codec_eos_token_id == 2150
    vllm_tok_cfg = VllmOmniTokenizerV2Config.from_pretrained(
        output_dir, subfolder="speech_tokenizer", local_files_only=True
    )
    assert vllm_tok_cfg.decoder_config.num_quantizers == 16
    assert vllm_tok_cfg.decoder_config.codebook_dim == 32

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        output_dir, subfolder="speech_tokenizer", local_files_only=True
    )
    assert feature_extractor.sampling_rate == 24000

    model = Qwen3TTSForConditionalGeneration.from_pretrained(output_dir, local_files_only=True)
    speech_tokenizer = Qwen3TTSTokenizerV2Model.from_pretrained(
        output_dir, subfolder="speech_tokenizer", local_files_only=True
    )
    assert speech_tokenizer.config.encoder_valid_num_quantizers == 16

    tokens = TalkerTokens.from_config(model.config)
    sub_vocab = model.config.talker_config.code_predictor_config.vocab_size
    codes = torch.randint(1, sub_vocab, (3, 16), dtype=torch.long)
    batch = build_talker_batch(
        [torch.tensor(encoded[:-TEXT_PROMPT_TRAILER_TOKENS], dtype=torch.long)],
        [codes],
        tokens,
        sub_codebook_vocab=sub_vocab,
    )
    speaker = torch.zeros(1, 128)
    embeddings = codec0_input_embeddings(model.talker, batch, speaker)
    assert embeddings.shape == (*batch.input_ids.shape[:2], 128)
    assert torch.isfinite(embeddings).all()
    logits = mask_codec0_logits(codec0_logits(model.talker, batch, speaker), sub_vocab, tokens.codec_eos)
    assert torch.isfinite(logits[0, :, tokens.codec_eos]).all()
    decoded = speech_tokenizer.decode(codes.unsqueeze(0))
    assert len(decoded.audio_values) == 1 and decoded.audio_values[0].numel() > 0
    assert torch.isfinite(decoded.audio_values[0]).all()

    speaker_path = tmp_path / "speaker.json"
    speaker_path.write_text(json.dumps([0.0] * 128), encoding="utf-8")
    configured = Qwen3TTSTalkerAdapter.configure_model(
        model,
        SimpleNamespace(
            use_remove_padding=True,
            override_config={"tts_spk_embed_path": str(speaker_path), "tts_language": "Auto"},
        ),
    )
    assert configured.config.talker_config.num_code_groups == 16
    configured_tok = Qwen3TTSTalkerAdapter.configure_tokenizer(
        str(output_dir),
        SimpleNamespace(trust_remote_code=True, hf_config=model.config),
    )
    assert configured_tok.chat_template is not None
    assert configured_tok.pad_token_id is not None
