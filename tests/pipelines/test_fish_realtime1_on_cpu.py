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

"""Exercise the Fish audio boundary without downloading a checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.decoders import Fuse
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from verl_omni.pipelines.model_base import OmniModelBase, OmniRolloutPipelineBase


@pytest.fixture
def processor():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"?": 0, "<|audio_pad|>": 1, "xx": 2}, unk_token="?")),
        additional_special_tokens=["<|audio_pad|>", "<|im_start|>", "<|im_end|>"],
    )
    tokenizer.backend_tokenizer.decoder = Fuse()
    config = SimpleNamespace(audio_pad_token_id=1, fish_audio_frontend={})
    adapter = OmniModelBase.get_class_by_name("FishOmniModel", "thinker")
    return adapter.configure_processor("", SimpleNamespace(tokenizer=tokenizer, hf_config=config))


def test_expand_replay_and_collapse(processor):
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    builder = create_continuous_token_builder(processor.tokenizer, hf_model_type="fish_omni", processor=processor)
    assert builder.supports_multimodal()
    clips = [np.zeros(16000, dtype=np.float32), np.ones(16640, dtype=np.float32)]
    inputs = processor("xx<|audio_pad|>xx<|audio_pad|>", audio=clips)
    assert inputs.audio_lengths.tolist() == [97, 101]
    assert inputs.audio_frames.shape == (198, 128)
    ids = inputs.input_ids[0].tolist()
    assert ids == [2] + [1] * 13 + [2] + [1] * 14
    assert processor.dedup_pad_tokens(ids + [2, 2]) == [2, 1, 2, 1, 2, 2]
    replay = processor(processor.tokenizer.decode(ids), audio=clips)
    assert replay.input_ids.eq(inputs.input_ids).all()


def test_processor_checkpoint_saves_tokenizer(processor, tmp_path):
    processor.save_pretrained(tmp_path)
    restored = PreTrainedTokenizerFast.from_pretrained(tmp_path)
    assert restored.convert_tokens_to_ids("<|audio_pad|>") == processor.audio_token_id


def test_misaligned_audio_fails(processor):
    with pytest.raises(ValueError, match="placeholder"):
        processor("xx<|audio_pad|>")
    with pytest.raises(ValueError, match="16 kHz"):
        processor("xx", sampling_rate=8000)


def test_single_text_stage():
    adapter = OmniRolloutPipelineBase.get_class("fish_omni_thinker")
    (stage,) = adapter.build_stage_configs()
    assert stage.final_output_type == "text"
    assert stage.requires_multimodal_data
    with pytest.raises(ValueError, match="pipeline mode"):
        adapter.build_stage_configs("full")


@pytest.fixture
def tiny_thinker():
    from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import FishOmniConfig

    adapter = OmniModelBase.get_class_by_name("FishOmniModel", "thinker")
    config = FishOmniConfig(
        audio_pad_token_id=1,
        eos_token_id=7,
        text_config=dict(
            vocab_size=16,
            hidden_size=32,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            pad_token_id=0,
            eos_token_id=7,
        ),
        audio_encoder_config=dict(
            d_model=16,
            encoder_layers=1,
            encoder_attention_heads=2,
            encoder_ffn_dim=32,
            downsample_hidden_size=4,
            output_dim=32,
            max_source_positions=128,
        ),
    )
    return adapter, config


def test_checkpoint_replay_and_trainability(tmp_path, tiny_thinker):
    import torch

    adapter, config = tiny_thinker
    model = adapter.auto_model_class.from_config(config).eval()
    model = adapter.configure_model(model, SimpleNamespace(override_config={}))
    inputs = dict(
        input_ids=torch.tensor([[2, 1, 1, 3]]), audio_frames=torch.randn(16, 128), audio_lengths=torch.tensor([16])
    )
    logits = model(**inputs).logits
    logits[0, -1].sum().backward()
    assert model.lm_head.weight.grad.abs().sum() > 0
    assert all(not p.requires_grad for p in model.audio_encoder.parameters())
    with pytest.raises(ValueError, match="Missing audio"):
        model(input_ids=inputs["input_ids"])
    model.save_pretrained(tmp_path)
    restored = adapter.auto_model_class.from_pretrained(pretrained_model_name_or_path=tmp_path, config=config)
    torch.testing.assert_close(restored(**inputs).logits, logits)
    for train_audio in (False, True):
        options = SimpleNamespace(override_config={"train_audio_encoder": train_audio})
        for candidate in (model, restored):
            adapter.configure_model(candidate, options)
            assert all(p.requires_grad == train_audio for p in candidate.audio_encoder.parameters())
            assert all(p.requires_grad for p in candidate.model.parameters())


def test_full_thinker_gradients(tiny_thinker):
    import torch

    adapter, config = tiny_thinker
    trainable = adapter.auto_model_class.from_config(config)
    trainable = adapter.configure_model(trainable, SimpleNamespace(override_config={"train_audio_encoder": True}))
    assert all(p.requires_grad for p in trainable.parameters())
    logits = trainable(
        input_ids=torch.tensor([[2, 1, 1, 3]]), audio_frames=torch.randn(16, 128), audio_lengths=torch.tensor([16])
    ).logits
    logits[0, -1].sum().backward()
    for layer in (trainable.audio_encoder.conv2d1, trainable.audio_encoder.proj2, trainable.lm_head):
        assert layer.weight.grad.abs().sum() > 0


def test_rollout_audio_frame_parity(processor):
    import torch
    from vllm_omni.model_executor.models.fish_realtime.processing import (
        FishRealtimeThinkerMultiModalProcessor,
        FishRealtimeThinkerProcessingInfo,
    )

    config = SimpleNamespace(fish_audio_frontend={})
    ctx = SimpleNamespace(get_hf_config=lambda _: config)
    rollout = SimpleNamespace(info=FishRealtimeThinkerProcessingInfo(ctx))
    for length, expected_frames, expected_tokens in ((16000, 97, 13), (16001, 101, 14)):
        clip = np.linspace(-0.5, 0.5, length, dtype=np.float32)
        actor = processor("xx<|audio_pad|>", audio=[clip])
        replay = FishRealtimeThinkerMultiModalProcessor._call_hf_processor(rollout, [2, 1], {"audios": [clip]}, {}, {})
        frames = replay.audio_feats_lengths.item()
        assert actor.audio_lengths.item() == frames == expected_frames
        assert actor.input_ids[0].tolist() == [2] + [1] * expected_tokens
        torch.testing.assert_close(actor.audio_frames, replay.audio_feats[0], rtol=0, atol=0)


def test_adapter_contract(processor, tiny_thinker, tmp_path):
    import torch
    from transformers import AutoConfig
    from vllm_omni.model_executor.models.fish_realtime.processing import FISH_REALTIME_THINKER_CHAT_TEMPLATE

    adapter, config = tiny_thinker
    adapter.register_auto_classes()
    assert isinstance(AutoConfig.for_model("fish_omni"), type(config))
    processor.save_pretrained(tmp_path)
    tokenizer = adapter.configure_tokenizer(tmp_path, config)
    assert tokenizer.chat_template == FISH_REALTIME_THINKER_CHAT_TEMPLATE
    inputs = {"input_ids": torch.tensor([[2, 3]])}
    assert adapter.prepare_model_inputs(inputs, inputs, config) is inputs
    with pytest.raises(ValueError, match="one sequence"):
        adapter.prepare_model_inputs(inputs, {"input_ids": torch.zeros(2, 3)}, config)


def test_rotary_precision_and_text_backends(tiny_thinker):
    import torch

    adapter, config = tiny_thinker
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = adapter.auto_model_class.from_config(config)
    assert model.model.language_model.config._attn_implementation == "eager"
    assert model.model.language_model.config._experts_implementation == "eager"
    adapter.configure_model(model, SimpleNamespace(override_config={}))
    rotary = model.model.language_model.rotary_emb
    expected = rotary.inv_freq.clone()
    assert not torch.equal(expected, expected.bfloat16().float())
    model.to(torch.bfloat16)
    assert model.lm_head.weight.dtype == torch.bfloat16
    for frequency in (rotary.inv_freq, rotary.original_inv_freq):
        torch.testing.assert_close(frequency, expected, rtol=0, atol=0)


def test_direct_checkpoint_audio_rope(tiny_thinker, tmp_path):
    import torch

    adapter, config = tiny_thinker
    model = adapter.auto_model_class.from_config(config)
    model.save_pretrained(tmp_path)
    restored = type(model).from_pretrained(tmp_path, config=config, dtype=torch.bfloat16)
    expected = model.model.language_model.rotary_emb.inv_freq
    torch.testing.assert_close(restored.model.language_model.rotary_emb.inv_freq, expected, rtol=0, atol=0)
    torch.testing.assert_close(restored.audio_encoder.freqs_cis, model.audio_encoder.freqs_cis, rtol=0, atol=0)


def test_text_only_audio_gradient(tiny_thinker):
    import torch

    adapter, config = tiny_thinker
    model = adapter.auto_model_class.from_config(config).eval()
    frozen = SimpleNamespace(override_config={})
    full = SimpleNamespace(override_config={"train_audio_encoder": True})
    assert adapter.get_fsdp_ignored_module_names(frozen) == ["audio_encoder"]
    assert adapter.get_fsdp_ignored_module_names(full) == []
    ids = torch.tensor([[2, 3, 4]])
    adapter.configure_model(model, frozen)
    expected = model(input_ids=ids).logits.detach()
    adapter.configure_model(model, full)
    logits = model(input_ids=ids).logits
    torch.testing.assert_close(logits, expected)
    logits.sum().backward()
    for param in model.audio_encoder.parameters():
        assert param.grad is not None
        assert torch.count_nonzero(param.grad) == 0


def test_explicit_text_backends_take_precedence(tiny_thinker):
    adapter, config = tiny_thinker
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    config.text_config._attn_implementation = "eager"
    config.text_config._experts_implementation = "eager"
    model = adapter.auto_model_class.from_config(config)
    assert model.model.language_model.config._attn_implementation == "eager"
    assert model.model.language_model.config._experts_implementation == "eager"


def test_reused_config_inherits_current_backends(tiny_thinker):
    adapter, config = tiny_thinker
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    first = adapter.auto_model_class.from_config(config)
    config._attn_implementation = "sdpa"
    config._experts_implementation = "grouped_mm"
    second = adapter.auto_model_class.from_config(config)
    assert first.model.language_model.config._attn_implementation == "eager"
    assert first.model.language_model.config._experts_implementation == "eager"
    assert second.model.language_model.config._attn_implementation == "sdpa"
    assert second.model.language_model.config._experts_implementation == "grouped_mm"
