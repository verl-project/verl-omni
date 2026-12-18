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
"""Regression for first-action EOS in native Talker rollout and replay."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTalkerConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeTalkerForConditionalGeneration

path = Path(__file__).parents[2] / "examples/grpo_trainer/qwen3_omni/talker_reference/codec0.py"
spec = importlib.util.spec_from_file_location("native_talker_reference", path)
assert spec is not None and spec.loader is not None
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


class ConstantModel(torch.nn.Module):
    def forward(self, inputs_embeds, **kwargs):
        return SimpleNamespace(last_hidden_state=inputs_embeds, past_key_values=None)


class EosBiasedTalker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            num_code_groups=2,
            codec_eos_token_id=3,
            code_predictor_config=SimpleNamespace(vocab_size=2),
        )
        self.vocab_size = 4
        self.model = ConstantModel()
        self.embedding = torch.nn.Embedding(2, 1)
        residual_embedding = torch.nn.Embedding(2, 1).requires_grad_(False)
        residual_head = torch.nn.Linear(1, 2).requires_grad_(False)
        self.code_predictor = SimpleNamespace(
            model=ConstantModel(),
            lm_head=[residual_head],
            get_input_embeddings=lambda: [residual_embedding],
            parameters=lambda: iter(residual_embedding.parameters()),
        )

    def get_input_embeddings(self):
        return self.embedding

    def codec_head(self, hidden):
        return hidden.new_tensor([0.0, 0.0, 0.0, 80.0]).expand(*hidden.shape[:-1], 4)


@pytest.mark.parametrize("max_frames,expected_eos", [(2, False), (4, True)])
@pytest.mark.parametrize("incremental", [False, True])
def test_two_codec_tokens_before_eos_and_matching_replay(max_frames, expected_eos, incremental):
    actor = EosBiasedTalker()
    context = (torch.zeros(1, 1, 1), torch.zeros(1, 0, 1), torch.zeros(1, 1, 1))
    empty, _, _, eos = reference.sample(actor, *context, max_frames, 17011, False, residual_seed=167011)
    assert len(empty) == 0 and eos

    codes, raw, actions, eos = reference.sample(
        actor, *context, max_frames, 17011, False, residual_seed=167011, min_codec0_tokens=2
    )
    assert len(codes) == 2 and eos is expected_eos
    logits, labels = reference.codec0_forward(
        actor, *context, codes, terminal_eos=eos, min_codec0_tokens=2, incremental=incremental
    )
    torch.testing.assert_close(labels, actions[::2], rtol=0, atol=0)
    torch.testing.assert_close(logits, raw[::2], rtol=0, atol=0)
    assert torch.isneginf(logits[:2, actor.config.codec_eos_token_id]).all()
    if expected_eos:
        assert torch.isfinite(logits[2, actor.config.codec_eos_token_id])
    with pytest.raises(ValueError, match="minimum codec-0"):
        reference.codec0_forward(actor, *context, empty, terminal_eos=True, min_codec0_tokens=2)


def test_cache_replay_matches_native_moe_rollout_and_backpropagates():
    text = dict(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 2]},
    )
    predictor = dict(
        hidden_size=32,
        head_dim=8,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=16,
        num_code_groups=16,
        max_position_embeddings=128,
    )
    config = Qwen3OmniMoeTalkerConfig(
        text_config=text,
        code_predictor_config=predictor,
        thinker_hidden_size=32,
        num_code_groups=16,
        codec_eos_token_id=18,
        pad_token_id=17,
        spatial_merge_size=2,
    )
    torch.manual_seed(91)
    actor = Qwen3OmniMoeTalkerForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, parameter in actor.model.named_parameters():
            if ".experts." in name:
                parameter.normal_(std=0.02)
    reference.configure_codec0_policy(actor)
    context = (torch.rand(1, 5, 32), torch.rand(1, 2, 32), torch.rand(1, 1, 32))
    codes, raw, actions, eos = reference.sample(actor, *context, 8, 27, False, residual_seed=30, min_codec0_tokens=2)
    logits, labels = reference.codec0_forward(
        actor, *context, codes, terminal_eos=eos, min_codec0_tokens=2, incremental=True
    )
    torch.testing.assert_close(logits.detach(), raw[::16], rtol=0, atol=0)
    torch.testing.assert_close(labels, actions[::16], rtol=0, atol=0)

    loss = -logits.log_softmax(-1).gather(1, labels[:, None]).mean()
    loss.backward()
    for tensor in (actor.codec_head.weight, actor.get_input_embeddings().weight):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all() and tensor.grad.norm() > 0
    assert all(parameter.grad is None for parameter in actor.code_predictor.parameters())
