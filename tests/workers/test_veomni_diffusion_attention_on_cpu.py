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
"""CPU checks for VeOmni diffusion attention selection and Qwen-Image mask routing."""

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from veomni.models.diffusers.qwen_image.qwen_image_transformer import (
    modeling_qwen_image_transformer as qwen_image,
)


def _tiny_qwen_image(**config_overrides):
    config = qwen_image.QwenImageTransformer2DModelConfig(
        num_layers=1,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        in_channels=4,
        out_channels=4,
        axes_dims_rope=(2, 2, 4),
        **config_overrides,
    )
    return qwen_image.QwenImageTransformer2DModel(config)


def test_qwen_image_routes_only_unmasked_inputs_to_hub(monkeypatch):
    from tests.workers.veomni_lora_helpers import make_veomni_engine
    from verl_omni.workers.config import VeOmniDiffusionEngineConfig

    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    kernels_stub = ModuleType("kernels")
    kernels_stub.__spec__ = ModuleSpec("kernels", loader=None)
    monkeypatch.setitem(sys.modules, "kernels", kernels_stub)
    engine = make_veomni_engine()
    engine.engine_config = VeOmniDiffusionEngineConfig(attn_implementation="flash_attention_2_hub")
    sdpa = qwen_image.VeomniOp("attention", "standard", "veomni_sdpa")
    # Exercise the processor on CPU using SDPA in place of the GPU-only Hub kernel.
    hub_kernel = Mock(wraps=sdpa)
    masked_kernel = Mock(wraps=sdpa)
    handles = {"veomni_flash_attention_2_hub": hub_kernel, "veomni_sdpa": masked_kernel}
    monkeypatch.setattr(qwen_image, "VeomniOp", lambda op, variant, impl: handles[impl])
    # Transformers preloads the selected FlashAttention kernel during model construction.
    monkeypatch.setattr("transformers.modeling_utils.lazy_import_flash_attention", Mock())
    model = _tiny_qwen_image(ops_implementation=engine._build_ops_config())
    attention = model.transformer_blocks[0].attn

    image = torch.randn(1, 2, 16)
    text = torch.randn(1, 2, 16)
    attention(image, encoder_hidden_states=text)
    hub_kernel.assert_called_once()
    assert hub_kernel.call_args.args[4] is None

    keep = torch.tensor([[True, False, True, True]])
    attention(image, encoder_hidden_states=text, attention_mask=keep)
    masked_kernel.assert_called_once()
    torch.testing.assert_close(masked_kernel.call_args.args[4], keep[:, None, None, :])
    hub_kernel.assert_called_once()


@pytest.mark.parametrize("target_query", [False, True])
def test_qwen_lora_only_exposes_weight_on_the_attention_query(target_query):
    from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel
    from veomni.lora.layers import LoraLinear

    from verl_omni.pipelines.qwen_image_flow_grpo.diffusers_training_adapter import QwenImage

    transformer = _tiny_qwen_image(attn_implementation="sdpa")
    # A same-named projection outside attention must keep its native LoRA type.
    transformer.to_q = torch.nn.Linear(8, 8)
    targets = ["to_k", "to_v", "to_out.0"]
    if target_query:
        targets.append("to_q")
    wrapped = VeOmniLoraModel(transformer, VeOmniLoraConfig(r=4, lora_alpha=8, target_modules=targets))
    attn = transformer.transformer_blocks[0].attn
    query = attn.to_q
    params = {key: id(value) for key, value in wrapped.named_parameters()}
    state_keys = set(wrapped.state_dict())

    QwenImage.configure_veomni_lora(transformer)
    QwenImage.configure_veomni_lora(transformer)

    assert attn.to_q is query
    assert {key: id(value) for key, value in wrapped.named_parameters()} == params
    assert set(wrapped.state_dict()) == state_keys
    for projection in (attn.to_k, attn.to_v, attn.to_out[0]):
        assert type(projection) is LoraLinear
    if target_query:
        assert type(transformer.to_q) is LoraLinear
        assert query.weight is query.base_layer.weight
    else:
        assert type(query) is torch.nn.Linear
    for dtype, expected in [(torch.float32, torch.bfloat16), (torch.float16, torch.float16)]:
        query.to(dtype=dtype)
        kernel = qwen_image.QwenImageAttentionKernelModule("eager", attn)
        assert kernel.config._pre_quantization_dtype == expected
