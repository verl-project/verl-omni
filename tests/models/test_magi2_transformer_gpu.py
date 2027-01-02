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

import pytest
import torch
from verl.utils.distributed.device import get_device_name

from tests.models.test_magi2_transformer_on_cpu import _check_sink_attention, _check_trainable_velocity
from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.models.magi2.attention import attention_with_sinks


@pytest.fixture(autouse=True)
def _require_cuda() -> None:
    assert get_device_name() == "cuda" and enabled_gpu_count(), "MAGI-2 requires vLLM's CUDA FlashAttention"


def test_flash_attention_sink_gradients() -> None:
    _check_sink_attention(torch.device(get_device_name()))


def test_flash_attention_rejects_trainable_sinks() -> None:
    device = torch.device(get_device_name())
    qkv = torch.randn(16, 2, 128, device=device, dtype=torch.bfloat16)
    sinks = torch.zeros(2, device=device, requires_grad=True)
    output = attention_with_sinks(qkv, qkv, qkv, sinks)
    with pytest.raises(NotImplementedError, match="frozen"):
        output.sum().backward()


def test_magi2_checkpointed_lora_update() -> None:
    _check_trainable_velocity(torch.device(get_device_name()))
