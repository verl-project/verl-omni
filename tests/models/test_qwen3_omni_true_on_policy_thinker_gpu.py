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
"""GPU tests for the rollout kernels of the true on-policy thinker at the Qwen3-Omni thinker shapes.

They run on Hopper GPUs only, where the mode is validated: elsewhere vLLM's batch-invariant mode also runs
``F.linear`` on its Triton matmul, and the expert tiles have not been compared.
"""

import subprocess
import sys

import pytest
import torch
from verl.utils.distributed.device import get_device_name
from vllm.model_executor.layers.fused_moe import fused_moe
from vllm_omni.model_executor.models.qwen3_omni.hf_numerics import hf_moe

from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.models.vllm_omni.qwen3_omni import hf_moe_decode_tiles


@pytest.fixture(autouse=True)
def _require_hopper_gpu() -> None:
    assert enabled_gpu_count(), "requires a GPU"
    assert torch.cuda.get_device_capability() == (9, 0), "requires a Hopper GPU"


HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K, TOKENS = 2048, 768, 128, 8, 512
DEVICE = get_device_name()

# The rollout decodes a few rows per call and the actor projects a packed batch, so a row needs the same bits at
# every batch size. The (out_features, in_features) pairs are the fused qkv, attention output and LM head
# projections. vLLM's batch-invariant mode is process-global, hence the subprocess.
_LINEAR_UNDER_BATCH_INVARIANCE = """
import os, torch
os.environ["VLLM_BATCH_INVARIANT"] = "1"
from vllm.model_executor.determinism.batch_invariant import init_batch_invariance, linear_batch_invariant
init_batch_invariance()
from verl_omni.models.vllm_omni.qwen3_omni import hf_linear
torch.manual_seed(0)
for out_features, in_features in ((5120, 2048), (2048, 4096), (152064, 2048)):
    weight = (torch.randn(out_features, in_features, device="cuda") * 0.05).to(torch.bfloat16)
    hidden_states = (torch.randn(1024, in_features, device="cuda") * 1.5).to(torch.bfloat16)
    reference = linear_batch_invariant(hidden_states, weight)
    for rows in (1, 2, 5, 16, 31, 32, 33, 64, 257, 1024):
        index = torch.randperm(1024, device="cuda")[:rows]
        assert torch.equal(hf_linear(hidden_states[index].contiguous(), weight, None), reference[index]), rows
"""


def test_linear_rows_match_the_batch_invariant_matmul_at_every_batch_size():
    result = subprocess.run([sys.executable, "-c", _LINEAR_UNDER_BATCH_INVARIANCE], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr[-2000:]


def test_decode_tiles_keep_the_bits_of_the_batch_invariant_tiles(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    fused_moe.get_moe_configs.cache_clear()
    torch.manual_seed(0)
    gate_weight = torch.randn(NUM_EXPERTS, HIDDEN, device=DEVICE, dtype=torch.bfloat16)
    w13 = 0.02 * torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN, device=DEVICE, dtype=torch.bfloat16)
    w2 = 0.02 * torch.randn(NUM_EXPERTS, HIDDEN, INTERMEDIATE, device=DEVICE, dtype=torch.bfloat16)
    hidden_states = torch.randn(TOKENS, HIDDEN, device=DEVICE, dtype=torch.bfloat16)

    whole = hf_moe(hidden_states, gate_weight, w13, w2, TOP_K, True)
    for chunk in (1, 8, 32, 256):
        parts = [
            hf_moe_decode_tiles(hidden_states[i : i + chunk], gate_weight, w13, w2, TOP_K, True)
            for i in range(0, TOKENS, chunk)
        ]
        assert torch.equal(torch.cat(parts), whole), chunk
