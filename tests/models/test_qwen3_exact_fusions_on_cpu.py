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
"""CPU unit tests for bitwise-exact Qwen3 actor fusions."""

from __future__ import annotations

import copy
import sys

import torch
import torch.nn as nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from verl_omni.models.transformers import qwen3_exact_fusions


def test_patch_qwen3_rmsnorm_matches_stock_forward_and_backward_on_cpu() -> None:
    torch.manual_seed(0)
    stock = nn.Sequential(Qwen3RMSNorm(16, eps=1e-6), Qwen3RMSNorm(16, eps=1e-6))
    patched = copy.deepcopy(stock)

    assert qwen3_exact_fusions.patch_qwen3_rmsnorm_fused_backward(patched) == 2
    assert qwen3_exact_fusions.patch_qwen3_rmsnorm_fused_backward(patched) == 0

    hidden_stock = torch.randn(3, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    hidden_patched = hidden_stock.detach().clone().requires_grad_(True)

    out_stock = stock(hidden_stock)
    out_patched = patched(hidden_patched)
    assert torch.equal(out_patched, out_stock)

    out_stock.float().sum().backward()
    out_patched.float().sum().backward()
    assert hidden_stock.grad is not None and hidden_patched.grad is not None
    assert torch.equal(hidden_patched.grad, hidden_stock.grad)


def test_apply_exact_forward_qwen3_fusions_skips_when_unavailable(monkeypatch) -> None:
    class Qwen3ForCausalLM(nn.Module):
        pass

    monkeypatch.setattr(qwen3_exact_fusions, "is_cuda_available", False)
    assert qwen3_exact_fusions.apply_exact_forward_qwen3_fusions(Qwen3ForCausalLM()) is False

    monkeypatch.setattr(qwen3_exact_fusions, "is_cuda_available", True)
    assert qwen3_exact_fusions.apply_exact_forward_qwen3_fusions(nn.Linear(4, 4)) is False

    monkeypatch.setitem(sys.modules, "liger_kernel", None)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops", None)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops.rms_norm", None)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers", None)
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.monkey_patch", None)
    assert qwen3_exact_fusions.apply_exact_forward_qwen3_fusions(Qwen3ForCausalLM()) is False
