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
"""Inspect the resident adapter in the PE smoke run without changing weight transfer."""

import hashlib

import torch
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension


class PromptEnhancerSmokeExtension(vLLMColocateWorkerExtension):
    def pe_adapter_digest(self, adapter_id: int) -> str:
        # vLLM 0.33 exposes IDs publicly, but stores the loaded weights in its adapter cache.
        if adapter_id not in self.list_loras():
            raise RuntimeError(f"Missing resident AR adapter {adapter_id}")
        adapter = self.model_runner.lora_manager._adapter_manager.get_adapter(adapter_id)
        if adapter is None or not adapter.loras:
            raise RuntimeError(f"Missing or empty vLLM adapter {adapter_id}")
        digest = hashlib.sha256()
        for name, layer in sorted(adapter.loras.items()):
            digest.update(name.encode())
            for weights in (layer.lora_a, layer.lora_b):
                # Packed projections hold one optional tensor per constituent projection.
                tensors = [weights] if isinstance(weights, torch.Tensor) else weights
                for tensor in tensors:
                    if tensor is not None:
                        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
        return digest.hexdigest()
