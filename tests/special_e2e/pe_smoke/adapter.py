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
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank


class PromptEnhancerSmokeExtension(vLLMColocateWorkerExtension):
    def pe_adapter_digest(self, adapter_id: int) -> tuple[int, str]:
        manager = self.model_runner.lora_manager._adapter_manager
        if adapter_id not in manager.lora_index_to_id or not manager.modules:
            raise RuntimeError(f"Missing active AR adapter {adapter_id} or its inference layers")
        slot = manager.lora_index_to_id.index(adapter_id)
        digest = hashlib.sha256()
        for name, layer in sorted(manager.modules.items()):
            digest.update(name.encode())
            for weights in (layer.lora_a_stacked, layer.lora_b_stacked):
                buffers = (weights,) if isinstance(weights, torch.Tensor) else weights
                if not buffers:
                    raise RuntimeError(f"Missing LoRA inference buffers for {name}")
                for buffer in buffers:
                    tensor = buffer[slot].detach().cpu().contiguous()
                    if not tensor.numel():
                        raise RuntimeError(f"Empty LoRA inference buffer for {name}")
                    digest.update(tensor.view(torch.uint8).numpy())
        return get_tensor_model_parallel_rank(), digest.hexdigest()
