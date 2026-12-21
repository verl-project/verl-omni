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
        # vLLM 0.33 exposes resident inference weights only through the worker's adapter manager.
        runner = getattr(self, "model_runner", None)
        manager = getattr(getattr(runner, "lora_manager", None), "_adapter_manager", None)
        slots = getattr(manager, "lora_index_to_id", None)
        modules = getattr(manager, "modules", None)
        if slots is None or not modules:
            raise RuntimeError("Cannot inspect LoRA slots or layers. Check the vLLM version and AR LoRA setup.")
        if adapter_id not in slots:
            raise RuntimeError(f"Missing active AR adapter {adapter_id}")
        slot = slots.index(adapter_id)
        digest = hashlib.sha256()
        for name, layer in sorted(modules.items()):
            digest.update(name.encode())
            for field in ("lora_a_stacked", "lora_b_stacked"):
                weights = getattr(layer, field, None)
                buffers = (weights,) if isinstance(weights, torch.Tensor) else weights
                if not buffers:
                    raise RuntimeError(f"Missing LoRA inference buffers for {name}.{field}")
                for buffer in buffers:
                    if not isinstance(buffer, torch.Tensor) or not buffer.ndim or slot >= buffer.shape[0]:
                        raise RuntimeError(f"Missing LoRA slot {slot} in {name}.{field}")
                    tensor = buffer[slot].detach().cpu().contiguous()
                    if not tensor.numel() or not torch.isfinite(tensor).all():
                        raise RuntimeError(f"Empty or non-finite LoRA weights in {name}.{field} slot {slot}")
                    digest.update(tensor.view(torch.uint8).numpy())
        return get_tensor_model_parallel_rank(), digest.hexdigest()
