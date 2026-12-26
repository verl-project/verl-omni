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
"""vLLM model classes verl-omni adds to the vLLM-Omni rollout."""


def register_models() -> None:
    """Register verl-omni's rollout model classes with vLLM and vLLM-Omni.

    vLLM calls this in every engine process through the ``vllm.general_plugins`` entry point. vLLM-Omni resolves
    a stage's ``model_arch`` in its own registry, vLLM's entrypoints in the global one.
    """
    from vllm.model_executor.models import ModelRegistry
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    for registry in (ModelRegistry, OmniModelRegistry):
        registry.register_model(
            "TrueOnPolicyQwen3OmniMoeThinker",
            "verl_omni.models.vllm_omni.qwen3_omni:TrueOnPolicyQwen3OmniMoeThinker",
        )
