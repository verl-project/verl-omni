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
"""Cosmos3 T2I and first-frame I2V FlowGRPO adapters."""

import logging

from .diffusers_training_adapter import Cosmos3FlowGRPO

__all__ = ["Cosmos3FlowGRPO"]

# Pinned vllm-omni Cosmos3 pipeline transitively imports OpenAI audio_utils_mixin -> torchaudio;
# keep plain package imports working in torchaudio-less installs (without the omni extra).
try:
    from .vllm_omni_rollout_adapter import Cosmos3FlowGRPOPipeline
except ModuleNotFoundError as error:
    if error.name is None or error.name.split(".", 1)[0] != "torchaudio":
        raise
    logging.getLogger(__name__).warning(
        "Cosmos3FlowGRPOPipeline rollout adapter is not registered because optional dependency %r is unavailable.",
        error.name,
    )
else:
    __all__ = ["Cosmos3FlowGRPO", "Cosmos3FlowGRPOPipeline"]
