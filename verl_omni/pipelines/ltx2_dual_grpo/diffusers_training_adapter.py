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

"""LTX-2.3 DiT training adapter for DualGRPO.

The joint audio-video replay is the FlowGRPO adapter. Rollout stores connector
embeddings of the rewritten prompt, so this class does not re-encode text.
"""

from verl_omni.pipelines.ltx2_flow_grpo.diffusers_training_adapter import LTX23FlowGRPO
from verl_omni.pipelines.model_base import DiffusionModelBase

__all__ = ["LTX23DualGRPO"]


@DiffusionModelBase.register("LTX2Pipeline", algorithm="dual_grpo")
class LTX23DualGRPO(LTX23FlowGRPO):
    """DiT adapter for LTX-2.3 DualGRPO.

    The Gemma text encoder is configured by ``LTX23DualGRPOAR``.
    """
