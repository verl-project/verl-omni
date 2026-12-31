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
from vllm_omni.diffusion.request import OmniDiffusionRequest

from verl_omni.pipelines.minimax_h3_flow_grpo.vllm_omni_rollout_adapter import MiniMaxH3PipelineWithLogProb
from verl_omni.pipelines.model_base import VllmOmniPipelineBase


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="pdmd")
class MiniMaxH3PipelinePDMD(MiniMaxH3PipelineWithLogProb):
    """Capture each deterministic CPS transition, including the final clean video and audio."""

    def _configure_flow_grpo(self, request: OmniDiffusionRequest) -> None:
        super()._configure_flow_grpo(request)
        if self._flow_grpo_sde_type != "cps" or self._flow_grpo_noise_level != 0:
            raise ValueError("MiniMax H3 PDMD requires sde_type=cps and noise_level=0 for deterministic replay.")
