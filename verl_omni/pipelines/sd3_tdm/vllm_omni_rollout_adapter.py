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
"""SD3.5 rollout adapter for TDM.

The rollout runs the unguided deterministic student trajectory and must return
all ``K + 1`` states. The recipe sets ``num_inference_steps=K``,
``noise_level=0`` and ``sde_window_range=[0, K]`` so every boundary state is
captured. Negative prompt embeddings are always encoded because the frozen
teacher runs CFG inside the TDM engine even though the student is unguided.
"""

from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb


@VllmOmniPipelineBase.register("StableDiffusion3Pipeline", algorithm="tdm")
class StableDiffusion3PipelineTDM(StableDiffusion3PipelineWithLogProb):
    """SD3.5 unguided trajectory rollout with teacher conditioning available."""

    always_encode_negative_prompt = True
    emit_clean_latents = True
    # Packed requests fall back to empty negatives for the whole batch when any
    # row lacks tokenized negatives, which would break the teacher CFG.
    supports_request_batch = False
