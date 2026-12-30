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
"""MAGI-2 offline unprojected DMD2 distillation pipeline."""

from .dataset import Magi2PromptCacheDataset, magi2_prompt_cache_collate_fn
from .diffusers_training_adapter import (
    MAGI2_DEFAULT_LORA_TARGET_MODULES,
    Magi2DMD2,
    resolve_magi2_architecture,
    resolve_magi2_index_path,
)
from .lora_export import (
    MAGI2_VLLM_LORA_PREFIX,
    convert_magi2_lora_state_dict_for_vllm,
    export_magi2_fsdp_lora_for_vllm,
    export_magi2_lora_for_vllm,
)
from .sampler import (
    Magi2EulerSchedule,
    Magi2Scheduler,
    apply_flow_shift,
    sample_noise,
    sample_score_timesteps,
    shifted_schedule,
)
from .sequence import MAGI2_SIZES_BY_RESOLUTION, Magi2GenerationConfig, Magi2Sequence, resolve_clip_geometry

__all__ = [
    "MAGI2_DEFAULT_LORA_TARGET_MODULES",
    "MAGI2_SIZES_BY_RESOLUTION",
    "MAGI2_VLLM_LORA_PREFIX",
    "Magi2DMD2",
    "Magi2EulerSchedule",
    "Magi2GenerationConfig",
    "Magi2PromptCacheDataset",
    "Magi2Scheduler",
    "Magi2Sequence",
    "apply_flow_shift",
    "convert_magi2_lora_state_dict_for_vllm",
    "export_magi2_fsdp_lora_for_vllm",
    "export_magi2_lora_for_vllm",
    "magi2_prompt_cache_collate_fn",
    "resolve_clip_geometry",
    "resolve_magi2_architecture",
    "resolve_magi2_index_path",
    "sample_noise",
    "sample_score_timesteps",
    "shifted_schedule",
]
