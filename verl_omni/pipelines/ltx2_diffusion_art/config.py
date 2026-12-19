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

"""LTX-2.3 rollout pipeline configuration for DiffusionART."""

from dataclasses import dataclass
from typing import Optional

from verl_omni.pipelines.ltx2_omni_nft.config import LTXDiffusionPipelineConfig

__all__ = ["LTXARTPipelineConfig"]


@dataclass
class LTXARTPipelineConfig(LTXDiffusionPipelineConfig):
    """LTX guidance overrides plus STG, for ``rollout.pipeline`` and ``rollout.val_kwargs.pipeline``.

    The DiffusionART rollout adapter switches off every guidance term beyond CFG that a request leaves unset,
    so a sampler that wants STG (the validation sampler of the recipe) has to ask for it here.
    """

    video_stg_scale: Optional[float] = None
    audio_stg_scale: Optional[float] = None
