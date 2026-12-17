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

"""Stable Diffusion 3 training-side adapter for diffusion DPO."""

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.sd3_dpo.common import DiffusionDPOModelBase, StableDiffusion3ModelBase

__all__ = ["StableDiffusion3DPO"]


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="dpo")
class StableDiffusion3DPO(DiffusionDPOModelBase, StableDiffusion3ModelBase):
    """SD3 transformer inputs and forwarding with the DPO training hooks.

    The pairwise DPO objective itself lives in ``verl_omni.trainer.diffusion.diffusion_algos``.
    """
