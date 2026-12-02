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

"""LTX-2.3 AR training adapter for the Gemma text encoder."""

from __future__ import annotations

import logging

import torch

from verl_omni.pipelines.model_base import DiffusionModelARBase

logger = logging.getLogger(__name__)

__all__ = ["LTX23DualGRPOAR"]

# Gemma3 multimodal submodules unused by T2AV text-only rewrite.
_GEMMA3_VISION_ATTRS = ("vision_tower", "multi_modal_projector")


def _strip_gemma3_vision(module: torch.nn.Module) -> bool:
    """Drop Gemma3 SigLIP vision + projector before FSDP wrap.

    LTX DualGRPO AR trains text-only prompt rewrite on
    ``Gemma3ForConditionalGeneration``. On T2AV the SigLIP tower never runs,
    and leaving it under FSDP2 trips unused-param ``_unsharded_param`` errors
    during micro-batch accumulation. TI2VA keeps the tower for image
    conditioning. Gemma3 layout is ``module.model.vision_tower`` /
    ``module.model.multi_modal_projector``.
    """
    owner = module.model if hasattr(module, "model") else module
    removed = []
    for attr in _GEMMA3_VISION_ATTRS:
        if hasattr(owner, attr):
            delattr(owner, attr)
            removed.append(attr)
    if not removed:
        logger.warning("Gemma3 vision submodules not found on LTX AR module; skipping strip")
        return False
    logger.info("Stripped Gemma3 vision submodules from LTX AR module: %s", ", ".join(removed))
    return True


@DiffusionModelARBase.register("LTX2Pipeline", algorithm="dual_grpo")
class LTX23DualGRPOAR(DiffusionModelARBase):
    """AR training adapter for the LTX-2.3 Gemma text encoder."""

    @classmethod
    def configure_module(cls, module: torch.nn.Module, model_config) -> None:
        """Keep Gemma3 vision for TI2VA image conditioning."""

        require_image_condition = getattr(model_config.pipeline, "task", None) == "ti2va"
        if require_image_condition:
            logger.info("Keeping Gemma3 vision submodules for pipeline.task=ti2va")
            return
        _strip_gemma3_vision(module)

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config) -> list[str]:
        # T2AV deletes vision in ``configure_module``; TI2VA keeps and trains with it.
        return []
