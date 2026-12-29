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

from typing import Any

from verl_omni.trainer.diffusion.v1.tq_utils import (
    diffusion_tq_batch_to_dataproto,
    put_dataproto_fields_to_tq,
)
from verl_omni.trainer.diffusion.v1.trainer_base import (
    DIFFUSION_TRAINER_REGISTRY,
    PolicyGradientDiffusionTrainerV1,
    get_diffusion_trainer_cls,
    register_diffusion_trainer,
)
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync
from verl_omni.trainer.diffusion.v1.trainer_separate_async import (
    PolicyGradientDiffusionTrainerV1SeparateAsync,
)
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync


def resolve_diffusion_trainer_cls(config: Any) -> type:
    """Return the v1 trainer class for a composed diffusion config."""
    algorithm = config.get("algorithm") or {}
    trainer_type = algorithm.get("trainer_type", "policy_gradient")
    if trainer_type == "composite_policy_gradient":
        trainer_mode = config.trainer.v1.get("trainer_mode", "sync")
        if trainer_mode != "sync":
            raise NotImplementedError(
                "Composite v1 training reuses the sync trainer; "
                f"got trainer.v1.trainer_mode={trainer_mode!r}, expected 'sync'."
            )
        return get_diffusion_trainer_cls("sync")
    if trainer_type == "distillation":
        trainer_mode = config.trainer.v1.get("trainer_mode", "sync")
        if trainer_mode != "sync":
            raise NotImplementedError(
                f"TDM reuses the v1 sync trainer; got trainer.v1.trainer_mode={trainer_mode!r}, expected 'sync'."
            )
        return get_diffusion_trainer_cls("sync")
    return get_diffusion_trainer_cls(config.trainer.v1.trainer_mode)


__all__ = [
    "DIFFUSION_TRAINER_REGISTRY",
    "PolicyGradientDiffusionTrainerV1",
    "PolicyGradientDiffusionTrainerV1ColocateAsync",
    "PolicyGradientDiffusionTrainerV1SeparateAsync",
    "PolicyGradientDiffusionTrainerV1Sync",
    "get_diffusion_trainer_cls",
    "register_diffusion_trainer",
    "resolve_diffusion_trainer_cls",
    "diffusion_tq_batch_to_dataproto",
    "put_dataproto_fields_to_tq",
]
