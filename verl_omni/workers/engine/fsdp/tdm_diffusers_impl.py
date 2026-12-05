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
"""FSDP engine for TDM (Trajectory Distribution Matching) diffusion distillation."""

from typing import Callable

from tensordict import TensorDict
from verl.workers.engine.base import EngineRegistry

from .diffusers_impl import PPODiffusersFSDPEngine


@EngineRegistry.register(model_type="tdm_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu", "xpu", "mlu"])
class TMDiffusersFSDPEngine(PPODiffusersFSDPEngine):
    """Diffusers FSDP engine placeholder for TDM.

    TDM updates a trainable student and a trainable fake score against a frozen
    teacher, so the engine owns its own update order and optimizer pair instead
    of the PPO forward/backward contract. Inference (``infer_batch``) is inherited
    unchanged. Phase B implements the three-role update; until then any training
    update fails closed rather than silently running PPO.
    """

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        raise NotImplementedError(
            "TDM training updates are not implemented yet (Phase B). The TDM engine must run the "
            "fake-score and student optimizer steps against the frozen teacher instead of PPO."
        )
