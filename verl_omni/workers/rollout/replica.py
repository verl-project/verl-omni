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
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.replica import RolloutReplicaRegistry

from verl_omni.pipelines.rollout_media import MediaArtifact
from verl_omni.workers.config import DiffusionRolloutConfig
from verl_omni.workers.rollout.base import get_rollout_world_size
from verl_omni.workers.rollout.diffusion_llm_server import PausableRequestLoadBalancer


class DiffusionOutput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    artifacts: dict[str, MediaArtifact] = Field(default_factory=dict)
    """Named per-sample media; empty only for legacy adapters or aborts."""
    preview_artifact: str | None = None
    """Explicit decoded preview selection for dump/W&B consumers."""
    primary_artifact: str | None = None
    """Explicit compatibility response selection (never inferred from shape)."""
    diffusion_output: Any
    """Generated uint8 pixel tensor (CHW/TCHW) in [0, 255], or floating-point latents."""
    log_probs: Optional[Any] = None
    """logprobs of generated image/video"""
    stop_reason: Optional[str] = None
    """stop reason: 'completed', 'aborted', or None for unknown"""
    num_preempted: Optional[int] = None
    """number of preempted times for metric calculation"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


class OmniLLMServerManager(LLMServerManager):
    """verl's manager for the ``vllm_omni`` replica.

    Defined in the module that registers the replica, so the manager actor imports it.
    """


class DiffusionLLMServerManager(LLMServerManager):
    """Include diffusion SP ranks without changing verl's rollout lifecycle."""

    def __init__(self, config, load_balancer_cls=None, router_config=None):
        # Without an injected balancer or a router plugin, route through the pausable balancer.
        if load_balancer_cls is None and router_config is None:
            load_balancer_cls = PausableRequestLoadBalancer
        super().__init__(config, load_balancer_cls=load_balancer_cls, router_config=router_config)

    @staticmethod
    def replica_world_size(rollout_config) -> int:
        """TP x DP x PP x SP; equals verl's count once SP is one."""
        config = omega_conf_to_dataclass(rollout_config, dataclass_type=DiffusionRolloutConfig)
        return get_rollout_world_size(config)

    async def _init_global_load_balancer(self) -> None:
        """Preserve configured determinism for the default pausable router."""
        if self._load_balancer_cls is not PausableRequestLoadBalancer:
            return await super()._init_global_load_balancer()
        # verl's factory forwards full_determinism to its own balancer class only.
        self.global_load_balancer = PausableRequestLoadBalancer(
            servers={},
            full_determinism=getattr(self.rollout_config, "full_determinism", False),
        )
        self._release_takes_request_id = "request_id" in self.global_load_balancer.require_release_fields()

    async def pause_generation_pool(self, name: str, mode: str = "keep") -> None:
        """Pause the engines of a pool while keeping its in-flight requests."""
        await self._call_pool(name, "pause_generation", mode=mode)

    async def unrout_pool(self, name: str) -> None:
        """Take a pool's servers out of routing without aborting its requests or sleeping its engines."""
        async with self._pool_lock:
            self.global_load_balancer.remove_servers(self._pool(name).server_addresses)


def _load_vllm_omni():
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    return vLLMOmniReplica


RolloutReplicaRegistry.register("vllm_omni", _load_vllm_omni)
