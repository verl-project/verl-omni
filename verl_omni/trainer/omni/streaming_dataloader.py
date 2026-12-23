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
"""Omni data actors on top of verl's V1 streaming dataloaders.

The ``omni_`` prefix of ``trainer.v1.trainer_mode`` only selects the omni trainer from verl's registry.
verl's data actor branches on the base mode names, so these actors hand it the base mode: ``omni_sync``
takes the sync actor and the async modes read ``watermark_batches`` / ``max_outstanding_batches`` from
``trainer.v1.{colocate,separate}_async``, the blocks the omni trainers themselves read.
"""

import ray
from omegaconf import DictConfig, OmegaConf
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader, StreamingDataloaderAsync

BASE_TRAINER_MODES = ("sync", "colocate_async", "separate_async")


def resolve_base_trainer_mode(trainer_mode: str) -> str:
    """Return the verl trainer mode behind an omni mode name (``omni_<base>`` becomes ``<base>``)."""
    base = trainer_mode.removeprefix("omni_")
    if base not in BASE_TRAINER_MODES:
        expected = ", ".join(f"omni_{mode}" for mode in BASE_TRAINER_MODES)
        raise ValueError(f"Unknown omni trainer_mode {trainer_mode!r}; expected one of: {expected}.")
    return base


class _OmniBaseModeMixin:
    """Rewrites the actor's config to the base trainer mode before verl's constructor reads it."""

    def __init__(self, *, config: DictConfig, **kwargs):
        config.trainer.v1.trainer_mode = resolve_base_trainer_mode(config.trainer.v1.trainer_mode)
        super().__init__(config=config, **kwargs)


class OmniStreamingDataloader(_OmniBaseModeMixin, StreamingDataloader):
    """Sync omni data actor: verl's ``StreamingDataloader`` under the base ``sync`` mode."""


class OmniStreamingDataloaderAsync(_OmniBaseModeMixin, StreamingDataloaderAsync):
    """Async omni data actor: verl's ``StreamingDataloaderAsync`` under the base async mode."""


OmniStreamingDataloaderActor = ray.remote(max_concurrency=1)(OmniStreamingDataloader)
OmniStreamingDataloaderAsyncActor = ray.remote(max_concurrency=1)(OmniStreamingDataloaderAsync)


def create_omni_streaming_dataloader_actor_cls(config) -> type:
    """Return the omni data actor class for ``trainer.v1.trainer_mode``: sync for ``omni_sync``, async otherwise."""
    custom_sampler = OmegaConf.select(config, "trainer.v1.sampler.custom_sampler", default=None)
    if custom_sampler is not None and custom_sampler.get("path") and custom_sampler.get("name"):
        raise NotImplementedError("trainer.v1.sampler.custom_sampler is not supported by the omni data actor")
    if resolve_base_trainer_mode(config.trainer.v1.trainer_mode) == "sync":
        return OmniStreamingDataloaderActor
    return OmniStreamingDataloaderAsyncActor
