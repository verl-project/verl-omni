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
"""Own frozen inference and streaming visual rewards for the standard synchronous AR trainer."""

import asyncio
import logging
import signal
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from typing import Any

import ray
import verl.single_controller.ray.base as ray_base
from omegaconf import DictConfig, OmegaConf
from ray.util.placement_group import remove_placement_group
from verl.single_controller.ray.base import ResourcePoolManager
from verl.trainer.main_ppo import TaskRunnerV1
from verl.trainer.ppo.utils import Role
from verl.utils.import_utils import load_class_from_fqn
from verl.workers.rollout.llm_server import LLMServerClient

from verl_omni.reward_loop.reward_loop import OmniRewardLoopManager
from verl_omni.utils.config import resolve_lora_config, validate_timeout
from verl_omni.utils.transfer_queue import bound_controller_requests
from verl_omni.workers.config.reward import (
    has_fsdp_reward_models,
    has_native_reward_models,
    resolve_reward_model_name,
    reward_role_required,
)
from verl_omni.workers.rollout.base import get_rollout_world_size
from verl_omni.workers.rollout.replica import DiffusionLLMServerManager


def validate_visual_rewards(config: DictConfig) -> None:
    """Each sampling worker must be able to obtain the complete reward from any one replica."""
    reward = config.reward
    if reward.num_workers != 0 or reward.reward_model.enable:
        raise ValueError("Only the named visual reward workers should be deployed")
    if len(reward.models) != 1 or not has_native_reward_models(config) or has_fsdp_reward_models(config):
        raise ValueError("Streaming visual scoring requires one replicated native reward model")
    if len(reward.reward_functions) != 1:
        raise ValueError("Expected one visual reward term")
    name, term = next(iter(reward.reward_functions.items()))
    model = resolve_reward_model_name(name, term, reward.models)
    if model not in reward.models or term.get("required") is not True or term.get("weight", 1) != 1:
        raise ValueError("The visual reward must select the native model and be required with unit weight")


class _VisualRewards(OmniRewardLoopManager):
    def __init__(self, config, pool, services: ExitStack):
        self._on_native_worker_created = partial(services.callback, ray.kill)
        super().__init__(config, rm_resource_pool=pool)

    @property
    def reward_loop_worker_handles(self) -> list:
        # Every replica serves the same required term. The runner wakes them before publishing this manager.
        return self.reward_loop_workers


def _close_visual_rewards(rewards: _VisualRewards, timeout: float) -> None:
    # Manager cancellation waits for in-flight loads. Bound the RPC wait before ExitStack kills the actors.
    requests = [worker.close_reward_model.remote() for worker in rewards.reward_loop_worker_handles]
    if requests:
        ray.get(requests, timeout=timeout)


def _start_visual_rewards(config: DictConfig, pool, services: ExitStack) -> _VisualRewards:
    rewards = _VisualRewards(config, pool, services)
    services.callback(_close_visual_rewards, rewards, min(config.prompt_enhancer.startup_timeout, 10))
    asyncio.run(rewards.multi_reward_model_manager.wake_up())
    if not rewards.reward_loop_worker_handles:
        raise RuntimeError("No visual reward workers were deployed")
    return rewards


class _RoutedClient(LLMServerClient):
    def __init__(self, *, generator_router: Any, **kwargs):
        super().__init__(**kwargs)
        self.generator_router = generator_router


@contextmanager
def _managed_services() -> Iterator[ExitStack]:
    with ExitStack() as services:
        try:
            yield services
        except BaseException as error:
            try:
                services.close()
            except Exception as cleanup_error:
                logging.getLogger(__name__).exception("Prompt enhancement cleanup failed")
                error.add_note(f"Service cleanup also failed: {cleanup_error!r}")
            raise


@contextmanager
def _track_placement_groups(groups: list[Any]) -> Iterator[None]:
    """Record placement groups as Ray creates them, before blocking ready() waits complete."""
    original = ray_base.placement_group

    def tracked(*args: Any, **kwargs: Any) -> Any:
        group = original(*args, **kwargs)
        groups.append(group)
        return group

    ray_base.placement_group = tracked
    try:
        yield
    finally:
        ray_base.placement_group = original


def _remove_placement_groups(groups: list[Any] | tuple[Any, ...], removed: set[Any] | None = None) -> None:
    seen = set() if removed is None else removed
    with ExitStack() as cleanup:
        for group in groups:
            key = getattr(group, "id", None) or id(group)
            if key not in seen:
                seen.add(key)
                cleanup.callback(remove_placement_group, group)


def _release_generator(
    manager: DiffusionLLMServerManager,
    groups: list[Any] | tuple[Any, ...] = (),
    removed: set[Any] | None = None,
) -> None:
    seen = set() if removed is None else removed
    with ExitStack() as cleanup:
        router = getattr(manager, "global_load_balancer", None)
        if router is not None:
            cleanup.callback(ray.kill, router)
        all_groups = list(groups)
        for replica in getattr(manager, "rollout_replicas", []):
            all_groups.extend(getattr(getattr(replica, "resource_pool", None), "pgs", None) or [])
            for worker in replica.workers:
                cleanup.callback(ray.kill, worker)
            for server in replica.servers:
                cleanup.callback(ray.kill, server)
        for group in all_groups:
            key = getattr(group, "id", None) or id(group)
            if key not in seen:
                seen.add(key)
                cleanup.callback(remove_placement_group, group)


def _close_generator(manager: DiffusionLLMServerManager, timeout: float) -> None:
    # All replicas share one grace period before the owning stack releases the actors.
    requests = [server.close_inference.remote() for replica in manager.rollout_replicas for server in replica.servers]
    if requests:
        ray.get(requests, timeout=timeout)


def validate_generator_config(config: DictConfig) -> None:
    """Check deadlines and the image request contract before Ray allocates the model pools."""
    validate_timeout(config.prompt_enhancer.startup_timeout, "prompt_enhancer.startup_timeout")
    validate_timeout(config.prompt_enhancer.batch_timeout, "prompt_enhancer.batch_timeout")
    validate_timeout(config.generator.timeout, "generator.timeout")
    sampling = config.generator.sampling
    if not OmegaConf.is_dict(sampling):
        raise ValueError("generator.sampling must be a mapping")
    reserved = {"prompt", "n", "response_format"}.intersection(sampling)
    if reserved:
        raise ValueError(f"generator.sampling cannot override fields set by the image request: {sorted(reserved)}")


def _check_placement(config: DictConfig, replica_size: int) -> None:
    """Use V1's aggregate device check before its separate pools compete for GPUs."""
    rollout = config.generator.rollout
    reward = config.reward.reward_model
    replicas = rollout.nnodes * rollout.n_gpus_per_node // replica_size
    pools = {
        "global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        "generator_pool": [replica_size] * replicas,
    }
    if reward.enable_resource_pool:
        pools["reward_pool"] = [reward.n_gpus_per_node] * reward.nnodes
    # create_resource_pool validates capacity. Placement groups are allocated lazily
    # by the actual workers, so Ray retains responsibility for per-node CPU packing.
    ResourcePoolManager(resource_pool_spec=pools, mapping={}).create_resource_pool()


def _generator_manager(generator: DictConfig) -> DiffusionLLMServerManager:
    view = OmegaConf.create({"actor_rollout_ref": {"model": generator.model, "rollout": generator.rollout}})
    return DiffusionLLMServerManager(view)


async def _start_generator(manager: DiffusionLLMServerManager) -> None:
    await manager._initialize_llm_servers()
    if len(manager.get_addresses()) > 1:
        await manager._init_global_load_balancer()


@ray.remote
class PromptEnhancerTaskRunner(TaskRunnerV1.__ray_actor_class__):
    """Keep both inference services alive through initial validation, training and final validation."""

    def run(self, config: DictConfig) -> None:
        lora = resolve_lora_config(config.actor_rollout_ref.model)
        if lora.adapter_path and lora.rank <= 0:
            raise ValueError("Set actor_rollout_ref.model.lora_rank when loading an adapter with V1 FSDP")
        if config.trainer.v1.trainer_mode != "sync" or config.algorithm.adv_estimator != "grpo":
            raise ValueError("Prompt enhancement requires synchronous token GRPO")
        validate_visual_rewards(config)
        validate_generator_config(config)
        rollout = config.generator.rollout
        size = get_rollout_world_size(rollout)
        capacity = rollout.nnodes * rollout.n_gpus_per_node
        if size <= 0 or capacity < size or capacity % size or size > rollout.n_gpus_per_node:
            raise ValueError("Allocate whole frozen replicas, each fitting on one node")
        if rollout.name != "vllm_omni" or not rollout.serve_native_images:
            raise ValueError("The generator requires vllm_omni with serve_native_images enabled")
        startup_timeout = config.prompt_enhancer.startup_timeout

        def startup_expired(signum: int, frame: Any) -> None:
            raise TimeoutError(f"PE startup exceeded {startup_timeout}s. Check Ray placement groups and model loading.")

        self._startup_groups: list[Any] = []
        self._removed_groups: set[Any] = set()
        with _managed_services() as self._services, ExitStack() as self._startup:
            # This synchronous Ray actor owns its main thread. Bound the upstream
            # blocking pg.ready() waits without replacing RayResourcePool or the trainer.
            self._services.callback(_remove_placement_groups, self._startup_groups, self._removed_groups)
            previous = signal.signal(signal.SIGALRM, startup_expired)
            self._startup.callback(signal.signal, signal.SIGALRM, previous)
            self._startup.callback(signal.setitimer, signal.ITIMER_REAL, 0)
            self._startup.enter_context(_track_placement_groups(self._startup_groups))
            signal.setitimer(signal.ITIMER_REAL, startup_timeout)
            _check_placement(config, size)
            super().run(config)

    def init_agent_loop_manager(self) -> None:
        """Install the live reward handles before the parent runner constructs sampling workers."""
        config = self.config
        bound_controller_requests(config.prompt_enhancer.batch_timeout)
        generator = config.generator
        servers = _generator_manager(generator)
        generator_groups: list[Any] = []
        # A server stuck in startup cannot handle a close RPC. Always release partial allocations.
        self._services.callback(_release_generator, servers, generator_groups, self._removed_groups)
        with _track_placement_groups(generator_groups):
            asyncio.run(_start_generator(servers))
        self._services.callback(_close_generator, servers, min(config.prompt_enhancer.startup_timeout, 10))

        pool = None
        if reward_role_required(config):
            pool = self.trainer.resource_pool_manager.get_resource_pool(Role.RewardModel)
        self.trainer.reward_loop_manager = _start_visual_rewards(config, pool, self._services)

        addresses = servers.get_addresses()
        if len(addresses) == 1:
            generator.service_url = "http://" + addresses[0]
            super().init_agent_loop_manager()
        else:
            generator.service_url = None
            agent = config.actor_rollout_ref.rollout.agent
            manager = load_class_from_fqn(agent.agent_loop_manager_class, "AgentLoopManager")
            client = self.trainer.llm_server_manager.get_client(
                client_cls=_RoutedClient, generator_router=servers.global_load_balancer
            )
            self.agent_loop_manager = manager.create(
                config=config,
                llm_client=client,
                teacher_client=self.trainer.get_teacher_client(),
                reward_loop_worker_handles=self.trainer.get_reward_handles(),
            )
        self._services.callback(self.agent_loop_manager.close)
        ray.get([worker.__ray_ready__.remote() for worker in self.agent_loop_manager.agent_loop_workers])
        self._startup_groups.clear()
        self._startup.close()
