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
"""Manage frozen image rollouts alongside verl's synchronous token trainer."""

import logging
import os
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pprint import pprint
from typing import Any

import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, OmegaConf
from ray.util.placement_group import remove_placement_group
from transfer_queue import KVBatchMeta
from transfer_queue.utils.common import ray_namespace
from verl.single_controller.ray.base import RayResourcePool
from verl.trainer.constants_ppo import available_physical_cores
from verl.trainer.ppo.reward import resolve_reward_manager_cls
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import PPOTrainerSync
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_name
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.logging_utils import configure_verl_logging
from verl.workers.rollout.llm_server import LLMServerClient

from verl_omni.agent_loop.prompt_enhancer_agent_loop import PE_AGENT_NAME, PromptEnhancerAgentLoopManager
from verl_omni.reward_loop.reward_loop import OmniRewardLoopManager
from verl_omni.reward_loop.reward_manager import MultiVisualRewardManager
from verl_omni.utils.config import resolve_lora_config, validate_timeout
from verl_omni.workers.config.reward import (
    NativeRewardModelConfig,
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
    if (reward.get("custom_reward_function") or {}).get("path"):
        raise ValueError("reward.custom_reward_function.path conflicts with PE's named visual reward")
    manager = resolve_reward_manager_cls(config)
    if not isinstance(manager, type) or not issubclass(manager, MultiVisualRewardManager):
        raise ValueError("reward.reward_manager.name must resolve to MultiVisualRewardManager or a subclass")
    name, term = next(iter(reward.reward_functions.items()))
    model = resolve_reward_model_name(name, term, reward.models)
    if model not in reward.models or term.get("required") is not True or term.get("weight", 1) != 1:
        raise ValueError("The visual reward must select the native model and be required with unit weight")
    spec = NativeRewardModelConfig.from_mapping(model, reward.models[model])
    if spec.resolved_offload:
        raise ValueError(f"Resident visual scoring requires reward.models.{model}.offload=false")
    if spec.dispatch_batch_size is not None:
        raise ValueError(f"Per-image scoring does not support reward.models.{model}.dispatch_batch_size")
    if not reward_role_required(config) and reward.reward_model.enable_resource_pool:
        raise ValueError("CPU reward replicas require reward.reward_model.enable_resource_pool=false")


def validate_generator_config(config: DictConfig) -> None:
    """Check sampling capacity, deadlines and image requests before allocating model pools."""
    agent = config.actor_rollout_ref.rollout.agent
    if agent.default_agent_loop != PE_AGENT_NAME:
        raise ValueError(f"actor_rollout_ref.rollout.agent.default_agent_loop must be {PE_AGENT_NAME!r}")
    if type(agent.num_workers) is not int or agent.num_workers < 1:
        raise ValueError("actor_rollout_ref.rollout.agent.num_workers must be a positive integer")
    validate_timeout(config.prompt_enhancer.startup_timeout, "prompt_enhancer.startup_timeout")
    validate_timeout(config.prompt_enhancer.batch_timeout, "prompt_enhancer.batch_timeout")
    validate_timeout(config.generator.timeout, "generator.timeout")
    sampling = config.generator.sampling
    if not OmegaConf.is_dict(sampling):
        raise ValueError("generator.sampling must be a mapping")
    reserved = {"prompt", "n", "response_format"}.intersection(sampling)
    if reserved:
        raise ValueError(f"generator.sampling cannot override fields set by the image request: {sorted(reserved)}")

    rollout = config.generator.rollout
    if rollout.disaggregation.enabled:
        raise ValueError("generator.rollout.disaggregation.enabled must be false for frozen image replicas")
    for field in (
        "nnodes",
        "n_gpus_per_node",
        "tensor_model_parallel_size",
        "data_parallel_size",
        "pipeline_model_parallel_size",
    ):
        value = getattr(rollout, field)
        if type(value) is not int or value < 1:
            raise ValueError(f"generator.rollout.{field} must be a positive integer")
    rollout = omega_conf_to_dataclass(rollout)
    if rollout.n_gpus_per_node % get_rollout_world_size(rollout):
        raise ValueError("Each generator node must fit a positive whole number of frozen replicas")
    if rollout.name != "vllm_omni" or not rollout.serve_native_images:
        raise ValueError("The generator requires vllm_omni with serve_native_images enabled")
    # verl applies non-null engine overrides after the rollout defaults when building the CLI.
    overrides = (rollout.engine_kwargs or {}).get("vllm_omni") or {}
    omni = {key.replace("-", "_"): value for key, value in overrides.items() if value is not None}
    prefix = "generator.rollout.engine_kwargs.vllm_omni"
    if omni.get("output_mode") == "ar":
        raise ValueError(f"{prefix}.output_mode=ar disables the native image endpoint")
    if omni.get("load_format", rollout.load_format) == "dummy":
        source = prefix if "load_format" in omni else "generator.rollout"
        raise ValueError(f"{source}.load_format=dummy is invalid for a frozen generator without weight sync")
    if omni.get("diffusion_load_format", "default") != "default":
        raise ValueError(f"{prefix}.diffusion_load_format must be default for native image serving")
    if omni.get("custom_pipeline_args"):
        raise ValueError(f"{prefix}.custom_pipeline_args conflicts with native image serving")


class _VisualRewards(OmniRewardLoopManager):
    def __init__(self, config, pool, services: ExitStack):
        super().__init__(config, rm_resource_pool=pool)
        for worker in self.reward_loop_workers:
            services.callback(ray.kill, worker)

    @property
    def reward_loop_worker_handles(self) -> list:
        # Every replica serves the same required term. The trainer wakes them before publishing this manager.
        return self.reward_loop_workers


def _wait_for_close(requests: list[ray.ObjectRef], timeout: float, service: str) -> None:
    """Give concurrent close requests one grace period before the owning stack kills the actors."""
    deadline = time.monotonic() + timeout
    failures = []
    for request in requests:
        try:
            ray.get(request, timeout=max(0.0, deadline - time.monotonic()))
        except ray.exceptions.RayTaskError as error:
            # RayTaskError can also inherit the exception type raised inside the remote method.
            failures.append(error)
        except (ray.exceptions.GetTimeoutError, ray.exceptions.ActorDiedError) as error:
            logging.getLogger(__name__).warning(
                "PE %s shutdown encountered %s. Continuing with actor release.", service, type(error).__name__
            )
        except Exception as error:
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup(f"PE {service} shutdown failed", failures)


def _close_visual_rewards(rewards: _VisualRewards, timeout: float) -> None:
    requests = [worker.close_reward_model.remote() for worker in rewards.reward_loop_worker_handles]
    _wait_for_close(requests, timeout, "reward")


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
                services.__exit__(type(error), error, error.__traceback__)
            except BaseException as cleanup_error:
                logging.getLogger(__name__).exception("Prompt enhancement cleanup failed")
                error.add_note(f"Service cleanup also failed: {cleanup_error!r}")
            raise


def _init_transfer_queue(config: DictConfig, cleanup: ExitStack) -> None:
    """Reject an existing queue before init can attach to another job's train and val partitions."""
    try:
        ray.get_actor("TransferQueueController", namespace=ray_namespace())
    except ValueError:
        tq.init(config)
        cleanup.callback(tq.close)
    else:
        raise RuntimeError(
            "PE requires its own TransferQueue controller. Use a separate Ray cluster for concurrent jobs."
        )


def _release_generator(manager: DiffusionLLMServerManager) -> None:
    with ExitStack() as cleanup:
        router = getattr(manager, "global_load_balancer", None)
        if router is not None:
            cleanup.callback(ray.kill, router)
        for replica in getattr(manager, "rollout_replicas", ()):
            for worker in replica.workers:
                cleanup.callback(ray.kill, worker)
            for server in replica.servers:
                cleanup.callback(ray.kill, server)


def _close_generator(manager: DiffusionLLMServerManager, timeout: float) -> None:
    replicas = getattr(manager, "rollout_replicas", ())
    requests = [server.close_inference.remote() for replica in replicas for server in replica.servers]
    _wait_for_close(requests, timeout, "generator")


class _FrozenGeneratorManager(DiffusionLLMServerManager):
    def __init__(self, generator: DictConfig, pools: list[RayResourcePool], services: ExitStack, grace: float) -> None:
        from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

        class FrozenGeneratorReplica(vLLMOmniReplica):
            async def init_standalone(self, resource_pool: RayResourcePool | None = None) -> None:
                """Both SP paths call this without forwarding the manager's pool."""
                await super().init_standalone(resource_pool=pools[self.replica_rank])

        self.rollout_replica_class = partial(FrozenGeneratorReplica, name_suffix="generator")
        view = OmegaConf.create({"actor_rollout_ref": {"model": generator.model, "rollout": generator.rollout}})
        super().__init__(view)
        services.callback(_release_generator, self)
        # create() can fail after a sibling replica has already launched its engine.
        services.callback(_close_generator, self, grace)


class PromptEnhancerTrainerSync(PPOTrainerSync):
    """Keep frozen replicas in the job's GPU budget and outside the AR checkpoint manager."""

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config)
        self._services = ExitStack()

    def _init_resource_pool_mgr(self) -> None:
        super()._init_resource_pool_mgr()
        rollout = self.config.generator.rollout
        size = get_rollout_world_size(rollout)
        replicas = rollout.nnodes * (rollout.n_gpus_per_node // size)
        self._generator_pools = [f"generator_pool_{rank}" for rank in range(replicas)]
        for name in self._generator_pools:
            self.resource_pool_manager.resource_pool_spec[name] = [size]

    def _place_services(self) -> tuple[list[RayResourcePool], RayResourcePool | None]:
        manager = self.resource_pool_manager
        pools = [manager.resource_pool_dict[name] for name in self._generator_pools]

        def reserve(pool: RayResourcePool) -> None:
            for group in pool.get_placement_groups(strategy="STRICT_PACK", device_name=get_device_name()):
                self._services.callback(remove_placement_group, group)

        for pool in pools:
            # Match standalone sharing without lifting a platform's one-worker cap.
            pool.max_colocate_count = min(2, pool.max_colocate_count)
            reserve(pool)
        reward = manager.get_resource_pool(Role.RewardModel) if reward_role_required(self.config) else None
        if reward is not None and self.config.reward.reward_model.enable_resource_pool:
            reserve(reward)
        return pools, reward

    def init(self) -> None:
        """Finish AR recovery before loading either frozen service."""
        super().init()
        pools, reward = self._place_services()
        timeout = self.config.prompt_enhancer.startup_timeout
        grace = min(timeout, 10)
        self.generator = _FrozenGeneratorManager.create(self.config.generator, pools, self._services, grace)
        rewards = _VisualRewards(self.config, reward, self._services)
        workers = rewards.reward_loop_worker_handles
        if not workers:
            raise RuntimeError("No visual reward workers were deployed")
        # Native model lifecycle coroutines wait through cancellation. Bound the resident scorer RPCs directly.
        model = next(iter(self.config.reward.models))
        ray.get([worker.wake_up_reward_model.remote(model) for worker in workers], timeout=timeout)
        self._services.callback(_close_visual_rewards, rewards, grace)
        self.reward_loop_manager = rewards

    def get_llm_client(self) -> LLMServerClient:
        """Deliver both routers without modifying the shared recipe."""
        return self.llm_server_manager.get_client(
            client_cls=_RoutedClient, generator_router=self.generator.global_load_balancer
        )

    def _validate(self) -> dict[str, float]:
        metrics = super()._validate()
        metrics.update(self.agent_loop_manager.pop_metrics("val"))
        return metrics

    def _compute_metrics(
        self, batch: KVBatchMeta, metrics: dict, timing_raw: dict, global_steps: int, epoch: int | None
    ) -> None:
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(self.agent_loop_manager.pop_metrics("train"))
        used = 0
        if self.config.trainer.critic_warmup <= global_steps:
            used = sum(not tag.get("is_padding", False) for tag in batch.tags)
        metrics["pe/train/used"] = used
        metrics["pe/train/trajectories_per_min"] = 60 * used / timing_raw["step"]

    def close(self) -> None:
        """Release the PE services before their dedicated placement groups."""
        self._services.close()


class PromptEnhancerTaskRunnerBase:
    """Adapt verl's TaskRunnerV1 to manage the synchronous PE trainer and its sampling workers."""

    def __init__(self) -> None:
        threads = available_physical_cores()
        os.environ["OMP_NUM_THREADS"] = str(threads)
        torch.set_num_threads(int(threads))

    def init_agent_loop_manager(self) -> None:
        """Pass the live trainer clients to the configured sampling manager."""
        self.agent_loop_manager = self.manager_cls.create(
            config=self.config,
            llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles(),
        )
        self._cleanup.callback(self.agent_loop_manager.close)
        ray.get(
            [worker.__ray_ready__.remote() for worker in self.agent_loop_manager.agent_loop_workers],
            timeout=self.config.prompt_enhancer.startup_timeout,
        )

    def run(self, config: DictConfig) -> None:
        """Own the queue across initial validation, all training steps and final validation."""
        configure_verl_logging()
        lora = resolve_lora_config(config.actor_rollout_ref.model)
        if lora.adapter_path and lora.rank <= 0:
            raise ValueError("Set actor_rollout_ref.model.lora_rank when loading an adapter with V1 FSDP")
        if config.trainer.v1.trainer_mode != "sync" or config.algorithm.adv_estimator != "grpo":
            raise ValueError("Prompt enhancement requires synchronous token GRPO")
        validate_visual_rewards(config)
        validate_generator_config(config)
        agent = config.actor_rollout_ref.rollout.agent
        self.manager_cls = load_class_from_fqn(agent.agent_loop_manager_class, "AgentLoopManager")
        if not isinstance(self.manager_cls, type) or not issubclass(self.manager_cls, PromptEnhancerAgentLoopManager):
            raise ValueError(
                "actor_rollout_ref.rollout.agent.agent_loop_manager_class must extend PromptEnhancerAgentLoopManager"
            )
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config
        with self._managed_trainer():
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)

    @contextmanager
    def _managed_trainer(self) -> Iterator[None]:
        def finish_tracking(exc_type, _exc, _tb) -> None:
            tracking = getattr(self.trainer, "logger", None)
            if tracking is not None:
                tracking.finish(exit_code=0 if exc_type is None else 1)

        # Keep tracking on the outer stack so even a failure in tq.close() affects the exit code.
        with _managed_services() as run, _managed_services() as self._cleanup:
            _init_transfer_queue(self.config.transfer_queue, self._cleanup)
            self.trainer = PromptEnhancerTrainerSync(self.config)
            run.push(finish_tracking)
            self._cleanup.callback(self.trainer.close)
            self._cleanup.callback(self.trainer.close_dataloaders)
            yield


PromptEnhancerTaskRunner = ray.remote(PromptEnhancerTaskRunnerBase)
