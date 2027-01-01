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

"""Entrypoint for omni model training.

``run_omni`` routes to one of two backends:

* **V1 PPO** (GSPO, GRPO, and other online RL algorithms): launches ``OmniTaskRunnerV1`` (verl's
  ``TaskRunnerV1`` spawning the omni data actor) with ``trainer.use_v1=True`` via ``launch_ray_task_runner``.
* **Direct preference** (``sample_source=offline``): uses ``RayTrainerTaskRunner``.
"""

from __future__ import annotations

import inspect
import os
import socket
from pprint import pprint
from typing import Any

import hydra
import ray
from omegaconf import DictConfig, OmegaConf, open_dict
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from verl.plugin.platform import get_platform
from verl.trainer.constants_ppo import batch_invariant_requested, export_batch_invariant_env, get_ppo_ray_runtime_env
from verl.trainer.main_ppo import TaskRunnerV1
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.distributed.device import auto_set_device, is_cuda_available

import verl_omni.trainer.omni  # noqa: F401  — registers @register_trainer("omni_sync")
from verl_omni.trainer.data_actor_runtime_env import data_actor_runtime_env
from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
    CompositePolicyGradientRayTrainer,
    DirectPreferenceRayTrainer,
    PolicyGradientRayTrainer,
)
from verl_omni.trainer.utils.nsight import resolve_controller_nsight_options
from verl_omni.trainer.utils.perf_profiler_trigger import is_perf_profiler_trigger_enabled
from verl_omni.utils.distributed.determinism import (
    prepare_determinism,
    validate_determinism_runtime_env,
)
from verl_omni.utils.logger.rl_insight import enable_rl_insight
from verl_omni.utils.misc.config import (
    resolve_lora_config,
    validate_routing_weight_norm,
)
from verl_omni.utils.misc.config import (
    validate_config as validate_omni_config,
)
from verl_omni.utils.misc.fs import resolve_model_local_dir
from verl_omni.workers.config.omni.distillation import is_self_distillation_enabled
from verl_omni.workers.config.reward import (
    named_streaming_enabled,
    normalize_reward_config,
    reward_pool_is_separate,
    reward_role_required,
    warn_deprecated_reward_config,
)

__all__ = [
    "OmniTaskRunnerV1",
    "RayTrainerTaskRunner",
    "get_ray_trainer_cls",
    "launch_ray_task_runner",
    "main",
    "maybe_set_determinism_env",
    "run_omni",
    "uses_v1_trainer",
]


def get_ray_trainer_cls(config):
    """Return the trainer class selected by ``algorithm.trainer_type`` and model type."""
    trainer_type = config.algorithm.trainer_type
    if trainer_type == "policy_gradient":
        return PolicyGradientRayTrainer
    if trainer_type == "composite_policy_gradient":
        return CompositePolicyGradientRayTrainer
    if trainer_type == "direct_preference":
        if config.actor_rollout_ref.model.get("model_type", "language_model") == "omni_model":
            from verl_omni.trainer.omni.ray_omni_trainer import OmniDirectPreferenceRayTrainer

            return OmniDirectPreferenceRayTrainer
        return DirectPreferenceRayTrainer
    raise ValueError(
        f"Unsupported trainer_type {trainer_type!r}. Expected one of: "
        "'policy_gradient', 'composite_policy_gradient', 'direct_preference'."
    )


_TaskRunnerV1Base = getattr(getattr(TaskRunnerV1, "__ray_metadata__", None), "modified_class", TaskRunnerV1)


@ray.remote(num_cpus=1)
class OmniTaskRunnerV1(_TaskRunnerV1Base):
    """``TaskRunnerV1`` subclass that spawns the omni data actor and keeps agent loops teacher-free
    during self-distillation."""

    def init_streaming_dataloader(self):
        """Spawn the data actor; self-distillation keeps its agent loops teacher-free.

        The actor builds the agent loop manager from the config it is created with, so the
        teacher-free copy is passed here instead of to a manager constructor.
        """
        agent_config = self.config
        if is_self_distillation_enabled(self.config.get("distillation")):
            # DIFF vs upstream: verl AgentLoop gates external teacher lookup on
            # distillation.enabled alone; pass a copy with distillation.enabled=False.
            agent_config = OmegaConf.create(OmegaConf.to_container(self.config, resolve=False))
            with open_dict(agent_config):
                agent_config.distillation.enabled = False

        from verl_omni.trainer.omni.streaming_dataloader import create_omni_streaming_dataloader_actor_cls

        dataloader_cls = create_omni_streaming_dataloader_actor_cls(self.config)
        self.streaming_dataloader = dataloader_cls.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(),
                soft=False,
            ),
            runtime_env=data_actor_runtime_env(),
        ).remote(
            config=agent_config,
            tokenizer=self.trainer.tokenizer,
            processor=self.trainer.processor,
            filter_groups_metric=self.trainer.filter_groups_metric,
        )


class RayTrainerTaskRunner:
    """Ray remote class for executing distributed training with the unified model engine."""

    def __init__(self):
        self.role_worker_mapping = {}
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """Add actor (and optional rollout/ref) workers using the unified model engine."""
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.utils import Role

        from verl_omni.workers.engine_workers import ActorRolloutRefWorker

        actor_rollout_cls = ActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup

        ref_in_actor = resolve_lora_config(config.actor_rollout_ref.model).enabled

        if config.algorithm.sample_source == "offline":
            if not hasattr(Role, "Actor"):
                raise ValueError("Offline training without rollout requires verl Role.Actor support.")
            role = Role.Actor
        elif need_reference_policy(config) and not ref_in_actor:
            role = Role.ActorRolloutRef
        else:
            role = Role.ActorRollout

        self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
        self.mapping[role] = "global_pool"
        return actor_rollout_cls, ray_worker_group_cls

    def init_resource_pool_mgr(self, config):
        """Initialize resource pool manager."""
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if reward_role_required(config) and reward_pool_is_separate(config):
            reward_gpus = config.reward.reward_model.n_gpus_per_node
            reward_nnodes = config.reward.reward_model.nnodes
            if reward_gpus <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if reward_nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [reward_gpus] * reward_nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        elif reward_role_required(config):
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        from verl.single_controller.ray import ResourcePoolManager

        return ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def add_reward_model_resource_pool(self, config):
        """Register reward-model GPU pool for online sampling."""
        from verl.trainer.ppo.utils import Role

        if config.algorithm.sample_source == "online":
            if reward_role_required(config):
                if reward_pool_is_separate(config):
                    self.mapping[Role.RewardModel] = "reward_pool"
                else:
                    self.mapping[Role.RewardModel] = "global_pool"

    def add_ref_policy_worker(self, config, ref_policy_cls):
        """Add reference policy worker if KL loss or KL reward is used."""
        del config, ref_policy_cls
        return

    def get_trainer_cls(self, config):
        """Return the trainer class for this task runner."""
        return get_ray_trainer_cls(config)

    def before_load_tokenizer(self, config):
        """Hook invoked before tokenizer/processor loading."""
        external_lib = config.actor_rollout_ref.model.get("external_lib", None)
        if external_lib:
            from verl.utils.misc.import_utils import import_external_libs

            import_external_libs(external_lib)

    @staticmethod
    def _load_tokenizer_and_processor(config, local_path: str):
        """Load tokenizer and processor for dataset construction."""
        model_cfg = config.actor_rollout_ref.model
        model_type = model_cfg.get("model_type", "language_model")
        trust_remote_code = model_cfg.get("trust_remote_code", False) or config.data.get("trust_remote_code", False)

        if model_type == "omni_model":
            from verl.utils.misc.config import omega_conf_to_dataclass

            from verl_omni.workers.config import OmniModelConfig

            with open_dict(model_cfg):
                if trust_remote_code:
                    model_cfg.trust_remote_code = True
            omni_model_config: OmniModelConfig = omega_conf_to_dataclass(model_cfg)
            return omni_model_config.tokenizer, omni_model_config.get_processor()

        from verl.utils import hf_processor, hf_tokenizer

        tokenizer = hf_tokenizer(model_cfg.tokenizer_path, trust_remote_code=trust_remote_code)
        processor_path = os.path.join(local_path, "processor")
        if not os.path.exists(processor_path):
            processor_path = local_path
        processor = hf_processor(processor_path, trust_remote_code=trust_remote_code, use_fast=True)
        return tokenizer, processor

    def run(self, config):
        """Execute the main training workflow."""
        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        local_path = resolve_model_local_dir(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )

        if config.actor_rollout_ref.model.tokenizer_path is None:
            tokenizer_path = os.path.join(local_path, "tokenizer")
            config.actor_rollout_ref.model.tokenizer_path = (
                tokenizer_path if os.path.exists(tokenizer_path) else local_path
            )

        self.before_load_tokenizer(config)

        tokenizer, processor = self._load_tokenizer_and_processor(config, local_path)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler, get_collate_fn

        collate_fn = get_collate_fn(config.data)
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler_config = config.data.get("train_sampler", config.data.get("sampler", None))
        train_sampler = create_rl_sampler(config.data, train_dataset, sampler_config=train_sampler_config)
        val_sampler_config = config.data.get("val_sampler", None)
        val_sampler = (
            create_rl_sampler(config.data, val_dataset, sampler_config=val_sampler_config)
            if val_sampler_config is not None
            else None
        )

        trainer_cls = self.get_trainer_cls(config)
        trainer = trainer_cls(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            val_sampler=val_sampler,
        )
        trainer.init_workers()
        trainer.fit()


def maybe_set_determinism_env(config: Any) -> None:
    """Propagate determinism env vars before ``ray.init()`` when configured."""
    from verl_omni.utils.misc.config import export_full_determinism_env

    export_full_determinism_env(config)


def _resolve_ppo_runtime_env(config) -> dict[str, Any]:
    signature = inspect.signature(get_ppo_ray_runtime_env)
    if len(signature.parameters) == 0:
        return get_ppo_ray_runtime_env()
    return get_ppo_ray_runtime_env(config)


def launch_ray_task_runner(
    config,
    task_runner_class,
    *,
    enable_transfer_queue_env: bool = False,
) -> None:
    """Initialize Ray (if needed) and run ``task_runner_class.run(config)`` remotely."""
    prepare_determinism(config)
    maybe_set_determinism_env(config)

    # Mirror verl's main_ppo: export before ray.init() so get_ppo_ray_runtime_env()
    # forwards the batch-invariant env pair to every actor worker.
    if batch_invariant_requested(config):
        export_batch_invariant_env()

    if not ray.is_initialized():
        default_runtime_env = _resolve_ppo_runtime_env(config)
        ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        if enable_transfer_queue_env and OmegaConf.select(config, "transfer_queue.enable", default=False):
            # Set on defaults rather than ray_init.runtime_env: the latter can be a
            # struct DictConfig where inserting a new env_vars key raises ConfigKeyError.
            default_runtime_env.setdefault("env_vars", {})["TRANSFER_QUEUE_ENABLE"] = "1"

        platform_runtime_env = get_platform().get_ray_init_kwargs().get("runtime_env", {})
        runtime_env = OmegaConf.merge(default_runtime_env, platform_runtime_env, runtime_env_kwargs)
        validate_determinism_runtime_env(config, runtime_env)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    if (
        is_cuda_available
        and OmegaConf.select(config, "global_profiler.tool") == "nsys"
        and OmegaConf.select(config, "global_profiler.steps") is not None
        and len(OmegaConf.select(config, "global_profiler.steps")) > 0
    ):
        from verl.utils.misc.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        if uses_v1_trainer(config):
            nsight_options = resolve_controller_nsight_options(config)
        else:
            nsight_options = OmegaConf.to_container(
                config.global_profiler.global_tool_config.nsys.controller_nsight_options
            )
        runner = task_runner_class.options(runtime_env={"nsight": nsight_options}).remote()
    else:
        runner = task_runner_class.remote()
    ray.get(runner.run.remote(config))

    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


def uses_v1_trainer(config) -> bool:
    """Return True unless the config explicitly selects offline direct preference training."""
    sample_source = OmegaConf.select(config, "algorithm.sample_source", default="online")
    trainer_type = OmegaConf.select(config, "algorithm.trainer_type", default="policy_gradient")
    return not (sample_source == "offline" and trainer_type == "direct_preference")


def run_omni(config: DictConfig, task_runner_class: Any = None) -> None:
    """Initialize Ray and run distributed Omni training."""
    config = normalize_reward_config(config)
    OmegaConf.resolve(config)
    validate_routing_weight_norm(config, loss_supports_norm=False)
    warn_deprecated_reward_config(config)
    if named_streaming_enabled(config):
        raise ValueError(
            "The Omni entrypoint does not support named reward streaming; "
            "use verl_omni.trainer.main_diffusion_v1 for V1 synchronous diffusion training"
        )
    if is_perf_profiler_trigger_enabled(config):
        if not uses_v1_trainer(config):
            raise ValueError("global_profiler.perf_profiler_trigger requires an Omni V1 trainer")
        if OmegaConf.select(config, "trainer.v1.trainer_mode") != "omni_sync":
            raise ValueError("global_profiler.perf_profiler_trigger on Omni requires trainer.v1.trainer_mode=omni_sync")
    enable_rl_insight(config)

    if uses_v1_trainer(config):
        config.trainer.use_v1 = True
        if task_runner_class is None:
            # Every V1 omni run spawns the omni data actor, self-distillation or not.
            task_runner_class = OmniTaskRunnerV1
        launch_ray_task_runner(
            config,
            task_runner_class,
            enable_transfer_queue_env=True,
        )
        return

    if task_runner_class is None:
        task_runner_class = ray.remote(num_cpus=1)(RayTrainerTaskRunner)
    launch_ray_task_runner(config, task_runner_class)


@hydra.main(config_path="./config", config_name="omni_trainer", version_base=None)
def main(config):
    """Omni model training entrypoint."""
    auto_set_device(config)
    OmegaConf.resolve(config)
    validate_omni_config(config)
    if uses_v1_trainer(config):
        from verl.trainer.ppo.utils import need_critic, need_reference_policy
        from verl.trainer.utils.config import validate_config

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )
    OmegaConf.resolve(config)
    run_omni(config)


if __name__ == "__main__":
    main()
