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

import asyncio
import logging
import os
from copy import deepcopy
from pprint import pprint

import hydra
import ray
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from verl.trainer.constants_ppo import (
    available_physical_cores,
    batch_invariant_requested,
    export_batch_invariant_env,
    get_ppo_ray_runtime_env,
)
from verl.utils.device import auto_set_device, is_cuda_available
from verl.utils.import_utils import load_class_from_fqn

from verl_omni.utils.config import export_full_determinism_env, validate_config
from verl_omni.utils.determinism import (
    prepare_determinism,
    validate_determinism_runtime_env,
)
from verl_omni.utils.diffusion_attention import validate_attention_consistency
from verl_omni.utils.rl_insight import enable_rl_insight
from verl_omni.workers.config.reward import (
    get_reward_model_entries,
    has_fsdp_reward_models,
    named_streaming_enabled,
    normalize_reward_config,
    parse_reward_model_config,
    validate_reward_model_terms,
    warn_deprecated_reward_config,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def run_diffusion_v1(config, task_runner_class=None) -> None:
    """Initialize Ray and run distributed v1 diffusion training.

    Args:
        config: Training configuration object containing all necessary parameters
                for distributed diffusion training including Ray initialization
                settings, model paths, and training hyperparameters.
        task_runner_class: For recipe to change TaskRunner.
    """
    config = normalize_reward_config(config)
    OmegaConf.resolve(config)
    prepare_determinism(config)
    warn_deprecated_reward_config(config)
    if named_streaming_enabled(config):
        manager_class_fqn = OmegaConf.select(config, "actor_rollout_ref.rollout.agent.agent_loop_manager_class")
        if manager_class_fqn:
            from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopManagerTQ

            manager_cls = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
            if not (
                isinstance(manager_cls, type)
                and issubclass(manager_cls, DiffusionAgentLoopManagerTQ)
                and callable(manager_cls.create)
                and callable(manager_cls.raise_if_reward_failed)
            ):
                raise ValueError(
                    "Named reward streaming requires agent_loop_manager_class to extend "
                    "DiffusionAgentLoopManagerTQ with callable create and raise_if_reward_failed methods"
                )
    # Reject unsupported profiling combinations before starting Ray or workers.
    if OmegaConf.select(config, "global_profiler.steps"):
        if (
            OmegaConf.select(config, "global_profiler.tool") == "nsys"
            and OmegaConf.select(
                config, "global_profiler.global_tool_config.nsys.controller_nsight_options.capture-range"
            )
            == "cudaProfilerApi"
        ):
            raise ValueError(
                "Diffusion V1 does not support controller-side Nsight capture-range=cudaProfilerApi. "
                "Remove global_profiler.global_tool_config.nsys.controller_nsight_options.capture-range; "
                "worker-side capture-range settings are unaffected."
            )
        if OmegaConf.select(config, "actor_rollout_ref.rollout.profiler.enable", default=False) and OmegaConf.select(
            config, "global_profiler.profile_continuous_steps", default=False
        ):
            raise ValueError(
                "Diffusion V1 rollout profiling requires global_profiler.profile_continuous_steps=False. "
                "Disable actor_rollout_ref.rollout.profiler.enable for actor-only continuous profiling."
            )

    # TransferQueue is required for v1; force-enable it before ray.init() so
    # TRANSFER_QUEUE_ENABLE is exported to every worker through the runtime env.
    config.transfer_queue.enable = True
    enable_rl_insight(config)

    export_full_determinism_env(config)
    if OmegaConf.select(config, "critic", default=None) is not None and batch_invariant_requested(config):
        export_batch_invariant_env()

    ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
    # Merge into a fresh config: user-provided env_vars may be in struct mode.
    runtime_env = OmegaConf.merge(
        get_ppo_ray_runtime_env(),
        ray_init_kwargs.get("runtime_env", {}),
    )
    if config.transfer_queue.enable:
        runtime_env = OmegaConf.merge(runtime_env, {"env_vars": {"TRANSFER_QUEUE_ENABLE": "1"}})
    validate_determinism_runtime_env(config, runtime_env)
    if not ray.is_initialized():
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    task_runner_class = task_runner_class or DiffusionTaskRunnerV1
    # An existing Ray job cannot inherit later changes to the driver's environment.
    runner_runtime_env = {"env_vars": OmegaConf.to_container(runtime_env.env_vars)}

    if (
        is_cuda_available
        and OmegaConf.select(config, "global_profiler.tool") == "nsys"
        and OmegaConf.select(config, "global_profiler.steps") is not None
        and len(OmegaConf.select(config, "global_profiler.steps")) > 0
    ):
        from verl.utils.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        from verl_omni.trainer.main_diffusion import _resolve_controller_nsight_options

        nsight_options = _resolve_controller_nsight_options(config)
        runner_runtime_env["nsight"] = nsight_options
    runner = task_runner_class.options(runtime_env=runner_runtime_env).remote()
    ray.get(runner.run.remote(config))

    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


def finish_training_resources(trainer, config, close_queue, primary_error=None, close_agent_loops=None):
    """Settle agent work, release owned reward models and always attempt queue shutdown."""
    errors = [] if primary_error is None else [primary_error]
    if close_agent_loops is not None:
        try:
            close_agent_loops()
        except BaseException as exc:
            errors.append(exc)
    try:
        manager = getattr(trainer, "reward_loop_manager", None)
        if manager is not None and (has_fsdp_reward_models(config) or named_streaming_enabled(config)):
            asyncio.run(manager.multi_reward_model_manager.close_native_models())
    except BaseException as exc:
        errors.append(exc)
    try:
        close_queue()
    except BaseException as exc:
        errors.append(exc)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("Training and resource cleanup failed", errors)


@ray.remote(num_cpus=1)  # keep the controller off the head node, as the v0 entrypoint does
class DiffusionTaskRunnerV1:
    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

        # Mirror verl's TaskRunnerV1: the job-wide OMP default is gone from the
        # runtime env (#8592 scopes it to the offload-carrying training workers),
        # so the runner sets its own thread count for the dataloader-driving process.
        value = str(available_physical_cores())
        os.environ["OMP_NUM_THREADS"] = value
        torch.set_num_threads(int(value))

    def init_agent_loop_manager(self):
        from verl_omni.agent_loop import create_diffusion_agent_loop_manager
        from verl_omni.workers.config.reward import get_streaming_reward_config

        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        create = create_diffusion_agent_loop_manager
        if manager_class_fqn:
            create = load_class_from_fqn(manager_class_fqn, "AgentLoopManager").create
        handles = self.trainer.get_reward_handles()
        agent_config = self.config
        if isinstance(handles, dict) and get_streaming_reward_config(self.config).extra_fields_by_scorer:
            agent_config = deepcopy(self.config)
            with open_dict(agent_config.reward):
                agent_config.reward["_scorers_by_group"] = self.trainer.reward_loop_manager.scorers_by_group
        self.agent_loop_manager = create(
            config=agent_config,
            llm_client=self.trainer.get_llm_client(),
            reward_loop_worker_handles=handles,
        )

    def _close_agent_loops(self):
        if named_streaming_enabled(self.config):
            self._close_reward_streaming()
            return
        if self.agent_loop_manager is None:
            return
        worker_cls = getattr(self.agent_loop_manager, "agent_loop_workers_class", None)
        custom_manager = self.config.actor_rollout_ref.rollout.agent.get("agent_loop_manager_class")
        if custom_manager and not callable(getattr(worker_cls, "close", None)):
            return
        ray.get([worker.close.remote() for worker in self.agent_loop_manager.agent_loop_workers], timeout=30)

    def run(self, config: DictConfig):
        """Run the v1 diffusion training process."""
        import transfer_queue as tq

        from verl_omni.trainer.diffusion.v1 import resolve_diffusion_trainer_cls

        # TransferQueue is required for v1; force-enable it regardless of the yaml default.
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        # initialize transfer queue inside the Ray task runner
        tq.init(config.transfer_queue)
        primary_error = None
        try:
            trainer_cls = resolve_diffusion_trainer_cls(config)
            self.trainer = trainer_cls(config=config)
            self.trainer.init()
            self.init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
        except BaseException as exc:
            primary_error = exc
        finally:
            finish_training_resources(self.trainer, config, tq.close, primary_error, self._close_agent_loops)

    def _close_reward_streaming(self):
        from verl_omni.agent_loop.diffusion_agent_loop_tq import wait_for_agent_rpcs

        if self.agent_loop_manager is not None:
            workers = self.agent_loop_manager.agent_loop_workers
            wait_for_agent_rpcs(worker.close_reward_streaming.remote() for worker in workers)


@hydra.main(config_path="./config", config_name="diffusion_trainer", version_base=None)
def main(config):
    """Main entry point for v1 diffusion training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)
    OmegaConf.resolve(config)
    config = normalize_reward_config(config)
    validate_config(config)
    validate_attention_consistency(config)

    if has_fsdp_reward_models(config):
        from verl_omni.reward_loop.native_fsdp import validate_executor_config

        validate_reward_model_terms(config)
        if not is_cuda_available:
            raise ValueError("Native FSDP requires a supported GPU runtime")
        for name, entry in get_reward_model_entries(config).items():
            model = parse_reward_model_config(name, entry)
            validate_executor_config(model.executor)
            if max(model.placement.bundle_indices) >= config.reward.reward_model.n_gpus_per_node:
                raise ValueError("Native FSDP bundle index exceeds the dedicated reward pool")

    if config.trainer.get("use_v1", False):
        run_diffusion_v1(config)
    else:
        # Explicit opt-out of the (default since v0.3.0) V1 trainer: fall back
        # to the legacy v0 entrypoint, which emits the deprecation warning.
        from verl_omni.trainer.main_diffusion import run_diffusion

        run_diffusion(config)


if __name__ == "__main__":
    main()
