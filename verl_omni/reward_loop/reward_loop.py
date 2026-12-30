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
import copy
import logging
from collections.abc import Callable

import numpy as np
import ray
import torch
from omegaconf import open_dict
from ray._private.state import available_resources_per_node
from tensordict import TensorDict
from verl.experimental.reward_loop import RewardLoopManager
from verl.experimental.reward_loop.reward_loop import RewardLoopWorker
from verl.protocol import DataProto
from verl.trainer.ppo.reward import resolve_reward_manager_cls

from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.utils.misc.asyncio_utils import await_owned, settle_owned
from verl_omni.workers.config.reward import (
    accelerator_workers_enabled,
    get_reward_model_entries,
    has_fsdp_reward_models,
    has_reward_models,
    parse_reward_model_config,
    resolve_reward_model_name,
    streaming_reward_enabled,
    validate_reward_model_terms,
)

from .replica_dispatch import dispatch_reward_groups
from .reward_model import MultiRewardModelManager
from .reward_model_executor import (
    EngineRewardExecutor,
    NativeRewardExecutor,
    build_engine_reward_executors,
    build_native_reward_executors,
)
from .streaming import merge_reward_outputs

logger = logging.getLogger(__name__)

_FSDP_FACADE_CPUS = 1


def _validate_named_reward_manager_cls(reward_manager_cls) -> None:
    from .reward_manager.multi import MultiRewardManager

    if reward_manager_cls is MultiRewardManager or not issubclass(reward_manager_cls, MultiRewardManager):
        raise ValueError(
            "reward.models requires a MultiRewardManager subclass with an input contract; "
            f"got {reward_manager_cls.__name__!r}."
        )


class OmniRewardLoopWorker(RewardLoopWorker):
    """RewardLoopWorker with named engine and native reward executors."""

    def __init__(
        self,
        config,
        reward_router_address=None,
        reward_model_specs=None,
    ):
        self.reward_model_specs = reward_model_specs or {}
        self.engine_reward_executors: dict[str, EngineRewardExecutor] = build_engine_reward_executors(
            self.reward_model_specs
        )
        self.native_reward_executors: dict[str, NativeRewardExecutor] = build_native_reward_executors(
            self.reward_model_specs
        )
        super().__init__(config, reward_router_address)

    def _init_reward_fn(self):
        super()._init_reward_fn()
        if hasattr(self.reward_manager, "set_reward_executors"):
            self.reward_manager.set_reward_executors(
                self.engine_reward_executors,
                self.native_reward_executors,
            )

    def get_score_node_id(self) -> str:
        """Report the actual Ray node receiving this worker's scoring payloads."""
        return ray.get_runtime_context().get_node_id()

    async def compute_score_batch(self, data: DataProto) -> list[dict]:
        """Keep sample work inside its RPC lifetime, including on failure."""
        results = await asyncio.gather(
            *(self.compute_score(data[index : index + 1]) for index in range(len(data))),
            return_exceptions=True,
        )
        failure = next((result for result in results if isinstance(result, ArtifactContractError)), None)
        if failure is not None:
            raise failure
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    def get_native_scorer_stats(self) -> dict[str, dict[str, int | float]]:
        """Read local class-based scorer counters without changing model residency."""
        return {
            name: stats
            for name, executor in self.native_reward_executors.items()
            if hasattr(executor, "get_runtime_stats") and (stats := executor.get_runtime_stats())
        }

    async def wake_up_reward_model(self, model_name: str) -> None:
        try:
            executor = self.native_reward_executors[model_name]
        except KeyError as exc:
            raise ValueError(f"Worker has no native reward model {model_name!r}") from exc
        await executor.wake_up()

    async def sleep_reward_model(self, model_name: str) -> None:
        try:
            executor = self.native_reward_executors[model_name]
        except KeyError as exc:
            raise ValueError(f"Worker has no native reward model {model_name!r}") from exc
        await executor.sleep()

    async def close_reward_model(self, name: str | None = None) -> None:
        """Drain and close one native executor, or all when ``name`` is None.

        Caller cancellation is reported after all submitted closes settle.
        """
        await await_owned(self._close_reward_model(name))

    async def _close_reward_model(self, name: str | None = None) -> None:
        if name is None:
            executors = self.native_reward_executors.values()
        else:
            try:
                executors = (self.native_reward_executors[name],)
            except KeyError as exc:
                raise ValueError(f"Worker has no native reward model {name!r}") from exc
        results = await asyncio.gather(*(executor.close() for executor in executors), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


class OmniFSDPRewardLoopWorker(OmniRewardLoopWorker):
    """One CPU scoring facade represents one complete FSDP rank group."""

    def __init__(self, config, specs, workers, processor_path, timeout):
        from .native_fsdp import NativeFSDPExecutor, attach_replica

        self._replica = attach_replica(workers, processor_path, timeout)
        super().__init__(config, reward_model_specs=specs)
        name = next(iter(specs))
        self.native_reward_executors = {name: NativeFSDPExecutor(self._replica, specs[name].executor_config["model"])}
        self.reward_manager.set_reward_executors({}, self.native_reward_executors)

    async def compute_score_batch(self, data: DataProto) -> list[dict]:
        from verl_omni.utils.reward_score.image_preference_utils import SingleImageRequiredError

        from .native_fsdp import NativeFSDPRequestError

        try:
            return await super().compute_score_batch(data)
        except RuntimeError as error:
            if not self._replica._closed and isinstance(
                error.__cause__, NativeFSDPRequestError | SingleImageRequiredError
            ):
                raise NativeFSDPRequestError(str(error)) from error
            raise

    def ready(self):
        """Acknowledge successful facade construction."""
        return self._replica.worker_group.world_size


class OmniRewardLoopManager(RewardLoopManager):
    """RewardLoopManager that can start/stop the profiler on the reward-model rollout servers.

    The reward-model servers are the same ``RolloutReplica`` stack as the actor rollout
    servers, whose per-server profiler fan-out already exists (``RolloutReplica.start_profile``);
    upstream ``RewardLoopManager`` just exposes no caller for it. The trainer invokes these
    around the phase where the servers actually score: the generation phase when reward
    computation streams with rollout, or ``compute_rm_score`` in colocate mode. Configured
    via ``reward.reward_model.rollout.profiler``.
    """

    def __init__(self, config, rm_resource_pool=None, accelerator_resource_pool=None):
        self._score_lock = asyncio.Lock()
        self._preserve_reward_components = config.reward.get("aggregation") == "preserve_components"
        if self._preserve_reward_components:
            if not has_reward_models(config):
                raise ValueError("preserve_components requires named reward.models.")
            loss_mode = config.actor_rollout_ref.actor.diffusion_loss.loss_mode
            if config.algorithm.get("trainer_type") != "direct_preference" or loss_mode != "omni_nft":
                raise ValueError(
                    "reward.aggregation=preserve_components requires the OmniNFT direct-preference trainer; "
                    "use reward.aggregation=weighted_sum for this trainer."
                )
        self.accelerator_resource_pool = accelerator_resource_pool
        enable_streaming = streaming_reward_enabled(config)
        named_reward_manager_cls = None
        if has_reward_models(config):
            validate_reward_model_terms(config)
            named_reward_manager_cls = resolve_reward_manager_cls(config)
            _validate_named_reward_manager_cls(named_reward_manager_cls)
        self.multi_reward_model_manager = MultiRewardModelManager(
            config,
            # The trainer maps Role.RewardModel to global_pool or reward_pool.
            # Each named model receives a sub-pool from this one parent.
            resource_pool=rm_resource_pool,
        )
        use_accelerator_workers = accelerator_workers_enabled(config)
        if self.multi_reward_model_manager.models or use_accelerator_workers:
            if use_accelerator_workers and config.reward.reward_model.get("enable", False):
                raise ValueError("Accelerator reward workers cannot be combined with reward.reward_model.enable=True")
            if self.multi_reward_model_manager.models and not config.reward.get("reward_functions"):
                raise ValueError("reward.models requires non-empty reward.reward_functions")
            self.config = config
            self.reward_model_manager = None
            self.reward_router_address = None
            self.reward_loop_workers_class = ray.remote(OmniRewardLoopWorker)
            self.reward_manager_cls = named_reward_manager_cls or resolve_reward_manager_cls(config)
            self._init_reward_loop_workers()
        else:
            super().__init__(config=config, rm_resource_pool=rm_resource_pool)
        if self.multi_reward_model_manager.models and enable_streaming:
            try:
                asyncio.run(self.multi_reward_model_manager.wake_up())
            except BaseException as wake_error:
                try:
                    asyncio.run(self.multi_reward_model_manager.close_native_models())
                except BaseException as close_error:
                    raise BaseExceptionGroup(
                        "Native reward startup and cleanup failed", [wake_error, close_error]
                    ) from None
                raise

    @property
    def reward_loop_worker_handles(self):
        """Expose manager-owned workers for per-sample scoring.

        Returns:
            None when disabled, a legacy actor list, or a mapping from named
            reward groups to replica tuples. The caller does not own teardown.
        """
        if not streaming_reward_enabled(self.config):
            return None
        if self.multi_reward_model_manager.models:
            return {name: tuple(workers) for name, workers in self._reward_worker_groups.items()}
        return super().reward_loop_worker_handles

    def get_native_scorer_stats(self) -> dict[str, list[dict[str, dict[str, int | float]]]]:
        """Query every reward worker explicitly, preserving group and worker identity."""
        groups = getattr(self, "_reward_worker_groups", {})
        if not groups:
            return {}
        calls = [
            (name, worker.get_native_scorer_stats.remote()) for name, workers in groups.items() for worker in workers
        ]
        snapshots = ray.get([ref for _, ref in calls])
        result = {name: [] for name in groups}
        for (name, _), snapshot in zip(calls, snapshots, strict=True):
            result[name].append(snapshot)
        return result

    def _init_reward_loop_workers(self):
        self.reward_loop_workers_class = ray.remote(OmniRewardLoopWorker)
        specs = self.multi_reward_model_manager.reward_model_specs
        self._reward_worker_groups = {}
        self._reward_worker_group_configs = {}
        self._reward_dispatch_batch_sizes = {}

        if self.multi_reward_model_manager.models:
            entries = self.config.reward.reward_functions
            models = get_reward_model_entries(self.config)
            native_names = {name for name, spec in specs.items() if spec.backend == "native"}
            terms_by_group = {}
            shared_terms = {}
            for term_name, term in entries.items():
                model_name = resolve_reward_model_name(term_name, term, models)
                if model_name in native_names:
                    terms_by_group.setdefault(model_name, {})[term_name] = term
                else:
                    shared_terms[term_name] = term

            shared_workers = []
            cpu_fsdp = None
            try:
                if shared_terms:
                    for name in terms_by_group:
                        owner = self.multi_reward_model_manager.models[name]
                        if owner.placement.is_cpu and owner.placement.replica_groups:
                            self._check_cpu_fsdp_capacity(owner)
                            cpu_fsdp = owner
                            break
                    group_config = self._copy_reward_config(shared_terms)
                    shared_workers.extend(
                        self._create_node_affinity_workers(
                            group_config,
                            {name: spec for name, spec in specs.items() if spec.backend == "engine"},
                            "engine_reward_loop_worker",
                        )
                    )
                    self._register_worker_group("shared", shared_workers, group_config)
                    if any(specs[name].device_type == "cpu" for name in terms_by_group):
                        # Start shared actors before native replicas reserve the available CPUs.
                        ray.get(
                            [worker.__ray_ready__.remote() for worker in shared_workers],
                            timeout=cpu_fsdp.timeout if cpu_fsdp is not None else None,
                        )

                self._register_native_worker_groups(terms_by_group, models, specs)
            except BaseException as startup:
                if cpu_fsdp is not None and shared_workers:
                    from .native_fsdp import terminate_ranks

                    try:
                        terminate_ranks(shared_workers, min(cpu_fsdp.timeout, 10))
                    except BaseException as cleanup:
                        raise BaseExceptionGroup(
                            "FSDP startup and shared worker cleanup failed", [startup, cleanup]
                        ) from None
                raise

            if not self._reward_worker_groups:
                raise ValueError("reward.models produced no reward worker groups")
            self.reward_loop_workers = self._flatten_worker_groups()
            return

        if specs:
            self._register_worker_group(
                "shared",
                list(self._create_node_affinity_workers(self.config, specs, "reward_loop_worker")),
                self.config,
            )
            self.reward_loop_workers = self._reward_worker_groups["shared"]
            return

        use_accelerator_workers = accelerator_workers_enabled(self.config)
        if use_accelerator_workers:
            accelerator_resource_pool = self.accelerator_resource_pool
            if accelerator_resource_pool is None:
                raise ValueError("Accelerator reward workers require an accelerator resource pool")
            from .accelerator_reward_workers import build_accelerator_reward_workers

            self.reward_loop_workers = build_accelerator_reward_workers(
                config=self.config,
                reward_loop_workers_class=self.reward_loop_workers_class,
                accelerator_resource_pool=accelerator_resource_pool,
                reward_router_address=self.reward_router_address,
                reward_model_specs=specs,
            )
            self._register_worker_group("legacy", self.reward_loop_workers, self.config)
            return
        super()._init_reward_loop_workers()

    def _copy_reward_config(self, reward_functions):
        group_config = copy.deepcopy(self.config)
        with open_dict(group_config.reward):
            group_config.reward.reward_functions = copy.deepcopy(reward_functions)
            group_config.reward.num_workers = self.config.reward.num_workers
        return group_config

    def _register_worker_group(self, name, workers, config):
        self._reward_worker_groups[name] = workers
        self._reward_worker_group_configs[name] = config

    def _flatten_worker_groups(self):
        return [worker for workers in self._reward_worker_groups.values() for worker in workers]

    def _create_node_affinity_workers(self, config, specs, name_prefix):
        node_ids = [node["NodeID"] for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) > 0]
        if not node_ids:
            raise ValueError("No alive Ray node with CPU resources is available for reward workers")
        for index in range(config.reward.num_workers):
            yield self.reward_loop_workers_class.options(
                name=f"{name_prefix}_{index}",
                scheduling_strategy=ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(
                    node_id=node_ids[index % len(node_ids)], soft=True
                ),
            ).remote(config, self.reward_router_address, specs)

    def _register_native_worker_groups(self, terms_by_model, models, specs):
        groups = {}
        single_device_owners = {}
        for name in terms_by_model:
            placement = self.multi_reward_model_manager.models[name].placement
            group = name
            if not placement.is_cpu and len(placement.devices) == 1:
                group = single_device_owners.setdefault(placement.devices[0], name)
            groups.setdefault(group, []).append(name)

        for name, members in groups.items():
            model = parse_reward_model_config(name, models[name])
            if model.dispatch_batch_size is not None:
                self._reward_dispatch_batch_sizes[name] = model.dispatch_batch_size
            placement = model.placement
            terms = {term_name: term for member in members for term_name, term in terms_by_model[member].items()}
            group_config = self._copy_reward_config(terms)
            with open_dict(group_config.reward):
                group_config.reward.num_workers = (
                    len(placement.replica_groups)
                    if placement.replica_groups
                    else placement.num_replicas
                    if placement.is_cpu
                    else len(placement.devices)
                )
            if placement.replica_groups:
                workers = self._create_fsdp_workers(group_config, specs[name], model)
            else:
                workers = self._create_native_workers(
                    group_config,
                    {member: specs[member] for member in members},
                    name,
                    f"native_reward_loop_worker_{name}",
                )
            self._register_worker_group(name, workers, group_config)
            for member in members:
                self.multi_reward_model_manager.bind_native_workers(member, workers)

    def _create_native_workers(self, config, specs, model_name, name_prefix):
        model = self.multi_reward_model_manager.models[model_name]
        if model.placement.is_cpu:
            placement = model.placement
            return [
                self.reward_loop_workers_class.options(
                    num_cpus=placement.cpus_per_worker,
                    name=f"{name_prefix}_{index}",
                ).remote(config, None, specs)
                for index in range(placement.num_replicas)
            ]

        from .accelerator_reward_workers import build_accelerator_reward_workers

        resource_pool = self.multi_reward_model_manager.native_resource_pools.get(model_name)
        if resource_pool is None:
            raise ValueError(f"Native reward model {model_name!r} requires an allocated resource pool")
        return build_accelerator_reward_workers(
            config=config,
            reward_loop_workers_class=self.reward_loop_workers_class,
            accelerator_resource_pool=resource_pool,
            reward_router_address=self.reward_router_address,
            reward_model_specs=specs,
            worker_name_prefix=name_prefix,
        )

    def _check_cpu_fsdp_capacity(self, owner):
        node_id = ray.get_runtime_context().get_node_id()
        capacity = available_resources_per_node().get(node_id, {}).get("CPU", 0)
        placement = owner.placement
        required = sum(len(group) * placement.cpus_per_worker + _FSDP_FACADE_CPUS for group in placement.replica_groups)
        if required > capacity:
            raise ValueError(
                f"FSDP reward model {owner.name!r} requires {required} CPUs on the controller node "
                f"for ranks and scoring workers, but only {capacity:g} CPUs are currently available"
            )
        return node_id

    def _create_fsdp_workers(self, config, spec, model):
        from .native_fsdp import build_replica, resolve_processor_path, validate_executor_config

        validate_executor_config(model.executor)
        processor_path = resolve_processor_path(model)
        owner = self.multi_reward_model_manager.models[model.name]
        facade = ray.remote(OmniFSDPRewardLoopWorker)
        placement = model.placement
        if placement.is_cpu:
            node_id = self._check_cpu_fsdp_capacity(owner)
            strategy = ray.util.scheduling_strategies.NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            facade = facade.options(num_cpus=_FSDP_FACADE_CPUS, scheduling_strategy=strategy)
        workers = []
        try:
            for indices in placement.replica_groups:
                if placement.is_cpu:
                    ranks = owner.build_cpu_ranks(model, strategy)
                else:
                    replica = build_replica(
                        self.multi_reward_model_manager.resource_pool,
                        model.model_path,
                        processor_path,
                        timeout=model.fsdp.timeout,
                        collective_timeout=model.fsdp.collective_timeout,
                        bundle_indices=indices,
                        executor_model=model.executor.model,
                    )
                    ranks = replica.worker_group.workers
                    owner.bind_rank_workers(ranks)
                worker = facade.remote(config, {model.name: spec}, ranks, processor_path, model.fsdp.timeout)
                workers.append(worker)
                owner.bind_workers(workers)
                ray.get(worker.ready.remote(), timeout=model.fsdp.timeout)
        except BaseException as exc:
            errors = [exc]
            try:
                owner._terminate_owned()
            except BaseException as cleanup:
                errors.append(cleanup)
            raise BaseExceptionGroup("FSDP scoring worker construction failed", errors) from None
        return workers

    def compute_rm_score(self, data, *, on_release: Callable[[], None] | None = None):
        """Score a batch synchronously. See `async_compute_rm_score` for release confirmation."""
        if not self.multi_reward_model_manager.models:
            if on_release is not None:
                raise ValueError("Release confirmation requires named reward models")
            return super().compute_rm_score(data)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.async_compute_rm_score(data, on_release=on_release))
        raise RuntimeError("compute_rm_score() cannot run inside an event loop; await async_compute_rm_score() instead")

    async def _drain_lifecycle(self, operation):
        """Keep accepted lifecycle work owned until completion, even on cancellation."""
        result, error, cancellation = await settle_owned(operation)
        if cancellation is not None:
            if isinstance(error, Exception):
                logger.error("Reward lifecycle failed while draining cancellation", exc_info=error)
            raise cancellation
        if error is not None:
            raise error
        return result

    async def async_compute_rm_score(self, data, *, on_release: Callable[[], None] | None = None):
        """Score a batch and optionally acknowledge release before returning or raising.

        The callback runs at most once under the score lock after accepted scoring
        work settles and reward wake and sleep succeed. It confirms reward release
        for this call only. The caller owns rollout restoration and must serialize
        access across the handoff and use offload-enabled shared models with an
        acknowledged sleep contract. The callback must be synchronous, must not
        re-enter scoring, and must not raise.
        """
        if not self.multi_reward_model_manager.models:
            if on_release is not None:
                raise ValueError("Release confirmation requires named reward models")
            return await asyncio.to_thread(super().compute_rm_score, data)
        async with self._score_lock:
            if on_release is not None:
                return await self._score_with_release_confirmation(data, on_release)
            scoring_error = None
            try:
                await self._drain_lifecycle(self.multi_reward_model_manager.wake_up())
                return await self._compute_named_model_scores(data)
            except BaseException as exc:
                scoring_error = exc
                raise
            finally:
                try:
                    await self._drain_lifecycle(self.multi_reward_model_manager.sleep())
                except Exception:
                    if scoring_error is None:
                        raise
                    logger.exception("Failed to sleep reward models after scoring failed")

    async def _score_with_release_confirmation(self, data, on_release):
        models = self.multi_reward_model_manager
        _, wake_error, primary_error = await settle_owned(models.wake_up())
        if wake_error is None and primary_error is None:
            try:
                result = await self._compute_named_model_scores(data, preserve_scoring_error_on_cancel=True)
            except BaseException as exc:
                primary_error = exc

        _, sleep_error, sleep_cancellation = await settle_owned(models.sleep())
        if isinstance(primary_error, asyncio.CancelledError):
            sleep_cancellation = None
        released = wake_error is None and sleep_error is None
        if released:
            on_release()

        # A failed wake can leave a fail-closed worker whose later sleep is a no-op.
        if wake_error is not None:
            wake_error.add_note("Named reward wake failed")
        if sleep_error is not None:
            sleep_error.add_note("Named reward sleep failed")
        errors = [error for error in (wake_error, primary_error, sleep_cancellation, sleep_error) if error is not None]
        if not errors:
            return result
        if len(errors) == 1:
            raise errors[0]
        message = "Named reward scoring failed" if released else "Named reward release unconfirmed"
        raise BaseExceptionGroup(message, errors)

    async def _compute_named_model_scores(
        self, data: DataProto, *, preserve_scoring_error_on_cancel: bool = False
    ) -> DataProto:
        if has_fsdp_reward_models(self.config):
            group_outputs = await dispatch_reward_groups(
                data,
                self._reward_worker_groups,
                self._reward_dispatch_batch_sizes,
                rpc_owners={
                    name: self.multi_reward_model_manager.models[name]
                    for name, entry in get_reward_model_entries(self.config).items()
                    if entry.get("placement", {}).get("replica_groups")
                },
            )
        else:
            group_outputs = await dispatch_reward_groups(
                data,
                self._reward_worker_groups,
                self._reward_dispatch_batch_sizes,
                preserve_scoring_error_on_cancel=preserve_scoring_error_on_cancel,
            )

        merged_scores = []
        merged_infos = []
        for index in range(len(data)):
            result = merge_reward_outputs([outputs[index] for outputs in group_outputs.values()])
            merged_scores.append(result["reward_score"])
            merged_infos.append(result["reward_extra_info"])

        meta_info = {}
        if self._preserve_reward_components:
            reward_names = sorted(self.config.reward.reward_functions)
            if not reward_names or not merged_infos:
                raise ValueError("Component rewards require non-empty reward functions and samples.")
            try:
                rm_scores = torch.tensor(
                    [[info[f"reward/{name}"] for name in reward_names] for info in merged_infos],
                    dtype=torch.float32,
                )
            except KeyError as exc:
                raise ValueError(f"Missing required component reward: {exc}") from exc
            if not torch.isfinite(rm_scores).all():
                raise ValueError("Required component rewards must be finite before actor update.")
            meta_info["reward_names"] = reward_names
        else:
            rm_scores = self.reward_manager_cls.assemble_rm_scores(data, merged_scores)
        batch = TensorDict({"rm_scores": rm_scores}, batch_size=len(data))
        reward_extra_keys = list(dict.fromkeys(key for info in merged_infos for key in info))
        non_tensor_batch = {key: np.array([info.get(key) for info in merged_infos]) for key in reward_extra_keys}
        return DataProto(
            batch=batch,
            non_tensor_batch=non_tensor_batch,
            meta_info={"reward_extra_keys": reward_extra_keys, **meta_info},
        )

    def start_profile(self, **kwargs) -> None:
        """Start profiling on all reward-model rollout servers. No-op without a reward model."""
        self._run_on_replicas("start_profile", **kwargs)

    def stop_profile(self) -> None:
        """Stop profiling on all reward-model rollout servers. No-op without a reward model."""
        self._run_on_replicas("stop_profile")

    def _run_on_replicas(self, method: str, **kwargs) -> None:
        if self.reward_model_manager is None:
            return
        replicas = self.reward_model_manager.rollout_replicas

        async def run_all():
            await asyncio.gather(*[getattr(replica, method)(**kwargs) for replica in replicas])

        asyncio.run(run_all())
