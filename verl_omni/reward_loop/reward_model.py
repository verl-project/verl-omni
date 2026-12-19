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
"""Controller-side lifecycle and resource management for named reward models."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from omegaconf import OmegaConf
from verl.experimental.reward_loop.reward_model import RewardModelManager
from verl.single_controller.ray.base import split_resource_pool

from verl_omni.utils.asyncio_utils import await_owned
from verl_omni.workers.config.reward import (
    EngineRewardModelConfig,
    NativeRewardModelConfig,
    RewardModelSpec,
    get_reward_model_entries,
    has_reward_models,
    parse_reward_model_config,
    to_mapping,
)

from .accelerator_reward_workers import _IndexedResourcePool

__all__ = [
    "EngineManagedRewardModel",
    "ManagedRewardModel",
    "MultiRewardModelManager",
    "NativeManagedRewardModel",
]

logger = logging.getLogger(__name__)


class MultiRewardModelManager:
    """Create and lifecycle-manage all configured named reward models."""

    def __init__(self, config, resource_pool=None):
        if has_reward_models(config) and config.reward.reward_model.get("enable", False):
            raise ValueError("reward.reward_model.enable cannot be combined with reward.models")
        self.config = config
        self.resource_pool = resource_pool
        self.models: dict[str, ManagedRewardModel] = {}
        self.engine_resource_pools: dict[str, Any] = {}
        self.native_resource_pools: dict[str, Any] = {}

        entries = [
            (name, parse_reward_model_config(name, model)) for name, model in get_reward_model_entries(config).items()
        ]
        base_config = config.reward.reward_model
        fallback_model = base_config.get("model_path")
        engine_entries = [(name, model) for name, model in entries if isinstance(model, EngineRewardModelConfig)]
        native_entries = [(name, model) for name, model in entries if isinstance(model, NativeRewardModelConfig)]

        self.native_device_assignments = self._validate_native_device_assignments(native_entries)
        engine_pools, self.native_resource_pools = self._split_model_resource_pools(
            engine_entries, native_entries, base_config
        )
        self.engine_resource_pools = engine_pools

        for name, model in entries:
            if isinstance(model, EngineRewardModelConfig):
                self.models[name] = EngineManagedRewardModel(
                    name, model, base_config, engine_pools.get(name), fallback_model
                )
            elif model.placement.replica_groups:
                from .native_fsdp import NativeFSDPManagedRewardModel

                self.models[name] = NativeFSDPManagedRewardModel(name, model)
            else:
                self.models[name] = NativeManagedRewardModel(name, model)

    @property
    def reward_model_specs(self) -> dict[str, RewardModelSpec]:
        return {name: model.executor_spec for name, model in self.models.items()}

    @property
    def has_engine_model(self) -> bool:
        return any(isinstance(model, EngineManagedRewardModel) for model in self.models.values())

    def get_reward_model_spec(self, name: str) -> RewardModelSpec:
        try:
            return self.reward_model_specs[name]
        except KeyError as exc:
            raise ValueError(f"Unknown reward model {name!r}") from exc

    def bind_native_workers(self, name: str, workers) -> None:
        model = self.models.get(name)
        if not isinstance(model, NativeManagedRewardModel):
            raise ValueError(f"Reward model {name!r} is not a native model")
        model.bind_workers(workers)

    async def wake_up(self) -> None:
        """Wake independent reward models concurrently."""
        results = await asyncio.gather(*(model.wake_up() for model in self.models.values()), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def sleep(self) -> None:
        """Attempt to sleep every model and report the first lifecycle error."""
        models = list(reversed(self.models.values()))
        results = await asyncio.gather(*(model.sleep() for model in models), return_exceptions=True)
        errors = []
        for model, result in zip(models, results, strict=True):
            if isinstance(result, BaseException):
                errors.append(result)
                logger.error("Failed to sleep reward model %s: %s", model.name, result)
        if errors:
            raise errors[0]

    async def close_native_models(self) -> None:
        """Release native models permanently without changing engine lifecycle."""
        await await_owned(self._close_native_models())

    async def _close_native_models(self) -> None:
        models = [model for model in self.models.values() if isinstance(model, NativeManagedRewardModel)]
        results = await asyncio.gather(*(model.close() for model in models), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    @staticmethod
    def _validate_native_device_assignments(
        native_entries: list[tuple[str, NativeRewardModelConfig]],
    ) -> dict[str, tuple[int, ...]]:
        """Validate overlapping bundle claims for static single-device native workers."""
        assignments: dict[str, tuple[int, ...]] = {}
        claimed_devices: dict[int, NativeRewardModelConfig] = {}
        for name, model in native_entries:
            if model.placement.is_cpu:
                continue
            devices = model.placement.bundle_indices
            for device in devices:
                previous = claimed_devices.setdefault(device, model)
                if previous is model:
                    continue
                if len(devices) != 1 or len(previous.placement.bundle_indices) != 1:
                    raise ValueError(
                        f"Native reward model {name!r} placement.devices overlaps parent-pool index {device} "
                        f"with {previous.name!r}; co-location requires a single device per model"
                    )
                if model.dispatch_batch_size is not None or previous.dispatch_batch_size is not None:
                    raise ValueError(f"Native reward models on bundle {device} require static dispatch")
                if model.resolved_offload != previous.resolved_offload:
                    raise ValueError(f"Native reward models on bundle {device} must use the same offload setting")
            assignments[name] = tuple(devices)
        return assignments

    def _split_engine_resource_pool(self, engine_entries, base_config) -> dict[str, Any]:
        """Return the engine-only view of the parent resource-pool split."""
        engine_pools, _ = self._split_model_resource_pools(engine_entries, [], base_config)
        return engine_pools

    def _split_model_resource_pools(self, engine_entries, native_entries, base_config):
        native_entries = [(name, model) for name, model in native_entries if not model.placement.is_cpu]
        if not engine_entries and not native_entries:
            return {}, {}
        if self.resource_pool is None:
            raise ValueError("Named reward models require a parent resource pool selected by the trainer")

        seen_suffixes: dict[str, str] = {}
        for name, _ in engine_entries:
            sfx = _model_name_suffix(name)
            if sfx in seen_suffixes and seen_suffixes[sfx] != name:
                raise ValueError(
                    f"Engine reward models {seen_suffixes[sfx]!r} and {name!r} collide on actor suffix {sfx!r}"
                )
            seen_suffixes[sfx] = name

        shared_entries = [(name, model) for name, model in engine_entries if model.share_pool]
        disjoint_entries = [(name, model) for name, model in engine_entries if not model.share_pool]
        shared_sizes = {name: model.requested_resource_size(base_config) for name, model in shared_entries}
        shared_span = max(shared_sizes.values(), default=0)
        if shared_span > self.resource_pool.world_size:
            widest = max(shared_sizes, key=shared_sizes.get)
            raise ValueError(
                f"Pool-sharing reward model {widest!r} requests {shared_span} devices, but the parent reward "
                f"pool has only {self.resource_pool.world_size}"
            )

        engine_requested_sizes = [model.requested_resource_size(base_config) for _, model in disjoint_entries]
        engine_requested = shared_span + sum(engine_requested_sizes)
        if engine_requested > self.resource_pool.world_size:
            raise ValueError(
                f"Named reward models request {engine_requested} devices, but the parent reward pool has only "
                f"{self.resource_pool.world_size}"
            )

        native_pools = {}
        for name, _ in native_entries:
            devices = self.native_device_assignments[name]
            highest_device = max(devices)
            if highest_device >= self.resource_pool.world_size:
                raise ValueError(
                    f"Native reward model {name!r} placement.devices contains parent-pool index {highest_device}, "
                    f"but the parent reward pool has only {self.resource_pool.world_size} bundles"
                )
            overlapping_engine_devices = [device for device in devices if device < engine_requested]
            if overlapping_engine_devices:
                raise ValueError(
                    f"Native reward model {name!r} placement.devices overlaps engine allocation at parent-pool "
                    f"indices {overlapping_engine_devices}"
                )
            native_pools[name] = _IndexedResourcePool(self.resource_pool, devices)

        engine_pools = {}
        for name, size in shared_sizes.items():
            split_sizes = [size]
            if size < self.resource_pool.world_size:
                split_sizes.append(self.resource_pool.world_size - size)
            engine_pools[name] = split_resource_pool(self.resource_pool, split_sizes)[0]
        if engine_requested_sizes:
            split_sizes = list(engine_requested_sizes)
            leading = [shared_span] if shared_span else []
            trailing = (
                [self.resource_pool.world_size - engine_requested]
                if engine_requested < self.resource_pool.world_size
                else []
            )
            sub_pools = split_resource_pool(self.resource_pool, leading + split_sizes + trailing)
            offset = len(leading)
            engine_pools.update(
                {
                    name: pool
                    for (name, _), pool in zip(
                        disjoint_entries, sub_pools[offset : offset + len(disjoint_entries)], strict=True
                    )
                }
            )
        return engine_pools, native_pools


def _model_name_suffix(name: str) -> str:
    """Ray-safe suffix for one engine model's colocated worker group names."""
    return re.sub(r"[^0-9A-Za-z_]", "_", str(name)) or "model"


@contextlib.contextmanager
def _suffixed_rollout_replica_names(name: str):
    """Give each engine reward model's colocated rollout actors a unique suffix."""
    import verl.experimental.reward_loop.reward_model as upstream

    original = getattr(upstream, "get_rollout_replica_class", None)
    if not callable(original):
        raise RuntimeError(
            "verl.experimental.reward_loop.reward_model.get_rollout_replica_class is unavailable; "
            "update _suffixed_rollout_replica_names for the pinned verl version."
        )
    suffix = _model_name_suffix(name)

    def _factory(rollout_name):
        base = original(rollout_name)
        base_init = base.__init__
        params = inspect.signature(base_init).parameters
        if "name_suffix" not in params and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            raise RuntimeError(f"Rollout replica {base.__name__}.__init__ does not accept name_suffix")

        def __init__(self, *args, **kwargs):
            kwargs.setdefault("name_suffix", suffix)
            base_init(self, *args, **kwargs)

        return type(f"{base.__name__}_{suffix}", (base,), {"__init__": __init__, "__module__": base.__module__})

    upstream.get_rollout_replica_class = _factory
    try:
        yield
    finally:
        upstream.get_rollout_replica_class = original


class ManagedRewardModel(ABC):
    """A named reward model with an explicit asynchronous lifecycle."""

    def __init__(self, spec: RewardModelSpec, offload: bool):
        self.spec = spec
        self.offload = offload

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def executor_spec(self) -> RewardModelSpec:
        return self.spec

    @abstractmethod
    async def wake_up(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def sleep(self) -> None:
        raise NotImplementedError


class EngineManagedRewardModel(ManagedRewardModel):
    """Engine-backed model owned by the upstream ``RewardModelManager``."""

    def __init__(self, name: str, model, base_config, resource_pool, fallback_model=None):
        if not isinstance(model, EngineRewardModelConfig):
            model = parse_reward_model_config(name, model)
        offload = model.resolved_offload
        config = _prepare_engine_config(model, base_config, fallback_model)
        with _suffixed_rollout_replica_names(name):
            self.reward_model_manager = RewardModelManager(config, resource_pool)
        super().__init__(
            RewardModelSpec(
                name=name,
                backend="engine",
                model_path=config.model_path,
                router_address=self.reward_model_manager.get_router_address(),
            ),
            offload=offload,
        )

    async def wake_up(self) -> None:
        if self.offload:
            await asyncio.to_thread(self.reward_model_manager.wake_up)

    async def sleep(self) -> None:
        if self.offload:
            await asyncio.to_thread(self.reward_model_manager.sleep)


class NativeManagedRewardModel(ManagedRewardModel):
    """Native model state owned by explicitly placed reward workers."""

    def __init__(self, name: str, model):
        if not isinstance(model, NativeRewardModelConfig):
            model = parse_reward_model_config(name, model)
        offload = model.resolved_offload
        self.placement = model.placement
        executor_config = {"model": model.executor.model, "kwargs": model.executor.kwargs}

        super().__init__(
            RewardModelSpec(
                name=name,
                backend="native",
                model_path=model.model_path,
                executor_config=executor_config,
                device_type=model.placement.resource,
            ),
            offload=offload,
        )
        self._workers = None
        self._resident = False
        self._closed = False
        self._lifecycle_lock = asyncio.Lock()

    def bind_workers(self, workers) -> None:
        self._workers = list(workers)

    async def _run_worker_lifecycle(self, method: str) -> None:
        if self._workers is None:
            raise RuntimeError(f"Native reward model {self.name!r} has no bound workers")
        refs = []
        submission_error = None
        try:
            for worker in self._workers:
                refs.append(getattr(worker, method).remote(self.name))
        except BaseException as exc:
            submission_error = exc
        results = await asyncio.gather(*refs, return_exceptions=True)
        if submission_error is not None:
            raise submission_error
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def wake_up(self) -> None:
        await await_owned(self._wake_up())

    async def _wake_up(self) -> None:
        async with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError(f"Native reward model {self.name!r} is closed")
            if not self.offload and self._resident and not self.placement.is_cpu:
                return
            await self._run_worker_lifecycle("wake_up_reward_model")
            self._resident = True

    async def sleep(self) -> None:
        await await_owned(self._sleep())

    async def _sleep(self) -> None:
        async with self._lifecycle_lock:
            if self._closed:
                return
            if not self.offload:
                return
            await self._run_worker_lifecycle("sleep_reward_model")
            self._resident = False

    async def close(self) -> None:
        await await_owned(self._close())

    async def _close(self) -> None:
        async with self._lifecycle_lock:
            if self._closed:
                return
            await self._run_worker_lifecycle("close_reward_model")
            self._resident = False
            self._closed = True


def _prepare_engine_config(model, base_config, fallback_model=None):
    if not isinstance(model, EngineRewardModelConfig):
        model = parse_reward_model_config("engine", model)
    offload = model.resolved_offload
    config = OmegaConf.merge(
        OmegaConf.create(to_mapping(base_config)),
        OmegaConf.create(model.to_engine_overrides()),
    )
    config.enable = True
    if config.get("model_path") is None:
        config.model_path = fallback_model
    if config.get("model_path") is None:
        raise ValueError("Engine reward model requires model_path")
    if config.get("rollout") is None:
        raise ValueError("Engine reward model requires rollout config")
    config.rollout.free_cache_engine = offload
    config.rollout.enable_sleep_mode = offload
    if OmegaConf.is_missing(config.rollout, "name") or config.rollout.get("name") == "???":
        config.rollout.name = "vllm"
    engine_kwargs = config.rollout.get("engine_kwargs") or {}
    vllm_kwargs = engine_kwargs.get("vllm") or {}
    if config.rollout.name == "vllm" and vllm_kwargs.get("runner") == "pooling":
        worker_extension_cls = "verl_omni.workers.rollout.vllm_rollout.pooling_utils.PoolingRewardModelWorkerExtension"
        if vllm_kwargs.get("worker_extension_cls") is None:
            config.rollout.engine_kwargs.vllm.worker_extension_cls = worker_extension_cls
    return config
