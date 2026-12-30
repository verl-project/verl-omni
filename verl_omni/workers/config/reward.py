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
"""Worker configuration contracts for named reward models."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from verl.base_config import BaseConfig
from verl.utils.distributed.device import get_device_name
from verl.utils.misc.config import omega_conf_to_dataclass

# Shared verbatim so the launch notices and the manager-level warning cannot drift.
DEPRECATED_AUDIO_MANAGER_MESSAGE = (
    "AudioRewardManager is deprecated since v0.4.0 and will be removed in a future release. "
    "Set reward.reward_manager.name=MultiAudioRewardManager and configure scorers under "
    "reward.reward_functions. See docs/algo/named_reward_models.md."
)
DEPRECATED_USE_ACCELERATOR_MESSAGE = (
    "reward.custom_reward_function.use_accelerator is deprecated since v0.4.0 and will be removed "
    "in a future release. Set reward.accelerator_workers.enabled instead."
)
DEPRECATED_VISUAL_MANAGER_MESSAGE = (
    "VisualRewardManager is deprecated since v0.4.0 and will be removed in a future release. "
    "Set reward.reward_manager.name=MultiVisualRewardManager and configure scorers under "
    "reward.reward_functions; see docs/algo/named_reward_models.md."
)

__all__ = [
    "DEPRECATED_AUDIO_MANAGER_MESSAGE",
    "DEPRECATED_VISUAL_MANAGER_MESSAGE",
    "REWARD_TERM_METADATA_KEYS",
    "EngineRewardModelConfig",
    "NativeRewardModelConfig",
    "NativeRewardFSDPConfig",
    "NativeRewardModelExecutorConfig",
    "RewardModelConfig",
    "RewardModelPlacementConfig",
    "RewardModelSpec",
    "StreamingRewardConfig",
    "accelerator_workers_enabled",
    "get_reward_model_entries",
    "get_streaming_reward_config",
    "has_engine_reward_models",
    "has_native_reward_models",
    "has_fsdp_reward_models",
    "has_reward_models",
    "is_engine_backend",
    "named_streaming_enabled",
    "normalize_reward_config",
    "parse_reward_model_placement",
    "parse_reward_model_config",
    "resolve_reward_model_name",
    "reward_is_enabled",
    "reward_pool_is_separate",
    "reward_role_required",
    "streaming_reward_enabled",
    "to_mapping",
    "validate_reward_model_terms",
    "validate_reward_weight_sum",
    "warn_deprecated_reward_config",
]

REWARD_TERM_METADATA_KEYS = frozenset(
    {
        "path",
        "name",
        "model",
        "weight",
        "required",
        "independent",
        "routing_weights",
        "use_rollout_sampling_params",
    }
)
_SCORER_FIELDS = REWARD_TERM_METADATA_KEYS | {"kwargs"}


def _same_typed_value(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if left is right:
        return True
    if not left == right:
        return False
    if isinstance(left, Mapping):
        if len(left) != len(right):
            return False
        remaining = list(right.items())
        for key, value in left.items():
            for index, (other_key, other_value) in enumerate(remaining):
                if _same_typed_value(key, other_key):
                    if not _same_typed_value(value, other_value):
                        return False
                    remaining.pop(index)
                    break
            else:
                return False
        return True
    if isinstance(left, list | tuple):
        return len(left) == len(right) and all(
            _same_typed_value(left_value, right_value) for left_value, right_value in zip(left, right, strict=True)
        )
    return True


def normalize_reward_config(config: DictConfig | dict[str, Any]) -> DictConfig | dict[str, Any]:
    """Project explicit scorer entries onto the existing multi-reward manager config.

    Resolve the selected subtree while it is still attached to its original parent,
    so both relative and absolute interpolations retain their Hydra meaning.
    Legacy configurations are returned unchanged.
    """
    reward = config.get("reward")
    if reward is None or "scorers" not in reward or reward.get("scorers") is None:
        return config

    scorers = reward.get("scorers")
    if not isinstance(scorers, DictConfig | Mapping) or not scorers:
        raise ValueError("reward.scorers must be a non-empty mapping")
    manager = reward.get("reward_manager") or {}
    module = manager.get("module") if isinstance(manager, Mapping) else None
    if (
        not isinstance(manager, Mapping)
        or not isinstance(module, Mapping)
        or manager.get("name") != "MultiVisualRewardManager"
        or manager.get("source") != "importlib"
        or module.get("path") != "pkg://verl_omni.reward_loop.reward_manager"
    ):
        raise ValueError(
            "reward.scorers requires reward.reward_manager.name=MultiVisualRewardManager, "
            "reward.reward_manager.source=importlib, and "
            "reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager"
        )
    custom = reward.get("custom_reward_function") or {}
    if custom.get("path"):
        raise ValueError("reward.scorers conflicts with reward.custom_reward_function.path")

    entries = (
        OmegaConf.to_container(scorers, resolve=True, throw_on_missing=True)
        if isinstance(scorers, DictConfig)
        else deepcopy(scorers)
    )
    projected = {}
    for term, entry in entries.items():
        if not isinstance(term, str) or not term:
            raise ValueError("reward.scorers names must be non-empty strings")
        if not isinstance(entry, Mapping):
            raise ValueError(f"reward.scorers.{term} must be a mapping")
        unknown = set(entry) - _SCORER_FIELDS
        if unknown:
            raise ValueError(f"reward.scorers.{term} has unknown fields: {sorted(unknown)}")
        for field_name in ("path", "name"):
            if not isinstance(entry.get(field_name), str) or not entry[field_name]:
                raise ValueError(f"reward.scorers.{term}.{field_name} must be a non-empty string")
        kwargs = entry.get("kwargs")
        if kwargs is None:
            kwargs = {}
        if not isinstance(kwargs, Mapping):
            raise ValueError(f"reward.scorers.{term}.kwargs must be a mapping or null")
        reserved = set(kwargs) & _SCORER_FIELDS
        if reserved:
            raise ValueError(f"reward.scorers.{term}.kwargs contains reserved fields: {sorted(reserved)}")
        projected[term] = {**{key: value for key, value in entry.items() if key != "kwargs"}, **kwargs}

    existing = reward.get("reward_functions")
    if existing:
        existing_entries = (
            OmegaConf.to_container(existing, resolve=True, throw_on_missing=True)
            if isinstance(existing, DictConfig)
            else existing
        )
        if (
            not isinstance(existing_entries, Mapping)
            or not _same_typed_value(list(existing_entries), list(projected))
            or any(
                not isinstance(existing_entry, Mapping)
                or not _same_typed_value(dict(existing_entry), dict(projected_entry))
                for existing_entry, projected_entry in zip(existing_entries.values(), projected.values(), strict=True)
            )
        ):
            raise ValueError("reward.scorers conflicts with reward.reward_functions")
        return config

    normalized = deepcopy(config)
    if isinstance(normalized, DictConfig):
        with open_dict(normalized.reward):
            normalized.reward.reward_functions = projected
    else:
        normalized["reward"]["reward_functions"] = projected
    return normalized


@dataclass
class StreamingRewardConfig(BaseConfig):
    """Bound named reward submissions from each diffusion agent worker."""

    # Auto-select eligible named deployments unless the caller forces streaming or batch scoring.
    enabled: bool | None = None
    # Maximum samples generating or scoring per agent worker, including draining requests.
    max_inflight: int = 8
    # Score expiry in seconds from scoring start; null disables it. Accepted RPCs still drain before returning.
    timeout: float | None = None
    # Optional generated fields sent to named groups; media fields are always retained. Null keeps all fields.
    extra_fields: list[str] | None = None
    # Prefer available reward replicas on the same Ray node as the submitting agent.
    prefer_local_workers: bool = False

    def __post_init__(self) -> None:
        if self.extra_fields is not None and (
            not isinstance(self.extra_fields, list)
            or any(not isinstance(key, str) or not key for key in self.extra_fields)
            or len(set(self.extra_fields)) != len(self.extra_fields)
        ):
            raise ValueError("reward.streaming.extra_fields must be a list of distinct non-empty strings or null")
        if self.enabled is not None and not isinstance(self.enabled, bool):
            raise ValueError("reward.streaming.enabled must be a boolean or null")
        if not isinstance(self.prefer_local_workers, bool):
            raise ValueError("reward.streaming.prefer_local_workers must be a boolean")
        if self.prefer_local_workers and self.enabled is False:
            raise ValueError("reward.streaming.prefer_local_workers requires named reward streaming")
        _validate_positive_int(self.max_inflight, "reward.streaming.max_inflight")
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, int | float)
            or not isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("reward.streaming.timeout must be a finite positive number or null")


def get_streaming_reward_config(config) -> StreamingRewardConfig:
    """Read the validated streaming settings, including legacy config defaults."""
    value = config.get("reward", {}).get("streaming")
    if isinstance(value, StreamingRewardConfig):
        return value
    if value is None:
        return StreamingRewardConfig()
    if not isinstance(value, Mapping):
        raise ValueError("reward.streaming must be a mapping")
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    # Structured config conversion can coerce strings and integers to booleans.
    if value.get("enabled") is not None and not isinstance(value["enabled"], bool):
        raise ValueError("reward.streaming.enabled must be a boolean or null")
    if not isinstance(value.get("prefer_local_workers", False), bool):
        raise ValueError("reward.streaming.prefer_local_workers must be a boolean")
    settings = omega_conf_to_dataclass(value, StreamingRewardConfig)
    for key, raw in value.items():
        if raw != settings[key]:
            raise ValueError(f"Invalid reward.streaming.{key}: {raw!r}")
    return settings


@dataclass
class RewardModelPlacementConfig(BaseConfig):
    """Placement for one native reward replica deployment.

    ``accelerator`` keeps the existing contract: ``devices`` are global logical
    bundle indices in the trainer-selected parent resource pool.  ``cpu`` uses
    ordinary Ray CPU actors counted by ``num_replicas``. CPU ``replica_groups``
    instead declare logical rank labels and reserve ``cpus_per_worker`` per rank.
    Neither CPU path requires an accelerator parent pool.
    """

    # Global accelerator bundle indices in the trainer-selected parent pool.
    devices: list[int] = field(default_factory=list)
    # Ordered GPU bundles or CPU rank labels for each two-rank FSDP replica.
    replica_groups: list[list[int]] = field(default_factory=list)
    # Ray resource kind used to place complete native replicas.
    resource: str = "accelerator"
    # CPU capacity per actor, including each rank in a CPU group.
    cpus_per_worker: int = 1
    # Number of complete CPU replicas; accelerator replicas use devices.
    num_replicas: int | None = None

    def __post_init__(self) -> None:
        if self.resource not in ("accelerator", "cpu"):
            raise ValueError("Native reward model placement.resource must be 'accelerator' or 'cpu'")
        if self.is_cpu:
            if self.devices:
                raise ValueError("CPU placement uses num_replicas or replica_groups; remove placement.devices")
            if self.replica_groups and self.num_replicas is not None:
                raise ValueError("CPU FSDP replica_groups and num_replicas are mutually exclusive")
            if not self.replica_groups:
                _validate_positive_int(self.num_replicas, "Native reward model placement.num_replicas")
        elif self.num_replicas is not None:
            raise ValueError("placement.num_replicas is only supported for resource='cpu'")
        if self.replica_groups:
            if self.devices:
                raise ValueError("placement.devices and placement.replica_groups are mutually exclusive")
            if not isinstance(self.replica_groups, list) or any(
                not isinstance(group, list) or len(group) != 2 for group in self.replica_groups
            ):
                raise ValueError("FSDP placement.replica_groups requires non-empty two-rank groups")
        elif not isinstance(self.devices, list) or (not self.is_cpu and not self.devices):
            raise ValueError("Native reward model placement.devices must be a non-empty list")
        devices = self.bundle_indices
        if any(isinstance(device, bool) or not isinstance(device, int) or device < 0 for device in devices):
            raise ValueError("Native reward model placement.devices must contain non-negative integers")
        if len(set(devices)) != len(devices):
            raise ValueError("Native reward model placement.devices must not contain duplicates")
        _validate_positive_int(self.cpus_per_worker, "Native reward model placement.cpus_per_worker")
        if self.resource == "accelerator" and self.cpus_per_worker != 1:
            raise ValueError("Native reward model placement.cpus_per_worker is only supported for resource='cpu'")

    @property
    def is_cpu(self) -> bool:
        """Whether the deployment uses ordinary Ray CPU resources."""
        return self.resource == "cpu"

    @property
    def bundle_indices(self) -> list[int]:
        """Declared accelerator bundles or CPU rank labels, preserving group/rank order."""
        return [index for group in self.replica_groups for index in group] if self.replica_groups else self.devices

    @classmethod
    def from_mapping(cls, name: str, value) -> RewardModelPlacementConfig:
        placement = to_mapping(value)
        allowed = {"devices", "replica_groups", "resource", "cpus_per_worker", "num_replicas"}
        _reject_unknown_fields(name, placement, allowed, prefix="placement.")
        if "devices" in placement and "replica_groups" in placement:
            raise ValueError("placement.devices and placement.replica_groups are mutually exclusive")
        if placement.get("resource", "accelerator") == "accelerator" and not (
            {"devices", "replica_groups"} & placement.keys()
        ):
            raise ValueError(f"Native reward model {name!r} requires placement.devices")
        try:
            return cls(
                devices=placement.get("devices", []),
                replica_groups=placement.get("replica_groups", []),
                resource=placement.get("resource", "accelerator"),
                cpus_per_worker=placement.get("cpus_per_worker", 1),
                num_replicas=placement.get("num_replicas"),
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Native reward model {name!r} {exc}") from exc


@dataclass
class NativeRewardModelExecutorConfig(BaseConfig):
    """Import contract for one worker-local native reward model."""

    model: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or ":" not in self.model or not all(self.model.rsplit(":", 1)):
            raise ValueError("Native reward model requires executor.model")
        if not isinstance(self.kwargs, dict):
            raise TypeError("Native reward model executor.kwargs must be a mapping")

    @classmethod
    def from_mapping(cls, name: str, value) -> NativeRewardModelExecutorConfig:
        executor = to_mapping(value)
        _reject_unknown_fields(name, executor, {"model", "kwargs"}, prefix="executor.")
        return cls(
            model=executor.get("model", ""),
            kwargs=to_mapping(executor.get("kwargs")),
        )


@dataclass
class RewardModelConfig(BaseConfig):
    """Fields shared by every named reward model."""

    name: str = ""
    backend: str = ""
    offload: bool | None = None
    model_path: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Reward model name must be a non-empty string")
        if self.offload is not None and not isinstance(self.offload, bool):
            raise ValueError("Reward model offload must be a boolean")
        if self.model_path is not None and (not isinstance(self.model_path, str) or not self.model_path):
            raise ValueError("Reward model model_path must be a non-empty string or null")

    @property
    def resolved_offload(self) -> bool:
        return self.offload if self.offload is not None else True


@dataclass
class EngineRewardModelConfig(RewardModelConfig):
    """Complete user-facing schema for one engine-backed reward model."""

    replicas: int = 1
    n_gpus_per_node: int | None = None
    nnodes: int | None = None
    rollout: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend != "engine":
            raise ValueError(f"Engine reward model {self.name!r} requires backend='engine'")
        _validate_positive_int(self.replicas, f"Engine reward model {self.name!r} replicas")
        if (self.n_gpus_per_node is None) != (self.nnodes is None):
            raise ValueError(f"Engine reward model {self.name!r} must set both n_gpus_per_node and nnodes")
        if self.n_gpus_per_node is not None:
            _validate_positive_int(
                self.n_gpus_per_node,
                f"Engine reward model {self.name!r} n_gpus_per_node",
            )
            _validate_positive_int(self.nnodes, f"Engine reward model {self.name!r} nnodes")
        if not isinstance(self.rollout, dict):
            raise TypeError(f"Engine reward model {self.name!r} rollout must be a mapping")
        lifecycle_aliases = sorted(set(self.rollout) & {"free_cache_engine", "enable_sleep_mode"})
        if lifecycle_aliases:
            raise ValueError(
                f"Engine reward model {self.name!r} must configure lifecycle with offload; "
                f"remove rollout settings {lifecycle_aliases}"
            )

    @classmethod
    def from_mapping(cls, name: str, value) -> EngineRewardModelConfig:
        model = to_mapping(value)
        allowed = {
            "backend",
            "offload",
            "model_path",
            "replicas",
            "n_gpus_per_node",
            "nnodes",
            "rollout",
        }
        _reject_unknown_fields(name, model, allowed)
        return cls(
            name=name,
            backend=model.get("backend", ""),
            offload=model.get("offload"),
            model_path=model.get("model_path"),
            replicas=model.get("replicas", 1),
            n_gpus_per_node=model.get("n_gpus_per_node"),
            nnodes=model.get("nnodes"),
            rollout=to_mapping(model.get("rollout")),
        )

    def rollout_world_size(self, base_config) -> int:
        base_rollout = to_mapping(base_config.get("rollout"))
        merged = {**base_rollout, **self.rollout}
        parallel_sizes = []
        for field_name in (
            "tensor_model_parallel_size",
            "data_parallel_size",
            "pipeline_model_parallel_size",
        ):
            value = merged.get(field_name, 1)
            _validate_positive_int(value, f"Engine reward model {self.name!r} rollout.{field_name}")
            parallel_sizes.append(value)
        return self.replicas * parallel_sizes[0] * parallel_sizes[1] * parallel_sizes[2]

    def requested_resource_size(self, base_config) -> int:
        world_size = self.rollout_world_size(base_config)
        requested = self.n_gpus_per_node * self.nnodes if self.n_gpus_per_node is not None else world_size
        if requested < world_size or requested % world_size:
            raise ValueError(
                f"Engine reward model {self.name!r} allocation ({requested}) must be a multiple of "
                f"rollout world size ({world_size})"
            )
        return requested

    def to_engine_overrides(self) -> dict[str, Any]:
        values = {
            "model_path": self.model_path,
            "n_gpus_per_node": self.n_gpus_per_node,
            "nnodes": self.nnodes,
            "rollout": self.rollout,
        }
        return {key: value for key, value in values.items() if value is not None}


@dataclass
class NativeRewardFSDPConfig(BaseConfig):
    """Deadlines for an opt-in, synchronous two-rank native deployment."""

    timeout: float = 120
    collective_timeout: float = 30

    def __post_init__(self):
        for name in ("timeout", "collective_timeout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"FSDP {name} must be a finite positive number")


@dataclass
class NativeRewardModelConfig(RewardModelConfig):
    """Complete user-facing schema for one worker-local native reward model."""

    placement: RewardModelPlacementConfig | None = None
    executor: NativeRewardModelExecutorConfig | None = None
    # Null preserves static splitting; a positive size enables completion-driven dispatch.
    dispatch_batch_size: int | None = None
    # Only replica_groups opts into FSDP; deadlines never change flat placement.
    fsdp: NativeRewardFSDPConfig | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend != "native":
            raise ValueError(f"Native reward model {self.name!r} requires backend='native'")
        if not isinstance(self.placement, RewardModelPlacementConfig):
            raise ValueError(f"Native reward model {self.name!r} requires placement.devices")
        if not isinstance(self.executor, NativeRewardModelExecutorConfig):
            raise ValueError(f"Native reward model {self.name!r} requires executor.model")
        if self.dispatch_batch_size is not None:
            _validate_positive_int(self.dispatch_batch_size, f"Native reward model {self.name!r} dispatch_batch_size")
        if self.placement.replica_groups:
            if not self.model_path:
                raise ValueError("Native FSDP requires an explicit immutable model_path")
            if self.fsdp is None:
                object.__setattr__(self, "fsdp", NativeRewardFSDPConfig())
            elif not isinstance(self.fsdp, NativeRewardFSDPConfig):
                raise ValueError("fsdp must be a NativeRewardFSDPConfig")
        elif self.fsdp is not None:
            raise ValueError("fsdp requires placement.replica_groups")

        if "device" in self.executor.kwargs:
            configured_device = self.executor.kwargs["device"]
            if not isinstance(configured_device, str | torch.device):
                raise ValueError(
                    f"Native reward model {self.name!r} executor.kwargs.device must be a device string or torch.device"
                )
            try:
                device = torch.device(configured_device)
            except (TypeError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Native reward model {self.name!r} executor.kwargs.device is invalid") from exc
            expected_device_type = "cpu" if self.placement.is_cpu else get_device_name()
            if device.type != expected_device_type or (device.type == "cpu" and not self.placement.is_cpu):
                raise ValueError(
                    f"Native reward model {self.name!r} executor.kwargs.device={str(device)!r} "
                    f"conflicts with placement.resource={self.placement.resource!r}"
                )

    @classmethod
    def from_mapping(cls, name: str, value) -> NativeRewardModelConfig:
        model = to_mapping(value)
        allowed = {"backend", "offload", "model_path", "placement", "executor", "dispatch_batch_size", "fsdp"}
        _reject_unknown_fields(name, model, allowed)
        placement = RewardModelPlacementConfig.from_mapping(name, model.get("placement"))
        fsdp_values = to_mapping(model.get("fsdp"))
        _reject_unknown_fields(name, fsdp_values, {"timeout", "collective_timeout"}, prefix="fsdp.")
        return cls(
            name=name,
            backend=model.get("backend", ""),
            offload=model.get("offload"),
            model_path=model.get("model_path"),
            placement=placement,
            executor=NativeRewardModelExecutorConfig.from_mapping(name, model.get("executor")),
            dispatch_batch_size=model.get("dispatch_batch_size"),
            fsdp=NativeRewardFSDPConfig(**fsdp_values) if model.get("fsdp") is not None else None,
        )


@dataclass
class RewardModelSpec(BaseConfig):
    """Static model metadata copied to reward-loop workers."""

    name: str = ""
    backend: str = ""
    model_path: str | None = None
    router_address: str | None = None
    executor_config: dict[str, Any] = field(default_factory=dict)
    # Worker-local executor device; accelerator selection is platform-specific.
    device_type: str = "accelerator"


def to_mapping(value) -> dict[str, Any]:
    """Convert an OmegaConf mapping to a plain dictionary without resolving values."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if OmegaConf.is_config(value):
        result = OmegaConf.to_container(value, resolve=False)
        if isinstance(result, dict):
            return result
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Expected a mapping, got {type(value).__name__}")


def get_reward_model_entries(config):
    """Return configured named reward models."""
    return config.get("reward", {}).get("models", {}) or {}


def has_reward_models(config) -> bool:
    """Return whether at least one named reward model is configured."""
    return bool(get_reward_model_entries(config))


def is_engine_backend(backend: str | None) -> bool:
    """Return whether a backend name selects the managed engine path."""
    return backend == "engine"


def has_engine_reward_models(config) -> bool:
    """Return whether any configured named model uses the engine backend."""
    return any(is_engine_backend(model.get("backend")) for model in get_reward_model_entries(config).values())


def has_native_reward_models(config) -> bool:
    """Return whether any configured named model uses the native backend."""
    return any(model.get("backend") == "native" for model in get_reward_model_entries(config).values())


def has_fsdp_reward_models(config) -> bool:
    """Whether explicit rank-group placement opts into native FSDP."""
    return any(
        model.get("backend") == "native" and model.get("placement", {}).get("replica_groups")
        for model in (config.get("reward", {}).get("models", {}) or {}).values()
    )


def resolve_reward_model_name(term_name: str, term, models) -> str | None:
    """Resolve an explicit model reference or the same-name shorthand."""
    model_name = term.get("model")
    if model_name is None and term_name in models:
        model_name = term_name
    return model_name


def validate_reward_weight_sum(terms) -> None:
    """Check the weight sum of a complete recipe before splitting its terms across workers."""
    total_weight = sum(float(term.get("weight", 1.0)) for term in terms.values())
    if total_weight <= 0:
        raise ValueError(
            f"Total weight of reward functions must be > 0, got {total_weight}. Check reward.reward_functions config."
        )


def validate_reward_model_terms(config) -> None:
    """Validate named-model references before allocating model resources."""
    models = get_reward_model_entries(config)
    fsdp_models = {
        name
        for name, entry in models.items()
        if entry.get("backend") == "native" and entry.get("placement", {}).get("replica_groups")
    }
    if fsdp_models:
        if len(models) != 1:
            raise ValueError("The initial native FSDP path supports one named deployment")
        if reward_role_required(config) and (
            not reward_pool_is_separate(config) or config.reward.reward_model.get("nnodes", 1) != 1
        ):
            raise ValueError("Native FSDP requires a dedicated single-node reward pool")
        trainer = config.get("trainer", {})
        if not trainer.get("use_v1", False) or trainer.get("v1", {}).get("trainer_mode", "sync") != "sync":
            raise ValueError("Native FSDP requires synchronous V1 diffusion training")
        if config.reward.get("streaming", {}).get("enabled", False):
            raise ValueError("Native FSDP does not support streaming rewards")
    terms = config.reward.get("reward_functions", {}) or {}
    if terms:
        validate_reward_weight_sum(terms)
    for term_name, term in terms.items():
        model_name = resolve_reward_model_name(term_name, term, models)
        if model_name is None:
            continue
        if model_name not in models:
            raise ValueError(f"Reward term {term_name!r} references unknown model {model_name!r}")
        if model_name in fsdp_models and term.get("required") is not True:
            raise ValueError(f"Native FSDP term {term_name!r} requires required=true so group loss is fatal")
        has_function = term.get("path") is not None and term.get("name") is not None
        if not has_function:
            raise ValueError(
                f"Reward model {model_name!r} needs path/name in reward term {term_name!r} "
                "to turn model output into a score"
            )


def reward_is_enabled(config) -> bool:
    """Return whether either the legacy or named-model reward path is enabled."""
    reward_model = config["reward"].get("reward_model", {})
    return bool(reward_model.get("enable", False) or has_reward_models(config))


def reward_scoring_configured(config) -> bool:
    """Return whether any reward scorer, model-based or model-free, is configured."""
    if reward_is_enabled(config):
        return True
    custom_reward = config.reward.get("custom_reward_function", {}) or {}
    if custom_reward.get("path"):
        return True
    if config.reward.get("reward_functions", None):
        return True
    return bool(config.reward.get("scorers", None))


def reward_role_required(config) -> bool:
    """Whether the reward loop needs the trainer-selected parent resource pool."""
    if config.reward.reward_model.get("enable", False) or has_engine_reward_models(config):
        return True
    for model in get_reward_model_entries(config).values():
        if model.get("backend") != "native":
            continue
        placement = model.get("placement") or {}
        resource = placement.get("resource", "accelerator")
        if resource == "accelerator":
            return True
    return False


def reward_pool_is_separate(config) -> bool:
    """Return whether reward models use the dedicated parent resource pool."""
    return bool(config["reward"].get("reward_model", {}).get("enable_resource_pool", False))


def _streaming_blocker(config, models) -> str | None:
    trainer = config.get("trainer", {})
    if not trainer.get("use_v1", False) or trainer.get("v1", {}).get("trainer_mode") != "sync":
        return "Named reward streaming requires V1 synchronous diffusion training"
    if config.get("algorithm", {}).get("trainer_type", "policy_gradient") != "policy_gradient":
        return "Named reward streaming requires algorithm.trainer_type=policy_gradient"
    if config["reward"].get("aggregation", "weighted_sum") != "weighted_sum":
        return "Named reward streaming requires reward.aggregation=weighted_sum"
    if has_fsdp_reward_models(config):
        return "Native FSDP does not support streaming rewards"
    for model in models.values():
        backend = model.get("backend")
        if is_engine_backend(backend):
            base = config["reward"].get("reward_model", {}).get("rollout") or {}
            rollout = model.get("rollout") or {}
            engine = rollout.get("name", "???")
            if engine == "???":
                engine = base.get("name", "vllm")
            if engine not in {"vllm", "sglang", "???"}:
                return "Named reward streaming requires a vllm or sglang engine"
        elif backend == "native":
            if (model.get("placement") or {}).get("resource", "accelerator") != "accelerator":
                return "Named reward streaming requires accelerator placement on every native model"
        else:
            return "Named reward streaming requires native or engine reward models"
    if not reward_pool_is_separate(config):
        return "Named reward streaming requires reward.reward_model.enable_resource_pool=true"
    if any(model.get("offload", True) is not False for model in models.values()):
        return "Named reward streaming requires offload=false on every reward model"
    return None


def named_streaming_enabled(config) -> bool:
    """Resolve auto mode conservatively and reject incompatible explicit requests."""
    settings = get_streaming_reward_config(config)
    enabled = True if settings.prefer_local_workers else settings.enabled
    if enabled is False:
        return False
    models = get_reward_model_entries(config)
    if not models:
        if enabled:
            option = "prefer_local_workers" if settings.prefer_local_workers else "enabled"
            raise ValueError(f"reward.streaming.{option} requires named reward.models")
        return False
    if enabled is None:
        agent = config.get("actor_rollout_ref", {}).get("rollout", {}).get("agent", {})
        if agent.get("agent_loop_manager_class") or config.get("omni_skip", {}).get("reward", {}).get("enable"):
            return False
    blocker = _streaming_blocker(config, models)
    if enabled and blocker:
        raise ValueError(blocker)
    return blocker is None


def streaming_reward_enabled(config) -> bool:
    """Keep legacy per-sample dispatch independent of the named-model switch."""
    named = named_streaming_enabled(config)
    if has_reward_models(config):
        return named
    legacy = config.get("reward", {}).get("reward_model", {})
    return not legacy.get("enable", False) or bool(legacy.get("enable_resource_pool", False))


def accelerator_workers_enabled(config) -> bool:
    """Whether existing custom reward workers use accelerator placement."""
    reward = config.reward
    accelerator_workers = reward.get("accelerator_workers", {}) or {}
    custom_reward = reward.get("custom_reward_function", {}) or {}
    if custom_reward.get("use_accelerator", False):
        warnings.warn(DEPRECATED_USE_ACCELERATOR_MESSAGE, DeprecationWarning, stacklevel=2)
    return bool(accelerator_workers.get("enabled", False) or custom_reward.get("use_accelerator", False))


def warn_deprecated_reward_config(config) -> None:
    """Emit the trainer-launch deprecation notices for legacy reward paths."""
    reward = config.get("reward", {}) or {}
    custom_reward = reward.get("custom_reward_function", {}) or {}
    reward_manager = reward.get("reward_manager", {}) or {}
    reward_model = reward.get("reward_model", {}) or {}
    if custom_reward.get("use_accelerator", False):
        warnings.warn(DEPRECATED_USE_ACCELERATOR_MESSAGE, DeprecationWarning, stacklevel=3)
    manager_name = reward_manager.get("name")
    visual_manager = manager_name == "VisualRewardManager"
    if visual_manager:
        warnings.warn(DEPRECATED_VISUAL_MANAGER_MESSAGE, DeprecationWarning, stacklevel=3)
    elif manager_name == "AudioRewardManager":
        warnings.warn(DEPRECATED_AUDIO_MANAGER_MESSAGE, DeprecationWarning, stacklevel=3)
    if visual_manager and reward_model.get("enable", False) and not reward.get("reward_functions"):
        warnings.warn(
            "The single global reward model (reward.reward_model.enable=true with one "
            "reward.custom_reward_function) is deprecated since v0.4.0 and will be removed in a future "
            "release. Configure a named engine model under reward.models and bind it from "
            "reward.reward_functions; see docs/algo/named_reward_models.md.",
            DeprecationWarning,
            stacklevel=3,
        )


def parse_reward_model_placement(name: str, value) -> RewardModelPlacementConfig:
    """Build and validate one native model placement schema."""
    return RewardModelPlacementConfig.from_mapping(name, value)


def parse_reward_model_config(name: str, value) -> EngineRewardModelConfig | NativeRewardModelConfig:
    """Parse and validate one named reward model before resource allocation."""
    model = to_mapping(value)
    backend = model.get("backend")
    if backend == "engine":
        return EngineRewardModelConfig.from_mapping(name, model)
    if backend == "native":
        return NativeRewardModelConfig.from_mapping(name, model)
    raise ValueError(f"Reward model {name!r} has unsupported backend {backend!r}; expected one of engine, native")


def _reject_unknown_fields(
    name: str,
    value: dict[str, Any],
    allowed: set[str],
    *,
    prefix: str = "",
) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        fields = ", ".join(f"{prefix}{field}" for field in unknown)
        raise ValueError(f"Reward model {name!r} has unsupported fields: {fields}")


def _validate_positive_int(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
