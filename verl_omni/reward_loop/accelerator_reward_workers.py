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
"""Placement helper for reward workers that execute on local accelerators.

This module deliberately owns no reward lifecycle or reward-manager policy.
It binds workers to bundles in a trainer-selected accelerator pool. Both
native named models and existing custom reward functions use this mechanism.
"""

from typing import Any

from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
from verl.plugin.platform import get_platform
from verl.utils.device import get_device_name

from verl_omni.utils.profiling.nsight import _build_ray_actor_nsight_launch_options, _resolve_ray_actor_profiler_config


class _IndexedResourcePool:
    """A per-deployment view of arbitrary bundles in one parent resource pool."""

    def __init__(self, parent_resource_pool: Any, bundle_indices: list[int] | tuple[int, ...]) -> None:
        self.parent_resource_pool = parent_resource_pool
        self.bundle_indices = tuple(bundle_indices)

    @property
    def world_size(self) -> int:
        return len(self.bundle_indices)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.parent_resource_pool, name)


def build_accelerator_reward_workers(
    config,
    reward_loop_workers_class,
    accelerator_resource_pool,
    reward_router_address=None,
    reward_model_specs=None,
    bundle_indices=None,
    worker_name_prefix="reward_loop_worker",
    profile_rank_offset=0,
):
    """Create reward workers bound one-per-bundle in an accelerator pool.

    Args:
        config: Trainer configuration passed to every reward worker.
        reward_loop_workers_class: Ray actor class used to create workers.
        accelerator_resource_pool: Existing pool that owns placement groups.
        reward_router_address: Optional engine router forwarded to workers.
        reward_model_specs: Named model specs forwarded to workers.
        bundle_indices: Optional pool-relative bundle indices. When omitted,
            the first ``reward.num_workers`` bundles are selected.
        worker_name_prefix: Prefix for Ray actor names.
        profile_rank_offset: First profiler rank in the flattened reward worker list.

    Returns:
        A list of Ray reward-worker actor handles.

    Raises:
        ValueError: If the pool or requested bundle indices are invalid.
    """
    if accelerator_resource_pool is None:
        raise ValueError("Accelerator reward workers require an accelerator resource pool")
    if accelerator_resource_pool.max_colocate_count < 2:
        raise ValueError(
            "Accelerator reward workers require resource_pool.max_colocate_count >= 2 when colocated with ActorRollout"
        )
    indexed_bundles = getattr(accelerator_resource_pool, "bundle_indices", None)
    parent_resource_pool = getattr(
        accelerator_resource_pool,
        "parent_resource_pool",
        accelerator_resource_pool,
    )
    placement_groups = parent_resource_pool.get_placement_groups(device_name=get_device_name())
    # SubRayResourcePool keeps the original placement groups and records the
    # flat bundle offset. Respect it when selecting from a native subpool.
    start_bundle_index = getattr(accelerator_resource_pool, "start_bundle_index", None)
    if indexed_bundles is not None:
        all_bundles = [
            (placement_group, bundle_index)
            for placement_group, local_world_size in zip(
                placement_groups,
                parent_resource_pool.store,
                strict=True,
            )
            for bundle_index in range(local_world_size)
        ]
        parent_start = getattr(parent_resource_pool, "start_bundle_index", 0)
        parent_world_size = getattr(parent_resource_pool, "world_size", sum(parent_resource_pool.store))
        parent_bundles = all_bundles[parent_start : parent_start + parent_world_size]
        bundles = [parent_bundles[index] for index in indexed_bundles]
    elif start_bundle_index is None:
        # Preserve the legacy round-robin node ordering for existing custom
        # accelerator reward functions.
        bundles = [
            (placement_group, bundle_index)
            for bundle_index in range(max(parent_resource_pool.store))
            for placement_group, local_world_size in zip(placement_groups, parent_resource_pool.store, strict=True)
            if bundle_index < local_world_size
        ]
    else:
        # ``split_resource_pool`` numbers the parent pool contiguously by
        # placement group, so map a native-subpool-relative index through that
        # same order. This remains correct when nodes have unequal bundle
        # counts (unlike the former divmod(store[0]) implementation).
        all_bundles = [
            (placement_group, bundle_index)
            for placement_group, local_world_size in zip(placement_groups, parent_resource_pool.store, strict=True)
            for bundle_index in range(local_world_size)
        ]
        bundles = all_bundles[start_bundle_index : start_bundle_index + accelerator_resource_pool.world_size]

    if bundle_indices is None:
        num_workers = config.reward.num_workers
        selected_bundles = bundles[:num_workers]
    else:
        if not bundle_indices:
            raise ValueError("bundle_indices must be a non-empty list")
        if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in bundle_indices):
            raise ValueError("bundle_indices must contain non-negative integers")
        if len(set(bundle_indices)) != len(bundle_indices):
            raise ValueError("bundle_indices must not contain duplicates")
        if max(bundle_indices) >= len(bundles):
            raise ValueError(f"bundle index {max(bundle_indices)} exceeds accelerator pool size ({len(bundles)})")
        selected_bundles = [bundles[index] for index in bundle_indices]
        num_workers = len(selected_bundles)

    if num_workers > len(bundles):
        raise ValueError(f"reward.num_workers ({num_workers}) exceeds accelerator pool size ({len(bundles)})")

    accelerator_options = get_platform().ray_resource_options(1 / accelerator_resource_pool.max_colocate_count)
    workers = []
    profiler_config = _resolve_ray_actor_profiler_config(config.reward.profiler, config)
    for worker_index, (placement_group, bundle_index) in enumerate(selected_bundles):
        options = dict(accelerator_options)
        nsight_options = _build_ray_actor_nsight_launch_options(
            profiler_config, rank=profile_rank_offset + worker_index, role="reward_loop"
        )
        if nsight_options is not None:
            options["runtime_env"] = {"nsight": nsight_options}
        workers.append(
            reward_loop_workers_class.options(
                **options,
                name=f"{worker_name_prefix}_{worker_index}",
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=placement_group,
                    placement_group_bundle_index=bundle_index,
                ),
            ).remote(config, reward_router_address, reward_model_specs or {})
        )
    return workers
