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
"""CPU contracts for named reward models and their lifecycle."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.protocol import DataProto
from verl.trainer.ppo.metric_utils import process_validation_metrics

from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.reward_loop import reward_model as reward_model_module
from verl_omni.reward_loop import reward_model_executor as executor_module
from verl_omni.reward_loop.reward_loop import (
    OmniRewardLoopManager,
    OmniRewardLoopWorker,
    _validate_named_reward_manager_cls,
)
from verl_omni.reward_loop.reward_manager import MultiRewardManager, MultiVisualRewardManager, VisualRewardManager
from verl_omni.reward_loop.reward_model import (
    EngineManagedRewardModel,
    MultiRewardModelManager,
    NativeManagedRewardModel,
    _prepare_engine_config,
)
from verl_omni.reward_loop.reward_model_executor import (
    NativeRewardExecutor,
    build_engine_reward_executors,
    build_native_reward_executors,
)
from verl_omni.trainer.diffusion.diffusion_trainer_utils import extract_reward
from verl_omni.workers.config.reward import (
    EngineRewardModelConfig,
    NativeRewardModelConfig,
    RewardModelSpec,
    accelerator_workers_enabled,
    parse_reward_model_config,
    resolve_reward_model_name,
    reward_is_enabled,
    reward_pool_is_separate,
    reward_role_required,
    streaming_reward_enabled,
    validate_reward_model_terms,
)


def _config(models=None):
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer")
    config.reward.reward_model.enable = False
    config.reward.models = OmegaConf.create(models or {})
    return config


def _parsed_models(config):
    return [(name, parse_reward_model_config(name, model)) for name, model in config.reward.models.items()]


@pytest.mark.asyncio
async def test_component_rewards_publish_standard_reward_extras():
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})

    class Worker:
        def __init__(self, name, scores):
            async def compute(chunk):
                return [
                    {"reward_score": score, "reward_extra_info": {f"reward/{name}": score}}
                    for score in scores[: len(chunk)]
                ]

            self.compute_score_batch = SimpleNamespace(remote=compute)

    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"video_align": {}, "audiobox": {}}}})
    manager._reward_worker_groups = {
        "video_align": [Worker("video_align", [0.25, 0.5])],
        "audiobox": [Worker("audiobox", [0.75, 1.0])],
    }
    result = await manager._compute_named_model_scores(data)
    reward_tensor, reward_extras = extract_reward(result)

    torch.testing.assert_close(reward_tensor, torch.tensor([[0.75, 0.25], [1.0, 0.5]]))
    assert result.meta_info["reward_names"] == ["audiobox", "video_align"]
    assert set(result.meta_info["reward_extra_keys"]) == {"reward/audiobox", "reward/video_align", "reward/combined"}
    assert reward_extras["reward/audiobox"].tolist() == pytest.approx([0.75, 1.0])
    assert reward_extras["reward/video_align"].tolist() == pytest.approx([0.25, 0.5])
    validation_metrics = process_validation_metrics(
        np.asarray(["omninft", "omninft"], dtype=object),
        ["prompt-0", "prompt-1"],
        {"reward": reward_tensor.sum(dim=1).tolist(), **reward_extras},
    )
    assert validation_metrics["omninft"]["reward/audiobox"]["mean@1"] == pytest.approx(0.875)
    assert validation_metrics["omninft"]["reward/video_align"]["mean@1"] == pytest.approx(0.375)


def test_engine_models_require_parent_pool():
    config = _config(
        {
            "ocr": {"backend": "engine"},
            "pickscore": {"backend": "engine"},
        }
    )

    with pytest.raises(ValueError, match="require a parent resource pool"):
        MultiRewardModelManager(config)


def test_mixed_engine_and_native_models_share_one_parent_pool(monkeypatch):
    config = _config(
        {
            "ocr": {"backend": "engine", "model_path": "/models/ocr"},
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [2, 3, 4, 5]},
            },
        }
    )
    manager = object.__new__(MultiRewardModelManager)
    manager.config = config
    manager.resource_pool = SimpleNamespace(world_size=10)
    parsed = dict(_parsed_models(config))
    manager.native_device_assignments = manager._validate_native_device_assignments(
        [("pickscore", parsed["pickscore"])]
    )
    observed = {}

    def fake_split(pool, sizes):
        observed["pool"] = pool
        observed["sizes"] = sizes
        return ["engine-pool", "unused-pool"]

    monkeypatch.setattr(reward_model_module, "split_resource_pool", fake_split)
    engine_pools, native_pools = manager._split_model_resource_pools(
        [("ocr", parsed["ocr"])],
        [("pickscore", parsed["pickscore"])],
        config.reward.reward_model,
    )

    assert observed == {"pool": manager.resource_pool, "sizes": [2, 8]}
    assert engine_pools == {"ocr": "engine-pool"}
    assert native_pools["pickscore"].parent_resource_pool is manager.resource_pool
    assert native_pools["pickscore"].bundle_indices == (2, 3, 4, 5)


def test_multi_reward_model_manager_splits_parent_pool(monkeypatch):
    manager = object.__new__(MultiRewardModelManager)
    manager.resource_pool = SimpleNamespace(world_size=8)
    parent = manager.resource_pool
    observed = {}

    def fake_split(pool, sizes):
        observed["pool"] = pool
        observed["sizes"] = sizes
        return [f"sub-{index}" for index in range(len(sizes))]

    monkeypatch.setattr(reward_model_module, "split_resource_pool", fake_split)
    config = _config(
        {
            "pickscore": {"backend": "engine", "rollout": {"tensor_model_parallel_size": 2}, "replicas": 2},
            "ocr": {"backend": "engine", "rollout": {"tensor_model_parallel_size": 2}, "replicas": 2},
        }
    )
    entries = _parsed_models(config)
    base_config = {"rollout": {"tensor_model_parallel_size": 1}}

    result = manager._split_engine_resource_pool(entries, base_config)

    assert observed == {"pool": parent, "sizes": [4, 4]}
    assert result == {"pickscore": "sub-0", "ocr": "sub-1"}


def test_multi_reward_model_manager_rejects_parent_pool_overcommit():
    manager = object.__new__(MultiRewardModelManager)
    manager.resource_pool = SimpleNamespace(world_size=4)
    config = _config(
        {
            "one": {"backend": "engine", "rollout": {"tensor_model_parallel_size": 2}, "replicas": 2},
            "two": {"backend": "engine", "rollout": {"tensor_model_parallel_size": 2}, "replicas": 1},
        }
    )
    entries = _parsed_models(config)

    with pytest.raises(ValueError, match="request 6 devices"):
        manager._split_engine_resource_pool(entries, {"rollout": {"tensor_model_parallel_size": 1}})


def test_multi_reward_model_manager_binds_each_engine_to_its_sub_pool(monkeypatch):
    config = _config(
        {
            "pickscore": {
                "backend": "engine",
                "model_path": "/models/pickscore",
                "rollout": {"tensor_model_parallel_size": 2},
            },
            "ocr": {
                "backend": "engine",
                "model_path": "/models/ocr",
                "rollout": {"tensor_model_parallel_size": 2},
            },
        }
    )
    parent_pool = SimpleNamespace(world_size=4)
    observed = []

    def fake_split(pool, sizes):
        assert pool is parent_pool
        assert sizes == [2, 2]
        return ["pickscore-pool", "ocr-pool"]

    class FakeEngineModel:
        def __init__(self, name, model, base_config, resource_pool, fallback_model):
            del model, base_config, fallback_model
            observed.append((name, resource_pool))
            self._spec = RewardModelSpec(name=name, backend="engine", router_address=f"{name}:8000")

        @property
        def executor_spec(self):
            return self._spec

        async def wake_up(self):
            return None

        async def sleep(self):
            return None

    monkeypatch.setattr(reward_model_module, "split_resource_pool", fake_split)
    monkeypatch.setattr(reward_model_module, "EngineManagedRewardModel", FakeEngineModel)

    manager = MultiRewardModelManager(config, resource_pool=parent_pool)

    assert observed == [("pickscore", "pickscore-pool"), ("ocr", "ocr-pool")]
    assert set(manager.reward_model_specs) == {"pickscore", "ocr"}


def test_engine_model_requires_trainer_parent_pool():
    config = _config({"pickscore": {"backend": "engine"}})
    assert reward_is_enabled(config)
    assert reward_role_required(config)
    assert not reward_pool_is_separate(config)
    assert not streaming_reward_enabled(config)

    config.reward.reward_model.enable_resource_pool = True
    assert reward_role_required(config)
    assert reward_pool_is_separate(config)
    assert not streaming_reward_enabled(config)


def test_native_only_model_uses_parent_pool_and_batch_scoring():
    config = _config(
        {
            "quality": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [0]},
            }
        }
    )

    assert reward_is_enabled(config)
    assert reward_role_required(config)
    assert not streaming_reward_enabled(config)


def test_cpu_native_only_model_does_not_require_parent_pool(monkeypatch):
    config = _config(
        {
            "quality": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"resource": "cpu", "num_replicas": 2, "cpus_per_worker": 2},
            }
        }
    )

    monkeypatch.setattr(
        reward_model_module,
        "split_resource_pool",
        lambda *args: pytest.fail("CPU-native models must not split an accelerator resource pool"),
    )
    manager = MultiRewardModelManager(config)

    assert manager.resource_pool is None
    assert manager.native_resource_pools == {}
    assert manager.native_device_assignments == {}
    assert manager.models["quality"].placement.is_cpu
    assert manager.models["quality"].placement.cpus_per_worker == 2
    assert not reward_role_required(config)
    assert reward_is_enabled(config)


def test_cpu_native_model_is_excluded_from_mixed_accelerator_pool_split(monkeypatch):
    config = _config(
        {
            "ocr": {"backend": "engine", "model_path": "/models/ocr"},
            "quality": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"resource": "cpu", "num_replicas": 1},
            },
        }
    )
    manager = object.__new__(MultiRewardModelManager)
    manager.config = config
    manager.resource_pool = SimpleNamespace(world_size=4)
    parsed = dict(_parsed_models(config))
    manager.native_device_assignments = manager._validate_native_device_assignments([("quality", parsed["quality"])])
    observed = {}

    def fake_split(pool, sizes):
        observed["pool"] = pool
        observed["sizes"] = sizes
        return ["engine-pool"]

    monkeypatch.setattr(reward_model_module, "split_resource_pool", fake_split)
    engine_pools, native_pools = manager._split_model_resource_pools(
        [("ocr", parsed["ocr"])], [("quality", parsed["quality"])], config.reward.reward_model
    )

    assert observed == {"pool": manager.resource_pool, "sizes": [2, 2]}
    assert engine_pools == {"ocr": "engine-pool"}
    assert native_pools == {}


def test_named_models_require_multi_reward_manager():
    _validate_named_reward_manager_cls(MultiVisualRewardManager)

    with pytest.raises(ValueError, match="requires a MultiRewardManager subclass"):
        _validate_named_reward_manager_cls(MultiRewardManager)
    with pytest.raises(ValueError, match="requires a MultiRewardManager subclass"):
        _validate_named_reward_manager_cls(VisualRewardManager)


def test_accelerator_worker_setting_keeps_the_legacy_alias():
    config = _config()

    assert not accelerator_workers_enabled(config)

    config.reward.accelerator_workers.enabled = True
    assert accelerator_workers_enabled(config)

    config.reward.accelerator_workers.enabled = False
    config.reward.custom_reward_function.use_accelerator = True
    assert accelerator_workers_enabled(config)


def test_engine_model_rejects_per_model_pool_switch():
    config = _config({"ocr": {"backend": "engine", "enable_resource_pool": True}})

    with pytest.raises(ValueError, match="unsupported fields: enable_resource_pool"):
        MultiRewardModelManager(config, resource_pool=SimpleNamespace(world_size=1))


def test_named_model_entries_parse_to_backend_specific_base_configs():
    engine = parse_reward_model_config(
        "ocr",
        OmegaConf.create({"backend": "engine", "model_path": "/models/ocr"}),
    )
    native = parse_reward_model_config(
        "quality",
        OmegaConf.create(
            {
                "backend": "native",
                "placement": {"devices": [0]},
                "executor": {"model": "tests.fake:Model", "kwargs": {"threshold": 0.5}},
                "dispatch_batch_size": 3,
            }
        ),
    )

    assert isinstance(engine, EngineRewardModelConfig)
    assert isinstance(native, NativeRewardModelConfig)
    assert native.executor.kwargs == {"threshold": 0.5}
    assert native.dispatch_batch_size == 3


@pytest.mark.parametrize("dispatch_batch_size", [0, -1, True, 1.5, "2"])
def test_native_model_rejects_invalid_dispatch_batch_size(dispatch_batch_size):
    with pytest.raises(ValueError, match="dispatch_batch_size must be a positive integer"):
        parse_reward_model_config(
            "quality",
            OmegaConf.create(
                {
                    "backend": "native",
                    "placement": {"devices": [0]},
                    "executor": {"model": "tests.fake:Model"},
                    "dispatch_batch_size": dispatch_batch_size,
                }
            ),
        )


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"backend": "engine", "replicas": 0}, "replicas must be a positive integer"),
        ({"backend": "engine", "n_gpus_per_node": 1}, "must set both n_gpus_per_node and nnodes"),
        ({"backend": "engine", "dispatch_batch_size": 1}, "unsupported fields: dispatch_batch_size"),
        ({"backend": "native", "placement": {"devices": [0]}}, "requires executor.model"),
        (
            {
                "backend": "native",
                "placement": {"devices": [0]},
                "executor": {"model": "tests.fake:Model"},
                "rollout": {},
            },
            "unsupported fields: rollout",
        ),
    ],
)
def test_backend_schema_rejects_invalid_single_model_fields(model, message):
    with pytest.raises(ValueError, match=message):
        parse_reward_model_config("model", OmegaConf.create(model))


def test_native_model_uses_configured_executor_class():
    model = NativeManagedRewardModel(
        "quality",
        OmegaConf.create(
            {
                "backend": "native",
                "executor": {"model": "my_package.reward:QualityModel"},
                "model_path": "/models/quality",
                "placement": {"devices": [0]},
            }
        ),
    )

    assert model.executor_spec.executor_config["model"] == "my_package.reward:QualityModel"
    assert model.executor_spec.model_path == "/models/quality"


def test_native_model_requires_configured_executor_class():
    with pytest.raises(ValueError, match="requires executor.model"):
        NativeManagedRewardModel(
            "quality",
            OmegaConf.create({"backend": "native", "placement": {"devices": [0]}}),
        )


@pytest.mark.asyncio
async def test_native_model_delegates_lifecycle_to_bound_workers():
    calls = []

    class _RemoteMethod:
        def __init__(self, method):
            self.method = method

        def remote(self, model_name):
            calls.append((self.method, model_name))

            async def done():
                return None

            return done()

    workers = [
        SimpleNamespace(
            wake_up_reward_model=_RemoteMethod("wake"),
            sleep_reward_model=_RemoteMethod("sleep"),
        )
        for _ in range(2)
    ]
    model = NativeManagedRewardModel(
        "pickscore",
        OmegaConf.create(
            {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "model_path": "/models/pickscore",
                "placement": {"devices": [0]},
            }
        ),
    )
    model.bind_workers(workers)

    await model.wake_up()
    await model.sleep()

    assert calls == [
        ("wake", "pickscore"),
        ("wake", "pickscore"),
        ("sleep", "pickscore"),
        ("sleep", "pickscore"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("placement", "wake_count"),
    [({"resource": "cpu", "num_replicas": 1}, 2), ({"devices": [0]}, 1)],
    ids=["cpu", "accelerator"],
)
async def test_native_model_can_stay_resident(placement, wake_count):
    calls = []

    class _RemoteMethod:
        def __init__(self, method):
            self.method = method

        def remote(self, model_name):
            calls.append((self.method, model_name))

            async def done():
                return None

            return done()

    worker = SimpleNamespace(
        wake_up_reward_model=_RemoteMethod("wake"),
        sleep_reward_model=_RemoteMethod("sleep"),
    )
    model = NativeManagedRewardModel(
        "pickscore",
        OmegaConf.create(
            {
                "backend": "native",
                "offload": False,
                "executor": {"model": "tests.fake:Model"},
                "model_path": "/models/pickscore",
                "placement": placement,
            }
        ),
    )
    model.bind_workers([worker])

    await model.wake_up()
    await model.sleep()
    await model.wake_up()

    assert calls == [("wake", "pickscore")] * wake_count


@pytest.mark.parametrize(
    ("models", "message"),
    [
        (
            {
                "pickscore": {
                    "backend": "native",
                    "executor": {"model": "tests.fake:Model"},
                    "placement": {"devices": []},
                }
            },
            "non-empty list",
        ),
        (
            {
                "pickscore": {
                    "backend": "native",
                    "executor": {"model": "tests.fake:Model"},
                    "placement": {"devices": [0, 0]},
                }
            },
            "duplicate",
        ),
        (
            {
                "pickscore": {
                    "backend": "native",
                    "executor": {"model": "tests.fake:Model"},
                    "placement": {"devices": [-1]},
                }
            },
            "non-negative integers",
        ),
        (
            {
                "pickscore": {
                    "backend": "native",
                    "executor": {"model": "tests.fake:Model"},
                    "placement": {"devices": [0]},
                    "rollout": {"tensor_model_parallel_size": 2},
                }
            },
            "unsupported fields: rollout",
        ),
    ],
)
def test_native_model_rejects_invalid_placement(models, message):
    with pytest.raises(ValueError, match=message):
        MultiRewardModelManager(_config(models), resource_pool=SimpleNamespace(world_size=8))


def test_native_model_rejects_overlapping_device_assignments():
    config = _config(
        {
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [0, 1]},
            },
            "hpsv3": {
                "backend": "native",
                "executor": {"model": "tests.fake:HpsModel"},
                "placement": {"devices": [1, 2]},
            },
        }
    )

    with pytest.raises(ValueError, match="overlaps parent-pool index 1"):
        MultiRewardModelManager._validate_native_device_assignments(_parsed_models(config))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dispatch_batch_size": 2}, "require static dispatch"),
        ({"offload": False}, "must use the same offload setting"),
    ],
)
def test_colocated_native_models_require_matching_static_configs(overrides, message):
    config = _config(
        {
            name: {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [0]},
                **extras,
            }
            for name, extras in (("first", {}), ("second", overrides))
        }
    )

    with pytest.raises(ValueError, match=message):
        MultiRewardModelManager(config, resource_pool=SimpleNamespace(world_size=1))


def test_native_model_rejects_engine_allocation_overlap():
    config = _config(
        {
            "ocr": {"backend": "engine", "model_path": "/models/ocr"},
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [1, 2]},
            },
        }
    )

    with pytest.raises(ValueError, match=r"overlaps engine allocation.*indices \[1\]"):
        MultiRewardModelManager(config, resource_pool=SimpleNamespace(world_size=8))


def test_native_model_rejects_parent_pool_out_of_range():
    config = _config(
        {
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [7, 8]},
            },
        }
    )

    with pytest.raises(ValueError, match="parent reward pool has only 8 bundles"):
        MultiRewardModelManager(config, resource_pool=SimpleNamespace(world_size=8))


def test_native_models_receive_independent_indexed_pools(monkeypatch):
    config = _config(
        {
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [2, 5]},
            },
            "hpsv3": {
                "backend": "native",
                "executor": {"model": "tests.fake:HpsModel"},
                "placement": {"devices": [4, 7]},
            },
        }
    )
    manager = object.__new__(MultiRewardModelManager)
    manager.config = config
    manager.resource_pool = SimpleNamespace(world_size=8)
    parsed = _parsed_models(config)
    manager.native_device_assignments = manager._validate_native_device_assignments(parsed)
    monkeypatch.setattr(
        reward_model_module,
        "split_resource_pool",
        lambda *args: pytest.fail("native indexed pools must not split the parent pool"),
    )
    engine_pools, native_pools = manager._split_model_resource_pools([], parsed, config.reward.reward_model)

    assert engine_pools == {}
    assert native_pools["pickscore"].parent_resource_pool is manager.resource_pool
    assert native_pools["pickscore"].bundle_indices == (2, 5)
    assert native_pools["pickscore"].world_size == 2
    assert native_pools["hpsv3"].parent_resource_pool is manager.resource_pool
    assert native_pools["hpsv3"].bundle_indices == (4, 7)
    assert native_pools["hpsv3"].world_size == 2
    assert manager.native_device_assignments == {"pickscore": (2, 5), "hpsv3": (4, 7)}


def test_native_models_create_isolated_worker_groups(monkeypatch):
    config = _config(
        {
            "pickscore": {
                "backend": "native",
                "executor": {"model": "tests.fake:Model"},
                "placement": {"devices": [0, 1]},
                "dispatch_batch_size": 2,
            },
            "hpsv3": {
                "backend": "native",
                "executor": {"model": "tests.fake:HpsModel"},
                "placement": {"devices": [2, 3]},
            },
        }
    )
    config.reward.reward_functions = OmegaConf.create(
        {
            "pickscore": {
                "path": "tests.fake.py",
                "name": "score_pickscore",
            },
            "hpsv3": {
                "path": "tests.fake.py",
                "name": "score_hpsv3",
            },
        }
    )
    specs = {
        "pickscore": RewardModelSpec(name="pickscore", backend="native", model_path="/models/pickscore"),
        "hpsv3": RewardModelSpec(name="hpsv3", backend="native", model_path="/models/hpsv3"),
    }
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = config
    manager.reward_router_address = None
    manager.multi_reward_model_manager = SimpleNamespace(
        models={name: NativeManagedRewardModel(name, model) for name, model in config.reward.models.items()},
        reward_model_specs=specs,
        bind_native_workers=lambda name, workers: observed_bindings.append((name, workers)),
    )
    observed = []
    observed_bindings = []

    def create_native_workers(group_config, group_specs, model_name, name_prefix):
        observed.append((group_config, group_specs, model_name, name_prefix))
        return [f"{name_prefix}-worker"]

    monkeypatch.setattr("verl_omni.reward_loop.reward_loop.ray.remote", lambda cls: cls)
    manager._create_node_affinity_workers = lambda *args: pytest.fail("no shared worker group expected")
    manager._create_native_workers = create_native_workers

    manager._init_reward_loop_workers()

    assert manager._reward_worker_groups == {
        "pickscore": ["native_reward_loop_worker_pickscore-worker"],
        "hpsv3": ["native_reward_loop_worker_hpsv3-worker"],
    }
    assert manager.reward_loop_workers == [
        "native_reward_loop_worker_pickscore-worker",
        "native_reward_loop_worker_hpsv3-worker",
    ]
    observed_groups = [
        (set(group_specs), model_name, name_prefix) for _, group_specs, model_name, name_prefix in observed
    ]
    assert observed_groups == [
        ({"pickscore"}, "pickscore", "native_reward_loop_worker_pickscore"),
        ({"hpsv3"}, "hpsv3", "native_reward_loop_worker_hpsv3"),
    ]
    assert [set(group_config.reward.reward_functions) for group_config, *_ in observed] == [
        {"pickscore"},
        {"hpsv3"},
    ]
    assert observed_bindings == [
        ("pickscore", ["native_reward_loop_worker_pickscore-worker"]),
        ("hpsv3", ["native_reward_loop_worker_hpsv3-worker"]),
    ]
    assert manager._reward_dispatch_batch_sizes == {"pickscore": 2}


async def _score_colocation_fixture(reward_model, ground_truth, model_offset):
    return await reward_model.score({"i": float(ground_truth) + model_offset})


@pytest.mark.asyncio
@pytest.mark.parametrize("second_bundle", [0, 1])
async def test_named_native_placements_share_one_worker_per_bundle(monkeypatch, second_bundle):
    config = _config(
        {
            name: {
                "backend": "native",
                "executor": {"model": "tests.reward_loop.test_native_scorer_executor_on_cpu:FakeScorer"},
                "placement": {"devices": [device]},
            }
            for name, device in (("scorer_a", 0), ("scorer_b", second_bundle))
        }
    )
    config.reward.reward_functions = OmegaConf.create(
        {
            term: {
                "model": name,
                "path": f"pkg://{__name__}",
                "name": "_score_colocation_fixture",
                "weight": weight,
                "required": True,
                "model_offset": offset,
            }
            for term, name, weight, offset in (("a", "scorer_a", 0.5, 1), ("b", "scorer_b", 2.0, 2))
        }
    )
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = config
    manager._preserve_reward_components = False
    manager._score_lock = asyncio.Lock()
    manager.reward_manager_cls = MultiVisualRewardManager
    manager.reward_router_address = None
    manager.multi_reward_model_manager = MultiRewardModelManager(config, resource_pool=SimpleNamespace(world_size=2))
    allocated = []
    bindings = {}
    monkeypatch.setattr("verl_omni.reward_loop.reward_loop.ray.remote", lambda cls: cls)
    monkeypatch.setattr(NativeRewardExecutor, "_placement_device", lambda self: torch.device("cpu"))
    bind_workers = manager.multi_reward_model_manager.bind_native_workers

    def record_binding(name, workers):
        bindings[name] = workers
        bind_workers(name, workers)

    monkeypatch.setattr(manager.multi_reward_model_manager, "bind_native_workers", record_binding)

    def create_worker(group_config, group_specs, model_name, name_prefix):
        del name_prefix
        pool = manager.multi_reward_model_manager.native_resource_pools[model_name]
        allocated.append((pool.bundle_indices, set(group_specs)))
        worker = object.__new__(OmniRewardLoopWorker)
        worker.native_reward_executors = build_native_reward_executors(group_specs)
        visual = MultiVisualRewardManager(group_config, tokenizer=None, compute_score=None)
        visual.set_reward_executors({}, worker.native_reward_executors)
        worker.compute_score = visual.run_single
        return [
            SimpleNamespace(
                compute_score_batch=SimpleNamespace(remote=worker.compute_score_batch),
                wake_up_reward_model=SimpleNamespace(remote=worker.wake_up_reward_model),
                sleep_reward_model=SimpleNamespace(remote=worker.sleep_reward_model),
                close_reward_model=SimpleNamespace(remote=worker.close_reward_model),
            )
        ]

    monkeypatch.setattr(manager, "_create_native_workers", create_worker)
    manager._init_reward_loop_workers()
    if second_bundle == 0:
        assert allocated == [((0,), {"scorer_a", "scorer_b"})]
        assert bindings["scorer_a"] is bindings["scorer_b"]
    else:
        assert allocated == [((0,), {"scorer_a"}), ((1,), {"scorer_b"})]
        assert bindings["scorer_a"] is not bindings["scorer_b"]

    data = DataProto.from_dict(
        tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)},
        non_tensors={"data_source": ["fixture", "fixture"], "reward_model": [{"ground_truth": 1}, {"ground_truth": 2}]},
    )
    try:
        result = await manager.async_compute_rm_score(data)
    finally:
        await manager.multi_reward_model_manager.close_native_models()
    assert result.non_tensor_batch["reward/a"].tolist() == pytest.approx([2.0, 3.0])
    assert result.non_tensor_batch["reward/b"].tolist() == pytest.approx([3.0, 4.0])
    assert result.non_tensor_batch["reward/combined"].tolist() == pytest.approx([7.0, 9.5])


def test_engine_config_fills_the_default_rollout_name():
    config = _config()
    engine_config = _prepare_engine_config(
        OmegaConf.create({"backend": "engine", "model_path": "/models/clip"}),
        config.reward.reward_model,
    )

    assert engine_config.enable is True
    assert engine_config.rollout.name == "vllm"
    assert engine_config.rollout.free_cache_engine is True
    assert engine_config.rollout.enable_sleep_mode is True
    assert "backend" not in engine_config


def test_engine_offload_false_disables_vllm_sleep_mode():
    config = _config()
    engine_config = _prepare_engine_config(
        OmegaConf.create({"backend": "engine", "offload": False, "model_path": "/models/clip"}),
        config.reward.reward_model,
    )

    assert engine_config.rollout.free_cache_engine is False
    assert engine_config.rollout.enable_sleep_mode is False
    assert "offload" not in engine_config


@pytest.mark.asyncio
async def test_engine_resident_model_skips_wake_and_sleep():
    manager = SimpleNamespace(
        wake_up=lambda: pytest.fail("unexpected wake"),
        sleep=lambda: pytest.fail("unexpected sleep"),
    )
    model = object.__new__(EngineManagedRewardModel)
    model.offload = False
    model.reward_model_manager = manager

    await model.wake_up()
    await model.sleep()


@pytest.mark.parametrize("offload", ["true", 1, 0])
def test_model_offload_must_be_boolean(offload):
    with pytest.raises(ValueError, match="offload must be a boolean"):
        NativeManagedRewardModel(
            "native",
            OmegaConf.create(
                {
                    "backend": "native",
                    "offload": offload,
                    "executor": {"model": "tests.fake:Model"},
                    "placement": {"devices": [0]},
                }
            ),
        )


@pytest.mark.parametrize("setting", ["free_cache_engine", "enable_sleep_mode"])
def test_engine_offload_rejects_legacy_sleep_aliases(setting):
    config = _config()
    with pytest.raises(ValueError, match="must configure lifecycle with offload"):
        _prepare_engine_config(
            OmegaConf.create(
                {
                    "backend": "engine",
                    "offload": False,
                    "model_path": "/models/clip",
                    "rollout": {setting: True},
                }
            ),
            config.reward.reward_model,
        )


def test_pooling_engine_uses_pooling_safe_worker_extension():
    config = _config()
    engine_config = _prepare_engine_config(
        OmegaConf.create(
            {
                "backend": "engine",
                "model_path": "/models/clip",
                "rollout": {"name": "vllm", "engine_kwargs": {"vllm": {"runner": "pooling"}}},
            }
        ),
        config.reward.reward_model,
    )

    assert engine_config.rollout.engine_kwargs.vllm.worker_extension_cls == (
        "verl_omni.workers.rollout.vllm_rollout.pooling_utils.PoolingRewardModelWorkerExtension"
    )


def test_pooling_engine_preserves_explicit_worker_extension():
    config = _config()
    engine_config = _prepare_engine_config(
        OmegaConf.create(
            {
                "backend": "engine",
                "model_path": "/models/clip",
                "rollout": {
                    "name": "vllm",
                    "engine_kwargs": {"vllm": {"runner": "pooling", "worker_extension_cls": "custom.WorkerExtension"}},
                },
            }
        ),
        config.reward.reward_model,
    )

    assert engine_config.rollout.engine_kwargs.vllm.worker_extension_cls == "custom.WorkerExtension"


def test_engine_executor_exposes_only_router_arguments():
    spec = RewardModelSpec(
        name="pickscore",
        backend="engine",
        model_path="/models/pickscore",
        router_address="router:8000",
        executor_config={},
    )

    executor = build_engine_reward_executors({"pickscore": spec})["pickscore"]

    assert executor.reward_kwargs() == {
        "reward_router_address": "router:8000",
        "model_name": "/models/pickscore",
    }


def test_engine_executor_loads_the_model_tokenizer_on_first_use(monkeypatch):
    loaded = []

    def load_tokenizer(name_or_path, **kwargs):
        loaded.append(name_or_path)
        return object()

    monkeypatch.setattr(executor_module, "hf_tokenizer", load_tokenizer)
    spec = RewardModelSpec(name="ocr", backend="engine", model_path="/models/judge", router_address="router:8000")
    executor = build_engine_reward_executors({"ocr": spec})["ocr"]

    executor.reward_kwargs()
    assert loaded == []
    assert executor.tokenizer is executor.tokenizer
    assert loaded == ["/models/judge"]


@pytest.mark.parametrize(
    ("models", "term", "message"),
    [
        ({}, {"model": "missing"}, "unknown model"),
        (
            {"native": {"backend": "native", "executor": {"model": "unused:Unused"}}},
            {"model": "native"},
            "needs path/name",
        ),
        (
            {"engine": {"backend": "engine"}},
            {"model": "engine"},
            "needs path/name",
        ),
    ],
)
def test_reward_model_terms_fail_fast(models, term, message):
    config = _config(models)
    config.reward.reward_functions = OmegaConf.create({"term": term})

    with pytest.raises(ValueError, match=message):
        validate_reward_model_terms(config)


def test_named_reward_weight_sum_is_checked_before_worker_split():
    model = {"backend": "native", "executor": {"model": "verl_omni.utils.reward_score.imagebind:ImageBindModel"}}
    config = _config({"imagebind": model})
    config.reward.reward_functions = {
        "clap": {"path": "pkg://verl_omni.utils.reward_score.clap", "name": "compute_score", "weight": 1.0},
        "imagebind": {
            "model": "imagebind",
            "path": "pkg://verl_omni.utils.reward_score.imagebind",
            "name": "compute_score_native",
            "weight": -0.5,
        },
    }
    validate_reward_model_terms(config)

    worker_config = config.copy()
    worker_config.reward.reward_functions = OmegaConf.masked_copy(config.reward.reward_functions, ["imagebind"])
    manager = MultiVisualRewardManager(worker_config, tokenizer=None, compute_score=None)
    assert [(term["key"], term["weight"]) for term in manager._sub_rewards] == [("imagebind", -0.5)]

    config.reward.reward_functions.clap.weight = -1.0
    with pytest.raises(ValueError, match=r"Total weight of reward functions must be > 0, got -1\.5"):
        validate_reward_model_terms(config)


def test_engine_pickscore_term_uses_a_reward_function():
    config = _config({"pickscore": {"backend": "engine"}})
    config.reward.reward_functions = OmegaConf.create(
        {
            "pickscore": {
                "path": "pkg://verl_omni.utils.reward_score.pickscore_reward",
                "name": "compute_score_pickscore_engine",
                "logit_scale": 98.86447,
            }
        }
    )

    validate_reward_model_terms(config)


def test_reward_term_uses_same_name_model_by_default_and_allows_explicit_binding():
    models = OmegaConf.create({"pickscore": {"backend": "engine"}, "clip": {"backend": "engine"}})

    assert resolve_reward_model_name("pickscore", OmegaConf.create({}), models) == "pickscore"
    assert resolve_reward_model_name("aesthetic", OmegaConf.create({"model": "clip"}), models) == "clip"
    assert resolve_reward_model_name("ocr", OmegaConf.create({}), models) is None


def test_native_pickscore_term_uses_a_reward_function():
    config = _config({"pickscore": {"backend": "native"}})
    config.reward.reward_functions = OmegaConf.create(
        {
            "pickscore": {
                "path": "pkg://verl_omni.utils.reward_score.pickscore_reward",
                "name": "compute_score_pickscore_native",
            }
        }
    )

    validate_reward_model_terms(config)


class _FakeModel:
    instances = []

    def __init__(self, model_path, device):
        self.model_path = model_path
        self.device = device
        self.closed = False
        self.__class__.instances.append(self)

    def infer(self, prompts, images):
        assert prompts == ["prompt"]
        assert len(images) == 1
        return torch.tensor([0.75])

    def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_native_executor_wakes_infers_and_sleeps(monkeypatch):
    spec = RewardModelSpec(
        name="native",
        backend="native",
        model_path="/models/native",
        router_address=None,
        executor_config={"model": "tests.fake:FakeModel"},
    )
    executor = NativeRewardExecutor(spec)
    _FakeModel.instances.clear()
    monkeypatch.setattr(executor_module, "import_from_spec", lambda _: _FakeModel)
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)

    await executor.wake_up()
    result = await executor.infer(["prompt"], [torch.zeros(3, 2, 2, dtype=torch.uint8)])
    await executor.sleep()

    torch.testing.assert_close(result, torch.tensor([0.75]))
    assert len(_FakeModel.instances) == 1
    assert _FakeModel.instances[0].model_path == "/models/native"
    assert _FakeModel.instances[0].device == torch.device("cpu", 0)
    assert _FakeModel.instances[0].closed
    assert executor._model is None


@pytest.mark.asyncio
async def test_native_executor_rejects_inference_while_asleep():
    executor = NativeRewardExecutor(
        RewardModelSpec(
            name="native",
            backend="native",
            model_path=None,
            router_address=None,
            executor_config={"model": "tests.fake:FakeModel"},
        )
    )

    with pytest.raises(RuntimeError, match="is not awake"):
        await executor.infer(["prompt"], [torch.zeros(3, 2, 2, dtype=torch.uint8)])


@pytest.mark.asyncio
async def test_native_executor_waits_for_inflight_score_before_sleep(monkeypatch):
    class _BlockingModel:
        release = False
        closed = False

        def __init__(self, **kwargs):
            del kwargs

        def infer(self, prompts, images):
            del prompts, images
            import time

            while not self.release:
                time.sleep(0.01)
            return torch.tensor([0.5])

        def close(self):
            self.closed = True

    spec = RewardModelSpec(
        name="native",
        backend="native",
        model_path=None,
        router_address=None,
        executor_config={"model": "tests.fake:BlockingModel"},
    )
    executor = NativeRewardExecutor(spec)
    _BlockingModel.release = False
    monkeypatch.setattr(executor_module, "import_from_spec", lambda _: _BlockingModel)
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)

    await executor.wake_up()
    infer_task = asyncio.create_task(executor.infer(["prompt"], [torch.zeros(3, 2, 2, dtype=torch.uint8)]))
    await asyncio.sleep(0.02)
    sleep_task = asyncio.create_task(executor.sleep())
    await asyncio.sleep(0.02)
    assert not sleep_task.done()
    _BlockingModel.release = True
    torch.testing.assert_close(await infer_task, torch.tensor([0.5]))
    await sleep_task
    assert executor._model is None


@pytest.mark.asyncio
async def test_native_executor_does_not_serialize_async_model_calls(monkeypatch):
    class _BatchingModel:
        instances = []

        def __init__(self, **kwargs):
            del kwargs
            self._entered = 0
            self._second_request = asyncio.Event()
            self.closed = False
            self.__class__.instances.append(self)

        async def infer(self, prompts, images):
            del prompts, images
            self._entered += 1
            if self._entered == 2:
                self._second_request.set()
            await self._second_request.wait()
            return [0.5]

        async def close(self):
            self.closed = True

    spec = RewardModelSpec(
        name="native",
        backend="native",
        model_path=None,
        router_address=None,
        executor_config={"model": "tests.fake:BatchingModel"},
    )
    executor = NativeRewardExecutor(spec)
    _BatchingModel.instances.clear()
    monkeypatch.setattr(executor_module, "import_from_spec", lambda _: _BatchingModel)
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)

    await executor.wake_up()
    results = await asyncio.wait_for(
        asyncio.gather(
            executor.infer(["first"], [torch.zeros(3, 2, 2, dtype=torch.uint8)]),
            executor.infer(["second"], [torch.zeros(3, 2, 2, dtype=torch.uint8)]),
        ),
        timeout=1,
    )
    await executor.sleep()

    assert results == [[0.5], [0.5]]
    assert _BatchingModel.instances[0]._entered == 2
    assert _BatchingModel.instances[0].closed


@pytest.mark.asyncio
async def test_worker_exposes_native_model_lifecycle():
    worker = object.__new__(OmniRewardLoopWorker)
    executor = SimpleNamespace(wake_up=AsyncMock(), sleep=AsyncMock())
    worker.native_reward_executors = {"native": executor}

    await worker.wake_up_reward_model("native")
    await worker.sleep_reward_model("native")

    executor.wake_up.assert_awaited_once_with()
    executor.sleep.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "native_reward_executors",
    [{}, {"native": object()}],
    ids=["shared", "native"],
)
async def test_worker_batch_failure_waits_for_active_sibling_sample(native_reward_executors):
    sibling_entered = asyncio.Event()
    release_sibling = asyncio.Event()
    calls = []
    worker = object.__new__(OmniRewardLoopWorker)
    worker.native_reward_executors = native_reward_executors

    async def compute_score(data):
        sample_id = data.batch["id"].item()
        calls.append(("enter", sample_id))
        if sample_id == 0:
            await sibling_entered.wait()
            raise RuntimeError("sample failed")
        sibling_entered.set()
        await release_sibling.wait()
        calls.append(("exit", sample_id))
        return {"reward_score": float(sample_id)}

    worker.compute_score = compute_score
    task = asyncio.create_task(worker.compute_score_batch(DataProto.from_dict(tensors={"id": torch.arange(2)})))
    await sibling_entered.wait()
    await asyncio.sleep(0)

    assert not task.done()
    release_sibling.set()
    with pytest.raises(RuntimeError, match="sample failed"):
        await task

    assert calls == [("enter", 0), ("enter", 1), ("exit", 1)]


def test_model_manager_rejects_existing_and_named_models():
    config = _config({"quality": {"backend": "native", "executor": {"model": "tests.fake:Model"}}})
    config.reward.reward_model.enable = True

    with pytest.raises(ValueError, match="cannot be combined"):
        MultiRewardModelManager(config)


def test_native_model_requires_allocated_native_resource_pool():
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager.multi_reward_model_manager = SimpleNamespace(
        native_resource_pools={},
        models={"pickscore": SimpleNamespace(placement=SimpleNamespace(is_cpu=False))},
    )

    with pytest.raises(ValueError, match="requires an allocated resource pool"):
        manager._create_native_workers(
            config=SimpleNamespace(),
            specs={},
            model_name="pickscore",
            name_prefix="native_reward_loop_worker_pickscore",
        )


@pytest.mark.asyncio
async def test_named_model_groups_merge_scores_and_extra_info():
    class _Worker:
        def __init__(self, outputs):
            self._outputs = outputs
            self._offset = 0

            async def compute(data):
                start = self._offset
                self._offset += len(data)
                return self._outputs[start : self._offset]

            self.compute_score_batch = SimpleNamespace(remote=compute)

    class _RewardManager:
        @staticmethod
        def assemble_rm_scores(data, scores):
            del data
            return torch.tensor(scores, dtype=torch.float32).unsqueeze(-1)

    data = DataProto.from_dict(
        tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)},
        non_tensors={"data_source": ["a", "b"]},
    )
    manager = object.__new__(OmniRewardLoopManager)
    manager.reward_manager_cls = _RewardManager
    manager._preserve_reward_components = False
    manager.config = _config({})
    manager._reward_dispatch_batch_sizes = {"pickscore": 1}
    manager._reward_worker_groups = {
        "shared": [
            _Worker(
                [
                    {"reward_score": 0.25, "reward_extra_info": {"reward/ocr": 0.25, "reward/combined": 0.25}},
                    {"reward_score": 0.5, "reward_extra_info": {"reward/ocr": 0.5, "reward/combined": 0.5}},
                ]
            )
        ],
        "pickscore": [
            _Worker(
                [
                    {
                        "reward_score": 0.75,
                        "reward_extra_info": {"reward/pickscore": 0.75, "reward/combined": 0.75},
                    },
                    {
                        "reward_score": 1.0,
                        "reward_extra_info": {"reward/pickscore": 1.0, "reward/combined": 1.0},
                    },
                ]
            )
        ],
    }
    result = await manager._compute_named_model_scores(data)

    assert torch.equal(result.batch["rm_scores"], torch.tensor([[1.0], [1.5]]))
    assert result.non_tensor_batch["reward/ocr"].tolist() == [0.25, 0.5]
    assert result.non_tensor_batch["reward/pickscore"].tolist() == [0.75, 1.0]
    assert result.non_tensor_batch["reward/combined"].tolist() == [1.0, 1.5]
    assert result.meta_info["reward_extra_keys"] == ["reward/ocr", "reward/pickscore", "reward/combined"]


def test_named_batch_accepts_score_only_results_with_streaming_disabled():
    class _ScoreOnlyRewardManager(MultiVisualRewardManager):
        async def run_single(self, data):
            return {"reward_score": float(data.batch["responses"].item()) + 0.25}

    config = _config({"quality": {"backend": "native"}})
    assert not streaming_reward_enabled(config)
    worker = object.__new__(OmniRewardLoopWorker)
    worker.config = config
    worker.reward_manager = object.__new__(_ScoreOnlyRewardManager)

    manager = object.__new__(OmniRewardLoopManager)
    manager.config = config
    manager._preserve_reward_components = False
    manager._score_lock = asyncio.Lock()
    manager.reward_manager_cls = _ScoreOnlyRewardManager
    manager.multi_reward_model_manager = SimpleNamespace(
        models={"quality": object()}, wake_up=AsyncMock(), sleep=AsyncMock()
    )
    manager._reward_worker_groups = {
        "quality": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=worker.compute_score_batch))]
    }
    manager._reward_dispatch_batch_sizes = {}
    data = DataProto.from_dict(tensors={"responses": torch.tensor([[0], [1]])})

    result = manager.compute_rm_score(data)

    assert torch.equal(result.batch["rm_scores"], torch.tensor([[0.25], [1.25]]))
    assert result.non_tensor_batch["reward/combined"].tolist() == [0.25, 1.25]
    assert result.meta_info["reward_extra_keys"] == ["reward/combined"]
    manager.multi_reward_model_manager.wake_up.assert_awaited_once_with()
    manager.multi_reward_model_manager.sleep.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("fatal", [False, True])
async def test_mixed_group_failure_drains_all_sample_work_before_lifecycle_sleep(fatal):
    calls = []
    shared_sibling_entered = asyncio.Event()
    native_entered = asyncio.Event()
    release_shared_sibling = asyncio.Event()
    release_native = asyncio.Event()

    shared_worker = object.__new__(OmniRewardLoopWorker)
    shared_worker.native_reward_executors = {}

    async def compute_shared_sample(data):
        sample_id = data.batch["id"].item()
        calls.append(("shared_enter", sample_id))
        if sample_id == 0:
            await asyncio.gather(shared_sibling_entered.wait(), native_entered.wait())
            raise RuntimeError("shared sample failed")
        shared_sibling_entered.set()
        await release_shared_sibling.wait()
        calls.append(("shared_exit", sample_id))
        if fatal:
            raise ArtifactContractError("shared sample failed")
        return {"reward_score": 1.0}

    async def compute_native_batch(data):
        calls.append(("native_enter", len(data)))
        native_entered.set()
        await release_native.wait()
        calls.append(("native_exit", len(data)))
        return [{"reward_score": 2.0} for _ in range(len(data))]

    async def wake_up():
        calls.append("wake_up")

    async def sleep():
        calls.append("sleep")

    shared_worker.compute_score = compute_shared_sample
    shared_handle = SimpleNamespace(
        compute_score_batch=SimpleNamespace(remote=shared_worker.compute_score_batch),
    )
    native_handle = SimpleNamespace(
        compute_score_batch=SimpleNamespace(remote=compute_native_batch),
    )
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()
    manager._reward_dispatch_batch_sizes = {"native": 2}
    manager._reward_worker_groups = {"shared": [shared_handle], "native": [native_handle]}
    manager.multi_reward_model_manager = SimpleNamespace(
        models={"engine": object(), "native": object()},
        wake_up=wake_up,
        sleep=sleep,
    )
    task = asyncio.create_task(manager.async_compute_rm_score(DataProto.from_dict(tensors={"id": torch.arange(2)})))
    await asyncio.gather(shared_sibling_entered.wait(), native_entered.wait())

    release_native.set()
    await asyncio.sleep(0)
    assert "sleep" not in calls
    release_shared_sibling.set()
    with pytest.raises(ArtifactContractError if fatal else RuntimeError, match="shared sample failed"):
        await task

    assert calls.index(("native_exit", 2)) < calls.index("sleep")
    assert calls.index(("shared_exit", 1)) < calls.index("sleep")


@pytest.mark.asyncio
async def test_named_model_groups_score_concurrently():
    entered = set()
    all_entered = asyncio.Event()

    class _Worker:
        def __init__(self, name, score):
            async def compute(data):
                assert len(data) == 1
                entered.add(name)
                if entered == {"engine", "native"}:
                    all_entered.set()
                await all_entered.wait()
                return [{"reward_score": score, "reward_extra_info": {f"reward/{name}": score}}]

            self.compute_score_batch = SimpleNamespace(remote=compute)

    class _RewardManager:
        @staticmethod
        def assemble_rm_scores(data, scores):
            del data
            return torch.tensor(scores, dtype=torch.float32).unsqueeze(-1)

    data = DataProto.from_dict(
        tensors={"responses": torch.zeros(1, 3, 2, 2, dtype=torch.uint8)},
        non_tensors={"data_source": ["a"]},
    )
    manager = object.__new__(OmniRewardLoopManager)
    manager.reward_manager_cls = _RewardManager
    manager._preserve_reward_components = False
    manager.config = _config({})
    manager._reward_dispatch_batch_sizes = {}
    manager._reward_worker_groups = {
        "engine": [_Worker("engine", 0.25)],
        "native": [_Worker("native", 0.75)],
    }

    result = await asyncio.wait_for(manager._compute_named_model_scores(data), timeout=1)

    assert entered == {"engine", "native"}
    assert torch.equal(result.batch["rm_scores"], torch.tensor([[1.0]]))


@pytest.mark.asyncio
async def test_async_compute_rm_score_brackets_scoring_with_one_lifecycle():
    calls = []
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()

    async def wake_up():
        calls.append("wake_up")

    async def sleep():
        calls.append("sleep")

    async def score(data):
        calls.append("score")
        return data

    manager.multi_reward_model_manager = SimpleNamespace(
        models={"engine": object(), "native": object()},
        wake_up=wake_up,
        sleep=sleep,
    )
    manager._reward_worker_groups = {"engine": [object()], "native": [object()]}
    manager._compute_named_model_scores = score

    data = object()
    assert await manager.async_compute_rm_score(data) is data
    assert calls == ["wake_up", "score", "sleep"]


@pytest.mark.asyncio
async def test_async_compute_rm_score_serializes_lifecycle_brackets():
    calls = []
    first_score_entered = asyncio.Event()
    release_first_score = asyncio.Event()
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()

    async def wake_up():
        calls.append("wake_up")

    async def sleep():
        calls.append("sleep")

    async def score(data):
        calls.append(f"score:{data}")
        if data == "first":
            first_score_entered.set()
            await release_first_score.wait()
        return data

    manager.multi_reward_model_manager = SimpleNamespace(
        models={"native": object()},
        wake_up=wake_up,
        sleep=sleep,
    )
    manager._compute_named_model_scores = score

    first = asyncio.create_task(manager.async_compute_rm_score("first"))
    await first_score_entered.wait()
    second = asyncio.create_task(manager.async_compute_rm_score("second"))
    await asyncio.sleep(0)

    assert calls == ["wake_up", "score:first"]

    release_first_score.set()
    assert await asyncio.gather(first, second) == ["first", "second"]
    assert calls == ["wake_up", "score:first", "sleep", "wake_up", "score:second", "sleep"]


@pytest.mark.parametrize(
    "trainer_type, loss_mode",
    [("direct_preference", "dpo"), ("policy_gradient", "flow_grpo"), ("direct_preference", "diffusion_nft")],
)
def test_component_rewards_reject_scalar_consumers_before_worker_setup(monkeypatch, trainer_type, loss_mode):
    from verl_omni.reward_loop import reward_loop as loop_module

    config = _config({"quality": {"backend": "engine"}})
    config.reward.aggregation = "preserve_components"
    config.algorithm.trainer_type = trainer_type
    config.actor_rollout_ref.actor.diffusion_loss.loss_mode = loss_mode

    def unexpected_setup(*args, **kwargs):
        pytest.fail("Unsupported component rewards must fail before allocating model resources")

    monkeypatch.setattr(loop_module, "MultiRewardModelManager", unexpected_setup)
    with pytest.raises(ValueError, match="preserve_components.*weighted_sum"):
        OmniRewardLoopManager(config)


def test_component_rewards_require_named_models():
    config = _config()
    config.reward.aggregation = "preserve_components"
    with pytest.raises(ValueError, match="requires named reward.models"):
        OmniRewardLoopManager(config)


def test_component_rewards_accept_registered_omninft_loss(monkeypatch):
    from verl_omni.reward_loop import reward_loop as loop_module

    config = _config({"quality": {"backend": "engine"}})
    config.reward.aggregation = "preserve_components"
    config.algorithm.trainer_type = "direct_preference"
    config.actor_rollout_ref.actor.diffusion_loss.loss_mode = "omni_nft"
    config.reward.reward_manager.name = "MultiVisualRewardManager"
    config.reward.reward_functions = OmegaConf.create({"quality": {"path": "unused", "name": "compute_score"}})
    monkeypatch.setattr(
        loop_module, "MultiRewardModelManager", lambda *args, **kwargs: SimpleNamespace(models={"quality": object()})
    )
    initialized = []
    monkeypatch.setattr(OmniRewardLoopManager, "_init_reward_loop_workers", lambda self: initialized.append(self))
    manager = OmniRewardLoopManager(config)
    assert initialized == [manager]
    assert manager._preserve_reward_components is True


def test_component_rewards_reject_policy_gradient_omninft_configuration():
    config = _config({"quality": {"backend": "engine"}})
    config.reward.aggregation = "preserve_components"
    config.algorithm.trainer_type = "policy_gradient"
    config.actor_rollout_ref.actor.diffusion_loss.loss_mode = "omni_nft"
    with pytest.raises(ValueError, match="OmniNFT direct-preference trainer"):
        OmniRewardLoopManager(config)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra, message",
    [
        ({}, "Missing required component"),
        ({"reward/quality": float("nan")}, "must be finite"),
        ({"reward/quality": float("inf")}, "must be finite"),
    ],
)
async def test_component_rewards_reject_missing_or_nonfinite_scores(extra, message):
    data = DataProto.from_dict(tensors={"responses": torch.zeros(1, 3, 2, 2, dtype=torch.uint8)})
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {"quality": {}}}})
    compute = AsyncMock(return_value=[{"reward_score": 0.0, "reward_extra_info": extra}])
    manager._reward_worker_groups = {"quality": [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute))]}
    with pytest.raises(ValueError, match=message):
        await manager._compute_named_model_scores(data)


def test_reward_manager_accepts_scalar_default(monkeypatch):
    from verl_omni.reward_loop import reward_loop as loop_module

    config = _config({"quality": {"backend": "engine"}})
    config.reward.aggregation = "weighted_sum"
    config.reward.reward_manager.name = "MultiVisualRewardManager"
    config.reward.reward_functions = OmegaConf.create({"quality": {"path": "unused", "name": "compute_score"}})
    monkeypatch.setattr(
        loop_module, "MultiRewardModelManager", lambda *args, **kwargs: SimpleNamespace(models={"quality": object()})
    )
    initialized = []
    monkeypatch.setattr(OmniRewardLoopManager, "_init_reward_loop_workers", lambda self: initialized.append(self))
    manager = OmniRewardLoopManager(config)
    assert initialized == [manager]
    assert manager._preserve_reward_components is False


@pytest.mark.asyncio
async def test_named_model_failure_drains_active_rpc_before_lifecycle_sleep():
    calls = []
    slow_entered = asyncio.Event()
    release_slow = asyncio.Event()

    async def fail(data):
        calls.append(("fail_enter", len(data)))
        await slow_entered.wait()
        raise RuntimeError("reward failed")

    async def slow(data):
        calls.append(("slow_enter", len(data)))
        slow_entered.set()
        await release_slow.wait()
        calls.append(("slow_exit", len(data)))
        return [{"reward_score": 1.0} for _ in range(len(data))]

    async def wake_up():
        calls.append("wake_up")

    async def sleep():
        calls.append("sleep")

    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()
    manager._reward_dispatch_batch_sizes = {"native": 1}
    manager._reward_worker_groups = {
        "native": [
            SimpleNamespace(compute_score_batch=SimpleNamespace(remote=fail)),
            SimpleNamespace(compute_score_batch=SimpleNamespace(remote=slow)),
        ]
    }
    manager.multi_reward_model_manager = SimpleNamespace(
        models={"native": object()},
        wake_up=wake_up,
        sleep=sleep,
    )
    task = asyncio.create_task(manager.async_compute_rm_score(DataProto.from_dict(tensors={"id": torch.arange(2)})))
    await slow_entered.wait()
    await asyncio.sleep(0)

    assert "sleep" not in calls
    release_slow.set()
    with pytest.raises(RuntimeError, match="reward failed"):
        await task

    assert calls.index(("slow_exit", 1)) < calls.index("sleep")


@pytest.mark.asyncio
async def test_named_model_repeated_cancellation_drains_active_rpcs_before_lifecycle_sleep():
    calls = []
    entered = [asyncio.Event(), asyncio.Event()]
    release = asyncio.Event()

    def blocking_worker(index):
        async def compute(data):
            calls.append((f"remote_{index}_enter", len(data)))
            entered[index].set()
            await release.wait()
            calls.append((f"remote_{index}_exit", len(data)))
            return [{"reward_score": float(index)} for _ in range(len(data))]

        return SimpleNamespace(compute_score_batch=SimpleNamespace(remote=compute))

    async def wake_up():
        calls.append("wake_up")

    async def sleep():
        calls.append("sleep")

    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()
    manager._reward_dispatch_batch_sizes = {"native": 1}
    manager._reward_worker_groups = {"native": [blocking_worker(0), blocking_worker(1)]}
    manager.multi_reward_model_manager = SimpleNamespace(
        models={"native": object()},
        wake_up=wake_up,
        sleep=sleep,
    )
    task = asyncio.create_task(manager.async_compute_rm_score(DataProto.from_dict(tensors={"id": torch.arange(2)})))
    await asyncio.gather(*(event.wait() for event in entered))

    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert "sleep" not in calls

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert calls.index(("remote_0_exit", 1)) < calls.index("sleep")
    assert calls.index(("remote_1_exit", 1)) < calls.index("sleep")


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["wake_up", "sleep"])
async def test_cancellation_during_lifecycle_drains_before_releasing_score_lock(phase):
    calls = []
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    rpc_cancelled = []

    async def lifecycle(method):
        calls.append(method)
        if method == phase and not completed.is_set():
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                rpc_cancelled.append(method)
                raise
            completed.set()

    models = object.__new__(MultiRewardModelManager)
    models.models = {
        "native": SimpleNamespace(
            name="native",
            wake_up=lambda: lifecycle("wake_up"),
            sleep=lambda: lifecycle("sleep"),
        )
    }
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()
    manager.multi_reward_model_manager = models

    async def score(data):
        calls.append(f"score:{data}")
        return data

    manager._compute_named_model_scores = score
    first = asyncio.create_task(manager.async_compute_rm_score("first"))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        second = asyncio.create_task(manager.async_compute_rm_score("second"))
        for _ in range(2):
            assert first.cancel()
            await asyncio.sleep(0)
            assert not first.done()
            assert manager._score_lock.locked()
            assert rpc_cancelled == []
        assert calls.count("wake_up") == 1
        assert "score:second" not in calls
        if phase == "wake_up":
            assert "sleep" not in calls
            assert "score:first" not in calls
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(first), timeout=5)
        assert completed.is_set()
        assert await asyncio.wait_for(second, timeout=5) == "second"
        assert rpc_cancelled == []
        assert not manager._score_lock.locked()
        assert calls.count("sleep") == 2
    finally:
        release.set()
        tasks = [first] if second is None else [first, second]
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["wake_up", "sleep"])
@pytest.mark.parametrize("synchronous", [False, True], ids=["async-failure", "submission-failure"])
async def test_native_lifecycle_failure_drains_accepted_worker_before_return(phase, synchronous):
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    rpc_tasks = []

    async def peer(name):
        await release.wait()
        completed.set()

    def submit_peer(name):
        entered.set()
        rpc = asyncio.create_task(peer(name))
        rpc_tasks.append(rpc)
        return rpc

    async def fail(name):
        await entered.wait()
        raise RuntimeError("lifecycle failed")

    def submit_failure(name):
        assert entered.is_set()
        raise RuntimeError("lifecycle failed")

    model = NativeManagedRewardModel(
        "native",
        OmegaConf.create(
            {"backend": "native", "executor": {"model": "tests.fake:Model"}, "placement": {"devices": [0]}}
        ),
    )
    method = f"{phase}_reward_model"
    model.bind_workers(
        [
            SimpleNamespace(**{method: SimpleNamespace(remote=submit_peer)}),
            SimpleNamespace(**{method: SimpleNamespace(remote=submit_failure if synchronous else fail)}),
        ]
    )
    model._resident = phase == "sleep"
    task = asyncio.create_task(getattr(model, phase)())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        done, _ = await asyncio.wait({task}, timeout=0.05)
        assert not done
        release.set()
        with pytest.raises(RuntimeError, match="lifecycle failed"):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        assert completed.is_set()
        assert model._resident == (phase == "sleep")
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, *rpc_tasks, return_exceptions=True), timeout=5)


@pytest.mark.asyncio
async def test_model_wake_failure_drains_other_model_before_sleep():
    entered = asyncio.Event()
    release = asyncio.Event()
    completed = asyncio.Event()
    calls = []

    async def slow_wake():
        entered.set()
        await release.wait()
        completed.set()

    async def fail_wake():
        await entered.wait()
        raise RuntimeError("wake failed")

    async def sleep():
        assert completed.is_set()
        calls.append("sleep")

    models = object.__new__(MultiRewardModelManager)
    models.models = {
        "slow": SimpleNamespace(name="slow", wake_up=slow_wake, sleep=sleep),
        "fail": SimpleNamespace(name="fail", wake_up=fail_wake, sleep=sleep),
    }
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = _config({})
    manager._score_lock = asyncio.Lock()
    manager.multi_reward_model_manager = models
    manager._compute_named_model_scores = AsyncMock()
    task = asyncio.create_task(manager.async_compute_rm_score("unused"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        done, _ = await asyncio.wait({task}, timeout=0.05)
        assert not done
        assert calls == []
        release.set()
        with pytest.raises(RuntimeError, match="wake failed"):
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        assert calls == ["sleep", "sleep"]
        manager._compute_named_model_scores.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)
