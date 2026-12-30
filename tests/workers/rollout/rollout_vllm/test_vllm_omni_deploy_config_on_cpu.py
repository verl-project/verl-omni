# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""CPU checks for vLLM-Omni deploy configs, replica allocation and SP rank mapping."""

import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from omegaconf import OmegaConf
from verl.utils.distributed.device import get_visible_devices_keyword
from verl.workers.rollout import utils as verl_rollout_utils
from vllm_omni.config.stage_config import StageExecutionType
from vllm_omni.distributed.omni_connectors import load_omni_transfer_config

from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.workers.config import DiffusionRolloutConfig
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy


def _run_write_deploy_config(
    monkeypatch, *, tensor_parallel_size, text_encoder_tp_size=1, include_text_encoder_tp_size=True
):
    config_kwargs = {"tensor_model_parallel_size": tensor_parallel_size}
    if include_text_encoder_tp_size:
        config_kwargs["text_encoder_tp_size"] = text_encoder_tp_size
    fake_self = types.SimpleNamespace(
        config=types.SimpleNamespace(**config_kwargs),
        model_config=types.SimpleNamespace(lora={}, lora_rank=0, true_on_policy=False),
    )

    class Adapter(OmniRolloutPipelineBase):
        @classmethod
        def build_stage_configs(cls, pipeline_mode="thinker_only"):
            return [
                types.SimpleNamespace(
                    stage_id=0,
                    execution_type=StageExecutionType.DIFFUSION,
                    final_output=True,
                    final_output_type="audio",
                    sampling_constraints={},
                )
            ]

        @classmethod
        def get_pipeline_id(cls, pipeline_mode="thinker_only"):
            return "minimax_h3"

    monkeypatch.setenv(get_visible_devices_keyword(), "0,1,2,3")

    engine_kwargs: dict = {}
    ARStrategy(fake_self)._write_deploy_config(engine_kwargs, "minimax_h3", Adapter, "t2av")
    with open(engine_kwargs["deploy_config"]) as f:
        return yaml.safe_load(f)


def test_deploy_config_stage_carries_sharded_text_encoder_tp_size(monkeypatch):
    deploy = _run_write_deploy_config(monkeypatch, tensor_parallel_size=4, text_encoder_tp_size=4)
    assert deploy["stages"], "expected at least one generated stage"
    for stage in deploy["stages"]:
        assert stage["tensor_parallel_size"] == 4
        assert stage["text_encoder_tp_size"] == 4


def test_deploy_config_stage_defaults_text_encoder_tp_size_to_one(monkeypatch):
    deploy = _run_write_deploy_config(monkeypatch, tensor_parallel_size=4, text_encoder_tp_size=1)
    for stage in deploy["stages"]:
        assert stage["text_encoder_tp_size"] == 1


def test_deploy_config_stage_defaults_when_config_lacks_text_encoder_tp_size(monkeypatch):
    # The AR/omni RolloutConfig has no text_encoder_tp_size; _write_deploy_config must not
    # crash and should default the stage field to 1 (regression for the Qwen3-Omni e2e).
    deploy = _run_write_deploy_config(monkeypatch, tensor_parallel_size=2, include_text_encoder_tp_size=False)
    for stage in deploy["stages"]:
        assert stage["text_encoder_tp_size"] == 1


def test_sp_does_not_require_a_verl_patch(monkeypatch):
    monkeypatch.delattr(verl_rollout_utils, "get_rollout_sequence_parallel_size", raising=False)
    config = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=1, ulysses_degree=4)
    assert config.tensor_model_parallel_size == 1


@pytest.mark.parametrize("tp,usp,ring", [(2, 1, 1), (1, 4, 1), (2, 2, 1), (1, 1, 4), (1, 8, 1)])
@pytest.mark.parametrize("standalone", [False, True])
async def test_manager_replica_and_worker_slices(monkeypatch, tp, usp, ring, standalone):
    from verl.workers.rollout.llm_server import LLMServerManager

    from verl_omni.workers.rollout import replica as replica_module
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    class RecordingReplica(vLLMOmniReplica):
        async def launch_servers(self):
            self._server_handle = f"handle-{self.replica_rank}"
            self._server_address = f"address-{self.replica_rank}"

        async def prepare_standalone(self, resource_pool=None):
            # No Ray cluster: record the resource shape the inherited method would reserve.
            self.resource_shape = [self.gpus_per_replica_node] * self.nnodes

    rollout = OmegaConf.create(
        {
            "_target_": "verl_omni.workers.config.DiffusionRolloutConfig",
            "name": "vllm_omni",
            "tensor_model_parallel_size": tp,
            "ulysses_degree": usp,
            "ring_degree": ring,
            "data_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "n_gpus_per_node": 4,
            "nnodes": 2,
            "disable_log_stats": True,
            "prometheus": {"enable": False},
            "disaggregation": {"enabled": False},
            "trace": {"enable_otel": False},
            "engine_kwargs": {},
        }
    )
    workers = list(range(8))
    manager = replica_module.DiffusionLLMServerManager(
        SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout, model=None))
    )
    manager.rollout_replica_class = RecordingReplica
    await manager._init_global_load_balancer()
    width = tp * usp * ring
    if standalone:
        assert await manager.init_standalone_pool() == 8 // width
        pool = manager._pools[LLMServerManager.STANDALONE_POOL]
    else:
        assert await manager.init_hybrid_pool(worker_handles=workers) == 8 // width
        pool = manager._pools[LLMServerManager.HYBRID_POOL]
    assert len(pool.replicas) == 8 // width
    for rank, replica in enumerate(pool.replicas):
        assert replica.world_size == width
        assert replica.config.tensor_model_parallel_size == tp
        assert replica.nnodes == max(1, width // 4)
        if standalone:
            assert sum(replica.resource_shape) == width
        else:
            assert replica.workers == workers[rank * width : (rank + 1) * width]
    assert pool.server_handles == [f"handle-{rank}" for rank in range(8 // width)]
    assert await manager.get_addresses() == [f"address-{rank}" for rank in range(8 // width)]
    configs = [replica.config for replica in pool.replicas]
    assert len({id(config) for config in configs}) == len(configs)
    configs[0].engine_kwargs["replica_local"] = True
    assert "replica_local" not in rollout.engine_kwargs
    assert all("replica_local" not in config.engine_kwargs for config in configs[1:])


@pytest.mark.parametrize("tp,usp,ring", [(2, 1, 1), (1, 4, 1), (2, 2, 1), (1, 1, 4), (1, 8, 1)])
@pytest.mark.parametrize("explicit_replica", [-1, 5])
def test_registered_adapter_rank_and_ipc_mapping(monkeypatch, tp, usp, ring, explicit_replica):
    import verl.workers.rollout.base as base
    import verl.workers.rollout.vllm.vllm_rollout as upstream

    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniServerAdapter

    monkeypatch.setattr(base, "omega_conf_to_dataclass", lambda config: config)
    monkeypatch.setattr(upstream.ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: "test"))
    monkeypatch.setattr(upstream, "is_support_ipc", lambda: True)
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "4")
    rollout = DiffusionRolloutConfig(
        name="vllm_omni",
        tensor_model_parallel_size=tp,
        ulysses_degree=usp,
        ring_degree=ring,
    )
    assert base.get_rollout_class("vllm_omni", "async") is vLLMOmniServerAdapter
    width = tp * usp * ring
    for rank in range(8 if explicit_replica == -1 else width):
        monkeypatch.setenv("RANK", str(rank))
        adapter = vLLMOmniServerAdapter(rollout, None, None, replica_rank=explicit_replica)
        replica_rank = rank // width if explicit_replica == -1 else explicit_replica
        local = rank % width
        assert (adapter.replica_rank, adapter.rollout_rank, adapter.node_rank) == (replica_rank, local, local // 4)
        assert adapter._has_server == (local == 0)
        assert adapter.config.tensor_model_parallel_size == tp
        assert adapter.zmq_handle == f"ipc:///tmp/rl-colocate-zmq-test-replica-{replica_rank}-rank-{local % 4}.sock"


async def test_sp_pool_divisibility_fails_before_launch():
    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    rollout = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=1, ulysses_degree=4)
    manager = DiffusionLLMServerManager(SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout, model=None)))
    await manager._init_global_load_balancer()
    manager.rollout_replica_class = Mock(side_effect=AssertionError("must not launch"))
    with pytest.raises(ValueError, match="multiple of the replica world size 4"):
        await manager.init_hybrid_pool(worker_handles=list(range(6)))
    manager.rollout_replica_class.assert_not_called()


def test_sp_one_replica_world_size_matches_verl():
    from verl.workers.rollout.llm_server import LLMServerManager

    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    rollout = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=2, data_parallel_size=2)
    assert DiffusionLLMServerManager.replica_world_size(rollout) == LLMServerManager.replica_world_size(rollout) == 4
    assert DiffusionLLMServerManager.replica_world_size(OmegaConf.create(rollout)) == 4
    # The hook adds the SP footprint verl's own sizing leaves out.
    sp = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=1, ulysses_degree=4)
    assert LLMServerManager.replica_world_size(sp) == 1
    assert DiffusionLLMServerManager.replica_world_size(sp) == 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "vllm"},
        {"data_parallel_size": 2},
        {"name": "trtllm"},
        {"engine_kwargs": {"vllm_omni": {"output_mode": "ar"}}},
        {"disaggregation": {"enabled": True}},
    ],
)
def test_sp_rejects_unsupported_modes(overrides):
    config = dict(name="vllm_omni", tensor_model_parallel_size=1, ulysses_degree=4)
    config.update(overrides)
    with pytest.raises(ValueError, match="sequence parallelism"):
        DiffusionRolloutConfig(**config)


def test_sp_rejects_pipeline_parallelism():
    with pytest.raises(NotImplementedError, match="pipeline_model_parallel_size"):
        DiffusionRolloutConfig(name="vllm_omni", ulysses_degree=4, pipeline_model_parallel_size=2)


def test_http_profiler_uses_sp_footprint(monkeypatch):
    from verl.utils.profiler import ProfilerConfig
    from verl.utils.profiler.config import TorchProfilerToolConfig

    from verl_omni.workers.rollout.vllm_rollout import vllm_omni_async_server as module

    server = object.__new__(module.vLLMOmniHttpServer)
    server.config = DiffusionRolloutConfig(
        name="vllm_omni",
        tensor_model_parallel_size=1,
        ulysses_degree=4,
        profiler=ProfilerConfig(tool="torch", ranks=[4]),
    )
    server.replica_rank = 1
    server.replica_world_size = 1
    server.profiler_controller = SimpleNamespace(
        config=ProfilerConfig(tool="torch", ranks=[4]),
        tool_config=TorchProfilerToolConfig(),
    )
    server._generate_strategy = SimpleNamespace(post_init=Mock())
    monkeypatch.setenv("VERL_ZMQ_BASE_VISIBLE_DEVICES", "")
    monkeypatch.setattr(module.vLLMHttpServer, "_post_init", lambda *_: None)
    server._post_init("0,1,2,3")
    assert server.replica_world_size == 4
    assert server.profiler_controller.config.ranks == [1]
    assert server.config.profiler.ranks == [4]


@pytest.mark.parametrize("standalone", [False, True])
@pytest.mark.parametrize(
    "prometheus_enabled,insight_enabled", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("start_rank", [None, 5])
@pytest.mark.parametrize("fail_init", [False, True])
async def test_manager_pools_match_verl_lifecycle_with_sp_footprint(
    monkeypatch, standalone, prometheus_enabled, insight_enabled, start_rank, fail_init
):
    from verl.workers.config.rollout import PrometheusConfig
    from verl.workers.rollout import llm_server as upstream

    from verl_omni.workers.rollout import replica as replica_module

    trace = Mock()
    trace.prometheus = AsyncMock()
    # Both pools register metrics through verl's pool commit.
    monkeypatch.setattr(upstream, "update_prometheus_config_async", trace.prometheus)
    monkeypatch.setattr(upstream.RLInsightLogger, "enabled", lambda: insight_enabled)
    monkeypatch.setattr(upstream.RLInsightLogger, "register_rollout_metrics", trace.insight)
    workers = list(range(8))
    results = []
    for manager_class, tp, usp in ((upstream.LLMServerManager, 4, 1), (replica_module.DiffusionLLMServerManager, 1, 4)):
        rollout = DiffusionRolloutConfig(
            name="vllm_omni",
            tensor_model_parallel_size=tp,
            ulysses_degree=usp,
            nnodes=1,
            n_gpus_per_node=8,
            disable_log_stats=False,
            prometheus=PrometheusConfig(enable=prometheus_enabled),
        )
        cfg = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout, model=None))
        manager = manager_class(cfg)
        await manager._init_global_load_balancer()

        async def noop(*args):
            return None

        def make_replica(*, replica_rank, config, model_config, gpus_per_node, expected_config=rollout):
            trace.construct(replica_rank, config is expected_config, model_config, gpus_per_node)

            async def init(*args):
                trace.init(replica_rank, *args)
                if fail_init:
                    raise RuntimeError("launch failed")

            return SimpleNamespace(
                replica_rank=replica_rank,
                init_hybrid=init,
                prepare_standalone=noop,
                launch_servers=init,
                release_standalone_resources=noop,
                get_request_server_endpoints=lambda: [(f"a{replica_rank}", f"h{replica_rank}")],
                get_metrics_server_endpoints=lambda: [(f"a{replica_rank}", {"replica": replica_rank})],
                _server_handle=f"h{replica_rank}",
                _server_address=f"a{replica_rank}",
            )

        manager.rollout_replica_class = make_replica
        if standalone:
            request = manager.init_standalone_pool(start_rank=start_rank)
        else:
            request = manager.init_hybrid_pool(worker_handles=workers)
        if fail_init:
            with pytest.raises(RuntimeError, match="launch failed"):
                await request
            trace.prometheus.assert_not_called()
            trace.insight.assert_not_called()
        else:
            assert await request == 2
            first = (0 if start_rank is None else start_rank) if standalone else 0
            pool = manager._pools[
                upstream.LLMServerManager.STANDALONE_POOL if standalone else upstream.LLMServerManager.HYBRID_POOL
            ]
            assert [r.replica_rank for r in pool.replicas] == [first, first + 1]
            assert pool.server_handles == [f"h{first}", f"h{first + 1}"]
            assert pool.server_addresses == [f"a{first}", f"a{first + 1}"]
            if prometheus_enabled:
                trace.prometheus.assert_called_once_with(rollout.prometheus, pool.server_addresses, "vllm_omni")
            if insight_enabled:
                trace.insight.assert_called_once_with(
                    pool.server_addresses, "vllm_omni", labels=[{"replica": first}, {"replica": first + 1}]
                )
        results.append(list(trace.mock_calls))
        trace.reset_mock()
    assert results[0] == results[1]


async def test_inherited_standalone_allocates_all_sp_ranks(monkeypatch):
    from verl.workers.rollout import replica as upstream

    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    config = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=1, ulysses_degree=8)
    replica = vLLMOmniReplica(2, config, None, gpus_per_node=4)
    pool = SimpleNamespace(pgs=["pg"])  # placement groups already reserved
    pool_manager = Mock(
        return_value=SimpleNamespace(
            create_resource_pool=Mock(),
            resource_pool_dict={"rollout_pool_2": pool},
        )
    )
    worker_group = Mock(return_value=SimpleNamespace(workers=list(range(8))))
    monkeypatch.setattr(upstream, "ResourcePoolManager", pool_manager)
    monkeypatch.setattr(upstream, "RayWorkerGroup", worker_group)
    monkeypatch.setattr(upstream, "get_device_name", lambda: "cpu")

    def master_addr_port():
        async def resolve():
            return "addr", 1234

        return resolve()

    monkeypatch.setattr(
        upstream,
        "get_master_addr_port",
        SimpleNamespace(options=lambda **kwargs: SimpleNamespace(remote=master_addr_port)),
    )
    replica.get_ray_class_with_init_args = Mock(return_value="worker-class")
    replica.launch_servers = AsyncMock()
    await replica.init_standalone()
    assert pool_manager.call_args.kwargs["resource_pool_spec"] == {"rollout_pool_2": [4, 4]}
    assert worker_group.call_args.kwargs["resource_pool"] is pool
    assert replica.workers == list(range(8))
    replica.launch_servers.assert_awaited_once()


def test_ar_adapter_keeps_parent_state(monkeypatch):
    import verl.workers.rollout.base as base
    import verl.workers.rollout.vllm.vllm_rollout as upstream
    from verl.workers.config import RolloutConfig

    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniServerAdapter

    monkeypatch.setattr(base, "omega_conf_to_dataclass", lambda config: config)
    monkeypatch.setattr(upstream.ray, "get_runtime_context", lambda: SimpleNamespace(get_job_id=lambda: "test"))
    monkeypatch.setattr(upstream, "is_support_ipc", lambda: True)
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "3")
    config = RolloutConfig(name="vllm_omni", tensor_model_parallel_size=2)
    parent = upstream.ServerAdapter(config, None, None)
    local = vLLMOmniServerAdapter(config, None, None)
    assert vars(local) == vars(parent)


@pytest.mark.parametrize("module_name", ["ray_diffusion_trainer", "v1.trainer_base", "v1.trainer_separate_async"])
def test_diffusion_trainers_select_local_manager(module_name):
    import importlib

    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    trainer = importlib.import_module(f"verl_omni.trainer.diffusion.{module_name}")
    assert trainer.LLMServerManager is DiffusionLLMServerManager


def test_manager_classes_live_in_the_module_that_registers_the_vllm_omni_replica():
    from verl.workers.rollout.llm_server import LLMServerManager
    from verl.workers.rollout.replica import get_rollout_replica_class

    from verl_omni.workers.rollout import replica as replica_module
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    # verl creates the manager as a Ray actor, which unpickles the class by reference: only a
    # class defined in the registering module makes that actor import it and resolve "vllm_omni".
    for manager_class in (replica_module.OmniLLMServerManager, replica_module.DiffusionLLMServerManager):
        assert manager_class.__module__ == replica_module.__name__
    assert get_rollout_replica_class("vllm_omni") is vLLMOmniReplica
    inherited = replica_module.OmniLLMServerManager
    for name in ("STANDALONE_POOL", "HYBRID_POOL"):
        assert getattr(inherited, name) is getattr(LLMServerManager, name)
    # Classmethods bind on every access; the functions are verl's and none is overridden.
    for name in ("create", "build_client"):
        assert name not in inherited.__dict__
        assert getattr(inherited, name).__func__ is getattr(LLMServerManager, name).__func__


@pytest.mark.parametrize("module_name", ["trainer_base", "ray_omni_trainer_separate_async"])
def test_omni_trainers_select_local_manager(module_name):
    import importlib

    from verl_omni.workers.rollout.replica import OmniLLMServerManager

    trainer = importlib.import_module(f"verl_omni.trainer.omni.{module_name}")
    assert trainer.LLMServerManager is OmniLLMServerManager


def _run_ar_write_deploy_config(monkeypatch, *, expert_parallel_stage_ids, stage_ids=(0, 1)):
    """Generate a deploy config for a multi-stage AR pipeline (Thinker-like)."""
    fake_self = types.SimpleNamespace(
        config=types.SimpleNamespace(tensor_model_parallel_size=2),
        model_config=types.SimpleNamespace(lora={}, lora_rank=0, true_on_policy=False),
    )

    class Adapter(OmniRolloutPipelineBase):
        @classmethod
        def build_stage_configs(cls, pipeline_mode="thinker_only"):
            return [
                types.SimpleNamespace(
                    stage_id=stage_id,
                    execution_type=StageExecutionType.LLM_AR,
                    final_output=stage_id == 0,
                    final_output_type="text" if stage_id == 0 else None,
                    sampling_constraints={},
                )
                for stage_id in stage_ids
            ]

        @classmethod
        def get_pipeline_id(cls, pipeline_mode="thinker_only"):
            return "qwen3_omni_moe"

    monkeypatch.setenv(get_visible_devices_keyword(), "0,1")

    engine_kwargs: dict = {}
    strategy = ARStrategy(fake_self)
    strategy._expert_parallel_stage_ids = expert_parallel_stage_ids
    strategy._write_deploy_config(engine_kwargs, "qwen3_omni_moe", Adapter, "thinker_only")
    with open(engine_kwargs["deploy_config"]) as f:
        return yaml.safe_load(f)


def test_deploy_config_marks_only_opted_in_stages_with_expert_parallel(monkeypatch):
    """vLLM-Omni reads EP as a per-stage flag, so only the Thinker stage gets it."""
    deploy = _run_ar_write_deploy_config(monkeypatch, expert_parallel_stage_ids=frozenset({0}))
    assert deploy["stages"][0]["enable_expert_parallel"] is True
    assert "enable_expert_parallel" not in deploy["stages"][1]


def test_deploy_config_omits_expert_parallel_by_default(monkeypatch):
    deploy = _run_ar_write_deploy_config(monkeypatch, expert_parallel_stage_ids=frozenset())
    assert all("enable_expert_parallel" not in stage for stage in deploy["stages"])


@pytest.mark.parametrize("stage_ids", [(0, 1), (0, 1, 2)])
def test_deploy_config_wires_each_hop_through_one_shared_memory_connector(monkeypatch, stage_ids):
    deploy = _run_ar_write_deploy_config(monkeypatch, expert_parallel_stage_ids=frozenset(), stage_ids=stage_ids)
    assert deploy["connectors"] == {"stage_handoff": {"name": "SharedMemoryConnector"}}
    stages = deploy["stages"]
    assert "input_connectors" not in stages[0]
    for previous, stage in zip(stages, stages[1:], strict=False):
        assert stage["input_connectors"] == {f"from_stage_{previous['stage_id']}": "stage_handoff"}
    transfer = load_omni_transfer_config(config_dict=deploy)
    assert {(source, target) for source, target in transfer.connectors} == set(
        zip((str(i) for i in stage_ids), (str(i) for i in stage_ids[1:]), strict=False)
    )
    specs = list(transfer.connectors.values())
    assert {spec.name for spec in specs} == {"SharedMemoryConnector"}
    assert len({spec.extra["wakeup_scope"] for spec in specs}) == 1


def test_deploy_config_single_stage_declares_no_edge(monkeypatch):
    deploy = _run_write_deploy_config(monkeypatch, tensor_parallel_size=2)
    assert "connectors" not in deploy
    assert all("input_connectors" not in stage for stage in deploy["stages"])


class _OneStageAdapter(OmniRolloutPipelineBase):
    """A one-stage AR pipeline that declares nothing beyond its topology."""

    @classmethod
    def build_stage_configs(cls, pipeline_mode="thinker_only"):
        return [
            types.SimpleNamespace(
                stage_id=0,
                execution_type=StageExecutionType.LLM_AR,
                final_output=True,
                final_output_type="text",
                sampling_constraints={},
            )
        ]

    @classmethod
    def get_pipeline_id(cls, pipeline_mode="thinker_only"):
        return "fixture_ar"


class _OverridingAdapter(_OneStageAdapter):
    @classmethod
    def get_pipeline_id(cls, pipeline_mode="thinker_only"):
        return "fixture_duplex"

    @classmethod
    def deploy_config_overrides(cls, pipeline_mode="thinker_only"):
        return {"session_mode": "duplex", "model_runner": "v2"}


class _AsyncChunkAdapter(_OneStageAdapter):
    @classmethod
    def deploy_config_overrides(cls, pipeline_mode="thinker_only"):
        return {"async_chunk": True}


def _run_adapter_write_deploy_config(
    monkeypatch, adapter_cls, *, engine_kwargs=None, num_workers=None, model_config=None
):
    """Generate the deploy config ``adapter_cls`` declares, through the AR strategy's writer.

    Returns the parsed deploy config and the engine-kwargs mapping after the write.
    """
    config = types.SimpleNamespace(tensor_model_parallel_size=2)
    if num_workers is not None:
        config.agent = types.SimpleNamespace(num_workers=num_workers)
    fake_self = types.SimpleNamespace(
        config=config,
        # No trainable LoRA unless a test brings one.
        model_config=model_config or types.SimpleNamespace(lora={}, lora_rank=0, true_on_policy=False),
    )
    monkeypatch.setenv(get_visible_devices_keyword(), "0,1")
    engine_kwargs = dict(engine_kwargs or {})
    pipeline_name = adapter_cls.get_pipeline_id()
    ARStrategy(fake_self)._write_deploy_config(engine_kwargs, pipeline_name, adapter_cls, "thinker_only")
    with open(engine_kwargs["deploy_config"]) as f:
        return yaml.safe_load(f), engine_kwargs


def test_deploy_config_merges_the_adapter_s_overrides(monkeypatch):
    deploy, _ = _run_adapter_write_deploy_config(monkeypatch, _OverridingAdapter)
    assert deploy["session_mode"] == "duplex" and deploy["model_runner"] == "v2"
    assert deploy["pipeline"] == "fixture_duplex"
    assert deploy["async_chunk"] is False


def test_deploy_config_without_overrides_carries_only_the_driver_s_fields(monkeypatch):
    deploy, _ = _run_adapter_write_deploy_config(monkeypatch, _OneStageAdapter)
    assert set(deploy) == {"pipeline", "async_chunk", "stages"}
    assert deploy["pipeline"] == "fixture_ar" and deploy["async_chunk"] is False
    assert set(deploy["stages"][0]) == {"stage_id", "devices", "tensor_parallel_size", "engine_extras"}


def test_deploy_config_adapter_cannot_override_the_driver_s_async_chunk_default(monkeypatch):
    # The merge precedes the driver's async-chunk default, so the default wins.
    assert _run_adapter_write_deploy_config(monkeypatch, _AsyncChunkAdapter)[0]["async_chunk"] is False


class _DuplexAdapter(_OneStageAdapter):
    """A one-stage duplex pipeline whose overrides carry an engine-side session budget."""

    @classmethod
    def get_pipeline_id(cls, pipeline_mode="thinker_only"):
        return "fixture_duplex"

    @classmethod
    def deploy_config_overrides(cls, pipeline_mode="thinker_only"):
        return {
            "session_mode": "duplex",
            "model_runner": "v2",
            "duplex_session": {"max_sessions": 16, "max_pending_output_events_per_session": 512},
        }


class _DuplexAdapterWithStageTable(_DuplexAdapter):
    @classmethod
    def get_stage_engine_extras(cls, stage_id, pipeline_mode="thinker_only", *, model_config):
        return {"max_num_seqs": 8}


_CAPACITY_KWARGS = {"duplex_session": {"max_sessions_per_worker": 4}, "max_num_seqs": 16}


def test_duplex_capacity_overwrites_max_sessions_and_sizes_the_policy_stage_table(monkeypatch):
    # The adapter's own cap (16, a standalone default) is overwritten by the training
    # capacity; the policy stage's runner table holds the same count, and the global
    # max_num_seqs is nulled so it no longer binds every stage.
    deploy, engine_kwargs = _run_adapter_write_deploy_config(
        monkeypatch, _DuplexAdapter, engine_kwargs=_CAPACITY_KWARGS, num_workers=16
    )
    assert deploy["duplex_session"] == {"max_sessions": 64, "max_pending_output_events_per_session": 512}
    assert deploy["stages"][0]["engine_extras"]["max_num_seqs"] == 64
    assert engine_kwargs["max_num_seqs"] is None
    assert engine_kwargs["duplex_session"] == {"max_sessions_per_worker": 4}  # the knob itself is not written


def test_duplex_capacity_is_left_alone_without_the_knob(monkeypatch):
    deploy, engine_kwargs = _run_adapter_write_deploy_config(
        monkeypatch, _DuplexAdapter, engine_kwargs={"max_num_seqs": 16}, num_workers=16
    )
    assert deploy["duplex_session"]["max_sessions"] == 16
    assert "max_num_seqs" not in deploy["stages"][0]["engine_extras"]
    assert engine_kwargs["max_num_seqs"] == 16


def test_duplex_capacity_setdefaults_the_stage_table(monkeypatch):
    # An adapter that already sizes its policy stage's table keeps it; only the
    # session cap is the training capacity's to set.
    deploy, engine_kwargs = _run_adapter_write_deploy_config(
        monkeypatch, _DuplexAdapterWithStageTable, engine_kwargs=_CAPACITY_KWARGS, num_workers=16
    )
    assert deploy["stages"][0]["engine_extras"]["max_num_seqs"] == 8
    assert deploy["duplex_session"]["max_sessions"] == 64
    assert engine_kwargs["max_num_seqs"] is None


@pytest.mark.parametrize(
    ("engine_kwargs", "num_workers"),
    [
        pytest.param({"duplex_session": {"max_sessions_per_worker": 0}}, 16, id="zero-per-worker"),
        pytest.param({"duplex_session": {"max_sessions_per_worker": True}}, 16, id="bool"),
        pytest.param({"duplex_session": {"max_sessions_per_worker": 4}}, 0, id="zero-workers"),
    ],
)
def test_duplex_capacity_refuses_non_positive_or_missing_factors(monkeypatch, engine_kwargs, num_workers):
    with pytest.raises(ValueError, match="must be a positive integer"):
        _run_adapter_write_deploy_config(
            monkeypatch, _DuplexAdapter, engine_kwargs=engine_kwargs, num_workers=num_workers
        )


def test_duplex_deploy_refuses_a_trainable_unmerged_lora(monkeypatch):
    # The pinned duplex engine reads no LoRA selector from the session config: a synced
    # unmerged adapter would never be selected and every session would run the base weights
    # while the actor trains the adapter. Refused at deploy time, before any session opens.
    unmerged = types.SimpleNamespace(lora={}, lora_rank=16, true_on_policy=False)
    with pytest.raises(ValueError, match=r"duplex engine takes LoRA only as merged weights.*lora\.merge=True"):
        _run_adapter_write_deploy_config(monkeypatch, _DuplexAdapter, model_config=unmerged)
    # Merged LoRA rides in the base weights: the duplex deploy goes through without engine LoRA args.
    merged = types.SimpleNamespace(lora={"merge": True}, lora_rank=16, true_on_policy=False)
    deploy, _ = _run_adapter_write_deploy_config(monkeypatch, _DuplexAdapter, model_config=merged)
    assert deploy["session_mode"] == "duplex" and "enable_lora" not in deploy["stages"][0]["engine_extras"]
    # The turn-based AR deploy keeps its unmerged LoRA engine args.
    deploy, _ = _run_adapter_write_deploy_config(monkeypatch, _OneStageAdapter, model_config=unmerged)
    assert deploy["stages"][0]["engine_extras"]["enable_lora"] is True


@pytest.mark.parametrize("value", ["4", 4, [1]])
def test_duplex_capacity_refuses_a_non_mapping_duplex_session(monkeypatch, value):
    with pytest.raises(ValueError, match="duplex_session must be a mapping"):
        _run_adapter_write_deploy_config(monkeypatch, _DuplexAdapter, engine_kwargs={"duplex_session": value})


@pytest.mark.parametrize("full_determinism", [False, True])
async def test_manager_preserves_configured_routing_behavior(monkeypatch, full_determinism):
    from verl.workers.rollout import router as router_module

    from verl_omni.workers.rollout.diffusion_llm_server import PausableRequestLoadBalancer
    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    manager = object.__new__(DiffusionLLMServerManager)
    manager.rollout_config = OmegaConf.create({"full_determinism": full_determinism})
    manager._load_balancer_cls = PausableRequestLoadBalancer  # the constructor's default
    manager._router_config = None
    await manager._init_global_load_balancer()
    # Embedded as a plain object, not a Ray actor, and the flag reaches the subclass.
    assert type(manager.global_load_balancer) is PausableRequestLoadBalancer
    assert manager.global_load_balancer._full_determinism is full_determinism
    assert manager._release_takes_request_id is False
    manager.global_load_balancer.add_servers({"first": "first handle", "second": "second handle"})
    request_id = "new request"
    hashed = ["first", "second"][hash(request_id) % 2]
    other = ["first", "second"][1 - ["first", "second"].index(hashed)]
    choose = Mock(return_value=other)
    monkeypatch.setattr(router_module.random, "choice", choose)
    selected, handle = manager.global_load_balancer.acquire_server(request_id)
    assert (selected, handle) == (
        (hashed, {"first": "first handle", "second": "second handle"}[hashed])
        if full_determinism
        else (other, {"first": "first handle", "second": "second handle"}[other])
    )
    if full_determinism:
        choose.assert_not_called()
    else:
        choose.assert_called_once()


async def test_manager_delegates_an_explicit_balancer_class_to_verl(monkeypatch):
    from verl.workers.rollout.router import GlobalRequestLoadBalancer

    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    manager = object.__new__(DiffusionLLMServerManager)
    manager.rollout_config = OmegaConf.create({"full_determinism": True})
    manager._load_balancer_cls = GlobalRequestLoadBalancer
    manager._router_config = None
    await manager._init_global_load_balancer()
    assert type(manager.global_load_balancer) is GlobalRequestLoadBalancer
    assert manager.global_load_balancer._full_determinism is True
    assert manager._release_takes_request_id is False
