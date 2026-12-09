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

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, create_autospec, patch

import pytest
from omegaconf import OmegaConf
from verl.utils.profiler.config import (
    NsightToolConfig,
    ProfilerConfig,
)


class TestVllmProfiler:
    @pytest.fixture
    def backend(self):
        return pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")

    @pytest.fixture
    def server(self, backend, monkeypatch):
        monkeypatch.setattr(backend, "_VLLM_VERSION", backend.version.parse("0.32.0"))
        from verl_omni.utils.profiling.vllm import ProfiledVLLMHttpServer

        server = ProfiledVLLMHttpServer.__new__(ProfiledVLLMHttpServer)
        server.node_rank = 0
        server.profiler_controller = Mock(config=SimpleNamespace(tool="nsys"))
        server.profiler_controller.check_enable.return_value = True
        server.profiler_controller.check_this_rank.return_value = True
        server.profiler_controller.is_discrete_mode.return_value = False

        # Match the pinned vLLM 0.32.0 API rather than accepting arbitrary engine kwargs.
        async def start_profile(profile_prefix=None, *, delay_iterations=None, max_iterations=None):
            pass

        server.engine = SimpleNamespace(start_profile=create_autospec(start_profile), stop_profile=AsyncMock())
        return server

    @pytest.mark.parametrize(
        "tool, discrete, expected",
        [("nsys", False, False), ("nsys", True, False), ("torch", True, True), ("torch", False, False)],
    )
    def test_should_profile_selects_only_engine_profilers(self, server, tool, discrete, expected):
        server.profiler_controller.config.tool = tool
        server.profiler_controller.is_discrete_mode.return_value = discrete
        assert server._should_profile() is expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool, discrete, kwargs, expected_calls, collect_traces",
        [
            ("torch", True, {"profile_step": 3, "role": "reward"}, [call.engine_start(), call.engine_stop()], True),
            (
                "torch",
                True,
                {
                    "profile_step": 3,
                    "role": "reward",
                    "profile_prefix": "reward",
                    "delay_iterations": 1,
                    "max_iterations": 4,
                    "profiler_kwargs": {"record_shapes": True},
                },
                [
                    call.engine_start(
                        profile_prefix="reward",
                        delay_iterations=1,
                        max_iterations=4,
                    ),
                    call.engine_stop(),
                ],
                True,
            ),
            (
                "nsys",
                False,
                {"profile_step": 3},
                [
                    call.server_start(profile_step=3),
                    call.server_stop(run_command=False),
                ],
                False,
            ),
        ],
        ids=["torch-context", "torch-engine-options", "nsys"],
    )
    async def test_start_stop_profile(self, backend, server, tool, discrete, kwargs, expected_calls, collect_traces):
        server.profiler_controller.config.tool = tool
        server.profiler_controller.is_discrete_mode.return_value = discrete
        server.profiler_controller.config = ProfilerConfig(tool=tool, save_path="/tmp/test", tool_config=None)
        server.replica_rank = 3
        server.replica_world_size = 2
        server.profiler_keep_global_ranks = {6}
        events = Mock()
        events.attach_mock(server.profiler_controller.start, "server_start")
        events.attach_mock(server.profiler_controller.stop, "server_stop")
        events.attach_mock(server.engine.start_profile, "engine_start")
        events.attach_mock(server.engine.stop_profile, "engine_stop")

        with patch.object(backend, "relocate_rollout_traces") as relocate:
            await server.start_profile(**kwargs)
            await server.stop_profile()

        assert events.mock_calls == expected_calls
        if collect_traces:
            relocate.assert_called_once_with(server.profiler_controller.config, 3, 2, {6})
        else:
            relocate.assert_not_called()
        # The training worker owns the shared directory's end-of-run upload.
        server.profiler_controller.run_finish_hook.assert_not_called()

    @pytest.mark.asyncio
    async def test_start_profile_preserves_vllm_033_profiler_kwargs(self, backend, server, monkeypatch):
        monkeypatch.setattr(backend, "_VLLM_VERSION", backend.version.parse("0.33.0"))
        server.profiler_controller.config.tool = "torch"
        server.profiler_controller.is_discrete_mode.return_value = True

        async def start_profile(
            profile_prefix=None, *, delay_iterations=None, max_iterations=None, profiler_kwargs=None
        ):
            pass

        server.engine.start_profile = create_autospec(start_profile)

        await server.start_profile(profile_step=3, role="reward", profiler_kwargs={"record_shapes": True})

        server.engine.start_profile.assert_awaited_once_with(profiler_kwargs={"record_shapes": True})

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool, server_calls", [("torch", 0), ("nsys", 1)])
    @pytest.mark.parametrize(
        "node_rank, enabled, selected",
        [(1, True, True), (0, False, True), (0, True, False)],
        ids=["secondary-node", "disabled", "unselected"],
    )
    async def test_skipped_engine_does_not_collect_traces(
        self, backend, server, tool, server_calls, node_rank, enabled, selected
    ):
        server.profiler_controller.config.tool = tool
        server.profiler_controller.is_discrete_mode.return_value = True
        server.node_rank = node_rank
        server.profiler_controller.check_enable.return_value = enabled
        server.profiler_controller.check_this_rank.return_value = selected

        with patch.object(backend, "relocate_rollout_traces") as relocate:
            await server.start_profile(profile_step=3)
            await server.stop_profile()

        server.engine.start_profile.assert_not_awaited()
        server.engine.stop_profile.assert_not_awaited()
        relocate.assert_not_called()
        assert server.profiler_controller.start.call_count == server_calls
        assert server.profiler_controller.stop.call_count == server_calls

    def test_init_accepts_nsight_and_sets_report_role(self, backend):
        profiler_config = ProfilerConfig(tool="nsys", tool_config={"nsys": NsightToolConfig()})
        from verl_omni.utils.profiling.vllm import ProfiledVLLMHttpServer

        server = ProfiledVLLMHttpServer.__new__(ProfiledVLLMHttpServer)
        server.config = SimpleNamespace(
            profiler=profiler_config,
            tensor_model_parallel_size=2,
            data_parallel_size=1,
            pipeline_model_parallel_size=1,
        )
        server.replica_rank = 3
        server.node_rank = 1
        with patch.object(backend, "build_rollout_dist_profiler") as build_profiler:
            server._init_profiler()

        build_profiler.assert_called_once_with(3, 2, config=profiler_config, supported_tools=("torch", "npu", "nsys"))
        assert server.profiler_controller is build_profiler.return_value
        assert server.profiler_controller.save_file_prefix == "rollout_server_node_1"


def test_vllm_replica_build_server_env_vars():
    backend = pytest.importorskip("verl_omni.utils.profiling.vllm")
    replica = object.__new__(backend.ProfiledVLLMReplica)
    node_ids = ["first-node", "second-node"]
    with (
        patch.object(
            backend.vLLMReplica,
            "_get_server_env_vars",
            return_value={"EXTRA": "value", "VISIBLE_DEVICES": "parent-devices"},
        ) as build_env,
        patch.object(backend, "get_visible_devices_keyword", return_value="VISIBLE_DEVICES"),
    ):
        env_vars = replica._get_server_env_vars(node_ids, 1, "2,3")

    build_env.assert_called_once_with(node_ids, 1, "2,3")
    assert env_vars == {"EXTRA": "value", "VISIBLE_DEVICES": "2,3"}


@pytest.mark.parametrize(
    "options, expected_env",
    [({"o": "rendered_%p"}, {"nsight": {"o": "rendered_%p"}}), (None, {})],
    ids=["nsight", "no-nsight"],
)
def test_vllm_replica_get_server_extra_runtime_env(options, expected_env):
    backend = pytest.importorskip("verl_omni.utils.profiling.vllm")
    replica = object.__new__(backend.ProfiledVLLMReplica)
    replica.world_size = 4
    replica.replica_rank = 3
    replica.config = SimpleNamespace(profiler={})

    with patch.object(backend, "_build_rollout_ray_actor_nsight_launch_options", return_value=options) as build_options:
        assert replica._get_server_extra_runtime_env(["node-a", "node-b"], 1, "2,3") == expected_env

    build_options.assert_called_once_with(
        replica.config.profiler, replica_rank=3, replica_world_size=4, role="rollout_server_node_1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"o": "test_%p"}, None], ids=["nsight", "no-nsight"])
async def test_vllm_replica_sets_assigned_devices_before_server_creation(options):
    """The runtime must expose the assigned GPU before Nsight imports CUDA."""
    backend = pytest.importorskip("verl.workers.rollout.vllm_rollout.vllm_async_server")
    node_id = backend.ray.NodeID.from_random().hex()
    worker = Mock()
    worker.__ray_call__ = Mock(remote=AsyncMock(side_effect=lambda callback: callback(None)))
    context = Mock()
    context.get_node_id.return_value = node_id
    context.get_accelerator_ids.return_value = {backend.get_resource_name(): ["2"]}
    server = Mock()
    server.get_master_address.remote = AsyncMock(return_value=("127.0.0.1", 10000, 10001))
    server.launch_server.remote = AsyncMock()
    server.get_server_address.remote = AsyncMock(return_value=("127.0.0.1", 10002))
    actor_class = Mock()
    actor_class.options.return_value.remote.return_value = server
    from verl_omni.utils.profiling import vllm as profile_backend

    replica = object.__new__(profile_backend.ProfiledVLLMReplica)
    replica.__dict__.update(
        workers=[worker],
        world_size=1,
        nnodes=1,
        gpus_per_replica_node=1,
        replica_rank=2,
        config=OmegaConf.create({"profiler": {}, "ray_actor_max_concurrency": 1}),
        resource_pool=None,
        model_config=None,
        rollout_mode=None,
        is_reward_model=False,
        is_teacher_model=False,
        name_suffix="",
        servers=[],
        server_class=actor_class,
        _get_server_name_prefix=lambda: "test_",
    )
    with (
        patch.object(backend.ray, "get_runtime_context", return_value=context),
        patch.object(
            profile_backend.vLLMReplica,
            "_get_server_env_vars",
            return_value={"CUSTOM_TOPOLOGY": "replica-topology", "VISIBLE_DEVICES": "wrong"},
        ) as build_env,
        patch.object(profile_backend, "get_visible_devices_keyword", return_value="VISIBLE_DEVICES"),
        patch.object(profile_backend, "_build_rollout_ray_actor_nsight_launch_options", return_value=options),
    ):
        await replica.launch_servers()

    expected_env = {"env_vars": {"CUSTOM_TOPOLOGY": "replica-topology", "VISIBLE_DEVICES": "2"}}
    if options is not None:
        expected_env["nsight"] = options
    assert actor_class.options.call_args.kwargs["runtime_env"] == expected_env
    build_env.assert_called_once_with([node_id], 0, "2")


def test_standard_vllm_managers_select_profiled_replica(monkeypatch):
    from verl.experimental.reward_loop import reward_model
    from verl.workers.rollout import llm_server

    from verl_omni.utils.profiling.llm_server import ProfiledLLMServerManager, ProfiledRewardModelManager
    from verl_omni.utils.profiling.vllm import ProfiledVLLMReplica, vLLMReplica

    rollout = OmegaConf.create(
        {
            "_target_": "verl.workers.config.RolloutConfig",
            "name": "vllm",
            "nnodes": 1,
            "disaggregation": {"enabled": False},
        }
    )
    config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout, model=None))
    monkeypatch.setattr(llm_server, "get_rollout_replica_class", lambda *args, **kwargs: vLLMReplica)
    monkeypatch.setattr(reward_model, "get_rollout_replica_class", lambda *args, **kwargs: vLLMReplica)

    manager = ProfiledLLMServerManager(config)
    reward_manager = object.__new__(ProfiledRewardModelManager)

    assert manager.rollout_replica_class is ProfiledVLLMReplica
    assert reward_manager._get_rollout_replica_class(rollout) is ProfiledVLLMReplica


def test_profiled_replica_preserves_custom_implementations():
    from verl_omni.utils.profiling.llm_server import _profiled_replica_class

    custom_replica = type("CustomReplica", (), {})
    assert _profiled_replica_class(custom_replica, {"name": "vllm"}) is custom_replica


def test_profiled_vllm_replica_creates_profiled_servers(monkeypatch):
    from verl_omni.utils.profiling import vllm as backend

    actor_class = Mock()
    monkeypatch.setattr(backend.vLLMReplica, "__init__", lambda self: None)
    remote = Mock(return_value=actor_class)
    monkeypatch.setattr(backend.ray, "remote", remote)

    replica = backend.ProfiledVLLMReplica()

    remote.assert_called_once_with(backend.ProfiledVLLMHttpServer)
    assert replica.server_class is actor_class
