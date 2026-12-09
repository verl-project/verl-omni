# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

import copy
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf
from verl.utils.profiler.config import GlobalProfilerConfig, ProfilerConfig

from verl_omni.trainer.config import GlobalNsightToolConfig
from verl_omni.utils.profiling.nsight import (
    _build_gpu_metrics_nsight_launch_options,
    _build_ray_actor_nsight_launch_options,
    _build_rollout_ray_actor_nsight_launch_options,
    _is_gpu_metrics_profile_enabled,
    _ray_actor_profile_enabled,
    _render_ray_actor_nsight_options,
    _resolve_ray_actor_profiler_config,
)


@pytest.mark.parametrize(
    "profiler_config, expected_options",
    [
        (
            ProfilerConfig(tool="nsys", ray_actor_nsight_options={"o": "role", "trace": "cuda"}),
            {"o": "role", "trace": "cuda"},
        ),
        (
            OmegaConf.create(
                {
                    "_target_": "verl.utils.profiler.ProfilerConfig",
                    "tool": "nsys",
                    "ray_actor_nsight_options": {"o": "role", "trace": "cuda"},
                },
                flags={"struct": True},
            ),
            {"o": "role", "trace": "cuda"},
        ),
        (
            ProfilerConfig(tool="nsys"),
            {"o": "global"},
        ),
        (
            OmegaConf.create(
                {"_target_": "verl.utils.profiler.ProfilerConfig", "tool": "nsys"}, flags={"struct": True}
            ),
            {"o": "global"},
        ),
        (ProfilerConfig(tool="nsys", ray_actor_nsight_options={}), {}),
    ],
    ids=[
        "role-options-dataclass",
        "role-options-omegaconf",
        "global-fallback",
        "structured-global-fallback",
        "empty-role-options",
    ],
)
def test_resolve_ray_actor_profiler_config(profiler_config, expected_options):
    config = OmegaConf.create(
        {
            "global_profiler": {
                "_target_": "verl.utils.profiler.config.GlobalProfilerConfig",
                "steps": [1],
                "profile_continuous_steps": False,
                "save_path": "global",
                "global_tool_config": {
                    "nsys": {
                        "_target_": "verl_omni.trainer.config.GlobalNsightToolConfig",
                        "worker_nsight_options": {"o": "${global_profiler.save_path}"},
                    }
                },
            }
        }
    )
    original_role = copy.deepcopy(profiler_config)
    original_global = copy.deepcopy(config)
    with patch(
        "verl_omni.utils.profiling.nsight.resolve_nsight_capture_options", return_value={"o": "resolved"}
    ) as resolve_options:
        result = _resolve_ray_actor_profiler_config(profiler_config, config)
    resolve_options.assert_called_once_with(expected_options, [1], False)
    assert isinstance(result, ProfilerConfig)
    assert result is not profiler_config
    # The resolver result replaces the full option mapping, including removed fields.
    assert result.ray_actor_nsight_options == {"o": "resolved"}
    result.ray_actor_nsight_options["o"] = "changed"
    assert profiler_config == original_role
    assert config == original_global


@pytest.mark.parametrize("profiler_config", [None, ProfilerConfig(tool="torch"), ProfilerConfig(tool="nsys")])
def test_resolve_ray_actor_profiler_config_without_nsight_options_is_unchanged(profiler_config):
    assert _resolve_ray_actor_profiler_config(profiler_config, OmegaConf.create({})) == profiler_config


@pytest.mark.parametrize(
    "tool, steps, options, expected",
    [
        ("nsys", [1], {"capture-range": "cudaProfilerApi"}, True),
        ("torch", [1], {"capture-range": "cudaProfilerApi"}, False),
        ("nsys", [], {"capture-range": "cudaProfilerApi"}, False),
        ("nsys", None, {"capture-range": "cudaProfilerApi"}, False),
        ("nsys", [1], {}, False),
        ("nsys", [1], None, False),
    ],
)
def test_gpu_metrics_launch_selection(tool, steps, options, expected):
    nsight = GlobalNsightToolConfig(worker_nsight_options={}, gpu_metrics_nsight_options=options)
    profiler = GlobalProfilerConfig(tool=tool, steps=steps, global_tool_config={"nsys": nsight})
    assert _is_gpu_metrics_profile_enabled(profiler) is expected


def test_gpu_metrics_profiling_defaults_to_disabled():
    assert not _is_gpu_metrics_profile_enabled(GlobalProfilerConfig())


@pytest.mark.parametrize("options", [{}, None])
def test_build_gpu_metrics_nsight_launch_options_requires_enabled_session(options):
    nsight = GlobalNsightToolConfig(gpu_metrics_nsight_options=options)
    with pytest.raises(ValueError, match="must not be empty"):
        _build_gpu_metrics_nsight_launch_options(GlobalProfilerConfig(global_tool_config={"nsys": nsight}))


@pytest.mark.parametrize("options", [{"gpu-metrics-devices": "all"}, {"capture-range": "nvtx"}])
def test_global_nsight_config_rejects_invalid_capture_range(options):
    with pytest.raises(ValueError, match="cudaProfilerApi"):
        GlobalNsightToolConfig(gpu_metrics_nsight_options=options)


def test_controller_setup_validates_configured_gpu_metrics_for_other_tools():
    from hydra.errors import InstantiationException

    from verl_omni.utils.profiler import _build_controller_runner_options

    config = OmegaConf.create(
        {
            "global_profiler": {
                "_target_": "verl.utils.profiler.config.GlobalProfilerConfig",
                "tool": "torch",
                "global_tool_config": {
                    "nsys": {
                        "_target_": "verl_omni.trainer.config.GlobalNsightToolConfig",
                        "gpu_metrics_nsight_options": {"capture-range": "nvtx"},
                    }
                },
            }
        }
    )
    with pytest.raises(InstantiationException, match="cudaProfilerApi"):
        _build_controller_runner_options(config)


def test_build_gpu_metrics_nsight_launch_options():
    options = {"capture-range": "cudaProfilerApi", "gpu-metrics-devices": "all"}
    profiler = GlobalProfilerConfig(
        steps=[1], global_tool_config={"nsys": GlobalNsightToolConfig(gpu_metrics_nsight_options=options)}
    )
    with patch(
        "verl_omni.utils.profiling.nsight.resolve_nsight_capture_options", return_value={"o": "resolved"}
    ) as resolve_options:
        result = _build_gpu_metrics_nsight_launch_options(profiler)
    resolve_options.assert_called_once_with(options, [1], False)
    assert result == {"o": "resolved"}


@pytest.mark.parametrize(
    "config, expected",
    [
        (None, False),
        (ProfilerConfig(tool="torch", enable=True), False),
        (ProfilerConfig(tool="nsys", enable=False), False),
        (ProfilerConfig(tool="nsys", enable=True), True),
    ],
)
def test_ray_actor_profile_enabled(config, expected):
    assert _ray_actor_profile_enabled(config) is expected


@pytest.mark.parametrize(
    "config, output, expected",
    [
        (
            ProfilerConfig(ray_actor_nsight_options={"o": "template", "trace": "cuda"}),
            "template",
            {"o": "rendered", "trace": "cuda"},
        ),
        (ProfilerConfig(ray_actor_nsight_options={}), None, {"o": "rendered"}),
    ],
    ids=["configured-output", "default-output"],
)
def test_render_ray_actor_nsight_options(config, output, expected):
    original_config = copy.deepcopy(config)
    with patch("verl_omni.utils.profiling.nsight.render_nsight_output_name", return_value="rendered") as render_output:
        result = _render_ray_actor_nsight_options(config, rank=1, role="reward_loop")
    render_output.assert_called_once_with(output, rank=1, role="reward_loop")
    assert type(result) is dict
    assert result == expected
    result["o"] = "changed"
    assert config == original_config


def test_render_ray_actor_nsight_options_requires_options():
    with pytest.raises(ValueError, match="options"):
        _render_ray_actor_nsight_options(ProfilerConfig(), rank=0, role="reward_loop")


@pytest.mark.parametrize(
    "enabled, selected, expected",
    [(False, True, None), (True, False, None), (True, True, {"o": "rendered"})],
    ids=["disabled", "unselected-rank", "selected-rank"],
)
def test_build_ray_actor_nsight_launch_options(enabled, selected, expected):
    config = ProfilerConfig(tool_config={})
    with (
        patch("verl_omni.utils.profiling.nsight._ray_actor_profile_enabled", return_value=enabled) as profile_enabled,
        patch("verl_omni.utils.profiling.nsight.profile_rank_selected", return_value=selected) as select_rank,
        patch(
            "verl_omni.utils.profiling.nsight._render_ray_actor_nsight_options", return_value={"o": "rendered"}
        ) as render,
    ):
        result = _build_ray_actor_nsight_launch_options(config, rank=1, role="reward_loop")
    assert result == expected
    if expected is not None:
        profile_enabled.assert_any_call(config)
        select_rank.assert_any_call(config, 1)
        render.assert_called_once_with(config, rank=1, role="reward_loop")


@pytest.mark.parametrize(
    "enabled, selected, expected",
    [(False, True, None), (True, False, None), (True, True, {"o": "rendered"})],
    ids=["disabled", "unselected-replica", "selected-replica"],
)
def test_build_rollout_ray_actor_nsight_launch_options(enabled, selected, expected):
    config = ProfilerConfig(ranks=[0], tool_config={})
    with (
        patch("verl_omni.utils.profiling.nsight._ray_actor_profile_enabled", return_value=enabled) as profile_enabled,
        patch("verl_omni.utils.profiling.nsight.rollout_replica_ranks", return_value=[7]) as map_ranks,
        patch("verl_omni.utils.profiling.nsight.profile_rank_selected", return_value=selected) as select_rank,
        patch(
            "verl_omni.utils.profiling.nsight._render_ray_actor_nsight_options", return_value={"o": "rendered"}
        ) as render,
    ):
        result = _build_rollout_ray_actor_nsight_launch_options(
            config, replica_rank=1, replica_world_size=2, role="rollout"
        )
    assert result == expected
    if expected is not None:
        profile_enabled.assert_any_call(config)
        map_ranks.assert_any_call([0], 2)
        select_rank.assert_any_call(config, 1, ranks=[7])
        render.assert_called_once_with(config, rank=1, role="rollout")


@pytest.mark.parametrize(
    "build_options, rank_kwargs",
    [
        (_build_ray_actor_nsight_launch_options, {"rank": 0}),
        (_build_rollout_ray_actor_nsight_launch_options, {"replica_rank": 0, "replica_world_size": 1}),
    ],
    ids=["actor", "rollout"],
)
def test_ray_actor_launch_options_reject_discrete_mode(build_options, rank_kwargs):
    config = ProfilerConfig(tool_config={"nsys": {"discrete": True}})
    with (
        patch("verl_omni.utils.profiling.nsight._ray_actor_profile_enabled", return_value=True),
        patch("verl_omni.utils.profiling.nsight.profile_rank_selected", return_value=True),
        pytest.raises(ValueError, match="discrete"),
    ):
        build_options(config, role="rollout", **rank_kwargs)


def test_rollout_nsys_defaults_initialize_profiler():
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass
    from verl.utils.profiler import build_rollout_dist_profiler
    from verl.utils.profiler.config import NsightToolConfig

    config_dir = str(Path(__file__).resolve().parents[2] / "verl_omni/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(
            config_name="diffusion_trainer",
            overrides=[
                "global_profiler.tool=nsys",
                "actor_rollout_ref.rollout.profiler.tool=nsys",
                "actor_rollout_ref.rollout.profiler.enable=True",
                "actor_rollout_ref.rollout.profiler.ranks=[0]",
            ],
        )

    global_nsight = omega_conf_to_dataclass(cfg.global_profiler).global_tool_config["nsys"]
    assert isinstance(global_nsight, GlobalNsightToolConfig)
    assert global_nsight.gpu_metrics_nsight_options == {}
    assert global_nsight.worker_nsight_options["capture-range"] == "cudaProfilerApi"

    profiler_config = omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout.profiler)
    tool_config = omega_conf_to_dataclass(profiler_config.tool_config.get(profiler_config.tool))
    profiler = build_rollout_dist_profiler(0, 1, config=profiler_config, tool_config=tool_config)

    assert isinstance(profiler.tool_config, NsightToolConfig)
    assert profiler.check_enable()
    assert profiler.check_this_rank()
    assert not profiler.is_discrete_mode()
