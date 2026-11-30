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
from verl.utils.profiler.config import ProfilerConfig

from verl_omni.utils.profiling.nsight import (
    _build_gpu_metrics_nsight_launch_options,
    _build_rollout_ray_actor_nsight_launch_options,
    _is_gpu_metrics_profile_enabled,
    _ray_actor_profile_enabled,
    _render_ray_actor_nsight_options,
    build_ray_actor_nsight_launch_options,
    resolve_ray_actor_profiler_config,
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
                {"tool": "nsys", "ray_actor_nsight_options": {"o": "role", "trace": "cuda"}}, flags={"struct": True}
            ),
            {"o": "role", "trace": "cuda"},
        ),
        (
            ProfilerConfig(tool="nsys"),
            {"o": "global"},
        ),
        (
            OmegaConf.create({"tool": "nsys"}, flags={"struct": True}),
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
                "steps": [1],
                "profile_continuous_steps": False,
                "global_tool_config": {"nsys": {"worker_nsight_options": {"o": "global"}}},
            }
        }
    )
    original_role = copy.deepcopy(profiler_config)
    original_global = copy.deepcopy(config)
    with patch(
        "verl_omni.utils.profiling.nsight._resolve_nsight_capture_options", return_value={"o": "resolved"}
    ) as resolve_options:
        result = resolve_ray_actor_profiler_config(profiler_config, config)
    resolve_options.assert_called_once_with(expected_options, [1], False)
    assert type(result) is type(profiler_config)
    assert result is not profiler_config
    # The resolver result replaces the full option mapping, including removed fields.
    assert result.ray_actor_nsight_options == {"o": "resolved"}
    if OmegaConf.is_config(result):
        assert OmegaConf.is_struct(result) == OmegaConf.is_struct(profiler_config)
    result.ray_actor_nsight_options["o"] = "changed"
    assert profiler_config == original_role
    assert config == original_global


@pytest.mark.parametrize("profiler_config", [None, ProfilerConfig(tool="torch"), ProfilerConfig(tool="nsys")])
def test_resolve_ray_actor_profiler_config_without_nsight_options_is_unchanged(profiler_config):
    assert resolve_ray_actor_profiler_config(profiler_config, {}) == profiler_config


@pytest.mark.parametrize(
    "tool, steps, options, expected",
    [
        ("nsys", [1], {"gpu-metrics-devices": "all"}, True),
        ("torch", [1], {"gpu-metrics-devices": "all"}, False),
        ("nsys", [], {"gpu-metrics-devices": "all"}, False),
        ("nsys", None, {"gpu-metrics-devices": "all"}, False),
        ("nsys", [1], {}, False),
        ("nsys", [1], None, False),
    ],
    ids=["enabled", "other-tool", "empty-steps", "null-steps", "empty-options", "null-options"],
)
def test_is_gpu_metrics_profile_enabled(tool, steps, options, expected):
    config = OmegaConf.create(
        {
            "global_profiler": {
                "tool": tool,
                "steps": steps,
                "global_tool_config": {"nsys": {"gpu_metrics_nsight_options": options}},
            }
        }
    )
    assert _is_gpu_metrics_profile_enabled(config) is expected


def test_gpu_metrics_profiling_defaults_to_disabled():
    assert _is_gpu_metrics_profile_enabled(OmegaConf.create({})) is False


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "must not be empty"),
        (None, "must not be empty"),
        ({"gpu-metrics-devices": "all"}, "cudaProfilerApi"),
        ({"capture-range": "nvtx"}, "cudaProfilerApi"),
    ],
    ids=["empty-options", "null-options", "missing-capture-range", "other-capture-range"],
)
def test_build_gpu_metrics_nsight_launch_options_rejects_invalid_options(options, message):
    config = OmegaConf.create(
        {"global_profiler": {"global_tool_config": {"nsys": {"gpu_metrics_nsight_options": options}}}}
    )
    with pytest.raises(ValueError, match=message):
        _build_gpu_metrics_nsight_launch_options(config)


def test_build_gpu_metrics_nsight_launch_options():
    options = {"capture-range": "cudaProfilerApi", "gpu-metrics-devices": "all"}
    config = OmegaConf.create(
        {
            "global_profiler": {
                "steps": [1],
                "profile_continuous_steps": False,
                "global_tool_config": {"nsys": {"gpu_metrics_nsight_options": options}},
            }
        }
    )
    with patch(
        "verl_omni.utils.profiling.nsight._resolve_nsight_capture_options", return_value={"o": "resolved"}
    ) as resolve_options:
        result = _build_gpu_metrics_nsight_launch_options(config)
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
        (
            OmegaConf.create({"ray_actor_nsight_options": {"o": "template", "trace": "cuda"}}),
            "template",
            {"o": "rendered", "trace": "cuda"},
        ),
        (ProfilerConfig(ray_actor_nsight_options={}), None, {"o": "rendered"}),
    ],
    ids=["dataclass", "omegaconf", "default-output"],
)
def test_render_ray_actor_nsight_options(config, output, expected):
    original_config = copy.deepcopy(config)
    with patch("verl_omni.utils.profiling.nsight._render_nsight_output_name", return_value="rendered") as render_output:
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
        patch("verl_omni.utils.profiling.nsight._profile_rank_selected", return_value=selected) as select_rank,
        patch(
            "verl_omni.utils.profiling.nsight._render_ray_actor_nsight_options", return_value={"o": "rendered"}
        ) as render,
    ):
        result = build_ray_actor_nsight_launch_options(config, rank=1, role="reward_loop")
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
        patch("verl_omni.utils.profiling.nsight._rollout_replica_ranks", return_value=[7]) as map_ranks,
        patch("verl_omni.utils.profiling.nsight._profile_rank_selected", return_value=selected) as select_rank,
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
        (build_ray_actor_nsight_launch_options, {"rank": 0}),
        (_build_rollout_ray_actor_nsight_launch_options, {"replica_rank": 0, "replica_world_size": 1}),
    ],
    ids=["actor", "rollout"],
)
def test_ray_actor_launch_options_reject_discrete_mode(build_options, rank_kwargs):
    config = ProfilerConfig(tool_config={"nsys": {"discrete": True}})
    with (
        patch("verl_omni.utils.profiling.nsight._ray_actor_profile_enabled", return_value=True),
        patch("verl_omni.utils.profiling.nsight._profile_rank_selected", return_value=True),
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
    profiler_config = omega_conf_to_dataclass(cfg.actor_rollout_ref.rollout.profiler)
    tool_config = omega_conf_to_dataclass(profiler_config.tool_config.get(profiler_config.tool))
    profiler = build_rollout_dist_profiler(0, 1, config=profiler_config, tool_config=tool_config)

    assert isinstance(profiler.tool_config, NsightToolConfig)
    assert profiler.check_enable()
    assert profiler.check_this_rank()
    assert not profiler.is_discrete_mode()
