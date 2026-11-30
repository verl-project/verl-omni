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
"""CPU tests for pre-ray.init() determinism env propagation in V0 and V1 diffusion entrypoints."""

import os
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from verl_omni.reward_loop.reward_model import _prepare_engine_config
from verl_omni.trainer import main_diffusion, main_diffusion_v1, main_omni

_DETERMINISM_ENV_KEYS = (
    "VERL_FULL_DETERMINISM",
    "VERL_SEED",
    "VLLM_BATCH_INVARIANT",
    "VLLM_ALLREDUCE_USE_SYMM_MEM",
    "VLLM_USE_AOT_COMPILE",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUBLASLT_WORKSPACE_SIZE",
    "PYTHONHASHSEED",
    "VERL_RL_INSIGHT_ENABLE",
)


def _clear_determinism_env(monkeypatch) -> None:
    # Register each key before deleting so monkeypatch restores keys that were
    # initially absent even after the exporter writes directly to os.environ.
    for key in _DETERMINISM_ENV_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


def _make_diffusion_config(
    *,
    actor_det: bool = False,
    actor_seed: int | None = 42,
    actor_batch_invariant: bool = False,
    rm_enable: bool = False,
    rm_det: bool = False,
    rm_seed: int | None = 42,
    named_models: dict | None = None,
    transfer_queue_enable: bool = False,
):
    return OmegaConf.create(
        {
            "trainer": {"use_v1": False, "logger": []},
            "algorithm": {"sample_source": "online", "trainer_type": "policy_gradient"},
            "actor_rollout_ref": {
                "actor": {"strategy": "fsdp2", "fsdp_config": {"batch_invariant": actor_batch_invariant}},
                "ref": {"fsdp_config": {"batch_invariant": False}},
                "rollout": {
                    "full_determinism": actor_det,
                    "seed": actor_seed,
                },
            },
            "critic": {"strategy": "fsdp2", "fsdp": {"batch_invariant": False}},
            "reward": {
                "reward_model": {
                    "enable": rm_enable,
                    "model_path": "/models/rm",
                    "rollout": {
                        "name": "???",
                        "full_determinism": rm_det,
                        "seed": rm_seed,
                    },
                },
                "models": named_models or {},
            },
            "transfer_queue": {"enable": transfer_queue_enable},
            "global_profiler": {"steps": None, "tool": None},
            "ray_kwargs": {"ray_init": {}, "timeline_json_file": None},
        }
    )


@pytest.mark.parametrize(
    ("kwargs", "expected_requested", "expected_seed"),
    [
        ({}, False, None),
        ({"rm_enable": False, "rm_det": True}, False, None),
        ({"actor_det": True, "actor_seed": 123}, True, "123"),
        ({"actor_det": True, "actor_seed": 0}, True, "0"),
        ({"actor_det": True, "actor_seed": None}, True, "42"),
        ({"rm_enable": True, "rm_det": True, "rm_seed": 77}, True, "77"),
        (
            {"named_models": {"ocr": {"backend": "engine", "rollout": {"full_determinism": True, "seed": 99}}}},
            True,
            "99",
        ),
        (
            {"rm_enable": False, "rm_det": True, "rm_seed": 77, "named_models": {"ocr": {"backend": "engine"}}},
            True,
            "77",
        ),
        (
            {
                "rm_enable": False,
                "rm_det": True,
                "rm_seed": 77,
                "named_models": {"ocr": {"backend": "engine", "rollout": {"seed": 99}}},
            },
            True,
            "99",
        ),
        (
            {
                "rm_enable": False,
                "rm_det": False,
                "rm_seed": 77,
                "named_models": {"ocr": {"backend": "engine", "rollout": {"full_determinism": True}}},
            },
            True,
            "77",
        ),
        (
            {
                "rm_enable": False,
                "rm_det": True,
                "rm_seed": 77,
                "named_models": {"ocr": {"backend": "engine", "rollout": {"full_determinism": False}}},
            },
            False,
            None,
        ),
        (
            {
                "rm_enable": False,
                "rm_det": True,
                "rm_seed": 77,
                "named_models": {"pickscore": {"backend": "native"}},
            },
            False,
            None,
        ),
        (
            {
                "rm_enable": False,
                "rm_det": True,
                "rm_seed": 77,
                "named_models": {
                    "opt_out": {"backend": "engine", "rollout": {"full_determinism": False}},
                    "inherit": {"backend": "engine"},
                },
            },
            True,
            "77",
        ),
        ({"actor_det": True, "actor_seed": 11, "rm_enable": True, "rm_det": True, "rm_seed": 22}, True, "11"),
    ],
)
def test_determinism_env_selection(monkeypatch, kwargs, expected_requested, expected_seed):
    _clear_determinism_env(monkeypatch)
    config = _make_diffusion_config(**kwargs)

    assert main_diffusion._determinism_requested(config) is expected_requested
    if expected_requested:
        main_diffusion._export_full_determinism_env(config)
        assert os.environ["VERL_FULL_DETERMINISM"] == "1"
        assert "VLLM_BATCH_INVARIANT" not in os.environ
        assert os.environ["PYTHONHASHSEED"] == expected_seed


@pytest.mark.parametrize(
    ("base_det", "base_seed", "model_rollout", "expected_det", "expected_engine_seed", "expected_env_seed"),
    [
        (True, 77, None, True, 77, "77"),
        (True, 77, {}, True, 77, "77"),
        (True, 77, {"seed": 99}, True, 99, "99"),
        (True, 77, {"seed": 0}, True, 0, "0"),
        (True, 77, {"seed": None}, True, None, "42"),
        (True, 77, {"full_determinism": False}, False, 77, None),
        (False, 77, {"full_determinism": True}, True, 77, "77"),
    ],
)
def test_named_engine_determinism_matches_prepare_engine_config(
    monkeypatch,
    base_det,
    base_seed,
    model_rollout,
    expected_det,
    expected_engine_seed,
    expected_env_seed,
):
    _clear_determinism_env(monkeypatch)
    model_entry: dict[str, object] = {"backend": "engine", "model_path": "/models/ocr"}
    if model_rollout is not None:
        model_entry["rollout"] = model_rollout
    config = _make_diffusion_config(
        rm_enable=False,
        rm_det=base_det,
        rm_seed=base_seed,
        named_models={"ocr": model_entry},
    )

    effective_engine = _prepare_engine_config(config.reward.models.ocr, config.reward.reward_model)
    assert bool(effective_engine.rollout.full_determinism) is expected_det
    assert effective_engine.rollout.seed == expected_engine_seed

    assert main_diffusion._determinism_requested(config) is expected_det
    main_diffusion._export_full_determinism_env(config)
    if expected_det:
        assert os.environ["VERL_FULL_DETERMINISM"] == "1"
        assert os.environ["PYTHONHASHSEED"] == expected_env_seed
        assert "VLLM_BATCH_INVARIANT" not in os.environ
    else:
        assert "VERL_FULL_DETERMINISM" not in os.environ
        assert "PYTHONHASHSEED" not in os.environ
        assert "VLLM_BATCH_INVARIANT" not in os.environ


def test_run_diffusion_v1_exports_determinism_env_before_ray_init(monkeypatch):
    _clear_determinism_env(monkeypatch)

    ray_init_env: dict[str, str] = {}

    class _FakeRunner:
        @staticmethod
        def remote():
            return SimpleNamespace(run=SimpleNamespace(remote=lambda _cfg: "done"))

    def fake_ray_init(**kwargs):
        ray_init_env.update(kwargs["runtime_env"]["env_vars"])

    monkeypatch.setattr(main_diffusion_v1, "normalize_reward_config", lambda cfg: cfg)
    monkeypatch.setattr(main_diffusion_v1, "warn_deprecated_reward_config", lambda _cfg: None)
    monkeypatch.setattr(main_diffusion_v1, "enable_rl_insight", lambda _cfg: None)
    monkeypatch.setattr(main_diffusion_v1.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(main_diffusion_v1.ray, "init", fake_ray_init)
    monkeypatch.setattr(main_diffusion_v1.ray, "get", lambda _ref: None)

    config = _make_diffusion_config(
        actor_det=True,
        actor_seed=314,
        named_models={"ocr": {"backend": "engine", "rollout": {"full_determinism": False, "seed": 42}}},
    )
    main_diffusion_v1.run_diffusion_v1(config, task_runner_class=_FakeRunner)

    assert ray_init_env["VERL_FULL_DETERMINISM"] == "1"
    assert ray_init_env["PYTHONHASHSEED"] == "314"
    assert ray_init_env["VLLM_BATCH_INVARIANT"] == "0"
    assert "VERL_SEED" not in ray_init_env


@pytest.mark.parametrize(
    ("kwargs", "expected_seed"),
    [
        ({}, None),
        ({"actor_det": True, "actor_seed": None}, "42"),
        ({"actor_det": True, "actor_seed": 0}, "0"),
        ({"rm_enable": True, "rm_det": True, "rm_seed": 77}, "77"),
        (
            {"named_models": {"ocr": {"backend": "engine", "rollout": {"full_determinism": True, "seed": 88}}}},
            "88",
        ),
    ],
)
def test_main_omni_maybe_set_determinism_env(monkeypatch, kwargs, expected_seed):
    _clear_determinism_env(monkeypatch)
    config = _make_diffusion_config(**kwargs)

    main_omni.maybe_set_determinism_env(config)

    if expected_seed is None:
        assert "VERL_FULL_DETERMINISM" not in os.environ
        assert "VLLM_BATCH_INVARIANT" not in os.environ
        assert "PYTHONHASHSEED" not in os.environ
    else:
        assert os.environ["VERL_FULL_DETERMINISM"] == "1"
        assert "VLLM_BATCH_INVARIANT" not in os.environ
        assert os.environ["PYTHONHASHSEED"] == expected_seed


@pytest.mark.parametrize(
    ("kwargs", "expected_det_flag", "expected_bi_flag", "expected_hash_seed"),
    [
        ({"actor_seed": None}, "0", "0", None),
        ({"actor_det": True, "actor_seed": None, "rm_enable": True, "rm_det": False}, "1", "0", "42"),
        ({"actor_det": True, "actor_seed": 0, "rm_enable": True, "rm_det": False}, "1", "0", "0"),
        ({"actor_det": False, "actor_seed": None, "rm_enable": True, "rm_det": True, "rm_seed": 77}, "1", "0", "77"),
        (
            {
                "actor_seed": None,
                "rm_enable": False,
                "rm_det": True,
                "rm_seed": 99,
                "named_models": {"ocr": {"backend": "engine"}},
            },
            "1",
            "0",
            "99",
        ),
        ({"actor_batch_invariant": True}, "0", "1", None),
    ],
)
def test_run_omni_v1_launches_with_server_local_batch_invariant(
    monkeypatch,
    kwargs,
    expected_det_flag,
    expected_bi_flag,
    expected_hash_seed,
):
    _clear_determinism_env(monkeypatch)
    ray_init_env: dict[str, str] = {}
    runner_configs: list[object] = []

    class _FakeRunner:
        @staticmethod
        def remote():
            return SimpleNamespace(run=SimpleNamespace(remote=lambda cfg: runner_configs.append(cfg)))

    def fake_ray_init(**init_kwargs):
        ray_init_env.update(init_kwargs["runtime_env"]["env_vars"])

    monkeypatch.setattr(main_omni, "normalize_reward_config", lambda cfg: cfg)
    monkeypatch.setattr(main_omni, "warn_deprecated_reward_config", lambda _cfg: None)
    monkeypatch.setattr(main_omni.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(main_omni.ray, "init", fake_ray_init)
    monkeypatch.setattr(main_omni.ray, "get", lambda _ref: None)

    config = _make_diffusion_config(transfer_queue_enable=True, **kwargs)
    OmegaConf.set_struct(config, True)
    main_omni.run_omni(config, task_runner_class=_FakeRunner)

    assert len(runner_configs) == 1
    assert runner_configs[0].trainer.use_v1 is True
    assert ray_init_env["TRANSFER_QUEUE_ENABLE"] == "1"
    assert ray_init_env["VERL_FULL_DETERMINISM"] == expected_det_flag
    assert ray_init_env["VLLM_BATCH_INVARIANT"] == expected_bi_flag
    assert ray_init_env.get("PYTHONHASHSEED") == expected_hash_seed
    assert "VERL_SEED" not in ray_init_env


def test_run_omni_offline_forwards_propagate_determinism(monkeypatch):
    captured: dict[str, object] = {}

    monkeypatch.setattr(main_omni, "normalize_reward_config", lambda cfg: cfg)
    monkeypatch.setattr(main_omni, "warn_deprecated_reward_config", lambda _cfg: None)
    monkeypatch.setattr(main_omni, "enable_rl_insight", lambda _cfg: None)
    monkeypatch.setattr(main_omni, "uses_v1_trainer", lambda _cfg: False)
    monkeypatch.setattr(
        main_omni,
        "launch_ray_task_runner",
        lambda config, task_runner_class, **kwargs: captured.update(
            {"config": config, "runner": task_runner_class, **kwargs}
        ),
    )

    config = _make_diffusion_config(actor_det=True, actor_seed=55)
    main_omni.run_omni(config, task_runner_class="fake-runner")

    assert captured["runner"] == "fake-runner"
    assert captured["propagate_determinism"] is True
