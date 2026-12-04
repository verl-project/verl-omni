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
"""CPU tests for vLLM-Omni rollout determinism propagation."""

import os
from types import SimpleNamespace

import pytest
import vllm.envs as vllm_envs
from omegaconf import OmegaConf
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.workers.rollout.vllm_rollout import vllm_async_server
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

from verl_omni.trainer import main_omni
from verl_omni.utils.config import export_full_determinism_env
from verl_omni.workers.rollout.vllm_rollout import utils as worker_utils
from verl_omni.workers.rollout.vllm_rollout.npu_utils import vLLMOmniNPUColocateWorkerExtension
from verl_omni.workers.rollout.vllm_rollout.utils import vLLMOmniColocateWorkerExtension
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_ar_strategy import ARStrategy
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniHttpServer
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy

_SERVER_ENV_KEYS = (
    "VERL_FULL_DETERMINISM",
    "VERL_SEED",
    "VLLM_BATCH_INVARIANT",
    "PYTHONHASHSEED",
    "CUDA_VISIBLE_DEVICES",
    "VERL_REPLICA_RANK",
    "VERL_RAY_JOB_ID",
    "VERL_ZMQ_BASE_VISIBLE_DEVICES",
)


def _clear_server_env(monkeypatch) -> None:
    # Register every key with monkeypatch before deleting so teardown restores
    # variables that were initially absent even after direct os.environ writes.
    for key in _SERVER_ENV_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key, raising=False)


def _stub_worker_extension_hooks(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(worker_utils, "set_death_signal", lambda: None)
    monkeypatch.setattr(worker_utils.VLLMOmniHijack, "hijack", lambda: None)
    monkeypatch.setattr(
        "verl_omni.workers.rollout.vllm_rollout.process_hidden_states.apply_hidden_states_patches",
        lambda: None,
    )
    monkeypatch.setattr(
        "verl.workers.engine.utils.enable_full_determinism",
        lambda *, seed: calls.append(seed),
    )
    return calls


@pytest.mark.parametrize(
    "extension_cls",
    [vLLMOmniColocateWorkerExtension, vLLMOmniNPUColocateWorkerExtension],
)
def test_worker_extension_enables_full_determinism_from_verl_seed(monkeypatch, extension_cls):
    calls = _stub_worker_extension_hooks(monkeypatch)
    monkeypatch.setenv("VERL_FULL_DETERMINISM", "1")
    monkeypatch.setenv("VERL_SEED", "123")

    instance = extension_cls.__new__(extension_cls)

    assert isinstance(instance, extension_cls)
    assert calls == [123]


@pytest.mark.parametrize(
    ("full_det", "verl_seed"),
    [
        (None, None),
        ("0", "42"),
        ("1", None),
    ],
)
def test_worker_extension_skips_determinism_without_flag_and_seed(monkeypatch, full_det, verl_seed):
    calls = _stub_worker_extension_hooks(monkeypatch)
    monkeypatch.delenv("VERL_FULL_DETERMINISM", raising=False)
    monkeypatch.delenv("VERL_SEED", raising=False)
    if full_det is not None:
        monkeypatch.setenv("VERL_FULL_DETERMINISM", full_det)
    if verl_seed is not None:
        monkeypatch.setenv("VERL_SEED", verl_seed)

    vLLMOmniColocateWorkerExtension.__new__(vLLMOmniColocateWorkerExtension)

    assert calls == []


@pytest.mark.parametrize(
    ("configured_seed", "expected_seed"),
    [
        (123, 123),
        (0, 0),
        (None, 42),
    ],
)
def test_server_post_init_exports_determinism_env_for_workers(monkeypatch, configured_seed, expected_seed):
    calls: list[int] = []
    _clear_server_env(monkeypatch)
    monkeypatch.setattr(
        "verl.workers.engine.utils.enable_full_determinism",
        lambda *, seed: calls.append(seed),
    )
    monkeypatch.setattr(vLLMHttpServer, "_post_init", lambda self, _devices: None)

    server = object.__new__(vLLMOmniHttpServer)
    server.config = SimpleNamespace(
        full_determinism=True,
        seed=configured_seed,
        ulysses_degree=1,
        ring_degree=1,
    )
    server._generate_strategy = SimpleNamespace(post_init=lambda _devices: None)

    server._post_init("0,1")

    assert calls == [expected_seed]
    assert os.environ["VERL_FULL_DETERMINISM"] == "1"
    assert os.environ["VERL_SEED"] == str(expected_seed)
    assert os.environ["VLLM_BATCH_INVARIANT"] == "1"


def test_server_post_init_leaves_determinism_env_untouched_when_disabled(monkeypatch):
    calls: list[int] = []
    _clear_server_env(monkeypatch)
    monkeypatch.setattr(
        "verl.workers.engine.utils.enable_full_determinism",
        lambda *, seed: calls.append(seed),
    )
    monkeypatch.setattr(vLLMHttpServer, "_post_init", lambda self, _devices: None)

    server = object.__new__(vLLMOmniHttpServer)
    server.config = SimpleNamespace(
        full_determinism=False,
        seed=7,
        ulysses_degree=1,
        ring_degree=1,
    )
    server._generate_strategy = SimpleNamespace(post_init=lambda _devices: None)

    server._post_init("0")

    assert calls == []
    assert "VERL_FULL_DETERMINISM" not in os.environ
    assert "VERL_SEED" not in os.environ
    assert "VLLM_BATCH_INVARIANT" not in os.environ


@pytest.mark.parametrize(
    ("actor_det", "actor_seed", "rm_det", "rm_seed", "expected_job_seed"),
    [
        (True, 42, False, 42, "42"),
        (False, 42, True, 77, "77"),
    ],
)
def test_mixed_actor_and_vllm_reward_server_isolates_batch_invariant(
    monkeypatch,
    actor_det,
    actor_seed,
    rm_det,
    rm_seed,
    expected_job_seed,
):
    """Job-wide VERL_FULL_DETERMINISM routing stays separate from per-server VLLM_BATCH_INVARIANT."""
    _clear_server_env(monkeypatch)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm_omni",
                    "full_determinism": actor_det,
                    "seed": actor_seed,
                }
            },
            "reward": {
                "reward_model": {"enable": False},
                "models": {
                    "ocr": {
                        "backend": "engine",
                        "rollout": {
                            "name": "vllm",
                            "full_determinism": rm_det,
                            "seed": rm_seed,
                        },
                    }
                },
            },
        }
    )

    assert export_full_determinism_env(config) is True
    job_env = get_ppo_ray_runtime_env()["env_vars"]
    assert job_env["VERL_FULL_DETERMINISM"] == "1"
    assert job_env["PYTHONHASHSEED"] == expected_job_seed
    assert job_env["VLLM_BATCH_INVARIANT"] == "0"
    assert "VERL_SEED" not in job_env

    def _reset_to_job_env():
        for key in ("VERL_FULL_DETERMINISM", "VLLM_BATCH_INVARIANT", "PYTHONHASHSEED"):
            os.environ[key] = job_env[key]
        os.environ.pop("VERL_SEED", None)

    calls = _stub_worker_extension_hooks(monkeypatch)
    monkeypatch.setattr(vllm_async_server, "get_visible_devices_keyword", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(
        vllm_async_server.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_job_id=lambda: "test-job"),
    )
    monkeypatch.setattr(vllm_async_server.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(
        vllm_async_server,
        "build_rollout_dist_profiler",
        lambda *_args, **_kwargs: SimpleNamespace(config=None, tool_config=None),
    )
    monkeypatch.setattr(vllm_async_server, "rollout_profiler_global_ranks", lambda _cfg: None)
    monkeypatch.setattr(vLLMHttpServer, "_init_config", lambda self, cfg: cfg)
    monkeypatch.setattr(vLLMHttpServer, "_init_model_config", lambda self, cfg: cfg)
    monkeypatch.setattr(vLLMHttpServer, "_validate_configs", lambda self: None)
    monkeypatch.setattr(vLLMHttpServer, "_post_init", lambda self, _devices: None)

    # 1. Diffusion actor (vLLMOmniHttpServer) starting from the job runtime env.
    _reset_to_job_env()
    calls.clear()
    actor_server = object.__new__(vLLMOmniHttpServer)
    actor_server.config = SimpleNamespace(
        full_determinism=actor_det,
        seed=actor_seed,
        ulysses_degree=1,
        ring_degree=1,
    )
    actor_server._generate_strategy = SimpleNamespace(post_init=lambda _devices: None)
    actor_server._post_init("0")

    assert os.environ["VLLM_BATCH_INVARIANT"] == ("1" if actor_det else "0")
    assert bool(vllm_envs.environment_variables["VLLM_BATCH_INVARIANT"]()) is actor_det
    if actor_det:
        assert os.environ["VERL_SEED"] == str(actor_seed)
        assert calls == [actor_seed]
    else:
        assert "VERL_SEED" not in os.environ
        assert calls == []

    calls.clear()
    vLLMOmniColocateWorkerExtension.__new__(vLLMOmniColocateWorkerExtension)
    assert calls == ([actor_seed] if actor_det else [])

    # 2. Regular vLLM OCR reward server (vLLMHttpServer) starting from the same job runtime env.
    _reset_to_job_env()
    calls.clear()
    vLLMHttpServer(
        config=SimpleNamespace(
            full_determinism=rm_det,
            seed=rm_seed,
            profiler=None,
            tensor_model_parallel_size=1,
            data_parallel_size=1,
            pipeline_model_parallel_size=1,
        ),
        model_config=SimpleNamespace(),
        rollout_mode="standalone",
        workers=[],
        replica_rank=0,
        node_rank=1,
        gpus_per_node=1,
        nnodes=1,
        cuda_visible_devices="1",
    )

    assert os.environ["VLLM_BATCH_INVARIANT"] == ("1" if rm_det else "0")
    assert bool(vllm_envs.environment_variables["VLLM_BATCH_INVARIANT"]()) is rm_det
    if rm_det:
        assert os.environ["VERL_SEED"] == str(rm_seed)
        assert calls == [rm_seed]
    else:
        assert "VERL_SEED" not in os.environ
        assert calls == []


@pytest.mark.parametrize(
    ("actor_det", "actor_seed", "rm_det", "rm_seed", "expected_job_seed"),
    [
        (True, 42, False, 42, "42"),
        (False, 42, True, 77, "77"),
    ],
)
def test_omni_v1_run_omni_mixed_actor_and_reward_isolates_batch_invariant(
    monkeypatch,
    actor_det,
    actor_seed,
    rm_det,
    rm_seed,
    expected_job_seed,
):
    """Real Omni V1 launch path keeps VLLM_BATCH_INVARIANT server-local for mixed actor/reward."""
    _clear_server_env(monkeypatch)
    job_env: dict[str, str] = {}

    class _FakeRunner:
        @staticmethod
        def remote():
            return SimpleNamespace(run=SimpleNamespace(remote=lambda _cfg: "done"))

    def fake_ray_init(**init_kwargs):
        job_env.update(init_kwargs["runtime_env"]["env_vars"])

    monkeypatch.setattr(main_omni, "normalize_reward_config", lambda cfg: cfg)
    monkeypatch.setattr(main_omni, "warn_deprecated_reward_config", lambda _cfg: None)
    monkeypatch.setattr(main_omni.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(main_omni.ray, "init", fake_ray_init)
    monkeypatch.setattr(main_omni.ray, "get", lambda _ref: None)

    config = OmegaConf.create(
        {
            "trainer": {"use_v1": False, "logger": []},
            "algorithm": {"sample_source": "online", "trainer_type": "policy_gradient"},
            "actor_rollout_ref": {
                "actor": {"strategy": "fsdp2", "fsdp_config": {"batch_invariant": False}},
                "ref": {"fsdp_config": {"batch_invariant": False}},
                "rollout": {
                    "name": "vllm_omni",
                    "full_determinism": actor_det,
                    "seed": actor_seed,
                },
            },
            "critic": {"strategy": "fsdp2", "fsdp": {"batch_invariant": False}},
            "reward": {
                "reward_model": {
                    "enable": True,
                    "rollout": {
                        "name": "vllm",
                        "full_determinism": rm_det,
                        "seed": rm_seed,
                    },
                },
                "models": {},
            },
            "transfer_queue": {"enable": True},
            "global_profiler": {"steps": None, "tool": None},
            "ray_kwargs": {"ray_init": {}, "timeline_json_file": None},
        }
    )
    OmegaConf.set_struct(config, True)
    main_omni.run_omni(config, task_runner_class=_FakeRunner)

    assert config.trainer.use_v1 is True
    assert job_env["TRANSFER_QUEUE_ENABLE"] == "1"
    assert job_env["VERL_FULL_DETERMINISM"] == "1"
    assert job_env["PYTHONHASHSEED"] == expected_job_seed
    assert job_env["VLLM_BATCH_INVARIANT"] == "0"
    assert "VERL_SEED" not in job_env

    def _reset_to_job_env():
        for key in ("VERL_FULL_DETERMINISM", "VLLM_BATCH_INVARIANT", "PYTHONHASHSEED"):
            os.environ[key] = job_env[key]
        os.environ.pop("VERL_SEED", None)

    calls = _stub_worker_extension_hooks(monkeypatch)
    monkeypatch.setattr(vllm_async_server, "get_visible_devices_keyword", lambda: "CUDA_VISIBLE_DEVICES")
    monkeypatch.setattr(
        vllm_async_server.ray,
        "get_runtime_context",
        lambda: SimpleNamespace(get_job_id=lambda: "test-job"),
    )
    monkeypatch.setattr(vllm_async_server.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(
        vllm_async_server,
        "build_rollout_dist_profiler",
        lambda *_args, **_kwargs: SimpleNamespace(config=None, tool_config=None),
    )
    monkeypatch.setattr(vllm_async_server, "rollout_profiler_global_ranks", lambda _cfg: None)
    monkeypatch.setattr(vLLMHttpServer, "_init_config", lambda self, cfg: cfg)
    monkeypatch.setattr(vLLMHttpServer, "_init_model_config", lambda self, cfg: cfg)
    monkeypatch.setattr(vLLMHttpServer, "_validate_configs", lambda self: None)
    monkeypatch.setattr(vLLMHttpServer, "_post_init", lambda self, _devices: None)

    # Actor server (vLLMOmniHttpServer) launched under Omni V1's real Ray runtime env.
    _reset_to_job_env()
    calls.clear()
    actor_server = object.__new__(vLLMOmniHttpServer)
    actor_server.config = SimpleNamespace(
        full_determinism=actor_det,
        seed=actor_seed,
        ulysses_degree=1,
        ring_degree=1,
    )
    actor_server._generate_strategy = SimpleNamespace(post_init=lambda _devices: None)
    actor_server._post_init("0")

    assert os.environ["VLLM_BATCH_INVARIANT"] == ("1" if actor_det else "0")
    assert bool(vllm_envs.environment_variables["VLLM_BATCH_INVARIANT"]()) is actor_det
    assert calls == ([actor_seed] if actor_det else [])

    # Reward server (regular vLLMHttpServer) launched under the same Omni V1 Ray runtime env.
    _reset_to_job_env()
    calls.clear()
    vLLMHttpServer(
        config=SimpleNamespace(
            full_determinism=rm_det,
            seed=rm_seed,
            profiler=None,
            tensor_model_parallel_size=1,
            data_parallel_size=1,
            pipeline_model_parallel_size=1,
        ),
        model_config=SimpleNamespace(),
        rollout_mode="standalone",
        workers=[],
        replica_rank=0,
        node_rank=1,
        gpus_per_node=1,
        nnodes=1,
        cuda_visible_devices="1",
    )

    assert os.environ["VLLM_BATCH_INVARIANT"] == ("1" if rm_det else "0")
    assert bool(vllm_envs.environment_variables["VLLM_BATCH_INVARIANT"]()) is rm_det
    if rm_det:
        assert os.environ["VERL_SEED"] == str(rm_seed)
        assert calls == [rm_seed]
    else:
        assert "VERL_SEED" not in os.environ
        assert calls == []


@pytest.mark.parametrize(
    ("full_determinism", "server_seed", "sampling_params", "expected_seed"),
    [
        (True, 99, {}, 99),
        (True, 99, {"seed": None}, 99),
        (True, 0, {}, 0),
        (True, None, {}, 42),
        (True, 99, {"seed": 7}, 7),
        (True, 99, {"seed": 0}, 0),
        (True, 99, {"extra_args": {"seed": 7}}, 7),
        (True, 99, {"extra_args": {"seed": 0}}, 0),
        (True, 99, {"extra_args": {"seed": None}}, 99),
        (False, 99, {}, None),
    ],
)
def test_diffusion_strategy_defaults_missing_seed_under_full_determinism(
    full_determinism,
    server_seed,
    sampling_params,
    expected_seed,
):
    server = SimpleNamespace(
        config=SimpleNamespace(full_determinism=full_determinism, seed=server_seed),
        model_config=None,
        engine=SimpleNamespace(
            default_sampling_params_list=[object()],
            engine=SimpleNamespace(
                get_stage_metadata=lambda _idx: SimpleNamespace(stage_type="diffusion"),
            ),
        ),
    )
    strategy = DiffusionStrategy(server)
    request = SimpleNamespace(to_diffusion_prompt=lambda: {"prompt_ids": [1, 2]})

    _prompt, params = strategy.preprocess_input(request, dict(sampling_params), lora_request=None)

    assert params[-1].seed == expected_seed
    if full_determinism:
        assert "seed" not in params[-1].extra_args


def test_diffusion_strategy_preprocess_input_tolerates_server_without_config():
    server = SimpleNamespace(
        engine=SimpleNamespace(
            default_sampling_params_list=[object()],
            engine=SimpleNamespace(
                get_stage_metadata=lambda _idx: SimpleNamespace(stage_type="diffusion"),
            ),
        ),
    )
    strategy = DiffusionStrategy(server)
    request = SimpleNamespace(to_diffusion_prompt=lambda: {"prompt_ids": [1, 2]})

    _prompt, params = strategy.preprocess_input(request, {}, lora_request=None)

    assert params[-1].seed is None


@pytest.mark.parametrize(
    ("full_determinism", "server_seed", "sampling_params", "expected_seed"),
    [
        (True, 99, {}, 99),
        (True, 99, {"seed": None}, 99),
        (True, 0, {"seed": None}, 0),
        (True, None, {"seed": None}, 42),
        (True, 99, {"seed": 7}, 7),
        (True, 99, {"seed": 0}, 0),
        (False, 99, {"seed": None}, None),
    ],
)
def test_ar_strategy_defaults_missing_or_null_seed_under_full_determinism(
    full_determinism,
    server_seed,
    sampling_params,
    expected_seed,
):
    server = SimpleNamespace(
        config=SimpleNamespace(
            full_determinism=full_determinism,
            seed=server_seed,
            max_model_len=64,
            prompt_length=32,
            response_length=16,
            repetition_penalty=1.0,
        ),
        model_config=SimpleNamespace(processor=None),
    )
    strategy = ARStrategy(server)
    request = SimpleNamespace(
        prompt=SimpleNamespace(
            token_ids=[1, 2, 3],
            mask=None,
            negative_token_ids=None,
            extra_token_ids=None,
            negative_extra_token_ids=None,
            mm_processor_kwargs=None,
        ),
        multi_modal_data=lambda: None,
    )

    _prompt, params = strategy.preprocess_input(request, dict(sampling_params), lora_request=None)

    assert params.seed == expected_seed
