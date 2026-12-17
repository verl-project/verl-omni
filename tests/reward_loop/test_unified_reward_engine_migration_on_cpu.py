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
"""CPU regression and parity checks for the UnifiedReward 2.0 named-engine path.

Shipped DualGRPO joint training still has an async-reward recipe
(``reward.reward_model.enable=True`` with a dedicated resource pool) until
named-model streaming lands. The V1 LoRA DualGRPO launcher already ships a
colocated named-engine recipe (``reward.models.unified_reward``). Named-engine
scoring parity is also covered with a synthetic colocated config.
"""

from __future__ import annotations

import json
import os
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from tensordict import TensorDict
from verl.protocol import DataProto
from verl.utils.import_utils import load_extern_object

from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.reward_loop.reward_model import _prepare_engine_config
from verl_omni.reward_loop.reward_model_executor import EngineRewardExecutor
from verl_omni.utils.reward_score import vlm_as_a_judge
from verl_omni.workers.config.reward import (
    EngineRewardModelConfig,
    RewardModelSpec,
    parse_reward_model_config,
    resolve_reward_model_name,
    reward_is_enabled,
    reward_pool_is_separate,
    reward_role_required,
    streaming_reward_enabled,
    validate_reward_model_terms,
    warn_deprecated_reward_config,
)

ROOT = Path(__file__).parents[2]
CONFIG_DIR = ROOT / "verl_omni/trainer/config"

PICKSCORE_SCORER_PATH = "pkg://verl_omni.utils.reward_score.pickscore_reward"
VLM_JUDGE_SCORER_PATH = "pkg://verl_omni.utils.reward_score.vlm_as_a_judge"
COLOCATED_MODEL_PATH = "CodeGoat24/UnifiedReward-2.0-qwen3vl-2b"
ASYNC_MODEL_PATH = "CodeGoat24/UnifiedReward-2.0-qwen3vl-8b"
EXPECTED_UNIFIED_MAX_TOKENS = 2048
EXPECTED_UNIFIED_TEMPERATURE = 0.0
EXPECTED_UNIFIED_TOP_P = 1.0

DEFERRED_STREAMING_SCRIPT_RELPATHS = frozenset(
    {
        "examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh",
    }
)
NAMED_ENGINE_SCRIPT_RELPATHS = frozenset(
    {
        "examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh",
    }
)


def _capture_recipe_args(recipe_relpath: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> list[str]:
    recipe = ROOT / recipe_relpath
    workspace = tmp_path / "workspace"
    shim = 'python3() { if [ "$1" = "-c" ]; then return 1; fi; printf "%s\\0" "$@"; }; export -f python3; bash "$@"'
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NUM_GPUS", "NUM_NODES", "NUM_GPUS_ACTOR_ROLLOUT", "NUM_GPUS_REWARD", "MAX_NUM_SEQS"}
    }
    env.update({"WORKSPACE": str(workspace), **(extra_env or {})})
    result = subprocess.run(
        ["bash", "-c", shim, "bash", str(recipe)],
        env=env,
        check=True,
        capture_output=True,
    )
    args = result.stdout.decode().rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl_omni.trainer.main_diffusion"]
    return args[2:]


def _compose_recipe(recipe_relpath: str, tmp_path: Path, extra_env: dict[str, str] | None = None):
    overrides = _capture_recipe_args(recipe_relpath, tmp_path, extra_env=extra_env)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


def _compose_named_engine_reward_config(tmp_path: Path, *, n_gpus_per_node: int = 4, nnodes: int = 1):
    """Synthetic colocated named-engine DualGRPO reward config (no shipped recipe)."""
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"data.train_files={workspace}/train.parquet",
        f"data.val_files={workspace}/test.parquet",
        "actor_rollout_ref.model.path=Qwen/Qwen-Image",
        "reward.num_workers=1",
        "reward.reward_model.enable=False",
        "reward.reward_model.enable_resource_pool=False",
        "reward.reward_manager.name=MultiVisualRewardManager",
        "+reward.models.unified_reward.backend=engine",
        "+reward.models.unified_reward.offload=False",
        f"+reward.models.unified_reward.model_path={COLOCATED_MODEL_PATH}",
        f"+reward.models.unified_reward.n_gpus_per_node={n_gpus_per_node}",
        f"+reward.models.unified_reward.nnodes={nnodes}",
        "+reward.models.unified_reward.rollout.name=vllm",
        f"+reward.models.unified_reward.rollout.tensor_model_parallel_size={n_gpus_per_node}",
        "+reward.models.unified_reward.rollout.gpu_memory_utilization=0.3",
        "+reward.models.unified_reward.rollout.max_model_len=8192",
        f"+reward.reward_functions.ar.path={PICKSCORE_SCORER_PATH}",
        "+reward.reward_functions.ar.name=compute_score_pickscore",
        "+reward.reward_functions.ar.weight=0.0",
        "+reward.reward_functions.ar.device=cuda:0",
        f"+reward.reward_functions.dit.path={VLM_JUDGE_SCORER_PATH}",
        "+reward.reward_functions.dit.name=compute_score_unified_reward",
        "+reward.reward_functions.dit.model=unified_reward",
        "+reward.reward_functions.dit.weight=1.0",
        "+reward.reward_functions.dit.use_rollout_sampling_params=True",
        "+reward.reward_functions.dit.on_malformed=zero",
        f"trainer.n_gpus_per_node={n_gpus_per_node}",
        f"trainer.nnodes={nnodes}",
    ]
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


def test_named_engine_unified_reward_config_composes(tmp_path: Path):
    config = _compose_named_engine_reward_config(tmp_path)

    validate_reward_model_terms(config)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_deprecated_reward_config(config)
    assert [w for w in caught if issubclass(w.category, DeprecationWarning)] == []

    assert reward_is_enabled(config) is True
    assert reward_role_required(config) is True
    assert reward_pool_is_separate(config) is False
    assert streaming_reward_enabled(config) is False
    assert config.reward.reward_model.enable is False
    assert config.reward.reward_model.enable_resource_pool is False
    assert config.reward.custom_reward_function.path is None
    assert config.reward.reward_manager.name == "MultiVisualRewardManager"
    assert config.reward.num_workers == 1

    model = parse_reward_model_config("unified_reward", config.reward.models.unified_reward)
    assert isinstance(model, EngineRewardModelConfig)
    assert model.backend == "engine"
    assert model.model_path == COLOCATED_MODEL_PATH
    assert model.resolved_offload is False
    assert model.n_gpus_per_node == 4
    assert model.nnodes == 1
    assert model.requested_resource_size(config.reward.reward_model) == 4
    assert model.requested_resource_size(config.reward.reward_model) <= (
        config.trainer.n_gpus_per_node * config.trainer.nnodes
    )
    assert model.rollout["name"] == "vllm"
    assert model.rollout["tensor_model_parallel_size"] == 4
    assert model.rollout["gpu_memory_utilization"] == pytest.approx(0.3)
    assert model.rollout.get("max_model_len") == 8192

    prepared = _prepare_engine_config(model, config.reward.reward_model)
    assert prepared.model_path == COLOCATED_MODEL_PATH
    assert prepared.rollout.free_cache_engine is False
    assert prepared.rollout.tensor_model_parallel_size == 4
    assert prepared.rollout.gpu_memory_utilization == pytest.approx(0.3)
    assert prepared.rollout.response_length == EXPECTED_UNIFIED_MAX_TOKENS

    terms = config.reward.reward_functions
    assert set(terms.keys()) == {"ar", "dit"}
    assert terms.ar.path == PICKSCORE_SCORER_PATH
    assert terms.ar.name == "compute_score_pickscore"
    assert float(terms.ar.weight) == pytest.approx(0.0)
    assert resolve_reward_model_name("ar", terms.ar, config.reward.models) is None

    assert terms.dit.path == VLM_JUDGE_SCORER_PATH
    assert terms.dit.name == "compute_score_unified_reward"
    assert terms.dit.model == "unified_reward"
    assert float(terms.dit.weight) == pytest.approx(1.0)
    assert terms.dit.on_malformed == "zero"
    assert terms.dit.use_rollout_sampling_params is True
    assert resolve_reward_model_name("dit", terms.dit, config.reward.models) == "unified_reward"

    assert callable(load_extern_object(terms.ar.path, terms.ar.name))
    assert load_extern_object(terms.dit.path, terms.dit.name) is vlm_as_a_judge.compute_score_unified_reward


def test_named_engine_unified_reward_matches_multinode_trainer_geometry(tmp_path: Path):
    config = _compose_named_engine_reward_config(tmp_path, n_gpus_per_node=2, nnodes=2)
    model = parse_reward_model_config("unified_reward", config.reward.models.unified_reward)
    assert model.n_gpus_per_node == config.trainer.n_gpus_per_node == 2
    assert model.nnodes == config.trainer.nnodes == 2
    assert model.requested_resource_size(config.reward.reward_model) == 4


@pytest.mark.parametrize("recipe_relpath", sorted(DEFERRED_STREAMING_SCRIPT_RELPATHS))
def test_async_streaming_unified_reward_recipes_keep_streaming_enabled(recipe_relpath: str, tmp_path: Path):
    config = _compose_recipe(recipe_relpath, tmp_path)

    assert config.reward.reward_model.enable is True
    assert config.reward.reward_model.enable_resource_pool is True
    assert config.reward.reward_model.model_path == ASYNC_MODEL_PATH
    assert streaming_reward_enabled(config) is True
    assert not (config.reward.get("models") or {})


def test_repo_drift_guard_covers_all_unified_reward_training_scripts():
    discovered = set()
    for base in (ROOT / "examples", ROOT / "tests"):
        for script in sorted(base.rglob("*.sh")):
            text = script.read_text(encoding="utf-8")
            if "compute_score_unified_reward" in text:
                discovered.add(script.relative_to(ROOT).as_posix())

    assert discovered == DEFERRED_STREAMING_SCRIPT_RELPATHS | NAMED_ENGINE_SCRIPT_RELPATHS
    assert DEFERRED_STREAMING_SCRIPT_RELPATHS.isdisjoint(NAMED_ENGINE_SCRIPT_RELPATHS)


def _sample_image_dataproto() -> DataProto:
    image = torch.full((1, 3, 16, 16), 128, dtype=torch.uint8)
    return DataProto(
        batch=TensorDict({"responses": image}, batch_size=[1]),
        non_tensor_batch={
            "data_source": np.array(["r2i_bench"], dtype=object),
            "media_kind": np.array(["image"], dtype=object),
            "reward_model": np.array([{"ground_truth": "a red cube on wood"}], dtype=object),
            "extra_info": np.array([{"prompt": "a red cube on wood"}], dtype=object),
        },
    )


class _DummyResponse:
    def __init__(self, reply_text: str, model: str):
        self._payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply_text},
                    "finish_reason": "stop",
                }
            ],
        }

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def text(self) -> str:
        return json.dumps(self._payload)


@pytest.mark.parametrize(
    ("rollout_overrides", "expected_max_tokens", "expected_temp", "expected_top_p"),
    [
        ({}, EXPECTED_UNIFIED_MAX_TOKENS, EXPECTED_UNIFIED_TEMPERATURE, EXPECTED_UNIFIED_TOP_P),
        ({"response_length": 768, "temperature": 0.25, "top_p": 0.9}, 768, 0.25, 0.9),
    ],
    ids=["default_rollout_budget", "tuned_rollout_sampling"],
)
@pytest.mark.asyncio
async def test_named_engine_unified_reward_matches_legacy_dualgrpo_scoring_parity(
    monkeypatch,
    tmp_path: Path,
    rollout_overrides: dict[str, int | float],
    expected_max_tokens: int,
    expected_temp: float,
    expected_top_p: float,
):
    captured_requests: list[tuple[str, dict]] = []
    reply_box = {"text": "Alignment Score: 4\nCoherence Score: 5\nStyle Score: 3"}

    class _DummySession:
        def __init__(self, timeout=None):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json):
            captured_requests.append((url, json))
            return _DummyResponse(reply_box["text"], model=json["model"])

    monkeypatch.setattr(vlm_as_a_judge.aiohttp, "ClientSession", _DummySession)

    from verl_omni.utils.reward_score import pickscore_reward

    pickscore_calls: list[str | None] = []

    def _fake_pickscore(data_source, solution_image, ground_truth, extra_info, device=None):
        assert data_source == "r2i_bench"
        assert solution_image is not None
        assert ground_truth == "a red cube on wood"
        assert extra_info["media_kind"] == "image"
        pickscore_calls.append(device)
        return {"score": 0.42}

    monkeypatch.setattr(pickscore_reward, "compute_score_pickscore", _fake_pickscore)

    router_address = "127.0.0.1:28123"
    named_cfg = _compose_named_engine_reward_config(tmp_path)
    with open_dict(named_cfg.reward.models.unified_reward.rollout):
        for key, value in rollout_overrides.items():
            named_cfg.reward.models.unified_reward.rollout[key] = value

    legacy_cfg = OmegaConf.create(OmegaConf.to_container(named_cfg, resolve=True))
    legacy_cfg.reward.models = {}
    legacy_cfg.reward.reward_model.enable = True
    legacy_cfg.reward.reward_model.model_path = COLOCATED_MODEL_PATH
    for key, value in rollout_overrides.items():
        legacy_cfg.reward.reward_model.rollout[key] = value
    legacy_cfg.reward.reward_functions.dit.pop("model", None)
    legacy_cfg.reward.reward_functions.dit.pop("use_rollout_sampling_params", None)

    legacy_manager = MultiVisualRewardManager(
        config=legacy_cfg,
        tokenizer=SimpleNamespace(),
        compute_score=None,
        reward_router_address=router_address,
        reward_model_tokenizer=SimpleNamespace(),
    )
    named_manager = MultiVisualRewardManager(
        config=named_cfg,
        tokenizer=SimpleNamespace(),
        compute_score=None,
        reward_router_address=None,
    )
    executor = EngineRewardExecutor(
        RewardModelSpec(
            name="unified_reward",
            backend="engine",
            model_path=COLOCATED_MODEL_PATH,
            router_address=router_address,
        )
    )
    executor.__dict__["tokenizer"] = SimpleNamespace()
    named_manager.set_reward_executors(
        engine_reward_executors={"unified_reward": executor},
        native_reward_executors={},
    )

    sample = _sample_image_dataproto()
    legacy_out = await legacy_manager.run_single(sample)
    named_out = await named_manager.run_single(sample)

    assert named_out == legacy_out
    assert named_out["reward_score"] == pytest.approx(0.75)
    assert named_out["reward_extra_info"]["reward/ar"] == pytest.approx(0.42)
    assert named_out["reward_extra_info"]["reward/dit"] == pytest.approx(0.75)
    assert named_out["reward_extra_info"]["reward/dit/raw_score"] == pytest.approx(4.0)
    assert named_out["reward_extra_info"]["reward/dit/malformed_frames"] == 0
    assert "reward/dit/errors" not in named_out["reward_extra_info"]
    assert len(captured_requests) == 2
    assert captured_requests[0] == captured_requests[1]
    assert pickscore_calls == ["cuda:0", "cuda:0"]

    url, payload = captured_requests[1]
    assert url == f"http://{router_address}/v1/chat/completions"
    assert payload["model"] == COLOCATED_MODEL_PATH
    assert payload["max_tokens"] == expected_max_tokens
    assert payload["temperature"] == pytest.approx(expected_temp)
    assert payload["top_p"] == pytest.approx(expected_top_p)

    reply_box["text"] = "unparseable judge reply"
    legacy_malformed = await legacy_manager.run_single(sample)
    named_malformed = await named_manager.run_single(sample)
    assert named_malformed == legacy_malformed
    assert named_malformed["reward_score"] == pytest.approx(0.0)
    assert named_malformed["reward_extra_info"]["reward/dit/malformed_frames"] == 1
    assert "reward/dit/errors" not in named_malformed["reward_extra_info"]
