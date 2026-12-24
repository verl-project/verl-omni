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
"""CPU regression checks for DualGRPO UnifiedReward recipe wiring.

Legacy joint DualGRPO keeps the async resource-pool path
(``reward.reward_model.enable=True``) until named-model streaming lands.
The V1 LoRA DualGRPO launcher already ships a colocated named-engine recipe
(``reward.models.unified_reward``).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl_omni.workers.config.reward import (
    EngineRewardModelConfig,
    parse_reward_model_config,
    resolve_reward_model_name,
    reward_is_enabled,
    reward_pool_is_separate,
    streaming_reward_enabled,
    validate_reward_model_terms,
)

ROOT = Path(__file__).parents[2]
CONFIG_DIR = ROOT / "verl_omni/trainer/config"

ASYNC_MODEL_PATH = "CodeGoat24/UnifiedReward-2.0-qwen3vl-8b"
NAMED_ENGINE_MODEL_PATH = "CodeGoat24/UnifiedReward-2.0-qwen3vl-2b"
PICKSCORE_SCORER_PATH = "pkg://verl_omni.utils.reward_score.pickscore_reward"
VLM_JUDGE_SCORER_PATH = "pkg://verl_omni.utils.reward_score.vlm_as_a_judge"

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
ALLOWED_ENTRYPOINTS = frozenset(
    {
        "verl_omni.trainer.main_diffusion",
        "verl_omni.trainer.main_diffusion_v1",
    }
)


def _capture_recipe_launch(
    recipe_relpath: str, tmp_path: Path, extra_env: dict[str, str] | None = None
) -> tuple[str, list[str]]:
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
    assert args[:2] == ["-m", args[1]]
    assert args[1] in ALLOWED_ENTRYPOINTS, f"unexpected trainer entrypoint: {args[1]}"
    return args[1], args[2:]


def _compose_recipe(recipe_relpath: str, tmp_path: Path, extra_env: dict[str, str] | None = None):
    entrypoint, overrides = _capture_recipe_launch(recipe_relpath, tmp_path, extra_env=extra_env)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return entrypoint, compose(config_name="diffusion_trainer", overrides=overrides)


@pytest.mark.parametrize("recipe_relpath", sorted(DEFERRED_STREAMING_SCRIPT_RELPATHS))
def test_async_streaming_unified_reward_recipes_keep_streaming_enabled(recipe_relpath: str, tmp_path: Path):
    entrypoint, config = _compose_recipe(recipe_relpath, tmp_path)

    assert entrypoint == "verl_omni.trainer.main_diffusion"
    assert config.reward.reward_model.enable is True
    assert config.reward.reward_model.enable_resource_pool is True
    assert config.reward.reward_model.model_path == ASYNC_MODEL_PATH
    assert streaming_reward_enabled(config) is True
    assert not (config.reward.get("models") or {})


@pytest.mark.parametrize("recipe_relpath", sorted(NAMED_ENGINE_SCRIPT_RELPATHS))
def test_v1_named_engine_unified_reward_recipe_wires_colocated_engine(recipe_relpath: str, tmp_path: Path):
    entrypoint, config = _compose_recipe(recipe_relpath, tmp_path)

    assert entrypoint == "verl_omni.trainer.main_diffusion_v1"
    assert config.trainer.use_v1 is True
    assert config.trainer.v1.trainer_mode == "sync"
    assert config.trainer.v1.sampler.drop_incomplete_groups is True
    assert config.algorithm.trainer_type == "composite_policy_gradient"
    assert config.actor_rollout_ref.model.train_ar is True
    assert config.actor_rollout_ref.model.model_type == "diffusion_composite_model"
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "composite_single_turn_agent"
    assert not config.actor_rollout_ref.rollout.agent.get("agent_loop_manager_class")

    validate_reward_model_terms(config)
    assert reward_is_enabled(config) is True
    assert reward_pool_is_separate(config) is False
    assert streaming_reward_enabled(config) is False
    assert config.reward.reward_model.enable is False
    assert config.reward.reward_model.enable_resource_pool is False
    assert config.reward.reward_manager.name == "MultiVisualRewardManager"
    assert config.reward.num_workers == 1

    model = parse_reward_model_config("unified_reward", config.reward.models.unified_reward)
    assert isinstance(model, EngineRewardModelConfig)
    assert model.backend == "engine"
    assert model.model_path == NAMED_ENGINE_MODEL_PATH
    assert model.resolved_offload is True
    assert model.n_gpus_per_node == config.trainer.n_gpus_per_node == 4
    assert model.nnodes == config.trainer.nnodes == 1
    assert model.rollout["name"] == "vllm"
    assert model.rollout["tensor_model_parallel_size"] == 4
    assert model.rollout["gpu_memory_utilization"] == pytest.approx(0.3)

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
    assert terms.dit.use_rollout_sampling_params is True
    assert terms.dit.on_malformed == "zero"
    assert resolve_reward_model_name("dit", terms.dit, config.reward.models) == "unified_reward"


def test_repo_drift_guard_covers_all_unified_reward_training_scripts():
    discovered = set()
    for base in (ROOT / "examples", ROOT / "tests"):
        for script in sorted(base.rglob("*.sh")):
            text = script.read_text(encoding="utf-8")
            if "compute_score_unified_reward" in text:
                discovered.add(script.relative_to(ROOT).as_posix())

    assert discovered == DEFERRED_STREAMING_SCRIPT_RELPATHS | NAMED_ENGINE_SCRIPT_RELPATHS
    assert DEFERRED_STREAMING_SCRIPT_RELPATHS.isdisjoint(NAMED_ENGINE_SCRIPT_RELPATHS)
