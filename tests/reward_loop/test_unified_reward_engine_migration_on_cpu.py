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

The remaining joint DualGRPO launcher keeps the legacy async resource-pool
path (``reward.reward_model.enable=True``) until named-model streaming
support lands.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl_omni.workers.config.reward import streaming_reward_enabled

ROOT = Path(__file__).parents[2]
CONFIG_DIR = ROOT / "verl_omni/trainer/config"

ASYNC_MODEL_PATH = "CodeGoat24/UnifiedReward-2.0-qwen3vl-8b"

DEFERRED_STREAMING_SCRIPT_RELPATHS = frozenset(
    {
        "examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh",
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

    assert discovered == DEFERRED_STREAMING_SCRIPT_RELPATHS
