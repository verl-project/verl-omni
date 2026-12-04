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
"""The MiniCPM-o 4.5 duplex GRPO recipe locks the sampling regime its results are quoted at."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
RECIPE = REPO_ROOT / "examples/grpo_trainer/minicpm_o/duplex_grpo/run_minicpmo_4_5_duplex_grpo_lora_v1.sh"


def _recipe_overrides(tmp_path: Path, *extra: str) -> list[str]:
    """Run the recipe with a stand-in python that records its argv, and return those overrides.

    The recipe checks its three required paths, writes under ``OUTPUT_DIR``, and ends at the trainer
    call; the stand-in makes that call a no-op so the test needs no GPU or model.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURED_ARGS"\n')
    python.chmod(0o755)
    for name in ("train.parquet", "val.parquet"):
        (tmp_path / name).touch()
    (tmp_path / "model").mkdir()
    captured = tmp_path / "python-args.txt"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPTURED_ARGS": str(captured),
        "PYTHON_BIN": str(python),
        "MODEL_PATH": str(tmp_path / "model"),
        "TRAIN_FILE": str(tmp_path / "train.parquet"),
        "VAL_FILE": str(tmp_path / "val.parquet"),
        "OUTPUT_DIR": str(tmp_path / "out"),
    }
    result = subprocess.run(["bash", str(RECIPE), *extra], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = captured.read_text().splitlines()
    assert args[:2] == ["-m", "verl_omni.trainer.main_omni"]
    return args[2:]


def _value(overrides: list[str], key: str) -> str | None:
    """The value of one hydra override, or ``None`` when the recipe does not set the key."""
    prefix = f"{key}="
    matches = [arg[len(prefix) :] for arg in overrides if arg.startswith(prefix)]
    assert len(matches) <= 1, f"{key} set more than once: {matches}"
    return matches[0] if matches else None


def test_recipe_locks_rollout_and_validation_sampling(tmp_path):
    """Rollout samples at T=1.2 / top_p=1.0 / top_k=100; every validation pass at T=0.7 / top_p=0.8.

    The trainer forwards ``val_kwargs`` to the session, so these are the regimes the quoted
    acceptance numbers were measured at. ``val_kwargs.top_k`` is left at verl's default (-1, the
    full vocabulary) on purpose.
    """
    overrides = _recipe_overrides(tmp_path)
    assert _value(overrides, "actor_rollout_ref.rollout.temperature") == "1.2"
    assert _value(overrides, "actor_rollout_ref.rollout.top_p") == "1.0"
    assert _value(overrides, "actor_rollout_ref.rollout.top_k") == "100"
    assert _value(overrides, "actor_rollout_ref.rollout.val_kwargs.temperature") == "0.7"
    assert _value(overrides, "actor_rollout_ref.rollout.val_kwargs.top_p") == "0.8"
    assert _value(overrides, "actor_rollout_ref.rollout.val_kwargs.do_sample") == "true"
    assert _value(overrides, "actor_rollout_ref.rollout.val_kwargs.n") == "1"
    assert _value(overrides, "actor_rollout_ref.rollout.val_kwargs.top_k") is None


def test_recipe_locks_the_kl_default_and_horizon(tmp_path):
    """The quoted results are for kl_loss_coef=0.04 over 160 steps.

    See docs/algo/duplex_grpo.md, "Choosing the KL coefficient".
    """
    overrides = _recipe_overrides(tmp_path)
    assert _value(overrides, "actor_rollout_ref.actor.kl_loss_coef") == "0.04"
    assert _value(overrides, "trainer.total_training_steps") == "160"


def test_recipe_runs_stage_zero_with_cuda_graphs_in_the_memory_budget(tmp_path):
    """Stage 0 runs compiled with CUDA graphs inside the colocated actor's memory budget.

    Eager stage 0 has a 17 ms floor per step at batch 1. Graphs at
    ``gpu_memory_utilization=0.45`` held 80 GB per GPU and the actor's log-prob
    forward ran out of memory. 0.35 leaves about 3 GiB free at the actor's peak.
    Synchronous scheduling drops one scheduler step per listening unit.
    """
    overrides = _recipe_overrides(tmp_path)
    assert _value(overrides, "actor_rollout_ref.rollout.enforce_eager") == "false"
    assert _value(overrides, "actor_rollout_ref.rollout.gpu_memory_utilization") == "0.35"
    assert _value(overrides, "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.async_scheduling") == "false"


def test_recipe_forwards_trailing_overrides_after_its_own(tmp_path):
    """A caller's overrides come last, so hydra applies them over the recipe's locks."""
    override = "actor_rollout_ref.rollout.val_kwargs.temperature=1.2"
    overrides = _recipe_overrides(tmp_path, override)
    assert overrides[-1] == override


@pytest.mark.parametrize("missing", ["MODEL_PATH", "TRAIN_FILE", "VAL_FILE"])
def test_recipe_refuses_a_missing_required_path(tmp_path, missing):
    """The recipe stops before the trainer call when a required path is unset or absent.

    An unset variable fails ``${VAR:?…}`` with status 1; a set one that does not exist fails the
    ``[[ -e ]]`` check with status 2. Neither reaches the trainer.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURED_ARGS"\n')
    python.chmod(0o755)
    captured = tmp_path / "python-args.txt"
    (tmp_path / "model").mkdir()
    for name in ("train.parquet", "val.parquet"):
        (tmp_path / name).touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPTURED_ARGS": str(captured),
        "PYTHON_BIN": str(python),
        "OUTPUT_DIR": str(tmp_path / "out"),
        "MODEL_PATH": str(tmp_path / "model"),
        "TRAIN_FILE": str(tmp_path / "train.parquet"),
        "VAL_FILE": str(tmp_path / "val.parquet"),
    }
    env.pop(missing, None)
    for status in (1, 2):
        result = subprocess.run(["bash", str(RECIPE)], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        assert missing in result.stderr
        assert not captured.exists()
        env[missing] = str(tmp_path / f"absent-{missing}")
        captured.unlink(missing_ok=True)
