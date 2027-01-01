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
"""The MiniCPM-o 4.5 duplex GRPO recipe locks the regime its results are quoted at and the keys its tools rely on."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
RECIPE = REPO_ROOT / "examples/grpo_trainer/minicpm_o/duplex_grpo/run_minicpmo_4_5_duplex_grpo_lora_v1.sh"
#: The GPU smoke's trailing overrides over the recipe (run_minicpmo_duplex_grpo_smoke.sh).
SMOKE_OVERRIDES = (
    "data.train_batch_size=4",
    "actor_rollout_ref.rollout.n=2",
    "actor_rollout_ref.actor.ppo_mini_batch_size=4",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
    "actor_rollout_ref.model.lora_rank=8",
    "actor_rollout_ref.model.lora_alpha=16",
    "trainer.val_before_train=false",
)
SMOKE_ENV = {
    "NUM_AGENT_WORKERS": "2",
    "TOTAL_TRAINING_STEPS": "2",
    "TEST_FREQ": "-1",
    "SAVE_FREQ": "-1",
    "RESUME_MODE": "disable",
}


#: Every recipe knob the recipe reads from the environment; cleared before a test run so a caller's
#: exports cannot bend the locked defaults (``env_overrides`` reapplies the ones a test sets).
RECIPE_KNOBS = "NUM_GPUS SEED TOTAL_TRAINING_STEPS TEST_FREQ SAVE_FREQ RESUME_MODE NUM_AGENT_WORKERS".split()
RECIPE_KNOBS += "DUPLEX_MAX_SESSIONS_PER_WORKER VAL_MAX_SAMPLES".split()


def _recipe_env(tmp_path: Path, env_overrides: dict[str, str] | None = None) -> tuple[dict, Path]:
    """The environment a recipe run needs, with a stand-in python that records its argv.

    The recipe checks its three required paths, writes under ``OUTPUT_DIR``, and ends at the trainer
    call; the stand-in makes that call a no-op so the test needs no GPU or model.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    python = bin_dir / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAPTURED_ARGS"\n')
    python.chmod(0o755)
    for name in ("train.parquet", "val.parquet"):
        (tmp_path / name).touch()
    (tmp_path / "model").mkdir(exist_ok=True)
    captured = tmp_path / "python-args.txt"
    captured.unlink(missing_ok=True)
    env = {
        **{name: value for name, value in os.environ.items() if name not in RECIPE_KNOBS},
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CAPTURED_ARGS": str(captured),
        "PYTHON_BIN": str(python),
        "MODEL_PATH": str(tmp_path / "model"),
        "TRAIN_FILE": str(tmp_path / "train.parquet"),
        "VAL_FILE": str(tmp_path / "val.parquet"),
        "OUTPUT_DIR": str(tmp_path / "out"),
        **(env_overrides or {}),
    }
    return env, captured


def _recipe_overrides(tmp_path: Path, *extra: str, env_overrides: dict[str, str] | None = None) -> list[str]:
    """Run the recipe and return the trainer overrides it produced."""
    env, captured = _recipe_env(tmp_path, env_overrides)
    result = subprocess.run(["bash", str(RECIPE), *extra], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    args = captured.read_text().splitlines()
    assert args[:2] == ["-m", "verl_omni.trainer.main_omni"]
    return args[2:]


def _values(overrides: list[str], key: str) -> list[str]:
    """Every value the argv assigns to one hydra override, in order (hydra applies the last)."""
    prefix = f"{key}="
    return [arg[len(prefix) :] for arg in overrides if arg.startswith(prefix)]


def _value(overrides: list[str], key: str) -> str | None:
    """The value of one hydra override, or ``None`` when the recipe does not set the key."""
    values = _values(overrides, key)
    assert len(values) <= 1, f"{key} set more than once: {values}"
    return values[0] if values else None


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


def test_recipe_locks_the_window_geometry_the_cold_stage_timeout_and_the_horizon(tmp_path):
    """A duplex session's KV window binds ``max_model_len`` / ``max_num_batched_tokens`` (the cold
    stage's 1800 s init timeout is omni_trainer.yaml's default) and stage 0 runs compiled with CUDA graphs
    inside the colocated actor's memory budget.

    Eager stage 0 has a 17 ms floor per step at batch 1. Graphs at ``gpu_memory_utilization=0.45``
    held 80 GB per GPU and the actor's log-prob forward ran out of memory; 0.35 leaves about 3 GiB
    free at the actor's peak. Synchronous scheduling drops one scheduler step per listening unit.
    """
    overrides = _recipe_overrides(tmp_path)
    assert _value(overrides, "actor_rollout_ref.rollout.max_model_len") == "8192"
    assert _value(overrides, "actor_rollout_ref.rollout.max_num_batched_tokens") == "8192"
    assert _value(overrides, "actor_rollout_ref.actor.kl_loss_coef") == "0.04"
    assert _value(overrides, "trainer.total_training_steps") == "160"
    assert _value(overrides, "actor_rollout_ref.rollout.enforce_eager") == "false"
    assert _value(overrides, "actor_rollout_ref.rollout.gpu_memory_utilization") == "0.35"
    assert _value(overrides, "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.async_scheduling") == "false"


def test_recipe_locks_the_duplex_engine_surface(tmp_path):
    """The keys the duplex driver, the dataset and the policy-gradient gate ride; the actor runs the
    packed layout the FSDP engine ships."""
    vllm_omni = "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni."
    overrides = _recipe_overrides(tmp_path)
    assert _value(overrides, f"{vllm_omni}output_mode") == "duplex"
    assert _value(overrides, f"{vllm_omni}pipeline_name") == "minicpmo_4_5_duplex"
    assert _value(overrides, f"{vllm_omni}pipeline_mode") == "duplex"
    assert _value(overrides, f"{vllm_omni}duplex_pg_tokens") == "control"
    assert _value(overrides, "actor_rollout_ref.rollout.agent.default_agent_loop") == "omni_duplex_agent"
    assert _value(overrides, "data.custom_cls.path") == "verl_omni/utils/duplex/episode_dataset.py"
    assert _value(overrides, "data.custom_cls.name") == "DuplexEpisodeDataset"
    assert _value(overrides, "actor_rollout_ref.model.use_remove_padding") == "true"
    assert (
        _value(overrides, "reward.custom_reward_function.path") == "verl_omni/utils/reward_score/duplex_turn_taking.py"
    )
    assert _value(overrides, "reward.custom_reward_function.name") == "compute_score_duplex_turn_taking"
    assert _value(overrides, "actor_rollout_ref.rollout.calculate_log_probs") == "false"


def test_recipe_defaults_survive_inherited_recipe_knobs(tmp_path, monkeypatch):
    """A caller's exported recipe knobs (``TOTAL_TRAINING_STEPS=2`` used to leak in) must not bend the locks."""
    for name in RECIPE_KNOBS:
        monkeypatch.setenv(name, "7")  # differs from every locked default, RESUME_MODE's "auto" included
    overrides = _recipe_overrides(tmp_path)
    locked = {
        "trainer.total_training_steps": "160",
        "trainer.n_gpus_per_node": "4",
        "trainer.test_freq": "10",
        "trainer.save_freq": "20",
        "trainer.resume_mode": "auto",
        "actor_rollout_ref.rollout.agent.num_workers": "16",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_session.max_sessions_per_worker": "4",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.seed": "2026",
        "data.val_max_samples": "-1",
    }
    assert {key: _value(overrides, key) for key in locked} == locked


def test_recipe_sizes_the_session_cap_per_worker_and_follows_the_worker_count(tmp_path):
    """The strategy sizes ``duplex_session.max_sessions`` to the per-worker knob times
    ``rollout.agent.num_workers``; the recipe sets 4 per worker and forwards the worker count."""
    knob = "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_session.max_sessions_per_worker"
    overrides = _recipe_overrides(tmp_path, env_overrides={"NUM_AGENT_WORKERS": "2"})
    assert _value(overrides, knob) == "4"
    assert _value(overrides, "actor_rollout_ref.rollout.agent.num_workers") == "2"
    overrides = _recipe_overrides(
        tmp_path, env_overrides={"NUM_AGENT_WORKERS": "5", "DUPLEX_MAX_SESSIONS_PER_WORKER": "3"}
    )
    assert _value(overrides, "actor_rollout_ref.rollout.agent.num_workers") == "5"
    assert _value(overrides, knob) == "3"


def test_recipe_forwards_trailing_overrides_after_its_own(tmp_path):
    """A caller's overrides come last, so hydra applies them over the recipe's locks."""
    override = "actor_rollout_ref.rollout.val_kwargs.temperature=1.2"
    overrides = _recipe_overrides(tmp_path, override)
    assert overrides[-1] == override


def test_the_smoke_s_override_set_survives_the_recipe(tmp_path):
    """The GPU smoke calls the recipe with its scale-down overrides; hydra applies the last
    occurrence, so the smoke's block must come after every recipe argument and win its keys."""
    overrides = _recipe_overrides(tmp_path, *SMOKE_OVERRIDES, env_overrides=SMOKE_ENV)
    assert overrides[-len(SMOKE_OVERRIDES) :] == list(SMOKE_OVERRIDES)
    for override in SMOKE_OVERRIDES:
        key, smoke_value = override.split("=", 1)
        values = _values(overrides, key)
        assert values[-1] == smoke_value, f"{key}: the smoke's value must win"
        if len(values) > 1:
            assert values[0] != smoke_value, f"{key}: the recipe's own value must precede the smoke's"
    assert _value(overrides, "actor_rollout_ref.rollout.agent.num_workers") == "2"
    assert _value(overrides, "trainer.total_training_steps") == "2"
    assert _value(overrides, "trainer.test_freq") == "-1"
    assert _value(overrides, "trainer.save_freq") == "-1"
    assert _value(overrides, "trainer.resume_mode") == "disable"
    # The recipe's locks the smoke does not override stay in force.
    assert _value(overrides, "actor_rollout_ref.rollout.tensor_model_parallel_size") == "2"
    assert _value(overrides, "actor_rollout_ref.rollout.max_model_len") == "8192"
    assert _value(overrides, "actor_rollout_ref.rollout.gpu_memory_utilization") == "0.35"
    assert _value(overrides, "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_pg_tokens") == "control"


@pytest.mark.parametrize("missing", ["MODEL_PATH", "TRAIN_FILE", "VAL_FILE"])
def test_recipe_refuses_a_missing_required_path(tmp_path, missing):
    """The recipe stops before the trainer call when a required path is unset or absent.

    An unset variable fails ``${VAR:?…}`` with status 1; a set one that does not exist fails the
    ``[[ -e ]]`` check with status 2. Neither reaches the trainer.
    """
    env, captured = _recipe_env(tmp_path)
    env.pop(missing, None)
    for status in (1, 2):
        result = subprocess.run(["bash", str(RECIPE)], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        assert missing in result.stderr
        assert not captured.exists()
        env[missing] = str(tmp_path / f"absent-{missing}")
        captured.unlink(missing_ok=True)
