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
"""Compose the H3 recipe exactly as a Ray driver receives it."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from verl.utils.misc.config import omega_conf_to_dataclass
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import resolve_minimax_h3_shape

from verl_omni.utils.misc.config import resolve_lora_config, validate_config

ROOT = Path(__file__).resolve().parents[3]


def _run_launcher(tmp_path, extra, *overrides):
    launcher = ROOT / "examples/pdmd_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh"
    python = tmp_path / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n')
    python.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", **extra}
    return subprocess.run(["bash", str(launcher), *overrides], env=env, capture_output=True, text=True)


@pytest.mark.parametrize("field", ["NNODES", "NUM_GPUS", "ROLLOUT_TP"])
@pytest.mark.parametrize("value", ["0", "-1", "1+1"])
def test_recipe_rejects_invalid_counts_before_launch(tmp_path, field, value):
    result = _run_launcher(tmp_path, {field: value})
    assert result.returncode != 0 and not result.stdout
    assert f"{field} must be a positive integer" in result.stderr


def test_recipe_rejects_uneven_rollout_groups(tmp_path):
    result = _run_launcher(tmp_path, {"NUM_GPUS": "8", "ROLLOUT_TP": "3"})
    assert result.returncode != 0 and not result.stdout
    assert "NUM_GPUS must be divisible by ROLLOUT_TP" in result.stderr


@pytest.mark.parametrize("extra,steps", [({}, 8), ({"INFER_STEPS": "4"}, 4)])
def test_recipe_uses_a_full_deterministic_trajectory(tmp_path, extra, steps):
    overrides = ["+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True"] if extra else []
    result = _run_launcher(tmp_path, extra, *overrides)
    result.check_returncode()
    argv = result.stdout.rstrip("\0").split("\0")
    assert argv[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    with initialize_config_dir(config_dir=str(ROOT / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=argv[2:])
    validate_config(config)
    assert resolve_lora_config(config.actor_rollout_ref.model).adapters == ("default", "fake")
    rollout = omega_conf_to_dataclass(config.actor_rollout_ref.rollout)
    assert rollout.algo.sde_type == rollout.val_kwargs.algo.sde_type == "cps"
    assert rollout.val_kwargs.algo.noise_level == 0.0
    assert rollout.algo.sde_window_size == steps and not rollout.calculate_log_probs
    assert bool(rollout.engine_kwargs.get("vllm_omni", {}).get("trust_remote_code", False)) == bool(overrides)
    pipeline = rollout.pipeline
    sampling = SimpleNamespace(
        height=pipeline.height,
        width=pipeline.width,
        num_frames=pipeline.num_frames,
        fps=pipeline.frame_rate,
        extra_args={"aspect_ratio": pipeline.aspect_ratio},
    )
    assert resolve_minimax_h3_shape("t2va", sampling, None)[:3] == (288, 384, 124)
    assert config.algorithm.distillation_method == "pdmd"
    assert config.trainer.nnodes * config.trainer.n_gpus_per_node == config.data.train_batch_size == 16
    assert config.actor_rollout_ref.rollout.agent.num_workers == 8
    assert config.actor_rollout_ref.rollout.pipeline.num_inference_steps == steps
    assert config.actor_rollout_ref.rollout.algo.sde_window_range == [0, steps]
    assert config.actor_rollout_ref.rollout.algo.noise_level == 0.0
    assert config.actor_rollout_ref.actor.optim.lr == 5e-5
