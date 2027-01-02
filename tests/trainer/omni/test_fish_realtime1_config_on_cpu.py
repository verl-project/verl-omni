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

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize("task,epochs", [("audiomcq", 1), ("temporal", 2)])
def test_full_audio_grpo_launcher(tmp_path, task, epochs):
    root = Path(__file__).resolve().parents[3]
    launcher = root / f"examples/grpo_trainer/fish_realtime1/run_fish_realtime1_grpo_{task}.sh"
    stub = tmp_path / "python3"
    stub.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\nexit 37\n")
    stub.chmod(0o755)
    env = dict(
        os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", MODEL_PATH="/model path", TRAIN_FILE="t", VAL_FILE="v"
    )
    result = subprocess.run(
        ["bash", str(launcher), "trainer.total_training_steps=2"], env=env, capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 37, result.stderr
    args = result.stdout.splitlines()
    assert args[:2] == ["-m", "verl_omni.trainer.main_omni"]
    with initialize_config_dir(config_dir=str(root / "verl_omni/trainer/config"), version_base=None):
        cfg = compose(config_name="omni_trainer", overrides=args[2:])
    policy = cfg.actor_rollout_ref
    assert policy.model.path == env["MODEL_PATH"]
    assert policy.model.lora_rank == 0 and policy.model.override_config.train_audio_encoder
    assert policy.actor.strategy == "fsdp2" and policy.actor.ppo_micro_batch_size_per_gpu == 1
    assert not policy.actor.use_kl_loss and not cfg.algorithm.use_kl_in_reward
    assert cfg.data.train_batch_size == 16 and policy.rollout.n == 8
    assert cfg.data.apply_chat_template_kwargs.enable_thinking
    assert cfg.reward.custom_reward_function.name == "compute_score_fish_thinking"
    assert cfg.algorithm.adv_estimator == "grpo"
    assert cfg.algorithm.rollout_correction.rollout_is == "token"
    assert cfg.algorithm.rollout_correction.rollout_is_threshold == 2.0
    assert cfg.trainer.total_training_steps == 2
    assert cfg.trainer.total_epochs == epochs
