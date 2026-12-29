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
"""Launcher contract test for the Qwen3-Omni Thinker on-policy distillation e2e smoke.

Runs the smoke with a recording python3 stub, composes the captured trainer
overrides, and materializes the distillation config, so the GPU run starts from
a config that validates on CPU.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_module
from hydra.errors import InstantiationException
from omegaconf import OmegaConf
from verl.utils.misc.config import omega_conf_to_dataclass

from verl_omni.workers.config.omni.distillation import OmniDistillationConfig

ROOT = Path(__file__).resolve().parents[3]
SMOKE = "tests/special_e2e/run_opd_qwen3_omni_thinker_lora_v1_smoke.sh"
BUILDER = "tests/special_e2e/build_qwen3_omni_tiny_random.py"
TRAINER_PREFIX = ["-m", "verl_omni.trainer.main_omni"]
METRICS_CHECK_PREFIX = ["-"]


def _compose(overrides):
    with initialize_config_module("verl_omni.trainer.config", version_base=None):
        return compose(config_name="omni_trainer", overrides=overrides)


def _launch(capture_launcher, *overrides, env_overrides=None):
    """Return the smoke's composed trainer config and its captured launches."""
    result, calls = capture_launcher(*overrides, env_overrides=env_overrides)
    assert result.returncode == 0, result.stderr
    trainer_calls = [args for args in calls if args[:2] == TRAINER_PREFIX]
    assert len(trainer_calls) == 1, calls
    return _compose(trainer_calls[0][2:]), calls


def _builder_calls(calls):
    """Return the tiny-checkpoint launches, in order."""
    return [args for args in calls if args[0].endswith(BUILDER)]


def _builder_option(calls, index, flag):
    """Return the value of ``flag`` in the ``index``-th tiny-checkpoint build."""
    args = _builder_calls(calls)[index]
    return args[args.index(flag) + 1]


def _teacher_path(config):
    return OmegaConf.select(config, "distillation.teacher_models.teacher_model.model_path")


@pytest.fixture
def capture_launcher(tmp_path):
    """Record every subprocess while stubbing only the Python executable."""
    stub = tmp_path / "python3"
    stub.write_text(
        f"#!{sys.executable} -S\n"
        "import json, os, sys\n"
        "with open(os.environ['OPD_CAPTURE'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "is_trainer = sys.argv[1:3] == ['-m', 'verl_omni.trainer.main_omni']\n"
        "raise SystemExit(int(os.environ.get('OPD_TRAINER_EXIT', '0')) if is_trainer else 0)\n"
    )
    stub.chmod(0o755)
    captured = tmp_path / "calls.jsonl"

    def run(*overrides, env_overrides=None, trainer_exit=0):
        captured.write_text("")
        env = {
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "OPD_CAPTURE": str(captured),
            "OPD_TRAINER_EXIT": str(trainer_exit),
            "NUM_GPUS": "2",
            "DATA_DIR": str(tmp_path / "data"),
        }
        result = subprocess.run(
            ["bash", str(ROOT / SMOKE), *overrides],
            env={**env, **(env_overrides or {})},
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        calls = [json.loads(line) for line in captured.read_text().splitlines()]
        return result, calls

    return run


def test_smoke_keeps_one_gpu_for_the_student_and_one_for_the_teacher(capture_launcher):
    config, _ = _launch(capture_launcher)

    assert config.trainer.n_gpus_per_node == 1
    assert config.trainer.nnodes == 1
    assert config.trainer.v1.trainer_mode == "omni_sync"
    assert config.actor_rollout_ref.rollout.tensor_model_parallel_size == 1
    assert config.distillation.enabled is True
    assert (config.distillation.n_gpus_per_node, config.distillation.nnodes) == (1, 1)


def test_distillation_config_places_one_teacher_replica_on_the_pool(capture_launcher):
    config, _ = _launch(capture_launcher)

    distillation = omega_conf_to_dataclass(config.distillation)
    assert isinstance(distillation, OmniDistillationConfig)
    assert set(distillation.teacher_models) == {"default"}
    teacher = distillation.teacher_models["default"]
    assert teacher.num_replicas == 1
    assert teacher.inference.name == "vllm_omni"
    assert teacher.inference.tensor_model_parallel_size == 1
    # The teacher scores the student's prompt and response in one forward pass.
    assert teacher.inference.prompt_length == config.data.max_prompt_length + config.data.max_response_length
    assert teacher.inference.response_length == 1
    assert distillation.distillation_loss.loss_mode == "kl"
    assert distillation.distillation_loss.use_policy_gradient is True


def test_teacher_is_a_different_tiny_checkpoint_than_the_student(capture_launcher):
    config, calls = _launch(capture_launcher)

    assert _builder_option(calls, 0, "--seed") != _builder_option(calls, 1, "--seed")
    assert config.actor_rollout_ref.model.path == _builder_option(calls, 0, "--output-dir")
    assert _teacher_path(config) == _builder_option(calls, 1, "--output-dir")


def test_explicit_checkpoints_skip_the_tiny_builders(capture_launcher, tmp_path):
    student, teacher = tmp_path / "tiny student", tmp_path / "tiny teacher"
    config, calls = _launch(
        capture_launcher, env_overrides={"STUDENT_PATH": str(student), "TEACHER_PATH": str(teacher)}
    )

    assert _builder_calls(calls) == []
    assert config.actor_rollout_ref.model.path == str(student)
    assert _teacher_path(config) == str(teacher)


def test_caller_overrides_reach_the_trainer(capture_launcher):
    config, _ = _launch(capture_launcher, "trainer.total_training_steps=3")

    assert config.trainer.total_training_steps == 3


def test_teacher_without_room_for_the_student_sequence_is_rejected(capture_launcher):
    config, _ = _launch(capture_launcher)
    OmegaConf.update(config, "distillation.teacher_models.teacher_model.inference.max_model_len", 512)

    with pytest.raises(InstantiationException, match="requires room for the student prompt"):
        omega_conf_to_dataclass(config.distillation)


def test_same_checkpoint_for_student_and_teacher_is_rejected(capture_launcher, tmp_path):
    result, calls = capture_launcher(
        env_overrides={"STUDENT_PATH": str(tmp_path / "model"), "TEACHER_PATH": str(tmp_path / "model")}
    )

    assert result.returncode == 2
    assert calls == []


def test_gpu_count_other_than_two_is_rejected(capture_launcher):
    result, calls = capture_launcher(env_overrides={"NUM_GPUS": "4"})

    assert result.returncode == 2
    assert calls == []


def test_trainer_failure_fails_the_smoke_before_the_metrics_check(capture_launcher):
    result, calls = capture_launcher(trainer_exit=17)

    assert result.returncode == 17
    assert not any(args[:1] == METRICS_CHECK_PREFIX for args in calls)


def test_omni_e2e_lane_runs_the_smoke_on_two_gpus():
    script = (ROOT / "tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh").read_text()
    blocks = [block for block in script.split("run_test ")[1:] if Path(SMOKE).name in block]

    assert len(blocks) == 1
    assert "NUM_GPUS=2" in blocks[0]
