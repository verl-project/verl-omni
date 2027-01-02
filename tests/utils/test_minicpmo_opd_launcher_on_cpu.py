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
"""MiniCPM-o OPD overrides after the wrapper delegates to the GSPO recipe."""

import subprocess
from pathlib import Path

import pytest

from tests.trainer.launcher_utils import capture_launcher, compose_launcher, prepare_launchers

launcher_root = pytest.fixture(scope="module")(prepare_launchers)

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / "examples/opd_trainer/minicpm_o/run_simplex_opd_lora.sh"


def _launch(launcher_root, *args, **env):
    settings = {
        "HOME": str(launcher_root),
        "STUDENT_MODEL": "/checkpoints/student model",
        "TEACHER_MODEL": "/checkpoints/teacher model",
        "TRAIN_FILE": "",
        "VAL_FILE": "",
        "REWARD_FUNCTION_PATH": "",
        **env,
    }
    (invocation,) = capture_launcher(_SCRIPT, launcher_root, *args, **settings)
    return compose_launcher(invocation)


@pytest.mark.parametrize(
    ("dataset", "subdir", "validation", "reward"),
    [
        ("avqa", "avqa_r1_6k", "validation", "choice_reward.py"),
        ("mmk12", "mmk12", "test", "mmk12_reward.py"),
        ("gsm8k", "gsm8k", "test", None),
    ],
)
def test_opd_student_teacher_and_dataset(launcher_root, dataset, subdir, validation, reward):
    config = _launch(launcher_root, DATASET=dataset, TEACHER_GPUS="6", TEACHER_TP="3")
    assert config.actor_rollout_ref.model.path == "/checkpoints/student model"
    assert config.actor_rollout_ref.model.use_remove_padding is True
    assert config.actor_rollout_ref.actor.policy_loss.loss_mode == "gspo"
    distillation = config.distillation
    assert distillation.enabled is True
    assert distillation.n_gpus_per_node == 6
    teacher = distillation.teacher_models.teacher_model
    assert teacher.model_path == "/checkpoints/teacher model"
    assert teacher.inference.name == "vllm_omni"
    assert teacher.inference.tensor_model_parallel_size == 3
    assert distillation.distillation_loss.loss_mode == "kl"
    assert distillation.distillation_loss.use_policy_gradient is True
    assert config.trainer.experiment_name == f"minicpm_o_4_5_thinker_lora_{dataset}_opd"
    data_dir = launcher_root / "data" / subdir
    assert config.data.train_files == str(data_dir / "train.parquet")
    assert config.data.val_files == str(data_dir / f"{validation}.parquet")
    scorer = config.reward.custom_reward_function
    if reward is None:
        assert scorer.path is None
    else:
        path = f"verl_omni/utils/reward_score/{reward}"
        actual = Path(scorer.path)
        if actual.is_absolute():
            actual = actual.relative_to(launcher_root / "repo")
        assert actual == Path(path)
        assert (_ROOT / actual).is_file()
        assert scorer.name == "compute_score"


def test_gsm8k_packed_windows_override_the_avqa_teacher(launcher_root):
    """AVQA's 20480-token chunks exhausted memory on packed GSM8K batches."""
    config = _launch(launcher_root, DATASET="gsm8k")
    policy = config.actor_rollout_ref
    teacher = config.distillation.teacher_models.teacher_model.inference
    assert config.data.max_prompt_length == 512
    assert config.data.max_response_length == teacher.response_length == 1024
    assert policy.rollout.prompt_length == teacher.prompt_length == 640
    assert teacher.max_model_len == 2048
    assert policy.actor.ppo_max_token_len_per_gpu == 4096
    assert policy.rollout.log_prob_max_token_len_per_gpu == policy.ref.log_prob_max_token_len_per_gpu == 4096


@pytest.mark.parametrize("dataset", ["mmk12", "gsm8k"])
def test_opd_caller_overrides_dataset_defaults(launcher_root, dataset):
    train = str(launcher_root / "custom train.parquet")
    val = str(launcher_root / "custom test.parquet")
    reward = str(launcher_root / "custom reward.py")
    args = ("distillation.teacher_models.teacher_model.inference.response_length=768",) if dataset == "gsm8k" else ()
    config = _launch(launcher_root, *args, DATASET=dataset, TRAIN_FILE=train, VAL_FILE=val, REWARD_FUNCTION_PATH=reward)

    assert config.data.train_files == train
    assert config.data.val_files == val
    if dataset == "gsm8k":
        # GSM8K uses verl's built-in reward even when the environment specifies a custom scorer.
        assert config.reward.custom_reward_function.path is None
        assert config.distillation.teacher_models.teacher_model.inference.response_length == 768
    else:
        assert config.reward.custom_reward_function.path == reward


@pytest.mark.parametrize(
    ("env", "reason"),
    [
        ({"STUDENT_MODEL": ""}, "STUDENT_MODEL"),
        ({"TEACHER_MODEL": ""}, "TEACHER_MODEL"),
        ({"DATASET": "unknown"}, "DATASET"),
        ({"TEACHER_GPUS": "0"}, "positive multiple"),
        ({"TEACHER_TP": "0"}, "positive multiple"),
        ({"TEACHER_GPUS": "3", "TEACHER_TP": "2"}, "positive multiple"),
    ],
)
def test_opd_rejects_invalid_launch_before_training(launcher_root, env, reason):
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _launch(launcher_root, **env)
    assert reason in failure.value.stderr
