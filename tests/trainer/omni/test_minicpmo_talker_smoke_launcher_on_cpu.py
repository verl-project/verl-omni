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
"""Launcher contract test for the MiniCPM-o 4.5 talker OPD recipe e2e smoke.

Runs the smoke with a recording python3 stub, composes the captured trainer
overrides on top of the recipe's, and pins the packed talker contract the GPU
run depends on: ``use_remove_padding``, the dynamic-bsz token budgets, the
talker stage on the two-stage pipeline, batch sizes that put two samples on
every actor GPU, and the reward that scores codec frames. The pass-criteria
check is extracted from the script and run against crafted logs.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_module

ROOT = Path(__file__).resolve().parents[3]
SMOKE = "tests/special_e2e/run_talker_opd_minicpmo_lora_smoke.sh"
BUILDER = "tests/special_e2e/build_minicpmo_tiny_random.py"
DATA = "tests/special_e2e/create_dummy_minicpmo_talker_data.py"
TRAINER_PREFIX = ["-m", "verl_omni.trainer.main_omni"]
METRICS_CHECK_PREFIX = ["-"]
STEP_LINE = "training/global_step:{} - "
PACKED_LINE = "MiniCPM-o talker micro-batch packed {} samples ({} tokens)"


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


def _calls_to(calls, script):
    return [args for args in calls if args[0].endswith(script)]


def _option(args, flag):
    return args[args.index(flag) + 1]


@pytest.fixture
def capture_launcher(tmp_path):
    """Record every subprocess while stubbing only the Python executable."""
    stub = tmp_path / "python3"
    stub.write_text(
        f"#!{sys.executable} -S\n"
        "import json, os, sys\n"
        "with open(os.environ['TALKER_CAPTURE'], 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "is_trainer = sys.argv[1:3] == ['-m', 'verl_omni.trainer.main_omni']\n"
        "raise SystemExit(int(os.environ.get('TALKER_TRAINER_EXIT', '0')) if is_trainer else 0)\n"
    )
    stub.chmod(0o755)
    captured = tmp_path / "calls.jsonl"
    paths = {
        "MODEL_PATH": str(tmp_path / "model"),
        "DATA_DIR": str(tmp_path / "data"),
        "OUTPUT_DIR": str(tmp_path / "out"),
    }

    def run(*overrides, env_overrides=None, trainer_exit=0):
        captured.write_text("")
        env = {
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "TALKER_CAPTURE": str(captured),
            "TALKER_TRAINER_EXIT": str(trainer_exit),
            "NUM_GPUS": "2",
            **paths,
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

    run.paths = paths
    return run


def _metrics_check(tmp_path, log_text, steps):
    """Run the smoke's own pass-criteria heredoc against ``log_text``; return the CompletedProcess."""
    script = (ROOT / SMOKE).read_text()
    match = re.search(r"<<'PY'\n(.*?)\nPY\n", script, re.DOTALL)
    assert match, "the smoke must keep its pass-criteria check in a quoted heredoc"
    log = tmp_path / "train.log"
    log.write_text(log_text)
    return subprocess.run([sys.executable, "-", str(log), steps], input=match.group(1), text=True, capture_output=True)


def test_smoke_runs_the_recipe_on_the_packed_talker_contract(capture_launcher):
    config, _ = _launch(capture_launcher)
    actor, rollout, model = (
        config.actor_rollout_ref.actor,
        config.actor_rollout_ref.rollout,
        config.actor_rollout_ref.model,
    )

    # Packed actor: verl's FSDP engine accepts packed inputs only, and the talker
    # adapter rejects a padded micro-batch.
    assert model.use_remove_padding is True
    assert model.model_stage == "talker"
    assert actor.use_dynamic_bsz is True
    assert actor.ppo_max_token_len_per_gpu == 16384
    assert rollout.log_prob_use_dynamic_bsz is True
    assert rollout.log_prob_max_token_len_per_gpu == 16384
    assert config.actor_rollout_ref.ref.log_prob_use_dynamic_bsz is True
    assert config.actor_rollout_ref.ref.log_prob_max_token_len_per_gpu == 16384

    # Two-stage rollout: the thinker writes on-policy, the talker speaks it;
    # thinker_talker rejects the engine's async-chunk prewarm.
    engine = rollout.engine_kwargs.vllm_omni
    assert engine.pipeline_name == "minicpmo_4_5"
    assert engine.pipeline_mode == "thinker_talker"
    assert engine.async_chunk is False

    # The recipe ships without the OPD teacher (no teacher-forced codec scoring
    # in the engine yet): KL to the frozen reference plus the codec reward.
    assert config.distillation.enabled is False
    assert actor.use_kl_loss is True
    assert config.reward.reward_manager.name == "minicpm_naive"
    assert config.reward.custom_reward_function.path.endswith("verl_omni/utils/reward_score/talker_codec_reward.py")
    assert (ROOT / config.reward.custom_reward_function.path).is_file()
    assert config.reward.custom_reward_function.name == "compute_score"

    assert rollout.tensor_model_parallel_size == 2
    assert config.trainer.n_gpus_per_node == 2
    assert config.trainer.total_training_steps == 2
    assert config.trainer.save_freq == -1
    assert config.trainer.val_before_train is False


def test_actor_batch_puts_two_samples_on_every_gpu_within_the_token_budget(capture_launcher):
    config, _ = _launch(capture_launcher)
    actor, rollout = config.actor_rollout_ref.actor, config.actor_rollout_ref.rollout

    # verl packs ceil(total_tokens / budget) micro-batches per GPU; one
    # micro-batch holding every sample of the rank needs samples * (dummy
    # prompt + codec frames) <= budget. Each sample's policy tokens are at
    # most 1 + response_length, so two per rank fit in one micro-batch.
    samples_per_gpu = config.data.train_batch_size * rollout.n / config.trainer.n_gpus_per_node
    assert samples_per_gpu >= 2
    assert config.data.train_batch_size * rollout.n % actor.ppo_mini_batch_size == 0
    policy_tokens = 1 + rollout.response_length
    assert samples_per_gpu * policy_tokens <= actor.ppo_max_token_len_per_gpu
    assert rollout.response_length == config.data.max_response_length


def test_builder_builds_the_talker_variant_into_the_model_path(capture_launcher):
    config, calls = _launch(capture_launcher)

    builds = _calls_to(calls, BUILDER)
    assert len(builds) == 1
    assert _option(builds[0], "--variant") == "talker"
    assert _option(builds[0], "--output-dir") == capture_launcher.paths["MODEL_PATH"]
    assert "--force" in builds[0]
    assert config.actor_rollout_ref.model.path == capture_launcher.paths["MODEL_PATH"]


def test_data_generator_runs_until_both_splits_exist(capture_launcher):
    config, calls = _launch(capture_launcher)
    data_dir = capture_launcher.paths["DATA_DIR"]

    # The trainer builds the val dataset at setup even with val_before_train=false.
    generates = _calls_to(calls, DATA)
    assert len(generates) == 1
    assert _option(generates[0], "--output-dir") == data_dir
    assert config.data.train_files == f"{data_dir}/train.parquet"
    assert config.data.val_files == f"{data_dir}/validation.parquet"

    Path(data_dir).mkdir(parents=True, exist_ok=True)
    Path(data_dir, "train.parquet").touch()
    _, calls = _launch(capture_launcher)
    assert len(_calls_to(calls, DATA)) == 1
    Path(data_dir, "validation.parquet").touch()
    _, calls = _launch(capture_launcher)
    assert _calls_to(calls, DATA) == []


def test_metrics_check_runs_on_the_captured_log_after_a_successful_trainer(capture_launcher):
    _, calls = _launch(capture_launcher)

    checks = [args for args in calls if args[:1] == METRICS_CHECK_PREFIX]
    assert len(checks) == 1
    assert checks[0][1] == f"{capture_launcher.paths['OUTPUT_DIR']}/train.log"
    assert checks[0][2] == "2"


def test_caller_overrides_reach_the_trainer(capture_launcher):
    config, calls = _launch(capture_launcher, "trainer.total_training_steps=3")

    assert config.trainer.total_training_steps == 3
    # The step gate is a floor: a longer run still satisfies the two-step minimum.
    assert [args for args in calls if args[:1] == METRICS_CHECK_PREFIX][0][2] == "2"


def test_step_budget_env_reaches_the_trainer_and_the_metrics_check(capture_launcher):
    config, calls = _launch(capture_launcher, env_overrides={"TOTAL_TRAIN_STEPS": "3"})

    assert config.trainer.total_training_steps == 3
    assert [args for args in calls if args[:1] == METRICS_CHECK_PREFIX][0][2] == "3"


def test_gpu_count_other_than_two_is_rejected(capture_launcher):
    for gpus in ("1", "4"):
        result, calls = capture_launcher(env_overrides={"NUM_GPUS": gpus})

        assert result.returncode == 2, gpus
        assert calls == [], gpus


def test_trainer_failure_fails_the_smoke_before_the_metrics_check(capture_launcher):
    result, calls = capture_launcher(trainer_exit=17)

    assert result.returncode == 17
    assert not any(args[:1] == METRICS_CHECK_PREFIX for args in calls)


@pytest.mark.parametrize(
    "log_text",
    [
        STEP_LINE.format(1),
        STEP_LINE.format(2),
        STEP_LINE.format(1) + PACKED_LINE.format(1, 257) + "\n" + STEP_LINE.format(2),
        PACKED_LINE.format(2, 514) + "\n" + PACKED_LINE.format(4, 1028),
    ],
)
def test_metrics_check_fails_without_step_two_and_a_multi_sample_micro_batch(tmp_path, log_text):
    result = _metrics_check(tmp_path, log_text, "2")

    assert result.returncode != 0, result.stdout
    assert "Expected" in result.stderr


def test_metrics_check_passes_once_step_two_ran_with_a_packed_micro_batch(tmp_path):
    log = STEP_LINE.format(1) + PACKED_LINE.format(2, 514) + "\n" + STEP_LINE.format(2) + PACKED_LINE.format(1, 257)

    assert _metrics_check(tmp_path, log, "2").returncode == 0
    # The same log is a failure for a run asked to train longer.
    assert _metrics_check(tmp_path, log, "3").returncode != 0
    # A run trained past the floor still passes it.
    assert _metrics_check(tmp_path, log + STEP_LINE.format(3), "2").returncode == 0


def test_omni_e2e_lane_runs_the_smoke_on_two_gpus():
    script = (ROOT / "tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh").read_text()
    blocks = [block for block in script.split("run_test ")[1:] if Path(SMOKE).name in block]

    assert len(blocks) == 1
    assert "NUM_GPUS=2" in blocks[0]


def test_talker_smoke_files_select_only_the_omni_e2e_group():
    selector_path = ROOT / "tests/gpu_smoke/select_gpu_smoke_groups.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_selector_for_talker_smoke", selector_path)
    selector = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = selector
    spec.loader.exec_module(selector)

    for path in (
        "tests/special_e2e/build_minicpmo_tiny_random.py",
        "tests/special_e2e/create_dummy_minicpmo_talker_data.py",
        "tests/special_e2e/run_talker_opd_minicpmo_lora_smoke.sh",
    ):
        assert selector.select_group_names([path]) == ["ci-e2e-omni"], path
