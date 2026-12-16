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
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "examples/gspo_trainer/qwen3_omni" / "run_qwen3_omni_thinker_gspo_avqa_v1.sh"
GSPO_E2E_SMOKE = REPO_ROOT / "tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh"

# Keep the NPU core/e2e smoke registries in sync with the Ascend Qwen3-Omni
# coverage: the Ascend grouped-MM kernel test (mirrors the GPU fused-MoE test)
# and the GSPO LoRA e2e trainer smoke (mirrors the GPU GSPO LoRA smoke).
NPU_CORE_SMOKE = REPO_ROOT / "tests/npu_smoke/run_npu_smoke_core.sh"
NPU_E2E_SMOKE = REPO_ROOT / "tests/npu_smoke/run_npu_smoke_e2e.sh"


def test_avqa_npu_launcher_wires_v1_multimodal_training():
    avqa_launcher = LAUNCHER.read_text(encoding="utf-8")

    required_settings = (
        "python3 -m verl_omni.trainer.main_omni",
        "data.custom_cls.name=QwenOmniRLHFDataset",
        "++data.mm_processor_kwargs.sampling_rate=16000",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.rollout.name=vllm_omni",
        "engine_kwargs.vllm_omni.pipeline_name=qwen3_omni_moe",
        "reward.reward_manager.source=register",
        "reward.custom_reward_function.path=verl_omni/utils/reward_score/choice_reward.py",
    )
    assert all(setting in avqa_launcher for setting in required_settings)
    assert "models.transformers" not in avqa_launcher


@pytest.mark.parametrize(
    ("model", "runner", "expected_runner", "graph_mode", "device_count", "exit_code"),
    [
        ("Ascend950DT", "unset", "0", "FULL_AND_PIECEWISE", 8, 0),
        ("Ascend910B", "unset", "unset", "PIECEWISE", 16, 0),
        ("", "1", "1", "PIECEWISE", 16, 0),
        ("Ascend950DT", "1", "0", "FULL_AND_PIECEWISE", 8, 7),
    ],
    ids=["ascend950dt", "other-npu", "gpu", "training-failure"],
)
def test_avqa_launcher_selects_runner_and_propagates_training_status(
    tmp_path, model, runner, expected_runner, graph_mode, device_count, exit_code
):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required to exercise the launcher")
    for env_script in (tmp_path / "cann/set_env.sh", tmp_path / "nnal/atb/set_env.sh"):
        env_script.parent.mkdir(parents=True)
        env_script.touch()

    stub = r"""
unset DEVICE NUM_GPUS_ACTOR_ROLLOUT_REWARD ROLLOUT_TP VLLM_OMNI_CUDAGRAPH_MODE VLLM_USE_V2_MODEL_RUNNER
export ASCEND_HOME_PATH=./cann MODEL_PATH=test-model TRAIN_FILE=test-train VAL_FILE=test-val
export TEST_NPU_MODEL="$2" TEST_TRAINER_EXIT="$4"
[[ "$3" == unset ]] || export VLLM_USE_V2_MODEL_RUNNER="$3"
npu-smi() {
    [[ "$TEST_NPU_MODEL" ]] || return 1
    for id in {0..7}; do printf '| %s | %s | OK |\n' "$id" "$TEST_NPU_MODEL"; done
}
python3() {
    printf 'runner=%s\n' "${VLLM_USE_V2_MODEL_RUNNER-unset}" > runner
    printf '%s\n' "$@" > trainer-argv
    printf 'trainer output\n'
    return "$TEST_TRAINER_EXIT"
}
export -f npu-smi python3
exec "$BASH" "$1"
"""
    env = {key: value for key, value in os.environ.items() if key not in {"BASH_ENV", "SHELLOPTS"}}
    result = subprocess.run(
        [bash, "-c", stub, "launcher", LAUNCHER.as_posix(), model, runner, str(exit_code)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == exit_code, result.stderr
    assert (tmp_path / "runner").read_text(encoding="utf-8").strip() == f"runner={expected_runner}"
    args = (tmp_path / "trainer-argv").read_text(encoding="utf-8").splitlines()
    assert args[:2] == ["-m", "verl_omni.trainer.main_omni"]
    assert f"++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.compilation_config.cudagraph_mode={graph_mode}" in args
    assert f"trainer.n_gpus_per_node={device_count}" in args
    assert "trainer output" in (tmp_path / "run_qwen3omni_npu_avqa_v1.log").read_text(encoding="utf-8").splitlines()


def test_gspo_npu_e2e_smoke_mirrors_gpu_recipe():
    """The Ascend GSPO LoRA smoke keeps the GPU V1 trainer wiring and adds NPU knobs."""
    smoke = GSPO_E2E_SMOKE.read_text(encoding="utf-8")

    required_settings = (
        'source "${SCRIPT_DIR}/lib_npu_e2e.sh"',
        '"${NPU_RUNTIME_ARGS[@]}"',
        "python3 -m verl_omni.trainer.main_omni",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.rollout.name=vllm_omni",
        'engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe"',
        "actor_rollout_ref.model.lora_rank=8",
        "actor_rollout_ref.actor.policy_loss.loss_mode=gspo",
        "reward.reward_manager.source=register",
        "++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.compilation_config.cudagraph_mode=PIECEWISE",
        "+actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        "actor_rollout_ref.model.use_remove_padding=false",
        "--head-dim 128",
    )
    assert all(setting in smoke for setting in required_settings)
    assert "CUDA_VISIBLE_DEVICES" not in smoke

    # lib_npu_e2e.sh defaults NUM_NPUS to 8 and validates the visible device
    # count as soon as it is sourced, so the 4-NPU default must be pinned first.
    source_line = smoke.index('source "${SCRIPT_DIR}/lib_npu_e2e.sh"')
    default_line = smoke.index("NUM_NPUS=${NUM_NPUS:-4}")
    assert default_line < source_line

    # The generator writes train.parquet before test.parquet, so a crash between
    # the writes can leave only train.parquet. Require both before skipping prep.
    assert 'if [ ! -f "${DATA_DIR}/train.parquet" ] || [ ! -f "${DATA_DIR}/test.parquet" ]; then' in smoke

    # The FSDP2 actor is data-parallel over NUM_NPUS ranks, and engine_workers
    # asserts ppo_mini_batch_size * rollout.n % dp_size == 0. The batch and
    # mini-batch must therefore scale with NUM_NPUS, not be hard-coded to 4/2
    # (that only satisfies DP sizes dividing 8, e.g. NOT 6).
    assert 'data.train_batch_size="${NUM_NPUS}"' in smoke
    assert 'actor_rollout_ref.actor.ppo_mini_batch_size="${NUM_NPUS}"' in smoke
    assert "data.train_batch_size=4" not in smoke
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=4" not in smoke
    rollout_n_match = re.search(r"actor_rollout_ref\.rollout\.n=(\d+)", smoke)
    assert rollout_n_match is not None
    rollout_n = int(rollout_n_match.group(1))
    for dp_size in (2, 4, 6, 8, 10, 16):
        assert dp_size * rollout_n % dp_size == 0


def test_npu_smoke_registers_qwen3_omni_cases():
    """Both Ascend Qwen3-Omni cases are wired into their core/e2e smoke groups."""
    core = NPU_CORE_SMOKE.read_text(encoding="utf-8")
    e2e = NPU_E2E_SMOKE.read_text(encoding="utf-8")

    assert "tests/pipelines/test_qwen3_omni_ascend_experts.py" in core
    assert "tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh" in e2e
