#!/usr/bin/env bash
# Lightweight Ascend E2E smoke test for actor-rollout + FSDP2 full_determinism.
#
# Note: not yet registered in the per-PR NPU smoke gate (tests/npu_smoke/run_npu_smoke_e2e.sh);
# kept here for manual verification and slated for gate registration once reproducible E2E
# training (#203) lands.
#
# Runs two independent 1-step FlowGRPO V1 sync training launches on tiny-random/Qwen-Image
# with actor_rollout_ref.rollout.full_determinism=True and actor.fsdp_config.full_determinism=True
# (TP=2, DP=NUM_NPUS/2, max_num_seqs=1, step_execution=False, deterministic JPEG rule reward),
# and asserts that:
#   1. All step-1 numerical training/reward metrics are finite and bitwise identical across runs.
#   2. actor/grad_norm > 0 (real non-degenerate update) and critic/rewards/std_mean > 0
#      (rollouts within a prompt group stay diverse).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Default to _native_npu before sourcing lib_npu_e2e.sh so Qwen-Image's
# [B, 1, 1, Skv] attention mask works across Ascend 910B/910C torch-npu builds.
export ATTN_BACKEND="${ATTN_BACKEND:-_native_npu}"
source "${SCRIPT_DIR}/lib_npu_e2e.sh"

MODEL_PATH="${MODEL_PATH:-${HOME}/.cache/modelscope/hub/models/tiny-random/Qwen-Image}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}/tokenizer}"
_CLEANUP_DIRS=()
if [[ -z "${DATA_DIR:-}" ]]; then
    DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verl-omni-flowgrpo-v1-det-data.XXXXXX")"
    _CLEANUP_DIRS+=("${DATA_DIR}")
fi
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/verl-omni-flowgrpo-v1-det-out.XXXXXX")"
    _CLEANUP_DIRS+=("${OUTPUT_DIR}")
fi
mkdir -p "${DATA_DIR}" "${OUTPUT_DIR}"
cleanup() {
    local dir
    for dir in "${_CLEANUP_DIRS[@]}"; do
        rm -rf "${dir}"
    done
}
trap cleanup EXIT

if [[ ! -f "${MODEL_PATH}/model_index.json" ]]; then
    python3 "${SCRIPT_DIR}/build_qwen_image_tiny_random.py" --output-dir "${MODEL_PATH}"
fi

n_resp_per_prompt=2
micro_bsz_per_npu=1
micro_bsz=$((micro_bsz_per_npu * NUM_NPUS))
mini_bsz=${micro_bsz}
train_batch_size=${micro_bsz}
max_prompt_length=256

dummy_train_path="${DATA_DIR}/train.parquet"
dummy_test_path="${DATA_DIR}/test.parquet"
python3 "${SCRIPT_DIR}/create_dummy_diffusion_data.py" \
    --local_save_dir "${DATA_DIR}" \
    --train_size "${train_batch_size}" \
    --val_size 2

run_once() {
    local run_name="$1"
    shift
    local metrics_file="${OUTPUT_DIR}/${run_name}.jsonl"
    rm -f "${metrics_file}"

    # Clear determinism env vars before launch so the test exercises verl-omni's
    # pre-ray.init() export and per-server worker propagation from a clean slate.
    env \
        -u VERL_FULL_DETERMINISM \
        -u VLLM_BATCH_INVARIANT \
        -u PYTHONHASHSEED \
        -u VERL_SEED \
        VERL_FILE_LOGGER_PATH="${metrics_file}" \
        python3 -m verl_omni.trainer.main_diffusion_v1 \
        "${NPU_RUNTIME_ARGS[@]}" \
        data.train_files="${dummy_train_path}" \
        data.val_files="${dummy_test_path}" \
        data.train_batch_size="${train_batch_size}" \
        data.max_prompt_length="${max_prompt_length}" \
        data.shuffle=False \
        actor_rollout_ref.model.algorithm=flow_grpo \
        actor_rollout_ref.model.path="${MODEL_PATH}" \
        actor_rollout_ref.model.tokenizer_path="${TOKENIZER_PATH}" \
        actor_rollout_ref.model.attn_backend="${ATTN_BACKEND}" \
        actor_rollout_ref.rollout.rollout_attn_backend="${ROLLOUT_ATTN_BACKEND}" \
        actor_rollout_ref.model.lora_rank=8 \
        actor_rollout_ref.model.lora_alpha=16 \
        actor_rollout_ref.model.target_modules=all-linear \
        actor_rollout_ref.actor.optim.lr=1e-4 \
        actor_rollout_ref.actor.optim.weight_decay=0.0001 \
        actor_rollout_ref.actor.ppo_mini_batch_size="${mini_bsz}" \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${micro_bsz_per_npu}" \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
        actor_rollout_ref.actor.fsdp_config.full_determinism=True \
        actor_rollout_ref.actor.fsdp_config.seed=42 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.04 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${micro_bsz_per_npu}" \
        actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
        actor_rollout_ref.rollout.name=vllm_omni \
        actor_rollout_ref.rollout.n="${n_resp_per_prompt}" \
        actor_rollout_ref.rollout.full_determinism=True \
        actor_rollout_ref.rollout.seed=42 \
        actor_rollout_ref.rollout.max_num_seqs=1 \
        actor_rollout_ref.rollout.step_execution=False \
        actor_rollout_ref.rollout.agent.num_workers=1 \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
        actor_rollout_ref.rollout.pipeline.height=256 \
        actor_rollout_ref.rollout.pipeline.width=256 \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.calculate_log_probs=True \
        actor_rollout_ref.rollout.pipeline.true_cfg_scale=4.0 \
        actor_rollout_ref.rollout.pipeline.max_sequence_length="${max_prompt_length}" \
        actor_rollout_ref.rollout.algo.noise_level=1.0 \
        actor_rollout_ref.rollout.algo.sde_type="sde" \
        actor_rollout_ref.rollout.algo.sde_window_size=2 \
        actor_rollout_ref.rollout.algo.sde_window_range="[0,4]" \
        actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
        actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${micro_bsz_per_npu}" \
        reward.num_workers=1 \
        reward.reward_model.enable=False \
        reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
        reward.custom_reward_function.name=_multi_reward_placeholder \
        reward.reward_manager.name=MultiVisualRewardManager \
        reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
        "+reward.reward_functions.jpeg.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility" \
        '+reward.reward_functions.jpeg.name=compute_score' \
        '+reward.reward_functions.jpeg.weight=1.0' \
        reward.aggregation=weighted_sum \
        trainer.logger='["console","file"]' \
        trainer.project_name=verl-test \
        trainer.experiment_name="flowgrpo-diffusion-v1-det-npu-${run_name}" \
        trainer.log_val_generations=0 \
        trainer.n_gpus_per_node="${NUM_NPUS}" \
        trainer.nnodes=1 \
        trainer.val_before_train=False \
        trainer.test_freq=-1 \
        trainer.save_freq=-1 \
        trainer.resume_mode=disable \
        trainer.total_training_steps=1 \
        trainer.use_v1=true \
        trainer.v1.trainer_mode=sync \
        ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH="${metrics_file}" \
        "$@"
}

run_once run1 "$@"
run_once run2 "$@"

python3 - "${SCRIPT_DIR}" "${OUTPUT_DIR}/run1.jsonl" "${OUTPUT_DIR}/run2.jsonl" <<'PY'
import math
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from check_diffusion_numerical_health import load_jsonl_metrics

run1 = load_jsonl_metrics(Path(sys.argv[2]))
run2 = load_jsonl_metrics(Path(sys.argv[3]))

assert 1 in run1 and 1 in run2, f"Missing step 1 metrics: run1={sorted(run1)}, run2={sorted(run2)}"
m1, m2 = run1[1], run2[1]

required_keys = (
    "actor/loss",
    "actor/grad_norm",
    "actor/kl_loss",
    "actor/ppo_kl",
    "critic/rewards/mean",
    "critic/rewards/min",
    "critic/rewards/max",
    "critic/rewards/std_mean",
    "critic/reward/jpeg/mean",
    "rollout_corr/rollout_log_ppl",
    "rollout_corr/training_log_ppl",
)
for key in required_keys:
    assert key in m1 and key in m2, f"Missing required metric {key!r}: run1={key in m1}, run2={key in m2}"
    assert isinstance(m1[key], float) and math.isfinite(m1[key]), f"Non-finite run1[{key!r}]={m1[key]!r}"
    assert isinstance(m2[key], float) and math.isfinite(m2[key]), f"Non-finite run2[{key!r}]={m2[key]!r}"

assert m1["actor/grad_norm"] > 0, f"Expected positive actor/grad_norm, got {m1['actor/grad_norm']}"
assert m1["critic/rewards/std_mean"] > 0, (
    f"Expected positive intra-group reward std_mean (diverse rollouts), got {m1['critic/rewards/std_mean']}"
)

# Compare every deterministic scalar metric (excluding timing/perf/memory counters).
skip_prefixes = ("timing_", "perf/", "memory/")
compared: list[str] = []
nonfinite: list[tuple[str, object, object]] = []
mismatches: list[tuple[str, object, object]] = []
for key in sorted(set(m1) | set(m2)):
    if key.startswith(skip_prefixes):
        continue
    v1, v2 = m1.get(key), m2.get(key)
    if isinstance(v1, float) or isinstance(v2, float):
        compared.append(key)
        if (isinstance(v1, float) and not math.isfinite(v1)) or (isinstance(v2, float) and not math.isfinite(v2)):
            nonfinite.append((key, v1, v2))
            continue
        if v1 != v2:
            mismatches.append((key, v1, v2))

assert compared, "No deterministic scalar metrics were compared."
assert not nonfinite, f"Non-finite deterministic scalar metrics: {nonfinite}"
assert not mismatches, f"Bitwise determinism mismatch across independent runs: {mismatches}"

print(
    f"PASS: FlowGRPO V1 Ascend full_determinism smoke matched bitwise across "
    f"{len(compared)} metrics (actor/loss={m1['actor/loss']!r}, "
    f"actor/grad_norm={m1['actor/grad_norm']!r}, "
    f"critic/rewards/mean={m1['critic/rewards/mean']!r}, "
    f"critic/rewards/std_mean={m1['critic/rewards/std_mean']!r})."
)
PY
