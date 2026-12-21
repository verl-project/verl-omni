#!/usr/bin/env bash
# FlowGRPO diffusion e2e smoke test (minimal runtime), V1 sync trainer,
# vllm_omni rollout.
#
# Single pass covering:
#   parquet load -> vllm_omni rollout -> multi-reward (jpeg_compressibility rule
#   reward + vLLM OCR reward model, weighted sum) -> flow_grpo -> FSDP LoRA -> sync.
#
# Requires: vllm-omni, diffusers>=0.37,
#   tiny Qwen-Image at ~/models/tiny-random/Qwen-Image
#   tiny qwen3-vl  at ~/models/tiny-random/qwen3-vl
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Override via env: NUM_GPUS, MODEL_PATH, REWARD_MODEL_PATH, DATA_DIR, TOTAL_TRAIN_STEPS,
#                   TRAIN_FILES, VAL_FILES, STEP1_RATIO_TOL, STEP1_KL_TOL,
#                   STEP1_ROLLOUT_LOGPROB_DIFF_TOL, STEP1_ROLLOUT_KL_TOL
NUM_GPUS=${NUM_GPUS:-4}
MODEL_PATH=${MODEL_PATH:-${HOME}/models/tiny-random/Qwen-Image}
TOKENIZER_PATH=${TOKENIZER_PATH:-${MODEL_PATH}/tokenizer}
REWARD_MODEL_PATH=${REWARD_MODEL_PATH:-${HOME}/models/tiny-random/qwen3-vl}
REWARD_TP=${REWARD_TP:-1}
DATA_DIR=${DATA_DIR:-${HOME}/data/dummy_diffusion}
dummy_train_path=${TRAIN_FILES:-${DATA_DIR}/train.parquet}
dummy_test_path=${VAL_FILES:-${DATA_DIR}/test.parquet}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-2}
STEP1_RATIO_TOL=${STEP1_RATIO_TOL:-0.05}
STEP1_KL_TOL=${STEP1_KL_TOL:-0.05}
STEP1_ROLLOUT_LOGPROB_DIFF_TOL=${STEP1_ROLLOUT_LOGPROB_DIFF_TOL:-0.05}
STEP1_ROLLOUT_KL_TOL=${STEP1_ROLLOUT_KL_TOL:-0.05}

ENGINE=vllm_omni
max_prompt_length=256

# Smoke: pin local FLASH_ATTN (product default remains FLASH_ATTN_3_HUB).
# Use exit-code checks only — importing verl/vllm may print INFO lines on stdout.
if [[ -z "${ATTN_BACKEND:-}" || -z "${ROLLOUT_ATTN_BACKEND:-}" ]]; then
    if python3 -c 'from verl_omni.utils.diffusion_attention import fa_available; raise SystemExit(0 if fa_available() else 1)' >/dev/null 2>&1; then
        ATTN_BACKEND=${ATTN_BACKEND:-_flash_3_varlen_hub}
        ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-FLASH_ATTN}
    else
        ATTN_BACKEND=${ATTN_BACKEND:-native}
        ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
    fi
fi

# This helper runs nvidia-smi in a background loop during training and
# fails if any vLLMOmniHttpServer process appears.
_LEAK_FILE=$(mktemp)
_METRICS_FILE=$(mktemp)
_SMOKE_LOG=$(mktemp)
_LEAK_PID=""
cleanup_leak_monitor() {
    [[ -n "${_LEAK_PID}" ]] && kill "${_LEAK_PID}" 2>/dev/null || true
    rm -f "${_LEAK_FILE}" "${_METRICS_FILE}" "${_SMOKE_LOG}"
}
trap cleanup_leak_monitor EXIT

start_leak_monitor() {
    : > "${_LEAK_FILE}"
    while true; do
        if nvidia-smi -i 0 2>&1 | grep -q "vLLMOmniHttpServer"; then
            echo "LEAK" >> "${_LEAK_FILE}"
        fi
        sleep 1
    done &
    _LEAK_PID=$!
}

check_leak_monitor() {
    kill "${_LEAK_PID}" 2>/dev/null || true
    _LEAK_PID=""
    if grep -q "LEAK" "${_LEAK_FILE}" 2>/dev/null; then
        echo ""
        echo "FAIL: unexpected vLLMOmniHttpServer process(es) detected on GPU-0 —"
        ray stop --force 2>/dev/null || true
        exit 1
    fi
}

actor_gpus=${NUM_GPUS}
reward_gpus=${NUM_GPUS}
reward_args=(+reward.models.ocr.offload=True)
health_args=(--require-positive-grad-norm)
if [[ "${STREAMING_OCR:-0}" == 1 ]]; then
    if (( NUM_GPUS < 2 )); then
        echo "Streaming OCR needs separate actor and reward devices." >&2
        exit 2
    fi
    actor_gpus=$((NUM_GPUS / 2))
    reward_gpus=$((NUM_GPUS - actor_gpus))
    reward_args=(
        +reward.models.ocr.offload=False
        reward.reward_model.enable_resource_pool=True
        reward.reward_model.nnodes=1
        reward.reward_model.n_gpus_per_node=${reward_gpus}
        +reward.reward_functions.jpeg.required=True
    )
    health_args+=(--require-streaming-ocr)
fi

n_resp_per_prompt=2
micro_bsz_per_gpu=1
micro_bsz=$((micro_bsz_per_gpu * actor_gpus))
mini_bsz=${micro_bsz}
train_batch_size=$((mini_bsz * n_resp_per_prompt))

python3 tests/special_e2e/create_dummy_diffusion_data.py \
    --local_save_dir "${DATA_DIR}" \
    --train_size "${train_batch_size}" \
    --val_size 4

start_leak_monitor
VERL_FILE_LOGGER_PATH="${_METRICS_FILE}" python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="${dummy_train_path}" \
    data.val_files="${dummy_test_path}" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.tokenizer_path="${TOKENIZER_PATH}" \
    actor_rollout_ref.model.attn_backend=${ATTN_BACKEND} \
    actor_rollout_ref.rollout.rollout_attn_backend=${ROLLOUT_ATTN_BACKEND} \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.04 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=${ENGINE} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.pipeline.height=256 \
    actor_rollout_ref.rollout.pipeline.width=256 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=4.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=${max_prompt_length} \
    actor_rollout_ref.rollout.algo.noise_level=1.0 \
    actor_rollout_ref.rollout.algo.sde_type="sde" \
    actor_rollout_ref.rollout.algo.sde_window_size=2 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,4]" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    +reward.models.ocr.backend=engine \
    +reward.models.ocr.model_path="${REWARD_MODEL_PATH}" \
    +reward.models.ocr.n_gpus_per_node=${reward_gpus} \
    +reward.models.ocr.nnodes=1 \
    +reward.models.ocr.rollout.name=vllm \
    +reward.models.ocr.rollout.tensor_model_parallel_size=${REWARD_TP} \
    +reward.models.ocr.rollout.gpu_memory_utilization=0.4 \
    +reward.models.ocr.rollout.prompt_length=${max_prompt_length} \
    +reward.models.ocr.rollout.response_length=32 \
    "+reward.reward_functions.jpeg.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility" \
    '+reward.reward_functions.jpeg.name=compute_score' \
    '+reward.reward_functions.jpeg.weight=0.5' \
    "+reward.reward_functions.ocr.path=pkg://verl_omni.utils.reward_score.genrm_ocr" \
    '+reward.reward_functions.ocr.name=compute_score_ocr' \
    '+reward.reward_functions.ocr.weight=0.5' \
    '+reward.reward_functions.ocr.required=True' \
    '+reward.reward_functions.ocr.use_rollout_sampling_params=True' \
    reward.aggregation=weighted_sum \
    "${reward_args[@]}" \
    trainer.logger='["console","file"]' \
    trainer.project_name=verl-test \
    trainer.experiment_name=flowgrpo-diffusion-v1-sync-e2e \
    trainer.log_val_generations=0 \
    trainer.n_gpus_per_node=${actor_gpus} \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_training_steps=${TOTAL_TRAIN_STEPS} \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH="${_METRICS_FILE}" \
    "$@" 2>&1 | tee "${_SMOKE_LOG}"
check_leak_monitor

effective_train_steps="${TOTAL_TRAIN_STEPS}"
for arg in "$@"; do
    case "${arg}" in
        trainer.total_training_steps=*|+trainer.total_training_steps=*|++trainer.total_training_steps=*)
            effective_train_steps="${arg#*=}"
            ;;
    esac
done
if [[ ! "${effective_train_steps}" =~ ^[1-9][0-9]*$ ]]; then
    echo "FAIL: effective trainer.total_training_steps must be a positive integer, got '${effective_train_steps}'." >&2
    exit 2
fi

expected_steps=()
for ((step = 1; step <= effective_train_steps; step++)); do
    expected_steps+=("${step}")
done
python3 "${SCRIPT_DIR}/check_diffusion_numerical_health.py" \
    --jsonl "${_METRICS_FILE}" \
    --log "${_SMOKE_LOG}" \
    --steps "${expected_steps[@]}" \
    --step1-ratio-tol "${STEP1_RATIO_TOL}" \
    --step1-kl-tol "${STEP1_KL_TOL}" \
    --step1-rollout-logprob-diff-tol "${STEP1_ROLLOUT_LOGPROB_DIFF_TOL}" \
    --step1-rollout-kl-tol "${STEP1_ROLLOUT_KL_TOL}" \
    "${health_args[@]}"

echo "FlowGRPO diffusion e2e test passed (training and numerical health checks succeeded)."
