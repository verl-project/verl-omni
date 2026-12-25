#!/usr/bin/env bash
# CI reserves eight accelerators; this recipe uses four for actor/rollout and two for reward.
# Reference: examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh
set -xeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)

DEVICE=${DEVICE:-auto}
if [ "${DEVICE}" = "auto" ]; then
    if command -v npu-smi >/dev/null 2>&1 && npu-smi info >/dev/null 2>&1; then
        DEVICE=npu
    elif command -v nvidia-smi >/dev/null 2>&1; then
        DEVICE=gpu
    else
        echo "No accelerator detected (npu-smi/nvidia-smi unavailable); set DEVICE=gpu or DEVICE=npu explicitly." >&2
        exit 1
    fi
fi
case "${DEVICE}" in
    gpu|cuda) DEVICE=gpu; TRAINER_DEVICE=cuda ;;
    npu) TRAINER_DEVICE=npu ;;
    *)
        echo "Unsupported DEVICE=${DEVICE} (expected gpu|cuda|npu|auto)." >&2
        exit 1
        ;;
esac

if [ "${DEVICE}" = "npu" ]; then
    export DEVICE_NAME=npu
    export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}
    export VERL_DATAPROTO_SERIALIZATION_METHOD=${VERL_DATAPROTO_SERIALIZATION_METHOD:-numpy}
    # Same env hardening as tests/npu_smoke/lib_npu_smoke.sh (from #818): pin the
    # Ascend vLLM plugin so every reward subprocess selects the Ascend platform, and
    # preload jemalloc before ModelConfig / Ray / any vLLM process to avoid the aarch64
    # glibc heap corruption ("corrupted size vs. prev_size", issue #791) at teardown.
    export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend}"
    if [[ "${LD_PRELOAD:-}" != *libjemalloc* ]]; then
        if [[ -z "${JEMALLOC_PATH:-}" ]] && ! JEMALLOC_PATH=$(ldconfig -p 2>/dev/null \
            | awk '/libjemalloc\.so/ && !path {path = $NF} END {print path}'); then
            JEMALLOC_PATH=
        fi
        if [[ -z "${JEMALLOC_PATH:-}" || ! -r "${JEMALLOC_PATH}" ]]; then
            echo "Unable to locate a readable jemalloc library for the NPU reward path." >&2
            exit 1
        fi
        export LD_PRELOAD="${JEMALLOC_PATH}${LD_PRELOAD:+:${LD_PRELOAD}}"
    fi
    ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
    set +u
    # shellcheck disable=SC1091
    source "${ASCEND_HOME_PATH}/set_env.sh"
    # shellcheck disable=SC1091
    source /usr/local/Ascend/nnal/atb/set_env.sh
    set -u
    echo "===== Ascend environment after source ====="
    ascend_env="$(
        {
            env | LC_ALL=C sort | grep -F "/usr/local/Ascend/" || true
            env | LC_ALL=C sort | grep -E "^(ASCEND|ATB|HCCL|NPU|DEVICE_|RANK_TABLE|RAY_EXPERIMENTAL_NOSET_ASCEND)" || true
        } | LC_ALL=C sort -u
    )"
    if [[ -n "${ascend_env}" ]]; then
        printf "%s\n" "${ascend_env}"
    else
        echo "No Ascend/NPU environment entries were found."
    fi
    if command -v npu-smi >/dev/null 2>&1; then
        npu-smi info || true
    fi
    echo "======================================"
    if [ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        NUM_NPUS=${NUM_NPUS:-8}
        npu_list=""
        for ((i = 0; i < NUM_NPUS; i++)); do
            npu_list="${npu_list:+${npu_list},}${i}"
        done
        export ASCEND_RT_VISIBLE_DEVICES="${npu_list}"
    fi
else
    export FLASHINFER_DISABLE_VERSION_CHECK=1
fi

WORKSPACE=${OCR_WORKSPACE:-${WORKSPACE:-$HOME}}
NUM_GPUS_ACTOR_ROLLOUT=${NUM_GPUS_ACTOR_ROLLOUT:-4}
NUM_GPUS_REWARD=${NUM_GPUS_REWARD:-2}
REQUIRED_GPUS=${REQUIRED_GPUS:-$((NUM_GPUS_ACTOR_ROLLOUT + NUM_GPUS_REWARD))}
ROLLOUT_TP=${ROLLOUT_TP:-2}
REWARD_TP=${REWARD_TP:-2}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-100}
# Follow a forwarded `trainer.total_training_steps=` Hydra override (Hydra keeps the
# last occurrence, and "$@" is appended after our own trainer arg). Gates derived from
# TOTAL_TRAIN_STEPS must follow it, otherwise a shortened smoke run such as
# `run_l4_convergence.sh <case> -- trainer.total_training_steps=10` fails the
# min_train_steps and val-step gates by construction. An explicit MIN_TRAIN_STEPS
# still wins below.
for _arg in "$@"; do
    case "${_arg}" in
        trainer.total_training_steps=*) TOTAL_TRAIN_STEPS=${_arg#*=} ;;
    esac
done
TEST_FREQ=${TEST_FREQ:-20}
IMAGE_RESOLUTION=${IMAGE_RESOLUTION:-384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
ROLLOUT_N=${ROLLOUT_N:-16}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
PPO_MICRO_BATCH_SIZE=${PPO_MICRO_BATCH_SIZE:-4}
LOG_PROB_MICRO_BATCH_SIZE=${LOG_PROB_MICRO_BATCH_SIZE:-4}
REWARD_GPU_MEMORY_UTILIZATION=${REWARD_GPU_MEMORY_UTILIZATION:-0.85}
OCR_JUDGE_RESPONSE_LENGTH=${OCR_JUDGE_RESPONSE_LENGTH:-256}
OCR_JUDGE_TEMPERATURE=${OCR_JUDGE_TEMPERATURE:-0.0}
OCR_JUDGE_TOP_P=${OCR_JUDGE_TOP_P:-1.0}
OCR_JUDGE_SEED=${OCR_JUDGE_SEED:-42}

MODEL_PATH=${MODEL_PATH:-stabilityai/stable-diffusion-3.5-medium}
REWARD_MODEL_PATH=${REWARD_MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}
OCR_RAW_DIR=${OCR_RAW_DIR:-${WORKSPACE}/data/ocr}
OCR_DATA_DIR=${OCR_DATA_DIR:-${OCR_RAW_DIR}/sd3}
TRAIN_FILES=${TRAIN_FILES:-${OCR_DATA_DIR}/train.parquet}
VAL_FILES=${VAL_FILES:-${OCR_DATA_DIR}/test.parquet}

ENGINE=vllm_omni
REWARD_ENGINE=vllm
if [ "${DEVICE}" = "npu" ]; then
    ATTN_BACKEND=${ATTN_BACKEND:-_native_npu}
else
    ATTN_BACKEND=${ATTN_BACKEND:-native}
fi
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
CUSTOM_CHAT_TEMPLATE='{% for message in messages %}{% if message['\''role'\''] == '\''user'\'' %}{{ message['\''content'\''] }}{% endif %}{% endfor %}'

if [ "${DEVICE}" = "npu" ]; then
    L4_TEST_CASE=${L4_TEST_CASE:-sd35_medium_ocr_lora_v1_npu}
else
    L4_TEST_CASE=${L4_TEST_CASE:-sd35_medium_ocr_lora_v1}
fi
OUTPUT_ROOT=${OUTPUT_ROOT:-${SCRIPT_DIR}/../outputs/l4_convergence}
CASE_DIR=${CASE_DIR:-${OUTPUT_ROOT}/${L4_TEST_CASE}}
LOG_DIR=${LOG_DIR:-${OUTPUT_ROOT}/logs/${L4_TEST_CASE}}
CONSOLE_LOG=${CONSOLE_LOG:-${LOG_DIR}/sd35_medium_ocr_lora_v1.log}
L4_METRICS_JSONL=${L4_METRICS_JSONL:-${CASE_DIR}/metrics.jsonl}
L4_REPORT_JSON=${L4_REPORT_JSON:-${CASE_DIR}/report.json}

SKIP_STEPS=${SKIP_STEPS:-2}
MIN_TRAIN_STEPS=${MIN_TRAIN_STEPS:-${TOTAL_TRAIN_STEPS}}
ROLLOUT_PROB_DIFF_MEAN_MAX=${ROLLOUT_PROB_DIFF_MEAN_MAX:-1e-4}
VAL_REWARD_MIN=${VAL_REWARD_MIN:-0.8}

count_visible_devices() {
    if [ "${DEVICE}" = "npu" ]; then
        if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
            local csv="${ASCEND_RT_VISIBLE_DEVICES// /}"
            if [[ -z "${csv}" ]]; then
                echo 0
                return
            fi
            local IFS=,
            local -a ids=(${csv})
            echo "${#ids[@]}"
            return
        fi
        # Fallback: count Ascend device nodes (/dev/davinci0..N, excluding the manager).
        local -a nodes
        shopt -s nullglob
        nodes=(/dev/davinci[0-9]*)
        echo "${#nodes[@]}"
        return
    fi
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        local csv="${CUDA_VISIBLE_DEVICES// /}"
        if [[ -z "${csv}" ]]; then
            echo 0
            return
        fi
        local IFS=,
        local -a ids=(${csv})
        echo "${#ids[@]}"
        return
    fi
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo 0
        return
    fi
    local n
    n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c . || true)
    echo "${n:-0}"
}

print_l4_thresholds() {
    cat <<EOF
================================================================================
[L4] sd35_medium_ocr_lora_v1 precision gates
================================================================================
  Device                   : ${DEVICE}
  Accelerators required    : ${REQUIRED_GPUS} (${NUM_GPUS_ACTOR_ROLLOUT} actor+rollout + ${NUM_GPUS_REWARD} reward)
  Rollout TP / Reward TP  : ${ROLLOUT_TP} / ${REWARD_TP}
  Train batch / rollout.n : ${TRAIN_BATCH_SIZE} / ${ROLLOUT_N}
  PPO mini / micro         : ${PPO_MINI_BATCH_SIZE} / ${PPO_MICRO_BATCH_SIZE}
  max_num_seqs            : ${MAX_NUM_SEQS}
  FSDP offload            : param + optimizer enabled
  Training steps (gate)   : ${MIN_TRAIN_STEPS}
  Warmup skip steps       : ${SKIP_STEPS} (gates apply to steps > ${SKIP_STEPS})
  Train-infer gap metric  : training/rollout_probs_diff_mean
                            or rollout_corr/logprob_abs_diff_mean
  Train-infer gap cap     : ${ROLLOUT_PROB_DIFF_MEAN_MAX} (every post-warmup step must be <= cap)
  Grad norm gate          : actor/grad_norm must be finite (no NaN/Inf)
  Val reward gate         : val-core/*/reward/mean@* at step ${MIN_TRAIN_STEPS}
  Val reward floor        : ${VAL_REWARD_MIN}
  Recorded only (no gate) : perf/time_per_step, timing_s/*, perf/throughput
================================================================================
EOF
}

if [ "${TRAIN_BATCH_SIZE}" -lt "${PPO_MINI_BATCH_SIZE}" ] || [ $((TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE)) -ne 0 ]; then
    echo "TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE} must be >= and divisible by PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE}." >&2
    exit 1
fi

VISIBLE_DEVICES=$(count_visible_devices)
if [[ "${VISIBLE_DEVICES}" -lt "${REQUIRED_GPUS}" ]]; then
    echo "L4 SD3.5 OCR LoRA v1 requires at least ${REQUIRED_GPUS} ${DEVICE} accelerators (visible=${VISIBLE_DEVICES})." >&2
    exit 1
fi

if [ ! -f "${TRAIN_FILES}" ] || [ ! -f "${VAL_FILES}" ]; then
    if [ -f "${OCR_RAW_DIR}/train.txt" ] && [ -f "${OCR_RAW_DIR}/test.txt" ]; then
        echo "OCR parquet missing under ${OCR_DATA_DIR}; converting ${OCR_RAW_DIR}/{train,test}.txt ..."
        mkdir -p "${OCR_DATA_DIR}"
        python3 "${REPO_ROOT}/examples/flowgrpo_trainer/data_process/sd3_ocr.py" \
            --input_dir "${OCR_RAW_DIR}" \
            --output_dir "${OCR_DATA_DIR}"
    fi
fi
if [ ! -f "${TRAIN_FILES}" ] || [ ! -f "${VAL_FILES}" ]; then
    echo "Missing OCR parquet under ${OCR_DATA_DIR} (train=${TRAIN_FILES}, val=${VAL_FILES})." >&2
    echo "Prepare data with: python3 examples/flowgrpo_trainer/data_process/sd3_ocr.py --input_dir \${OCR_RAW_DIR:-${WORKSPACE}/data/ocr} --output_dir ${OCR_DATA_DIR}" >&2
    exit 1
fi

# Ascend's model inspection has crashed with glibc heap corruption. Exercise
# the Qwen2.5-VL reward import path before training so the error is not hidden
# behind reward-server startup. Repeat the checks because the crash is intermittent.
DIAG_ROUNDS=${DIAG_ROUNDS:-3}

diag_python() {
    local label="$1" expr="$2" i
    for ((i = 1; i <= DIAG_ROUNDS; i++)); do
        if ! python3 -c "${expr}" 2>&1; then
            echo "[DIAG] FAIL: ${label} (round ${i}/${DIAG_ROUNDS})" >&2
            return 1
        fi
    done
    echo "[DIAG] PASS: ${label} (${DIAG_ROUNDS}/${DIAG_ROUNDS} rounds)"
}

DIAG_FAILED=0
echo "===== vLLM reward-path preflight diagnostics (rounds=${DIAG_ROUNDS}) ====="
python3 -m pip list 2>/dev/null | grep -Ei 'vllm|torch|ascend|cann|pyarrow' || true
ldd --version 2>/dev/null | head -1 || true

set +e
diag_python "A: import vllm (pulls in vllm-ascend plugin)" \
    "import vllm; print('import vllm OK')" || DIAG_FAILED=1
diag_python "B: ModelConfig for Qwen2.5-VL reward model (triggers the exact CI inspection subprocess)" \
    "from vllm.config import ModelConfig; ModelConfig(model='${REWARD_MODEL_PATH}'); print('ModelConfig(inspect) OK')" || DIAG_FAILED=1
diag_python "C: import vllm.model_executor.models.qwen2_5_vl (reward model class)" \
    "import vllm.model_executor.models.qwen2_5_vl; print('import qwen2_5_vl OK')" || DIAG_FAILED=1
# Control only: the reward path needs qwen2_5_vl, not qwen3_vl, and a GPU vllm
# build may not ship qwen3_vl at all — report it, never fail on it.
if ! diag_python "D: control import vllm.model_executor.models.qwen3_vl" \
    "import vllm.model_executor.models.qwen3_vl; print('import qwen3_vl OK')"; then
    echo "[DIAG] WARN: control import qwen3_vl failed (informational; not part of the reward path)." >&2
fi
set -e

if [[ "${DIAG_FAILED}" -ne 0 ]]; then
    cat >&2 <<'EOF'
[DIAG] ====================================================================
[DIAG] vLLM reward-path preflight FAILED: the container's native dependency
[DIAG] stack (vllm / vllm-ascend / torch-npu) cannot import the Qwen2.5-VL
[DIAG] model class. Training would fail at reward-server startup anyway.
[DIAG] This is an environment/dependency-level issue, not data or verl-omni
[DIAG] code. For a sharper repro on the runner, try:
[DIAG]   MALLOC_CHECK_=3 MALLOC_PERTURB_=165 python3 -c \
[DIAG]     "import vllm.model_executor.models.qwen2_5_vl"
[DIAG] ====================================================================
EOF
    exit 1
fi

if [ ! -e "${MODEL_PATH}" ] && [[ "${MODEL_PATH}" == /* ]]; then
    echo "Missing policy weights at ${MODEL_PATH}." >&2
    exit 1
fi
if [ ! -e "${REWARD_MODEL_PATH}" ] && [[ "${REWARD_MODEL_PATH}" == /* ]]; then
    echo "Missing reward weights at ${REWARD_MODEL_PATH}." >&2
    exit 1
fi

if [ $((NUM_GPUS_ACTOR_ROLLOUT % ROLLOUT_TP)) -ne 0 ]; then
    echo "NUM_GPUS_ACTOR_ROLLOUT=${NUM_GPUS_ACTOR_ROLLOUT} must be divisible by ROLLOUT_TP=${ROLLOUT_TP}." >&2
    exit 1
fi
if [ $((NUM_GPUS_REWARD % REWARD_TP)) -ne 0 ]; then
    echo "NUM_GPUS_REWARD=${NUM_GPUS_REWARD} must be divisible by REWARD_TP=${REWARD_TP}." >&2
    exit 1
fi

export PYTHONHASHSEED=${PYTHONHASHSEED:-42}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export L4_METRICS_JSONL

print_l4_thresholds

rm -rf "${CASE_DIR}"
mkdir -p "${CASE_DIR}" "${LOG_DIR}"

set +e
python3 "${SCRIPT_DIR}/run.py" \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.val_max_samples=32 \
    data.max_prompt_length=512 \
    data.truncation=error \
    data.shuffle=false \
    data.seed=42 \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.custom_chat_template="\"${CUSTOM_CHAT_TEMPLATE}\"" \
    'actor_rollout_ref.model.extra_tokenizers={clip: {path: tokenizer, max_length: 77}, t5: {path: tokenizer_3, max_length: 256}}' \
    actor_rollout_ref.model.attn_backend="${ATTN_BACKEND}" \
    actor_rollout_ref.rollout.rollout_attn_backend="${ROLLOUT_ATTN_BACKEND}" \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out']" \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.seed=42 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.name="${ENGINE}" \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS_ACTOR_ROLLOUT / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.pipeline.height="${IMAGE_RESOLUTION}" \
    actor_rollout_ref.rollout.pipeline.width="${IMAGE_RESOLUTION}" \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.max_prompt_embed_length=333 \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    actor_rollout_ref.rollout.algo.sde_type="cps" \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,5]" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs="${MAX_NUM_SEQS}" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=28 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="${LOG_PROB_MICRO_BATCH_SIZE}" \
    reward.num_workers=$((NUM_GPUS_REWARD / REWARD_TP)) \
    reward.reward_model.enable=False \
    reward.reward_model.enable_resource_pool=True \
    reward.reward_model.nnodes=1 \
    reward.reward_model.n_gpus_per_node="${NUM_GPUS_REWARD}" \
    reward.reward_manager.name=MultiVisualRewardManager \
    +reward.models.ocr.backend=engine \
    +reward.models.ocr.offload=False \
    +reward.models.ocr.model_path="${REWARD_MODEL_PATH}" \
    +reward.models.ocr.n_gpus_per_node="${NUM_GPUS_REWARD}" \
    +reward.models.ocr.nnodes=1 \
    +reward.models.ocr.rollout.name="${REWARD_ENGINE}" \
    +reward.models.ocr.rollout.response_length="${OCR_JUDGE_RESPONSE_LENGTH}" \
    +reward.models.ocr.rollout.temperature="${OCR_JUDGE_TEMPERATURE}" \
    +reward.models.ocr.rollout.top_p="${OCR_JUDGE_TOP_P}" \
    +reward.models.ocr.rollout.seed="${OCR_JUDGE_SEED}" \
    +reward.models.ocr.rollout.full_determinism=True \
    +reward.models.ocr.rollout.gpu_memory_utilization="${REWARD_GPU_MEMORY_UTILIZATION}" \
    '+reward.models.ocr.rollout.engine_kwargs.vllm.limit_mm_per_prompt={image:1,video:0}' \
    +reward.models.ocr.rollout.tensor_model_parallel_size="${REWARD_TP}" \
    +reward.models.ocr.rollout.enforce_eager=False \
    +reward.scorers.ocr.path=pkg://verl_omni.utils.reward_score.genrm_ocr \
    +reward.scorers.ocr.name=compute_score_ocr \
    +reward.scorers.ocr.weight=1.0 \
    +reward.scorers.ocr.required=True \
    +reward.scorers.ocr.use_rollout_sampling_params=True \
    trainer.device="${TRAINER_DEVICE}" \
    trainer.logger=console \
    trainer.project_name=verl-l4 \
    trainer.experiment_name="${L4_TEST_CASE}" \
    trainer.log_val_generations=0 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node="${NUM_GPUS_ACTOR_ROLLOUT}" \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.resume_mode=disable \
    trainer.total_training_steps="${TOTAL_TRAIN_STEPS}" \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@" 2>&1 | tee "${CONSOLE_LOG}"
RUN_RC=${PIPESTATUS[0]}
set -e

# Exit 134 (SIGABRT) is tolerated only on NPU, where it is the known Ascend
# teardown abort (issue #791). On GPU any nonzero exit, including 134, is a real
# crash and must fail immediately instead of being deferred to the gates.
if [ "${RUN_RC}" -ne 0 ] && { [ "${RUN_RC}" -ne 134 ] || [ "${DEVICE}" != "npu" ]; }; then
    echo "Trainer failed with exit code ${RUN_RC}." >&2
    exit "${RUN_RC}"
fi
if [ "${RUN_RC}" -eq 134 ]; then
    echo "Trainer exit=134 (Ascend teardown abort); deferring success to collect_report gates." >&2
fi

python3 "${SCRIPT_DIR}/collect_report.py" \
    --metrics-jsonl "${L4_METRICS_JSONL}" \
    --log-file "${CONSOLE_LOG}" \
    --output "${L4_REPORT_JSON}" \
    --skip-steps "${SKIP_STEPS}" \
    --min-train-steps "${MIN_TRAIN_STEPS}" \
    --rollout-prob-diff-mean-max "${ROLLOUT_PROB_DIFF_MEAN_MAX}" \
    --val-reward-min "${VAL_REWARD_MIN}"

echo "L4 SD3.5 OCR LoRA v1 precision check passed."
