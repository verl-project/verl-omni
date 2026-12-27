#!/usr/bin/env bash
# Two-node NPU smoke for the Qwen3-Omni (omni) and Qwen-Image (diffusion) V1 trainers on a KubeRay RayJob.
#
# Runs as the RayJob driver on the head pod, which has no NPUs, and drives both worker nodes through the
# ambient Ray cluster (RAY_ADDRESS). It deliberately does not source tests/npu_smoke/lib_npu_smoke.sh:
# that library's cleanup_runtime would run `ray stop --force` and pkill, tearing down the RayJob's cluster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

NNODES=${NNODES:-2}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}
SHARED_CACHE_ROOT=${SHARED_CACHE_ROOT:-/root/.cache}
RUN_ROOT=${RUN_ROOT:?RUN_ROOT must point to a directory under the shared cache}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-2}
NODE_LOCAL_CACHE=/tmp/verl_omni_ci_cache

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

for value in "${NNODES}" "${NPUS_PER_NODE}"; do
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || {
        echo "NNODES and NPUS_PER_NODE must be positive integers, got NNODES=${NNODES} NPUS_PER_NODE=${NPUS_PER_NODE}" >&2
        exit 2
    }
done
case "${RUN_ROOT}" in
    "${SHARED_CACHE_ROOT}"/?*) ;;
    *)
        echo "RUN_ROOT=${RUN_ROOT} must be a subdirectory of SHARED_CACHE_ROOT=${SHARED_CACHE_ROOT} so every Ray node sees it" >&2
        exit 2
        ;;
esac

export NNODES NPUS_PER_NODE NUM_NPUS="${NPUS_PER_NODE}" TOTAL_TRAIN_STEPS
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export NPU_E2E_SKIP_DEVICE_COUNT_CHECK=1
unset HCCL_OP_EXPANSION_MODE

# Worker processes inherit the pod environment, never this shell; the workflow adds the same pairs to the
# RayJob container env and the preflight below asserts every worker sees them.
POD_ENV=(
    "HCCL_INTER_HCCS_DISABLE=TRUE"
    "HCCL_HOST_SOCKET_PORT_RANGE=30000-30999"
    "HCCL_NPU_SOCKET_PORT_RANGE=31000-31999"
    "HCCL_CONNECT_TIMEOUT=1500"
    "HCCL_EXEC_TIMEOUT=17340"
    "XDG_CACHE_HOME=${NODE_LOCAL_CACHE}"
    "TRITON_CACHE_DIR=${NODE_LOCAL_CACHE}/triton"
    "TORCH_EXTENSIONS_DIR=${NODE_LOCAL_CACHE}/torch_extensions"
    "ASCEND_CACHE_PATH=${NODE_LOCAL_CACHE}/ascend"
    "ACL_OP_COMPILER_CACHE_DIR=${NODE_LOCAL_CACHE}/acl"
    "HF_HOME=${NODE_LOCAL_CACHE}/huggingface"
    "RAY_DEDUP_LOGS=0"
    "PYTHONUNBUFFERED=1"
)
for pair in "${POD_ENV[@]}"; do
    export "${pair?}"
done
mkdir -p "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" "${ASCEND_CACHE_PATH}" "${ACL_OP_COMPILER_CACHE_DIR}" "${HF_HOME}"

if [[ "${LD_PRELOAD:-}" != *libjemalloc* ]]; then
    jemalloc_path="${JEMALLOC_PATH:-}"
    if [[ -z "${jemalloc_path}" ]] && command -v ldconfig >/dev/null 2>&1; then
        jemalloc_path="$(ldconfig -p | awk '/libjemalloc\.so/ && !path {path = $NF} END {print path}')"
    fi
    if [[ -n "${jemalloc_path}" && -r "${jemalloc_path}" ]]; then
        export LD_PRELOAD="${jemalloc_path}${LD_PRELOAD:+:${LD_PRELOAD}}"
        log "Using jemalloc via LD_PRELOAD=${LD_PRELOAD}"
    else
        log "libjemalloc not found; continuing without LD_PRELOAD"
    fi
fi

LOG_DIR="${RUN_ROOT}/logs"
mkdir -p "${LOG_DIR}" "${RUN_ROOT}/data/omni" "${RUN_ROOT}/data/flowgrpo" "${RUN_ROOT}/models"
touch "${RUN_ROOT}/shared_fs.marker"

preflight_args=(--nodes "${NNODES}" --npus-per-node "${NPUS_PER_NODE}" --run-root "${RUN_ROOT}" --work-repo "${REPO_ROOT}")
for pair in "${POD_ENV[@]}"; do
    preflight_args+=(--expect-env "${pair}")
done
python3 tests/npu_smoke/multinode/preflight_npu_multinode.py "${preflight_args[@]}"

python3 tests/special_e2e/build_qwen_image_tiny_random.py --output-dir "${RUN_ROOT}/models/Qwen-Image"

declare -a CASE_IDS=() CASE_NAMES=() CASE_RESULTS=() CASE_DURATIONS=()

run_case() {
    local id="$1" name="$2"
    shift 2
    local logfile="${LOG_DIR}/test_${id}.log"
    local probe_log="${LOG_DIR}/test_${id}.probe.json"
    local stop_file="${RUN_ROOT}/probe_${id}.stop"
    rm -f "${stop_file}"

    python3 tests/npu_smoke/multinode/actor_placement_probe.py \
        --actor-class WorkerDict --min-nodes "${NNODES}" --stop-file "${stop_file}" \
        >"${probe_log}" 2>&1 &
    local probe_pid=$!

    log "Starting [${id}] ${name}"
    local start_ts end_ts elapsed rc log_guard_rc=0 probe_rc=0
    local -a statuses
    start_ts="$(date +%s)"
    set +e
    "$@" 2>&1 | tee "${logfile}"
    statuses=("${PIPESTATUS[@]}")
    set -e
    rc="${statuses[0]}"
    touch "${stop_file}"
    wait "${probe_pid}" || probe_rc=$?
    python3 tests/gpu_smoke/check_gpu_smoke_log.py --log "${logfile}" || log_guard_rc=$?

    end_ts="$(date +%s)"
    elapsed=$((end_ts - start_ts))
    CASE_IDS+=("${id}")
    CASE_NAMES+=("${name}")
    CASE_DURATIONS+=("${elapsed}s")
    if [[ "${rc}" -eq 0 && "${probe_rc}" -eq 0 && "${log_guard_rc}" -eq 0 ]]; then
        CASE_RESULTS+=("PASS")
        echo "[PASS] [${id}] ${name} (${elapsed}s)"
    else
        CASE_RESULTS+=("FAIL")
        echo "[FAIL] [${id}] ${name} (${elapsed}s) exit=${rc} probe=${probe_rc} log_guard=${log_guard_rc}"
    fi
}

run_omni_case() {
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${RUN_ROOT}/data/omni" \
        bash tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh \
        "++trainer.nnodes=${NNODES}" \
        "++actor_rollout_ref.actor.fsdp_config.fsdp_size=${NPUS_PER_NODE}"
}

run_flowgrpo_case() {
    env DATA_DIR="${RUN_ROOT}/data/flowgrpo" MODEL_PATH="${RUN_ROOT}/models/Qwen-Image" \
        bash tests/special_e2e/run_flowgrpo_qwen_image_v1_npu.sh \
        "++trainer.nnodes=${NNODES}" \
        "++reward.reward_model.nnodes=${NNODES}" \
        "++reward.models.ocr.nnodes=${NNODES}" \
        "reward.num_workers=${NNODES}" \
        "actor_rollout_ref.rollout.agent.num_workers=${NNODES}" \
        "++actor_rollout_ref.actor.fsdp_config.fsdp_size=$((NPUS_PER_NODE / 2))"
}

run_case 1 "Qwen3-Omni Thinker GSPO V1 (${NNODES} nodes)" run_omni_case
run_case 2 "Qwen-Image FlowGRPO V1 (${NNODES} nodes)" run_flowgrpo_case

failed=0
for result in "${CASE_RESULTS[@]}"; do
    [[ "${result}" == PASS ]] || failed=$((failed + 1))
done
echo "Logs: ${LOG_DIR}"
(( failed == 0 )) || exit 1
