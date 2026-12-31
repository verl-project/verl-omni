#!/usr/bin/env bash

set -euo pipefail

NPU_SMOKE_CALLER_SCRIPT="${BASH_SOURCE[1]:-}"
if [[ -n "${NPU_SMOKE_CALLER_SCRIPT}" && "${NPU_SMOKE_CALLER_SCRIPT}" != /* ]]; then
    NPU_SMOKE_CALLER_SCRIPT="$(cd "$(dirname "${NPU_SMOKE_CALLER_SCRIPT}")" && pwd)/$(basename "${NPU_SMOKE_CALLER_SCRIPT}")"
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
pass() { echo "[PASS] $*"; }
fail() { echo "[FAIL] $*"; }
warn() { echo "[WARN] $*"; }
sep() { printf '%0.s-' {1..78}; echo; }

NPU_SMOKE_GROUP="${NPU_SMOKE_GROUP:?NPU_SMOKE_GROUP must be set}"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
if [[ -z "${LOG_DIR:-}" ]]; then
    NPU_SMOKE_LOG_ROOT="${REPO_ROOT}/logs/npu_smoke/${NPU_SMOKE_GROUP}"
    mkdir -p "${NPU_SMOKE_LOG_ROOT}"
    LOG_DIR="$(mktemp -d "${NPU_SMOKE_LOG_ROOT}/${TIMESTAMP}.XXXXXX")"
fi
mkdir -p "${LOG_DIR}"
SUMMARY_LOG="${LOG_DIR}/summary.log"

export PYTHONUNBUFFERED=1
export RAY_DEDUP_LOGS=0
export DEVICE_NAME=npu
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES-1}"
export VLLM_PLUGINS="${VLLM_PLUGINS:-ascend}"

if [[ "${LD_PRELOAD:-}" != *libjemalloc* ]]; then
    if [[ -z "${JEMALLOC_PATH:-}" ]] && ! JEMALLOC_PATH=$(ldconfig -p 2>/dev/null \
        | awk '/libjemalloc\.so/ && !path {path = $NF} END {print path}'); then
        JEMALLOC_PATH=
    fi
    if [[ -z "${JEMALLOC_PATH:-}" || ! -r "${JEMALLOC_PATH}" ]]; then
        fail "Unable to locate a readable jemalloc library for NPU smoke tests."
        exit 1
    fi
    export LD_PRELOAD="${JEMALLOC_PATH}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

log "NPU smoke tests will use jemalloc via LD_PRELOAD=${LD_PRELOAD}"

REQUESTED_NUM_NPUS="${NUM_NPUS:-8}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        -n|--num-npus)
            [[ $# -ge 2 ]] || { fail "Missing value for $1"; exit 2; }
            REQUESTED_NUM_NPUS="$2"
            shift 2
            ;;
        --num-npus=*)
            REQUESTED_NUM_NPUS="${1#*=}"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--num-npus N]"
            exit 0
            ;;
        *)
            fail "Unknown argument: $1"
            exit 2
            ;;
    esac
done

[[ "${REQUESTED_NUM_NPUS}" =~ ^[1-9][0-9]*$ ]] || {
    fail "Invalid --num-npus value '${REQUESTED_NUM_NPUS}'"
    exit 2
}
NUM_NPUS="${REQUESTED_NUM_NPUS}"
export NUM_NPUS

build_npu_device_list() {
    local devices=()
    local i
    for ((i = 0; i < $1; i++)); do
        devices+=("${i}")
    done
    local IFS=,
    echo "${devices[*]}"
}
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(build_npu_device_list "${NUM_NPUS}")}"

case "${NPU_SMOKE_SHARD_INDEX:-}" in
    ''|0|1) ;;
    *) fail "NPU_SMOKE_SHARD_INDEX must be unset, 0 or 1."; exit 2 ;;
esac

declare -a TEST_IDS=()
declare -a TEST_NAMES=()
declare -a TEST_RESULTS=()
declare -a TEST_DURATIONS=()
declare -a TEST_LOG_FILES=()

# Measured seconds per test id from the green shard summaries; ids without a row use the median.
declare -A NPU_SMOKE_TEST_WEIGHTS=(
    [0]=172 [3]=156 [4]=434 [5]=256 [6]=244 [7]=375 [11]=79 [12]=405 [13]=166 [14]=54
    [15]=109 [16]=37 [17]=417 [28]=173 [30]=38
    [18]=626 [19]=415 [20]=455 [21]=413 [22]=469 [23]=410 [24]=551 [29]=631
)
declare -a NPU_SMOKE_REGISTERED_IDS=()
declare -A NPU_SMOKE_SHARD_OF=()
NPU_SMOKE_PARTITIONED=0

npu_smoke_assign_shards() {
    [[ -n "${NPU_SMOKE_SHARD_INDEX:-}" && -n "${NPU_SMOKE_CALLER_SCRIPT}" && -r "${NPU_SMOKE_CALLER_SCRIPT}" ]] || return 0
    local id
    while read -r id; do
        NPU_SMOKE_REGISTERED_IDS+=("${id}")
    done < <(awk '/^run_test [0-9]+ / {print $2}' "${NPU_SMOKE_CALLER_SCRIPT}")
    [[ ${#NPU_SMOKE_REGISTERED_IDS[@]} -gt 0 ]] || return 0

    local -a sorted_weights=()
    mapfile -t sorted_weights < <(printf '%s\n' "${NPU_SMOKE_TEST_WEIGHTS[@]}" | sort -n)
    local default_weight="${sorted_weights[$(( ${#sorted_weights[@]} / 2 ))]}"
    local total0=0 total1=0
    local -a remaining=()
    for id in "${NPU_SMOKE_REGISTERED_IDS[@]}"; do
        if [[ "${id}" == 29 ]]; then
            NPU_SMOKE_SHARD_OF[29]=1
            total1=$((total1 + NPU_SMOKE_TEST_WEIGHTS[29]))
        else
            remaining+=("${id}")
        fi
    done
    local weight
    while read -r weight id; do
        if (( total0 <= total1 )); then
            NPU_SMOKE_SHARD_OF[${id}]=0
            total0=$((total0 + weight))
        else
            NPU_SMOKE_SHARD_OF[${id}]=1
            total1=$((total1 + weight))
        fi
    done < <(for id in "${remaining[@]}"; do
        printf '%s %s\n' "${NPU_SMOKE_TEST_WEIGHTS[$id]:-${default_weight}}" "${id}"
    done | sort -k1,1nr -k2,2n)
    NPU_SMOKE_PARTITIONED=1
}

npu_smoke_shard_of() {
    local id="$1"
    if [[ "${NPU_SMOKE_PARTITIONED}" == 1 && -v "NPU_SMOKE_SHARD_OF[$id]" ]]; then
        echo "${NPU_SMOKE_SHARD_OF[$id]}"
    else
        echo "$(( id % 2 ))"
    fi
}

npu_smoke_assign_shards

cleanup_runtime() {
    if [[ "${NPU_SMOKE_SKIP_GLOBAL_CLEANUP:-0}" == 1 ]]; then
        return
    fi
    ray stop --force || true
    pkill -TERM -f DiffusionWorker || true
    pkill -TERM -f VLLMWorker || true
    pkill -TERM -f vLLMOmniHttpServer || true
    sleep 5
    pkill -KILL -f DiffusionWorker || true
    pkill -KILL -f VLLMWorker || true
    pkill -KILL -f vLLMOmniHttpServer || true
    npu-smi info || true
}

run_test() {
    local id="$1"
    local name="$2"
    shift 2
    local logfile="${LOG_DIR}/test_${id}.log"

    if [[ -n "${NPU_SMOKE_SHARD_INDEX:-}" ]] && [[ "$(npu_smoke_shard_of "${id}")" != "${NPU_SMOKE_SHARD_INDEX}" ]]; then
        log "[${id}] Assigned to the other NPU smoke shard."
        return 0
    fi

    cleanup_runtime
    sep
    log "Starting  [${id}] ${name}"
    log "Command : $*"
    log "Log file: ${logfile}"
    sep

    local start_ts end_ts elapsed rc log_guard_status=0
    local -a statuses
    start_ts="$(date +%s)"
    set +e
    "$@" 2>&1 | tee "${logfile}"
    statuses=("${PIPESTATUS[@]}")
    set -e
    rc="${statuses[0]}"
    if [[ "${statuses[1]}" -ne 0 ]]; then
        fail "[${id}] Unable to write test log: tee exit=${statuses[1]}"
        [[ "${rc}" -ne 0 ]] || rc="${statuses[1]}"
    fi
    # The V1 agent loops log and absorb rollout-session errors, so exit 0 alone
    # does not prove a clean run; judge the log like the GPU smoke lib does.
    python3 "${REPO_ROOT}/tests/gpu_smoke/check_gpu_smoke_log.py" --log "${logfile}" || log_guard_status=$?

    end_ts="$(date +%s)"
    elapsed=$((end_ts - start_ts))
    TEST_IDS+=("${id}")
    TEST_NAMES+=("${name}")
    TEST_DURATIONS+=("${elapsed}s")
    TEST_LOG_FILES+=("${logfile}")
    if [[ "${log_guard_status}" -ne 0 ]]; then
        TEST_RESULTS+=("FAIL")
        fail "[${id}] ${name}  (${elapsed}s)  exit=${rc} log_guard=${log_guard_status}"
    elif [[ "${rc}" -eq 0 ]]; then
        TEST_RESULTS+=("PASS")
        pass "[${id}] ${name}  (${elapsed}s)"
    else
        TEST_RESULTS+=("FAIL")
        fail "[${id}] ${name}  (${elapsed}s)  exit=${rc}"
    fi

    return 0
}

print_summary() {
    sep | tee "${SUMMARY_LOG}"
    echo "  ${NPU_SMOKE_GROUP^^} NPU SMOKE TEST SUMMARY" | tee -a "${SUMMARY_LOG}"
    sep | tee -a "${SUMMARY_LOG}"

    local passed=0 failed=0 i result
    for i in "${!TEST_NAMES[@]}"; do
        result="${TEST_RESULTS[$i]}"
        case "${result}" in
            PASS) ((++passed)) ;;
            FAIL) ((++failed)) ;;
        esac
        printf "%-4s  %-7s  %-8s  %s\n"             "${TEST_IDS[$i]}" "${result}" "${TEST_DURATIONS[$i]}" "${TEST_NAMES[$i]}"             | tee -a "${SUMMARY_LOG}"
        if [[ "${result}" == "FAIL" ]]; then
            echo "            log: ${TEST_LOG_FILES[$i]}" | tee -a "${SUMMARY_LOG}"
        fi
    done

    sep | tee -a "${SUMMARY_LOG}"
    echo "Passed: ${passed}" | tee -a "${SUMMARY_LOG}"
    echo "Failed: ${failed}" | tee -a "${SUMMARY_LOG}"
    echo "Logs  : ${LOG_DIR}" | tee -a "${SUMMARY_LOG}"
    [[ "${passed}" -gt 0 ]] || { fail "No tests executed."; return 1; }
    [[ "${failed}" -eq 0 ]]
}

trap cleanup_runtime EXIT

print_header() {
    local shard_ids="all"
    if [[ -n "${NPU_SMOKE_SHARD_INDEX:-}" ]]; then
        if [[ ${#NPU_SMOKE_REGISTERED_IDS[@]} -eq 0 ]]; then
            shard_ids="per group"
        else
            shard_ids=""
            local id
            for id in "${NPU_SMOKE_REGISTERED_IDS[@]}"; do
                if [[ "$(npu_smoke_shard_of "${id}")" == "${NPU_SMOKE_SHARD_INDEX}" ]]; then
                    shard_ids+="${shard_ids:+ }${id}"
                fi
            done
            shard_ids="${shard_ids:-none}"
        fi
    fi
    sep
    echo "  verl-omni NPU Smoke Test: ${NPU_SMOKE_GROUP}"
    echo "  Date      : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  Repo root : ${REPO_ROOT}"
    echo "  Log dir   : ${LOG_DIR}"
    echo "  NUM_NPUS  : ${NUM_NPUS}"
    echo "  Shard     : ${NPU_SMOKE_SHARD_INDEX:-all}"
    echo "  Shard ids : ${shard_ids}"
    echo "  ASCEND_RT_VISIBLE_DEVICES : ${ASCEND_RT_VISIBLE_DEVICES}"
    sep
}
