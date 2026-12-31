#!/usr/bin/env bash
# MiniCPM-o 4.5 streaming duplex GRPO e2e smoke: tiny random checkpoint, two steps.
#
# Drives the real recipe (examples/grpo_trainer/minicpm_o/duplex_grpo/
# run_minicpmo_4_5_duplex_grpo_lora_v1.sh) with env knobs and trailing
# smoke-scale overrides, then asserts on the train log: the step count, the
# per-axis reward columns, the advantage-gate shares, the KL column and the
# weight-sync timing. Coverage is structural — the random-weights policy's
# reward accuracy is not a gate (it speaks on nearly every unit, which trips
# the speak-ratio band by construction).
#
# Requires: verl, verl-omni, vllm-omni with duplex action capture, soundfile, torchaudio.
#
# Override via env: NUM_GPUS, MODEL_PATH, DATA_DIR, OUTPUT_DIR, WORK_DIR, PYTHON_BIN,
# NUM_AGENT_WORKERS, TOTAL_TRAINING_STEPS

set -xeuo pipefail

export NCCL_IB_DISABLE=1
export CPATH=/usr/include${CPATH:+:${CPATH}}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RECIPE="${REPO_ROOT}/examples/grpo_trainer/minicpm_o/duplex_grpo/run_minicpmo_4_5_duplex_grpo_lora_v1.sh"

NUM_GPUS="${NUM_GPUS:-2}"
[[ "${NUM_GPUS}" =~ ^[0-9]+$ && "${NUM_GPUS}" -ge 2 ]] || {
    echo "MiniCPM-o duplex smoke requires at least two GPUs (rollout TP=2)" >&2
    exit 2
}
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/minicpmo_duplex_grpo_smoke_${USER:-user}_$$}"
MODEL_PATH="${MODEL_PATH:-${WORK_DIR}/tiny-random/MiniCPM-o-4_5}"
DATA_DIR="${DATA_DIR:-${WORK_DIR}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORK_DIR}/output}"
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-2}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2}"
EXPECTED_TRAINING_STEPS="${TOTAL_TRAINING_STEPS}"
for arg in "$@"; do
    case "${arg}" in
        trainer.total_training_steps=*|+trainer.total_training_steps=*|++trainer.total_training_steps=*)
            EXPECTED_TRAINING_STEPS="${arg#*=}"
            ;;
    esac
done
mkdir -p "${WORK_DIR}" "${OUTPUT_DIR}"

# The duplex runtime embeds the checkpoint's bundled reference clip in every
# audio session, so the tiny checkpoint carries it too.
"${PYTHON_BIN}" "${REPO_ROOT}/tests/special_e2e/build_minicpmo_tiny_random.py" \
    --output-dir "${MODEL_PATH}" --with-ref-audio --force

"${PYTHON_BIN}" "${REPO_ROOT}/tests/special_e2e/create_dummy_minicpmo_duplex_episodes.py" \
    --output-dir "${DATA_DIR}"

# Smoke-scale overrides over the recipe: batch 4 x n=2 (8 episodes per step),
# one micro-batch per GPU, LoRA r=8, no validation. Everything else — TP=2,
# max_model_len=8192, gpu_memory_utilization=0.35, stage_init_timeout=1800,
# duplex_pg_tokens=control, max_sessions_per_worker=4 — is the recipe's.
MODEL_PATH="${MODEL_PATH}" \
TRAIN_FILE="${DATA_DIR}/train.parquet" \
VAL_FILE="${DATA_DIR}/val.parquet" \
OUTPUT_DIR="${OUTPUT_DIR}" \
NUM_GPUS="${NUM_GPUS}" \
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS}" \
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS}" \
TEST_FREQ=-1 \
SAVE_FREQ=-1 \
RESUME_MODE=disable \
PYTHON_BIN="${PYTHON_BIN}" \
bash "${RECIPE}" \
    data.train_batch_size=4 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    trainer.val_before_train=false \
    "$@"

TRAIN_LOG="${OUTPUT_DIR}/train.log"
[[ -f "${TRAIN_LOG}" ]] || { echo "Missing train log: ${TRAIN_LOG}" >&2; exit 1; }
if grep -q "CUDA out of memory" "${TRAIN_LOG}"; then
    echo "CUDA out of memory in ${TRAIN_LOG}" >&2
    exit 1
fi
if grep -q "Traceback" "${TRAIN_LOG}"; then
    echo "Traceback in ${TRAIN_LOG}" >&2
    exit 1
fi

# Positive assertions on the trainer's step metrics. The random policy speaks on
# nearly every unit, so an axis latency can be inf for a whole step and the
# trainer logs the column's `<key>_never_share` companion instead of its mean;
# each axis counts as measured when either form appears. WEIGHT_SYNC_PATTERN
# is the trainer's own timing metric for the weight sync — confirm it on the
# first CI run.
"${PYTHON_BIN}" - "${TRAIN_LOG}" "${EXPECTED_TRAINING_STEPS}" <<'PY'
import math
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
total_steps = int(sys.argv[2])
WEIGHT_SYNC_PATTERN = "timing_s/update_weights"


def values(key: str) -> list[float]:
    pattern = rf"{re.escape(key)}:(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|inf|nan|-inf)"
    return [float(value) for value in re.findall(pattern, text)]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def require_finite_column(key: str, *, at_most: float | None = None, below: float | None = None) -> None:
    measured = values(key)
    require(measured, f"Expected {key} in the train log, observed none")
    require(all(math.isfinite(value) for value in measured), f"Expected finite {key}, observed {measured!r}")
    if at_most is not None:
        require(max(measured) <= at_most, f"Expected {key} <= {at_most}, observed {measured!r}")
    if below is not None:
        require(max(measured) < below, f"Expected {key} < {below}, observed {measured!r}")


steps = [int(step) for step in re.findall(r"training/global_step:(\d+)(?!\d)", text)]
require(steps and max(steps) == total_steps, f"Expected training/global_step to reach exactly {total_steps}, observed {steps!r}")
require(len(set(steps)) == total_steps, f"Expected {total_steps} distinct steps, observed {sorted(set(steps))!r}")

for key in ("reward/duplex_pause_spoken_share", "reward/duplex_turn_latency_s", "reward/duplex_yield_latency_s"):
    require(values(key) or values(f"{key}_never_share"), f"Expected the scorer to measure {key}, observed neither form")
    require(all(math.isfinite(value) for value in values(key)), f"Expected finite {key}, observed {values(key)!r}")
for key in ("reward/duplex_speak_ratio", "reward/duplex_silence_share", "reward/duplex_episode_failed", "actor/kl_loss"):
    require_finite_column(key)
# Degenerate episodes are bounded, not forbidden: engine-injected silence on a
# slow box drops a pacing-corrupted episode, but not every one of them.
require_finite_column("reward/duplex_pacing_corrupted", below=1.0)
require_finite_column("advantage/excluded_sample_share", at_most=0.25)
require(values(WEIGHT_SYNC_PATTERN), f"Expected the weight-sync metric {WEIGHT_SYNC_PATTERN} in the train log, observed none")
PY
echo "MiniCPM-o 4.5 duplex GRPO e2e smoke passed; artifacts: ${WORK_DIR}"
