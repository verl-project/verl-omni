#!/usr/bin/env bash
# MiniCPM-o 4.5 talker OPD recipe LoRA e2e smoke (collocated sync, packed actor).
#
# Runs examples/opd_trainer/minicpm_o/run_talker_opd_lora.sh for two steps on a
# tiny random remote-code checkpoint that keeps the talker stage and on
# text-only dummy prompts. The frozen thinker answers on-policy, the talker
# speaks the answer, and the actor teacher-forces the codec frames through the
# packed talker forward (use_remove_padding=true, dynamic bsz). Only model size,
# batch, rollout lengths, LoRA rank and GPU count change; the recipe's wiring
# (two-stage vllm_omni pipeline, talker_codec_reward, GSPO + KL to the frozen
# reference) is what runs. Coverage is structural: a random model's reward is
# not a gate.
#
# Pass criteria, read from the trainer log: training/global_step reaches at
# least TOTAL_TRAIN_STEPS, and at least one talker micro-batch packed 2+ samples
# (the adapter's "MiniCPM-o talker micro-batch packed N samples" line) — only
# single-sample micro-batches would mean the packed path never ran.
#
# Requires: verl, verl-omni, vllm-omni, soundfile, torchaudio, Pillow; exactly
# 2 GPUs (TP=2 rollout, and two samples per actor GPU for the packing check).
#
# Override via env: NUM_GPUS, MODEL_PATH, DATA_DIR, OUTPUT_DIR, TOTAL_TRAIN_STEPS.
# Arguments are appended as Hydra overrides after the recipe's own.
set -xeuo pipefail

export NCCL_IB_DISABLE=1
export CPATH=/usr/include${CPATH:+:$CPATH}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

NUM_GPUS=${NUM_GPUS:-2}
if [[ "${NUM_GPUS}" -ne 2 ]]; then
    echo "The MiniCPM-o talker smoke needs exactly 2 GPUs (TP=2 rollout, two samples per actor GPU); got NUM_GPUS=${NUM_GPUS}." >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH=${MODEL_PATH:-${HOME}/models/tiny-random/MiniCPM-o-4_5-talker}
DATA_DIR=${DATA_DIR:-${HOME}/data/minicpmo_talker_smoke}
OUTPUT_DIR=${OUTPUT_DIR:-$(mktemp -d)}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-2}
mkdir -p "${OUTPUT_DIR}"

# The talker variant builds the TTS stage too (init_tts=true, shrunk tts_config).
python3 "${REPO_ROOT}/tests/special_e2e/build_minicpmo_tiny_random.py" \
    --variant talker --output-dir "${MODEL_PATH}" --force

# The trainer builds the val dataset at setup even with val_before_train=false,
# so the rebuild must trigger when either split is missing.
if [ ! -f "${DATA_DIR}/train.parquet" ] || [ ! -f "${DATA_DIR}/validation.parquet" ]; then
    python3 "${REPO_ROOT}/tests/special_e2e/create_dummy_minicpmo_talker_data.py" \
        --output-dir "${DATA_DIR}"
fi

# The recipe has no log sink of its own; tee its output so the pass criteria can
# be read back. With pipefail the trainer's exit status is the pipeline's. The
# engine budget covers the talker stage as well as the thinker: the conditioning
# span (up to response_length) + text_eos/audio_bos + the codec frames.
STUDENT_MODEL="${MODEL_PATH}" \
TRAIN_FILE="${DATA_DIR}/train.parquet" \
VAL_FILE="${DATA_DIR}/validation.parquet" \
bash "${REPO_ROOT}/examples/opd_trainer/minicpm_o/run_talker_opd_lora.sh" \
    data.train_batch_size=4 \
    data.max_prompt_length=256 \
    data.max_response_length=256 \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${NUM_GPUS}" \
    actor_rollout_ref.rollout.prompt_length=512 \
    actor_rollout_ref.rollout.response_length=256 \
    trainer.n_gpus_per_node="${NUM_GPUS}" \
    trainer.nnodes=1 \
    trainer.total_training_steps="${TOTAL_TRAIN_STEPS}" \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    "$@" 2>&1 | tee "${OUTPUT_DIR}/train.log"

python3 - "${OUTPUT_DIR}/train.log" "${TOTAL_TRAIN_STEPS}" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text()
expected = int(sys.argv[2])
steps = [int(step) for step in re.findall(r"training/global_step:(\d+)(?!\d)", text)]
if not steps or max(steps) < expected:
    raise SystemExit(f"Expected training/global_step to reach at least {expected}, observed {steps!r}")
packed = [int(count) for count in re.findall(r"MiniCPM-o talker micro-batch packed (\d+) samples", text)]
if not packed or max(packed) < 2:
    raise SystemExit(f"Expected a talker micro-batch with at least 2 packed samples, observed {packed!r}")
PY
echo "MiniCPM-o 4.5 talker OPD LoRA e2e smoke passed; log: ${OUTPUT_DIR}/train.log"
