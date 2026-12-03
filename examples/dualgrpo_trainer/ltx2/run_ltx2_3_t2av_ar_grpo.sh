#!/usr/bin/env bash
# LTX-2.3 AR-only full-weight DualGRPO (no LoRA).
# Isolates EXP_NAME/OUTPUT_DIR from the LoRA recipe so resume_mode=auto cannot
# load a PEFT checkpoint into a full-weight Gemma module.
set -euo pipefail

export NUM_GPUS="${NUM_GPUS:-8}"
export LTX_TASK="${LTX_TASK:-t2av}"
export LTX_FREEZE_DIFFUSION="${LTX_FREEZE_DIFFUSION:-true}"
# Force the full-weight experiment name; do not inherit a LoRA EXP_NAME.
export EXP_NAME=ltx2_3_t2av_ar_grpo
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/${EXP_NAME}}"
# Rebind if a LoRA recipe directory was inherited from the environment.
if [[ "$OUTPUT_DIR" == *ar_lora_grpo* ]]; then
    export OUTPUT_DIR="outputs/${EXP_NAME}"
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$SCRIPT_DIR/run_ltx2_3_t2av_ar_lora_grpo.sh" \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.model.target_modules=[] \
    actor_rollout_ref.model.ar.target_modules=[] \
    actor_rollout_ref.model.lora.merge=False \
    actor_rollout_ref.model.ar.optim.lr=2e-6 \
    "$@"
