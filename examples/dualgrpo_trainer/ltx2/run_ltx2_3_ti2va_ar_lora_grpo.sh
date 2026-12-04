#!/usr/bin/env bash
# LTX-2.3 text-and-image-to-audio-video AR-only LoRA training.
set -euo pipefail

export LTX_TASK=ti2va
export LTX_FREEZE_DIFFUSION="${LTX_FREEZE_DIFFUSION:-true}"
export EXP_NAME=ltx2_3_ti2va_ar_lora_grpo
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/${EXP_NAME}}"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$SCRIPT_DIR/run_ltx2_3_t2av_ar_lora_grpo.sh" "$@"
