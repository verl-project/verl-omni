#!/usr/bin/env bash
# LTX-2.3 text-and-image-to-audio-video LoRA DualGRPO.
# Thin wrapper over the joint launcher with LTX_TASK=ti2va.
set -euo pipefail

export LTX_TASK=ti2va
export LTX_FREEZE_DIFFUSION="${LTX_FREEZE_DIFFUSION:-true}"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bash "$SCRIPT_DIR/run_ltx2_3_t2av_ar_lora_grpo.sh" "$@"
