#!/usr/bin/env bash
# MAGI-2 482B MoE offline unprojected DMD2 distillation on 16x B300 (2 nodes x 8 GPUs).
#
# Phase 2 high-resolution / larger-batch launcher delegating to run_magi2_dmd2_8xb300.sh
# with 2-node FSDP2 defaults (720p 8s default clip geometry, global batch size 16).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NUM_GPUS=${NUM_GPUS:-8}
export NNODES=${NNODES:-2}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export VIDEO_WIDTH=${VIDEO_WIDTH:-1280}
export VIDEO_HEIGHT=${VIDEO_HEIGHT:-720}
export NUM_FRAMES=${NUM_FRAMES:-200}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-magi2_dmd2_720p_16xb300}
export OUTPUT_DIR=${OUTPUT_DIR:-${WORKSPACE:-$HOME}/checkpoints/magi2_dmd2_720p_16xb300}

exec bash "$SCRIPT_DIR/run_magi2_dmd2_8xb300.sh" "$@"
