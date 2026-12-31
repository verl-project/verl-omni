#!/usr/bin/env bash
set -euo pipefail

export TORCH_COMPILE_DISABLE=1
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy

# OFFLINE_DPO_TRAIN_PATH and OFFLINE_DPO_TEST_PATH select the pair parquet files.
# Default guidance requires negative prompt embeddings from prepare_offline_dpo.py.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/run_sd35_medium_offline_dpo_lora.sh" \
    trainer.device=npu \
    actor_rollout_ref.model.attn_backend=_native_npu \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    trainer.logger='["console", "tensorboard"]' \
    "$@"
