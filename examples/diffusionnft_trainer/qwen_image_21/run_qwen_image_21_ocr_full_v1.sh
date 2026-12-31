#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_qwen_image_21_ocr_lora_v1.sh" \
    actor_rollout_ref.model.lora_rank=0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.rollout.n=2 \
    data.train_batch_size=4 \
    data.train_max_samples=7200 \
    data.seed="${QWEN21_SEED:-42}" \
    algorithm.timestep_fraction=0.1 \
    trainer.experiment_name=ocr_full_v1 \
    "$@"
