#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
QWEN21_EDIT_MODE=1 exec bash "$script_dir/run_qwen_image_21_ocr_full_v1.sh" \
    data.train_max_samples=-1 \
    actor_rollout_ref.rollout.max_prompt_embed_length=4096 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=4096 \
    trainer.experiment_name=edit_full_v1 \
    "$@"
