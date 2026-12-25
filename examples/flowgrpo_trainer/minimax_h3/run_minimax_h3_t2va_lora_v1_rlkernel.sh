#!/usr/bin/env bash
# MiniMax H3 T2VA LoRA FlowGRPO with RL-Kernel on both sides, for bitwise equal log-probs in the rollout
# and the actor. See docs/algo/rl_kernel_zero_mismatch.md.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export OUTPUT_DIR=${OUTPUT_DIR:-$script_dir/../../../outputs/minimax_h3_t2va_lora_v1_rlkernel}
exec bash "$script_dir/run_minimax_h3_t2va_lora_v1.sh" \
    "hydra.searchpath=[pkg://rl_engine.integrations.verl_omni.hydra_config]" \
    +rl_kernel=h3_t2va_lora \
    actor_rollout_ref.actor.strategy=rl_kernel_h3 \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    trainer.experiment_name=minimax_h3_t2va_lora_v1_rlkernel \
    "$@"
