#!/usr/bin/env bash
# Qwen-Image LoRA RL with the VeOmni actor engine on 4x Intel Arc Pro B60 (24 GB).
# Runs run_qwen_image_ocr_lora_veomni.sh with the overrides that fit it on 24 GB cards:
# one rollout replica sharded over all 4 cards, tiled VAE decode, bf16 VeOmni weights,
# micro batch 1, and a smaller reward-model KV cache. The FlashAttention-3 hub kernels
# have no Intel GPU build, so the actor and reference use eager attention.
# Requires veomni>=0.1.15 and the setup in docs/start/install_xpu.md.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
NUM_GPUS=${NUM_GPUS:-4}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}

NUM_GPUS=$NUM_GPUS MAX_NUM_SEQS=$MAX_NUM_SEQS exec bash "$SCRIPT_DIR/run_qwen_image_ocr_lora_veomni.sh" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$NUM_GPUS" \
    actor_rollout_ref.rollout.text_encoder_tp_size="$NUM_GPUS" \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.vae_use_slicing=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.vae_use_tiling=true \
    actor_rollout_ref.actor.veomni_config.attn_implementation=eager \
    actor_rollout_ref.ref.veomni_config.attn_implementation=eager \
    actor_rollout_ref.actor.veomni_config.mixed_precision=False \
    actor_rollout_ref.ref.veomni_config.mixed_precision=False \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    reward.reward_model.rollout.gpu_memory_utilization=0.45 \
    reward.reward_model.rollout.max_model_len=4096 \
    reward.reward_model.rollout.max_num_seqs=64 \
    trainer.val_before_train=False \
    trainer.experiment_name=qwen_image_ocr_lora_veomni_xpu \
    "$@"
