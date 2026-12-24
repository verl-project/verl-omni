#!/usr/bin/env bash
# Cosmos3-Nano (16B) T2I LoRA FlowGRPO with PickScore reward (V1 synchronous trainer).
#
# Prerequisites:
#   1. Download nvidia/Cosmos3-Nano to a local directory containing text_tokenizer/
#      (default: $WORKSPACE/models/Cosmos3-Nano).
#      Cosmos3 checkpoints are governed by NVIDIA's model license terms.
#   2. Prepare Pick-a-Pic v1 prompts:
#        python3 examples/flowgrpo_trainer/data_process/cosmos3_t2i.py \
#            --output-dir "$WORKSPACE/data/pickapic_v1/cosmos3_t2i"
#
# Usage (4x GPU default matching the verified 80-step 4x B200 1024x1024 convergence run
# at ~79.1 GiB peak VRAM and ~101.5 s/step; on 4x 80 GB GPUs set FSDP_SIZE=4
# RESHARD_AFTER_FORWARD=True ENABLE_GRADIENT_CHECKPOINTING=True for ~47.7 GiB steady VRAM):
#   MODEL_PATH=/path/to/Cosmos3-Nano \
#       bash examples/flowgrpo_trainer/cosmos3/run_cosmos3_nano_t2i_pickscore_lora_v1.sh
set -xeuo pipefail

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-$WORKSPACE/models/Cosmos3-Nano}
TOKENIZER_PATH=${TOKENIZER_PATH:-$MODEL_PATH/text_tokenizer}
PICKSCORE_MODEL_PATH=${PICKSCORE_MODEL_PATH:-yuvalkirstain/PickScore_v1}
PICKSCORE_DEVICES=${PICKSCORE_DEVICES:-[0,1,2,3]}
DATA_DIR=${DATA_DIR:-$WORKSPACE/data/pickapic_v1/cosmos3_t2i}
NUM_GPUS=${NUM_GPUS:-4}
ROLLOUT_TP=${ROLLOUT_TP:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
ROLLOUT_N=${ROLLOUT_N:-16}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-80}
ATTN_BACKEND=${ATTN_BACKEND:-native}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.65}
ENABLE_GRADIENT_CHECKPOINTING=${ENABLE_GRADIENT_CHECKPOINTING:-False}
FSDP_SIZE=${FSDP_SIZE:-1}
RESHARD_AFTER_FORWARD=${RESHARD_AFTER_FORWARD:-False}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
HEIGHT=${HEIGHT:-1024}
WIDTH=${WIDTH:-1024}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-12}
VAL_INFERENCE_STEPS=${VAL_INFERENCE_STEPS:-20}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-10}

if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ || ! "$ROLLOUT_TP" =~ ^[1-9][0-9]*$ ]] || (( NUM_GPUS % ROLLOUT_TP != 0 )); then
    echo "NUM_GPUS (${NUM_GPUS}) and ROLLOUT_TP (${ROLLOUT_TP}) must be positive integers with NUM_GPUS divisible by ROLLOUT_TP." >&2
    exit 1
fi
if [[ ! -d "$MODEL_PATH" || ! -d "$TOKENIZER_PATH" ]]; then
    echo "MODEL_PATH must point to a local Cosmos3 checkpoint containing text_tokenizer/ (got MODEL_PATH='${MODEL_PATH}', TOKENIZER_PATH='${TOKENIZER_PATH}')." >&2
    exit 1
fi

train_path=$DATA_DIR/train.parquet
test_path=$DATA_DIR/test.parquet

script_path=$(readlink -f "$0")
script_name=$(basename "$script_path" .sh)
repo_root=$(dirname "$script_path")
while [[ "$repo_root" != "/" && ! -f "$repo_root/LICENSE" ]]; do
    repo_root=$(dirname "$repo_root")
done
if [[ ! -f "$repo_root/LICENSE" ]]; then
    echo "Unable to locate repo root from $script_path: no LICENSE found" >&2
    exit 1
fi

output_dir=${OUTPUT_DIR:-$WORKSPACE/outputs/$script_name}
checkpoint_dir=$output_dir/checkpoints
validation_dir=$output_dir/validation
mkdir -p "$checkpoint_dir" "$validation_dir"

reward_scorer_args=(
    '+reward.scorers.pickscore.path=pkg://verl_omni.utils.reward_score.scorers.pickscore'
    '+reward.scorers.pickscore.name=compute_score_pickscore_batched'
    '+reward.scorers.pickscore.model=pickscore'
    '+reward.scorers.pickscore.weight=1.0'
    '+reward.scorers.pickscore.required=True'
)
source "$repo_root/examples/flowgrpo_trainer/reward_overrides.sh" || exit 1
apply_legacy_reward_overrides "$@"

python3 -m verl_omni.trainer.main_diffusion_v1 \
    "data.train_files=$train_path" \
    "data.val_files=$test_path" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.val_max_samples=32 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.seed=42 \
    algorithm.adv_estimator=flow_grpo \
    algorithm.global_std=False \
    actor_rollout_ref.model.algorithm=flow_grpo \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    "actor_rollout_ref.model.tokenizer_path=$TOKENIZER_PATH" \
    actor_rollout_ref.model.attn_backend=$ATTN_BACKEND \
    actor_rollout_ref.model.enable_gradient_checkpointing=$ENABLE_GRADIENT_CHECKPOINTING \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.target_modules="['add_q_proj','add_k_proj','add_v_proj','to_add_out']" \
    actor_rollout_ref.model.fsdp_layer_prefixes="['layers.']" \
    'actor_rollout_ref.model.trajectory_fields.required=[all_latents,all_next_latents,cond_input_ids,cond_attention_mask,uncond_input_ids,uncond_attention_mask]' \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.use_no_sync_for_gradient_accumulation=False \
    actor_rollout_ref.actor.optim.lr=2e-4 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=5 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.25 \
    actor_rollout_ref.actor.optim.weight_decay=1e-3 \
    actor_rollout_ref.actor.optim.clip_grad=0.5 \
    actor_rollout_ref.actor.optim.override_optimizer_config="{eps: 1e-9}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-4 \
    actor_rollout_ref.actor.diffusion_loss.adv_clip_max=5.0 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.002 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$FSDP_SIZE \
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=$RESHARD_AFTER_FORWARD \
    actor_rollout_ref.actor.fsdp_config.param_offload=$PARAM_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$OPTIMIZER_OFFLOAD \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.ref.fsdp_config.fsdp_size=$FSDP_SIZE \
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=$RESHARD_AFTER_FORWARD \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.max_num_seqs=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.rollout_attn_backend=$ROLLOUT_ATTN_BACKEND \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.prompt_length=$MAX_PROMPT_LENGTH \
    actor_rollout_ref.rollout.pipeline.task=t2i \
    actor_rollout_ref.rollout.pipeline.height=$HEIGHT \
    actor_rollout_ref.rollout.pipeline.width=$WIDTH \
    actor_rollout_ref.rollout.pipeline.num_frames=1 \
    actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=$NUM_INFERENCE_STEPS \
    actor_rollout_ref.rollout.pipeline.guidance_scale=5.0 \
    actor_rollout_ref.rollout.pipeline.video_flow_shift=3.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=$MAX_PROMPT_LENGTH \
    +actor_rollout_ref.rollout.pipeline.output_type=image \
    actor_rollout_ref.rollout.algo.noise_level=0.9 \
    actor_rollout_ref.rollout.algo.sde_type=sde \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    actor_rollout_ref.rollout.algo.sde_window_range="[2,9]" \
    actor_rollout_ref.rollout.algo.sde_contiguous=False \
    actor_rollout_ref.rollout.algo.sde_window_seed=42 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.task=t2i \
    actor_rollout_ref.rollout.val_kwargs.pipeline.height=$HEIGHT \
    actor_rollout_ref.rollout.val_kwargs.pipeline.width=$WIDTH \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=1 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=$VAL_INFERENCE_STEPS \
    actor_rollout_ref.rollout.val_kwargs.pipeline.guidance_scale=5.0 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.video_flow_shift=3.0 \
    +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=image \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    reward.num_workers=$NUM_GPUS \
    reward.reward_model.enable=False \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    +reward.models.pickscore.backend=native \
    +reward.models.pickscore.offload=True \
    "+reward.models.pickscore.model_path=$PICKSCORE_MODEL_PATH" \
    "+reward.models.pickscore.placement.devices=$PICKSCORE_DEVICES" \
    +reward.models.pickscore.executor.model=pkg://verl_omni.utils.reward_score.scorers.pickscore:PickScoreScorer \
    "${reward_scorer_args[@]}" \
    reward.aggregation=weighted_sum \
    trainer.logger='["console"]' \
    trainer.project_name=flow_grpo \
    trainer.experiment_name=cosmos3_nano_t2i_pickscore_lora_v1 \
    "trainer.default_local_dir=$checkpoint_dir" \
    "trainer.validation_data_dir=$validation_dir" \
    trainer.log_val_generations=32 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=15 \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync "$@"
