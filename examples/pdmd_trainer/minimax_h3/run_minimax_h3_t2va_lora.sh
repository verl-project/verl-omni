#!/usr/bin/env bash
# Run once on the head of a Ray cluster. Each node contributes NUM_GPUS local devices.
set -euo pipefail

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-$WORKSPACE/models/MiniMax-H3/FL2VA}
ACTOR_CONFIG_PATH=${ACTOR_CONFIG_PATH:-$(dirname "$MODEL_PATH")/transformer}
DATA_DIR=${DATA_DIR:-$WORKSPACE/data/vid_prompt/verl_omni}
NNODES=${NNODES:-2}
NUM_GPUS=${NUM_GPUS:-8}
ROLLOUT_TP=${ROLLOUT_TP:-2}
for parallelism in NNODES NUM_GPUS ROLLOUT_TP; do
    if [[ ! ${!parallelism} =~ ^[1-9][0-9]*$ ]]; then
        echo "$parallelism must be a positive integer, got '${!parallelism}'." >&2
        exit 1
    fi
done
if (( NUM_GPUS % ROLLOUT_TP != 0 )); then
    echo "NUM_GPUS must be divisible by ROLLOUT_TP." >&2
    exit 1
fi
BATCH_SIZE=${BATCH_SIZE:-$((NNODES * NUM_GPUS))}
HEIGHT=${HEIGHT:-288}
WIDTH=${WIDTH:-384}
NUM_FRAMES=${NUM_FRAMES:-124}
ASPECT_RATIO=${ASPECT_RATIO:-4:3}
INFER_STEPS=${INFER_STEPS:-8}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-16}

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/test.parquet" \
    data.train_batch_size="$BATCH_SIZE" \
    data.max_prompt_length=1024 \
    data.truncation=error \
    data.seed=42 \
    algorithm.trainer_type=distillation \
    algorithm.distillation_method=pdmd \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.config_path="$ACTOR_CONFIG_PATH" \
    actor_rollout_ref.model.algorithm=pdmd \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.pipeline.height="$HEIGHT" \
    actor_rollout_ref.model.pipeline.width="$WIDTH" \
    actor_rollout_ref.model.pipeline.num_frames="$NUM_FRAMES" \
    actor_rollout_ref.model.pipeline.num_inference_steps="$INFER_STEPS" \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']" \
    actor_rollout_ref.model.fsdp_layer_prefixes="['transformer_blocks.','token_refiner.refiner_blocks.']" \
    '+actor_rollout_ref.model.policy_state_adapters=[fake]' \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=pdmd \
    actor_rollout_ref.actor.diffusion_loss.video_weight=0.8 \
    actor_rollout_ref.actor.diffusion_loss.audio_weight=0.8 \
    actor_rollout_ref.actor.diffusion_loss.pdmd_critic_steps=5 \
    actor_rollout_ref.actor.diffusion_loss.pdmd_fake_score_lr=1e-5 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    'actor_rollout_ref.actor.optim.betas=[0.0,0.9]' \
    actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH_SIZE" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.fsdp_size="$NUM_GPUS" \
    '+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[MiniMaxH3TransformerBlock,MiniMaxH3TokenRefinerBlock]' \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
    actor_rollout_ref.rollout.text_encoder_tp_size="$ROLLOUT_TP" \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.agent.num_workers=$((NNODES * NUM_GPUS / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.max_prompt_embed_length=1024 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.pipeline.height="$HEIGHT" \
    actor_rollout_ref.rollout.pipeline.width="$WIDTH" \
    actor_rollout_ref.rollout.pipeline.num_frames="$NUM_FRAMES" \
    actor_rollout_ref.rollout.pipeline.aspect_ratio="$ASPECT_RATIO" \
    actor_rollout_ref.rollout.pipeline.frame_rate=24 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps="$INFER_STEPS" \
    actor_rollout_ref.rollout.pipeline.guidance_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=1024 \
    actor_rollout_ref.rollout.algo.noise_level=0.0 \
    actor_rollout_ref.rollout.algo.sde_type=cps \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,$INFER_STEPS]" \
    actor_rollout_ref.rollout.algo.sde_window_size="$INFER_STEPS" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps="$INFER_STEPS" \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    reward.reward_model.enable=False \
    trainer.logger='["console"]' \
    trainer.project_name=pdmd \
    trainer.experiment_name=minimax_h3_t2va_lora \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes="$NNODES" \
    trainer.save_freq=${SAVE_FREQ:-16} \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.total_epochs=100 \
    trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
