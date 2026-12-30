#!/usr/bin/env bash
# MAGI-2 482B MoE offline unprojected DMD2 distillation on 8x B300 (Phase 1: 540p 4s-6s).
#
# Prerequisites:
#   1. Prepare deduplicated Combo 1 prompts via prepare_combo1_prompts.py.
#   2. Build the offline Qwen3.5-27B prompt-embedding cache via build_prompt_cache.py.
#   3. Point MODEL_PATH at a local sand-ai/MAGI-2 safetensors checkpoint directory.
#
# Architecture notes:
#   - Actor-only offline distillation (algorithm.sample_source=offline): no vLLM-Omni
#     rollout server runs during training; the actor synthesizes dual-modality student
#     trajectories internally via 4-step dual-shifted Euler backward simulation
#     (video shift 7.0, audio shift 3.0) and matches the frozen 16-step teacher on its
#     exact teacher_grid support.
#   - FSDP2 sharded meta-device loading streams the 482B base checkpoint rank-locally
#     into BF16/FP32 shards and keeps all LoRA adapters (default, fake, ema) in FP32.
#   - actor_rollout_ref.actor.checkpoint.save_lora_only=true persists only LoRA + aux
#     optimizer state (~few hundred MiB per checkpoint) instead of re-writing 482B weights.
set -euo pipefail
set -x

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-$WORKSPACE/models/MAGI-2}
PROMPT_CACHE_DIR=${PROMPT_CACHE_DIR:-$WORKSPACE/data/magi2_dmd2/prompt_cache_train}
OUTPUT_DIR=${OUTPUT_DIR:-$WORKSPACE/checkpoints/magi2_dmd2_540p_8xb300}

NUM_GPUS=${NUM_GPUS:-8}
NNODES=${NNODES:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-1}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-4}

VIDEO_WIDTH=${VIDEO_WIDTH:-896}
VIDEO_HEIGHT=${VIDEO_HEIGHT:-512}
NUM_FRAMES=${NUM_FRAMES:-100}
BACKWARD_SIM_STEPS=${BACKWARD_SIM_STEPS:-4}
BACKWARD_SIM_STEP_SAMPLING=${BACKWARD_SIM_STEP_SAMPLING:-fixed_last}

LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
STUDENT_LR=${STUDENT_LR:-1e-5}
FAKE_SCORE_LR=${FAKE_SCORE_LR:-2e-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-50}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
FAKE_UPDATE_RATIO=${FAKE_UPDATE_RATIO:-5}
TEACHER_GUIDANCE_SCALE=${TEACHER_GUIDANCE_SCALE:-1.0}
CFG_NORM=${CFG_NORM:-none}
SCORE_TIMESTEP_MODE=${SCORE_TIMESTEP_MODE:-teacher_grid}
EMA_DECAY=${EMA_DECAY:-0.995}
EMA_START_STEP=${EMA_START_STEP:-50}
VIDEO_WEIGHT=${VIDEO_WEIGHT:-1.0}
AUDIO_WEIGHT=${AUDIO_WEIGHT:-1.0}

TOTAL_EPOCHS=${TOTAL_EPOCHS:-100}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2000}
SAVE_FREQ=${SAVE_FREQ:-100}
SEED=${SEED:-42}
PROJECT_NAME=${PROJECT_NAME:-magi2_dmd2}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-magi2_dmd2_540p_8xb300}

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="$PROMPT_CACHE_DIR" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.dataloader_num_workers=$DATALOADER_NUM_WORKERS \
    data.custom_cls.path=pkg://verl_omni.pipelines.magi2_dmd2.dataset \
    data.custom_cls.name=Magi2PromptCacheDataset \
    data.custom_cls.collate_fn=magi2_prompt_cache_collate_fn \
    data.seed=$SEED \
    algorithm.trainer_type=distillation \
    algorithm.distillation_method=dmd2 \
    algorithm.sample_source=offline \
    actor_rollout_ref.model.architecture=Magi2ForTraining \
    actor_rollout_ref.model.algorithm=dmd2 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.load_tokenizer=false \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.pipeline.width=$VIDEO_WIDTH \
    actor_rollout_ref.model.pipeline.height=$VIDEO_HEIGHT \
    actor_rollout_ref.model.pipeline.num_frames=$NUM_FRAMES \
    actor_rollout_ref.model.pipeline.frame_rate=25.0 \
    actor_rollout_ref.model.pipeline.num_inference_steps=$BACKWARD_SIM_STEPS \
    actor_rollout_ref.model.lora_rank=$LORA_RANK \
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.target_modules='["attention.linear_qkv","attention.linear_proj","mlp.gate_up_proj","mlp.down_proj"]' \
    actor_rollout_ref.model.policy_state_adapters='[default,fake,ema]' \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=dmd2 \
    actor_rollout_ref.actor.diffusion_loss.video_weight=$VIDEO_WEIGHT \
    actor_rollout_ref.actor.diffusion_loss.audio_weight=$AUDIO_WEIGHT \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.actor.data_loader_seed=$SEED \
    actor_rollout_ref.actor.optim.lr=$STUDENT_LR \
    actor_rollout_ref.actor.optim.betas='[0.0,0.999]' \
    actor_rollout_ref.actor.optim.weight_decay=$WEIGHT_DECAY \
    actor_rollout_ref.actor.optim.lr_warmup_steps=$LR_WARMUP_STEPS \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.fsdp_config.offload_policy=false \
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=true \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.checkpoint.save_lora_only=true \
    dmd.student_lr=$STUDENT_LR \
    dmd.fake_score_optim.lr=$FAKE_SCORE_LR \
    dmd.fake_score_optim.betas='[0.0,0.999]' \
    dmd.fake_score_optim.weight_decay=$WEIGHT_DECAY \
    dmd.fake_update_ratio=$FAKE_UPDATE_RATIO \
    dmd.max_grad_norm=$MAX_GRAD_NORM \
    dmd.teacher_guidance_scale=$TEACHER_GUIDANCE_SCALE \
    dmd.cfg_norm=$CFG_NORM \
    dmd.video_timestep_shift=7.0 \
    dmd.audio_timestep_shift=3.0 \
    dmd.score_timestep_mode=$SCORE_TIMESTEP_MODE \
    dmd.teacher_num_inference_steps=16 \
    dmd.backward_sim_steps=$BACKWARD_SIM_STEPS \
    dmd.backward_sim_step_sampling=$BACKWARD_SIM_STEP_SAMPLING \
    dmd.ema_decay=$EMA_DECAY \
    dmd.ema_start_step=$EMA_START_STEP \
    dmd.export_role=student_ema \
    distillation.enabled=false \
    reward.reward_model.enable=false \
    trainer.logger='["console"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=$NNODES \
    trainer.save_freq=$SAVE_FREQ \
    trainer.val_before_train=false \
    trainer.test_freq=-1 \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
