#!/usr/bin/env bash
# Online Editing Mini BF16 DiffusionNFT with the VideoAlign preference reward.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to a local Vidu-S3 snapshot with the frozen encoder and video codecs}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the editing train parquet}"
: "${VAL_FILE:?Set VAL_FILE to the editing validation parquet}"
: "${VIDEO_REWARD_PATH:?Set VIDEO_REWARD_PATH to VideoReward/checkpoint-11352/model.pth}"
: "${REWARD_BASE_PATH:?Set REWARD_BASE_PATH to the Qwen2-VL-2B-Instruct processor and config}"
npu_count=${NPU_COUNT:-2}
frames=${NUM_FRAMES:-5}
batch_size=${TRAIN_BATCH_SIZE:-1}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
python3 -m verl_omni.trainer.main_diffusion_v1 \
    "data.train_files=$TRAIN_FILE" "data.val_files=$VAL_FILE" "data.train_batch_size=$batch_size" data.max_prompt_length=4096 \
    actor_rollout_ref.model.algorithm=diffusion_nft actor_rollout_ref.model.model_type=diffusion_nft_model \
    "actor_rollout_ref.model.path=$MODEL_PATH" "actor_rollout_ref.model.tokenizer_path=$MODEL_PATH/local/text_encoder" \
    actor_rollout_ref.model.attn_backend=_native_npu actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=8 \
    'actor_rollout_ref.model.policy_state_adapters=[default,old]' \
    'actor_rollout_ref.model.target_modules=[x_qkv,timestep_embed.linear1]' \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.optim.lr=1e-4 actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$batch_size" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm_omni actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA actor_rollout_ref.rollout.rollout_adapter=old \
    actor_rollout_ref.rollout.layered_summon=False actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.max_num_seqs=1 actor_rollout_ref.rollout.prompt_length=4096 actor_rollout_ref.rollout.max_prompt_embed_length=4096 \
    actor_rollout_ref.rollout.n=2 "actor_rollout_ref.rollout.agent.num_workers=$npu_count" \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=2 actor_rollout_ref.rollout.pipeline.frame_rate=24 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=2 "+actor_rollout_ref.rollout.val_kwargs.seed=${VAL_SEED:-42}" \
    "actor_rollout_ref.rollout.pipeline.num_frames=$frames" "actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=$frames" \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage_overrides={0:{model_config:{model_variant:editing-mini,backbone_precision:bf16}}}' \
    algorithm.trainer_type=direct_preference algorithm.sample_source=online algorithm.adv_mode=continuous \
    algorithm.timestep_fraction=1.0 algorithm.old_policy_decay_schedule=delayed_linear_to_0_999 \
    algorithm.old_policy_update_interval=2 \
    reward.reward_model.enable=False reward.num_workers=1 reward.reward_manager.name=MultiVisualRewardManager \
    reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
    reward.custom_reward_function.name=_multi_reward_placeholder \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager reward.aggregation=weighted_sum \
    +reward.models.video_align.backend=native +reward.models.video_align.offload=true \
    '+reward.models.video_align.placement.devices=[0]' "+reward.models.video_align.model_path=$VIDEO_REWARD_PATH" \
    +reward.models.video_align.executor.model=verl_omni.utils.reward_score.videoalign:VideoAlignModel \
    "+reward.models.video_align.executor.kwargs.base_model_path=$REWARD_BASE_PATH" \
    +reward.reward_functions.video_align.model=video_align +reward.reward_functions.video_align.fps=24 \
    +reward.reward_functions.video_align.path=pkg://verl_omni.utils.reward_score.videoalign \
    +reward.reward_functions.video_align.name=compute_score +reward.reward_functions.video_align.required=true \
    +reward.reward_functions.video_align.weight=1.0 \
    trainer.device=npu trainer.nnodes=1 "trainer.n_gpus_per_node=$npu_count" 'trainer.logger=[console]' \
    trainer.project_name=vidu_s3 trainer.experiment_name=editing_mini_nft_a3 trainer.save_freq=1 \
    trainer.val_before_train=False "trainer.total_training_steps=${TRAIN_STEPS:-2}" "$@"
