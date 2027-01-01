#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set the SD3.5-Medium checkpoint path}"
: "${PICKSCORE_MODEL_PATH:?Set the PickScore_v1 checkpoint path}"
: "${PROCESSOR_PATH:?Set the CLIP ViT-H-14 processor path}"
: "${TRAIN_FILES:?Set the training parquet path}"
: "${VAL_FILES:?Set the validation parquet path}"

MICRO_BATCH=${MICRO_BATCH:-8}
custom_chat_template="{% for message in messages %}{% if message['role'] == 'user' %}{{ message['content'] }}{% endif %}{% endfor %}"

python3 -m verl_omni.trainer.main_diffusion_v1 \
    "data.train_files='$TRAIN_FILES'" \
    "data.val_files='$VAL_FILES'" \
    data.train_batch_size="${PROMPTS:-6}" \
    data.val_max_samples="${VAL_SAMPLES:-12}" \
    data.max_prompt_length=512 \
    data.truncation=error \
    data.seed=42 \
    algorithm.trainer_type=policy_gradient \
    actor_rollout_ref.model.algorithm=tempflow_grpo \
    "actor_rollout_ref.model.path='$MODEL_PATH'" \
    "actor_rollout_ref.model.custom_chat_template=\"$custom_chat_template\"" \
    'actor_rollout_ref.model.extra_tokenizers={clip: {path: tokenizer, max_length: 77}, t5: {path: tokenizer_3, max_length: 256}}' \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    'actor_rollout_ref.model.target_modules=[to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out]' \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH:-3}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$MICRO_BATCH" \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.agent.num_workers="${AGENT_WORKERS:-3}" \
    actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS:-16}" \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.n=24 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.seed_group_size=6 \
    actor_rollout_ref.rollout.pipeline.height=512 \
    actor_rollout_ref.rollout.pipeline.width=512 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.max_prompt_embed_length=333 \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    actor_rollout_ref.rollout.algo.sde_type=sde \
    actor_rollout_ref.rollout.algo.sde_window_size=1 \
    'actor_rollout_ref.rollout.algo.sde_window_range=[0,10]' \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=50 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    'actor_rollout_ref.rollout.val_kwargs.algo.sde_window_range=[0,1]' \
    reward.num_workers=1 \
    reward.reward_model.enable_resource_pool=true \
    reward.reward_model.nnodes=1 \
    reward.reward_model.n_gpus_per_node=1 \
    reward.reward_manager.name=MultiVisualRewardManager \
    +reward.models.pickscore.backend=native \
    "+reward.models.pickscore.model_path='$PICKSCORE_MODEL_PATH'" \
    '+reward.models.pickscore.placement.devices=[0]' \
    +reward.models.pickscore.offload=false \
    +reward.models.pickscore.executor.model=pkg://verl_omni.utils.reward_score.scorers.pickscore:PickScoreScorer \
    "+reward.models.pickscore.executor.kwargs.processor_path='$PROCESSOR_PATH'" \
    +reward.scorers.pickscore.path=pkg://verl_omni.utils.reward_score.scorers.pickscore \
    +reward.scorers.pickscore.name=compute_score_pickscore_batched \
    +reward.scorers.pickscore.required=true \
    +reward.scorers.pickscore.weight=1.0 \
    +reward.scorers.pickscore.kwargs.score_divisor=1.0 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.v1.sampler.drop_incomplete_groups=true \
    trainer.n_gpus_per_node=3 \
    'trainer.logger=[console]' \
    trainer.project_name=tempflow_grpo \
    trainer.experiment_name=sd35_pickscore \
    "trainer.default_local_dir='${OUTPUT_DIR:-checkpoints/tempflow_grpo/sd35_pickscore}'" \
    trainer.resume_mode=disable \
    trainer.val_before_train="${VAL_BEFORE:-false}" \
    trainer.test_freq="${TEST_FREQ:--1}" \
    trainer.total_training_steps="${STEPS:-10}" "$@"
