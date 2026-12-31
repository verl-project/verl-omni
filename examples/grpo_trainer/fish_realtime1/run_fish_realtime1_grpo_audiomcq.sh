#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Fish Realtime1-Mini-Thinker checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the AudioMCQ training parquet}"
: "${VAL_FILE:?Set VAL_FILE to the held-out AudioMCQ parquet}"
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni

exec python3 -m verl_omni.trainer.main_omni \
    "data.train_files=$TRAIN_FILE" \
    "data.val_files=$VAL_FILE" \
    data.train_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.truncation=error \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=null \
    data.custom_cls.path=pkg://verl_omni.utils.dataset.omni_rl_datasets \
    data.custom_cls.name=QwenOmniRLHFDataset \
    +data.mm_processor_kwargs.sampling_rate=16000 \
    +data.apply_chat_template_kwargs.enable_thinking=true \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    +actor_rollout_ref.model.override_config.train_audio_encoder=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.optimizer_impl=torchao.optim \
    actor_rollout_ref.actor.optim.optimizer=_AdamW \
    actor_rollout_ref.actor.optim.override_optimizer_config="{bf16_stochastic_round:true}" \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=false \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.enable_prefix_caching=false \
    actor_rollout_ref.rollout.enforce_eager=true \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=ar \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=fish_omni_thinker \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs=16 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    algorithm.adv_estimator=grpo \
    algorithm.rollout_correction.bypass_mode=false \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    algorithm.use_kl_in_reward=false \
    reward.reward_manager.source=register \
    reward.reward_manager.name=naive \
    reward.custom_reward_function.path=pkg://verl_omni.utils.reward_score.audio_mcq \
    reward.custom_reward_function.name=compute_score_fish_thinking \
    trainer.val_before_train=true \
    trainer.test_freq=5 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=verl-omni-audiomcq \
    trainer.experiment_name=fish-realtime1-mini-full-grpo \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=25 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=100 \
    "$@"
