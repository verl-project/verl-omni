#!/usr/bin/env bash
# MiniCPM-o 4.5 talker training with an acoustic-quality reward: the engine's
# frozen Code2Wav stage decodes every rollout, and SQUIM scores the decoded
# speech — conditioned on the response ending on its own codec stop token, so
# a truncated clip scores below every complete one (see the scorer docstring
# for the offline separation measurements). Same GSPO + LoRA shape as the
# talker recipe next door; only the pipeline mode, the reward path, and the
# reward worker differ.

set -euxo pipefail

export VERL_USE_EXTERNAL_MODULES=verl_omni

STUDENT_MODEL=${STUDENT_MODEL:-"$HOME/models/MiniCPM-o-4_5"}
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/talker_opd/train_prompts.parquet"}
VAL_FILE=${VAL_FILE:-"$HOME/data/talker_opd/val_prompts.parquet"}

# GSPO training-dynamics guidance (measured on the length-control demo, 8xH100):
#  - rollout.n=1 degenerates GRPO advantages to the raw score (uncentered, all
#    positive): every sampled sequence is reinforced, entropy climbs, and long
#    runs eventually destabilize the codec distribution.
#  - rollout.n>1 groups and centers the advantages, but with the default
#    token-mean aggregation the longest suppressed samples dominate the
#    gradient (the loss is weighted by token count) and training drifts away
#    from the reward optimum. loss_agg_mode=seq-mean-token-mean — the GSPO
#    paper's recommended aggregation — restores stable, correctly-directed
#    learning, so keep the two settings together when raising rollout.n.
#
# Reward wiring:
#  - reward.num_workers=1 attaches the reward loop to the agent loop, so the
#    rollout's audio and completion fields reach the scorer's extra_info.
#  - The scorer needs the `omni` extra (torchaudio) and downloads the 28 MB
#    SQUIM bundle into the torch cache on first use (TORCH_HOME).
python3 -m verl_omni.trainer.main_omni \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.truncation='error' \
    data.filter_overlong_prompts=false \
    data.custom_cls.path=pkg://verl_omni.utils.dataset.omni_rl_datasets \
    data.custom_cls.name=MiniCPMORLHFDataset \
    ++data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path="${STUDENT_MODEL}" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.model_stage="talker" \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.model.exclude_modules=".*llm.*|.*vpm.*|.*apm.*|.*resampler.*|.*code2wav.*|.*code_predictor.*|.*codec_decoder.*|.*audio_decoder.*|.*audio_generator.*" \
    actor_rollout_ref.model.target_modules="['q_proj','k_proj','v_proj','o_proj']" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.prompt_length=1024 \
    actor_rollout_ref.rollout.response_length=2048 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode="ar" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name="minicpmo_4_5" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_mode="thinker_talker_audio" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs=8 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage_init_timeout=3600 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.async_chunk=false \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.agent.default_agent_loop=omni_single_turn_agent \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    ++distillation.enabled=false \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    reward.num_workers=1 \
    reward.reward_manager.source=register \
    reward.reward_manager.name=minicpm_naive \
    reward.custom_reward_function.path="${REPO_ROOT}/verl_omni/utils/reward_score/talker_squim_reward.py" \
    reward.custom_reward_function.name=compute_score \
    ++reward.custom_reward_function.reward_kwargs.truncation_penalty=0.5 \
    trainer.val_before_train=false \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=talker_squim \
    trainer.experiment_name=minicpm_o_4_5_talker_squim_lora \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=2 \
    "$@"
