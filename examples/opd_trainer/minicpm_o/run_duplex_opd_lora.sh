#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
#
# MiniCPM-o 4.5 streaming duplex on-policy distillation (LoRA, colocated
# student). Same rollout stack as the duplex GRPO recipe
# (duplex episodes through the vLLM-Omni duplex pipeline with action capture),
# but the update learns from a frozen teacher instead of task rewards: the
# teacher replays each episode training-side and scores the student's sampled
# actions under the engine's two-stage measure, and verl's sampled reverse-KL
# loss updates the student on those actions.
#
# Requires a vLLM-Omni build with the duplex action-capture surface
# (vllm-project/vllm-omni#10627), exactly like the duplex GRPO recipe:
#   uv pip install --no-deps "vllm-omni @ git+https://github.com/vllm-project/vllm-omni@<capture-revision>"

set -euo pipefail

STUDENT_MODEL="${STUDENT_MODEL:?Set STUDENT_MODEL to the student MiniCPM-o 4.5 directory}"
TEACHER_MODEL="${TEACHER_MODEL:?Set TEACHER_MODEL to the frozen teacher MiniCPM-o 4.5 directory}"
TRAIN_FILE="${TRAIN_FILE:?Set TRAIN_FILE to the mined duplex episode parquet}"
VAL_FILE="${VAL_FILE:?Set VAL_FILE to the fixed validation episode parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/minicpmo_4_5_duplex_opd}"
NUM_GPUS="${NUM_GPUS:-4}"
TEACHER_GPUS="${TEACHER_GPUS:-4}"
SEED="${SEED:-2026}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-160}"
TEST_FREQ="${TEST_FREQ:-10}"
SAVE_FREQ="${SAVE_FREQ:-20}"
RESUME_MODE="${RESUME_MODE:-auto}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
for path in "${STUDENT_MODEL}" "${TEACHER_MODEL}" "${TRAIN_FILE}" "${VAL_FILE}"; do
    [[ -e "${path}" ]] || { printf 'Missing required path: %s\n' "${path}" >&2; exit 2; }
done

mkdir -p "${OUTPUT_DIR}"
export PYTHONHASHSEED="${SEED}"
export TOKENIZERS_PARALLELISM=false
export VERL_USE_EXTERNAL_MODULES=verl_omni
NUM_AGENT_WORKERS="${NUM_AGENT_WORKERS:-16}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
export VERL_OMNI_DUPLEX_MAX_SESSIONS="${VERL_OMNI_DUPLEX_MAX_SESSIONS:-${NUM_AGENT_WORKERS}}"

# Non-obvious settings beyond the duplex GRPO recipe (whose comments apply
# verbatim — the rollout stack below is that recipe's):
# - distillation.teacher_models.teacher_model.model_path: the teacher is a
#   TRAINING-side worker, not an engine: duplex actions are scored under the
#   two-stage joint (chunk_eos boundary + forbidden-set masked content softmax)
#   that an engine prompt_logprobs pass cannot reproduce. No
#   ``inference.*`` block is configured; the teacher keeps the student's
#   pipeline layout and loads its own checkpoint and tokenizer.
# - distillation.nnodes=1 / n_gpus_per_node=TEACHER_GPUS: the frozen teacher
#   occupies its own resource pool on the same node ; the student
#   keeps the GRPO recipe's four GPUs.
# - actor_rollout_ref.rollout.agent.agent_loop_manager_class: swaps in the
#   duplex-OPD agent-loop worker, which never requests an engine teacher score.
# - distillation.distillation_loss.loss_mode=kl with use_policy_gradient=true
#   and use_task_rewards=false: verl's sampled
#   reverse-KL path with per-token distillation losses as advantages. The CPU
#   rule rewards still run for metrics; they do not enter the update.
# - rollout.n=1 and temperature=1.0: no group baseline is needed when the
#   advantage comes from the teacher; start at one PPO epoch,
#   temperature 1.
# - use_kl_loss=false: the reference-KL regularizer is dropped — the OPD
#   objective is itself a KL toward the frozen teacher. The ``ref.*`` block
#   still configures the teacher worker (engine shape, CPU offload between
#   scoring passes) because the teacher derives its config from it.
# - The teacher must share the student's tokenizer, special-token ids, and
#   codec vocabulary ; an identical checkpoint is a numerical
#   consistency smoke test, not a distillation result.

"${PYTHON_BIN}" -m verl_omni.trainer.main_omni \
    "data.train_files=${TRAIN_FILE}" \
    "data.val_files=${VAL_FILE}" \
    "data.seed=${SEED}" \
    "data.custom_cls.path=verl_omni/utils/dataset/duplex/duplex_rl_dataset.py" \
    "data.custom_cls.name=DuplexEpisodeDataset" \
    data.train_batch_size=32 \
    data.dataloader_num_workers=2 \
    data.max_prompt_length=128 \
    data.max_response_length=1024 \
    "data.val_max_samples=${VAL_MAX_SAMPLES}" \
    data.validation_shuffle=false \
    "actor_rollout_ref.model.path=${STUDENT_MODEL}" \
    actor_rollout_ref.model.model_stage=thinker \
    actor_rollout_ref.model.trust_remote_code=true \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=True \
    "actor_rollout_ref.model.exclude_modules='(apm|vpm|resampler)\..*'" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.shuffle=false \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
    actor_rollout_ref.actor.loss_scale_factor=128 \
    actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=vanilla \
    actor_rollout_ref.actor.optim.lr=1.5e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.optim.weight_decay=0.0 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    "actor_rollout_ref.actor.data_loader_seed=${SEED}" \
    "actor_rollout_ref.actor.fsdp_config.fsdp_size=${NUM_GPUS}" \
    "actor_rollout_ref.actor.fsdp_config.seed=${SEED}" \
    actor_rollout_ref.actor.fsdp_config.model_dtype=float32 \
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16 \
    '+actor_rollout_ref.actor.fsdp_config.mixed_precision={param_dtype:bf16,reduce_dtype:fp32,buffer_dtype:fp32}' \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.fsdp_config.use_orig_params=true \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=false \
    actor_rollout_ref.actor.fsdp_config.wrap_policy.min_num_params=0 \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=100 \
    actor_rollout_ref.rollout.dtype=bfloat16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.enable_prefix_caching=false \
    actor_rollout_ref.rollout.calculate_log_probs=false \
    actor_rollout_ref.rollout.free_cache_engine=false \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=true \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    "actor_rollout_ref.rollout.agent.num_workers=${NUM_AGENT_WORKERS}" \
    actor_rollout_ref.rollout.agent.default_agent_loop=omni_duplex_agent \
    "+actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni.agent_loop.duplex_opd_agent_loop.DuplexOPDAgentLoopManagerTQ" \
    "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.seed=${SEED}" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=duplex \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=minicpmo_4_5_duplex \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_mode=duplex \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.async_chunk=false \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.stage_init_timeout=1800 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_pg_tokens=control \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    "actor_rollout_ref.ref.fsdp_config.fsdp_size=${TEACHER_GPUS}" \
    "actor_rollout_ref.ref.fsdp_config.seed=${SEED}" \
    actor_rollout_ref.ref.fsdp_config.model_dtype=float32 \
    actor_rollout_ref.ref.fsdp_config.dtype=bfloat16 \
    '+actor_rollout_ref.ref.fsdp_config.mixed_precision={param_dtype:bf16,reduce_dtype:fp32,buffer_dtype:fp32}' \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.ref.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.ref.fsdp_config.use_orig_params=true \
    distillation.enabled=true \
    distillation.nnodes=1 \
    "distillation.n_gpus_per_node=${TEACHER_GPUS}" \
    "distillation.teacher_models.teacher_model.model_path=${TEACHER_MODEL}" \
    distillation.distillation_loss.loss_mode=kl \
    distillation.distillation_loss.use_policy_gradient=true \
    distillation.distillation_loss.use_task_rewards=false \
    distillation.distillation_loss.policy_loss_mode=vanilla \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=false \
    algorithm.use_kl_in_reward=false \
    reward.num_workers=1 \
    reward.reward_manager.source=register \
    reward.reward_manager.name=naive \
    reward.custom_reward_function.path=verl_omni/utils/reward_score/duplex_turn_taking.py \
    reward.custom_reward_function.name=compute_score_duplex_turn_taking \
    trainer.val_before_train=true \
    trainer.balance_batch=true \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=minicpmo_4_5_duplex_opd \
    trainer.experiment_name=minicpmo_4_5_duplex_opd_lora_v1 \
    "trainer.n_gpus_per_node=${NUM_GPUS}" \
    trainer.nnodes=1 \
    trainer.total_epochs=100 \
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}" \
    "trainer.test_freq=${TEST_FREQ}" \
    "trainer.save_freq=${SAVE_FREQ}" \
    "trainer.resume_mode=${RESUME_MODE}" \
    trainer.max_actor_ckpt_to_keep=10 \
    "trainer.default_local_dir=${OUTPUT_DIR}/checkpoints" \
    "trainer.validation_data_dir=${OUTPUT_DIR}/validation" \
    "trainer.rollout_data_dir=${OUTPUT_DIR}/rollout" \
    "$@" 2>&1 | tee "${OUTPUT_DIR}/train.log"
