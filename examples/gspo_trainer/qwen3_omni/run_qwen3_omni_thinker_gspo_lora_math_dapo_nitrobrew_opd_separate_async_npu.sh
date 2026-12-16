#!/usr/bin/env bash
# Qwen3-Omni Thinker GSPO + LoRA + math DAPO + full-vocabulary (Nitrobrew) OPD,
# omni separate-async V1 trainer, Ascend NPU.
#
# Student  : the base Qwen3-Omni-30B-A3B-Instruct checkpoint.
# Teacher  : any Hugging Face Qwen3-Omni thinker checkpoint (for example, a LoRA
#            merged into the base model). The teacher serves last-layer hidden
#            states; the actor reconstructs teacher logits in vocabulary chunks
#            with the teacher lm_head and applies a supervised full-vocab KL.
#
# Topology (16 NPUs):
#   4  FSDP2 trainer        trainer.n_gpus_per_node=4
#   8  standalone rollout   rollout.n_gpus_per_node=8, TP=2 -> 4 replicas
#   4  teacher pool         distillation.n_gpus_per_node=4, TP=2 -> 2 replicas
#
# The actor keeps the DAPO task reward (use_task_rewards stays true) and adds
# the distillation loss, so the update is `ppo_loss + distillation_loss`
# (distillation.distillation_loss_coef defaults to 1.0). Nitrobrew requires
# use_policy_gradient=false: the whole-vocab signal is backpropagated directly
# instead of being turned into a reward.
#
# The separate-async trainer uses OmniPPOTrainer's shared full-vocabulary
# distillation update. This recipe configures separate pools, LoRA, and Nitrobrew.
#
# Prerequisites on every Ray node:
#   - Ascend NPU environment with torch_npu; source the CANN `set_env.sh` before
#     launching (this script does not).
#   - ASCEND_RT_VISIBLE_DEVICES covering the trainer, rollout and teacher devices.
#   - A local Hugging Face teacher directory that vllm_omni can serve.
#
# Data preparation: same math_dapo parquet as the other math examples, one row
# per problem with data_source="math_dapo" and reward_model.ground_truth.

set -euo pipefail
set -x

export VERL_USE_EXTERNAL_MODULES=verl_omni
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy

WORKSPACE=${WORKSPACE:-$HOME}

STUDENT_MODEL=${STUDENT_MODEL:-"$WORKSPACE/models/Qwen/Qwen3-Omni-30B-A3B-Instruct"}
TEACHER_MODEL=${TEACHER_MODEL:-"$WORKSPACE/models/Qwen/Qwen3-Omni-30B-A3B-Instruct-teacher"}
TRAIN_FILE=${TRAIN_FILE:-"$WORKSPACE/data/dapo_math/train.parquet"}
VAL_FILE=${VAL_FILE:-"$WORKSPACE/data/dapo_math/val.parquet"}

TRAINER_DIES=${TRAINER_DIES:-4}
ROLLOUT_DIES=${ROLLOUT_DIES:-8}
TEACHER_DIES=${TEACHER_DIES:-4}
ROLLOUT_TP=${ROLLOUT_TP:-2}
TEACHER_TP=${TEACHER_TP:-2}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-16}
PARAM_SYNC_STEP=${PARAM_SYNC_STEP:-4}
N_RESP_PER_PROMPT=${N_RESP_PER_PROMPT:-16}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}

MAX_PROMPT_LENGTH=2048
MAX_RESPONSE_LENGTH=16384
ACTOR_MAX_TOKENS=20480
# The teacher scores prompt + response in a single prefill.
TEACHER_PROMPT_LENGTH=$((MAX_PROMPT_LENGTH + 64))
TEACHER_MAX_MODEL_LEN=$((TEACHER_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 64))

if (( TRAINER_DIES + ROLLOUT_DIES + TEACHER_DIES != 16 )); then
    echo "TRAINER_DIES + ROLLOUT_DIES + TEACHER_DIES must be 16," \
         "got ${TRAINER_DIES} + ${ROLLOUT_DIES} + ${TEACHER_DIES}" >&2
    exit 1
fi
if [[ ! ${ROLLOUT_TP} =~ ^[1-9][0-9]*$ ]]; then
    echo "ROLLOUT_TP must be a positive integer, got ${ROLLOUT_TP}" >&2
    exit 1
fi
if [[ ! ${TEACHER_TP} =~ ^[1-9][0-9]*$ ]]; then
    echo "TEACHER_TP must be a positive integer, got ${TEACHER_TP}" >&2
    exit 1
fi
if (( ROLLOUT_DIES % ROLLOUT_TP != 0 )); then
    echo "ROLLOUT_DIES (${ROLLOUT_DIES}) must be divisible by ROLLOUT_TP (${ROLLOUT_TP})" >&2
    exit 1
fi
if (( TEACHER_DIES % TEACHER_TP != 0 )); then
    echo "TEACHER_DIES (${TEACHER_DIES}) must be divisible by TEACHER_TP (${TEACHER_TP})" >&2
    exit 1
fi
if (( TRAIN_BATCH_SIZE != PARAM_SYNC_STEP * MINI_BATCH_SIZE )); then
    echo "data.train_batch_size (${TRAIN_BATCH_SIZE}) must equal" \
         "parameter_sync_step (${PARAM_SYNC_STEP}) * ppo_mini_batch_size (${MINI_BATCH_SIZE})" >&2
    exit 1
fi

python3 -m verl_omni.trainer.main_omni \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.truncation='error' \
    data.filter_overlong_prompts=true \
    actor_rollout_ref.model.path="${STUDENT_MODEL}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.exclude_modules=".*talker.*|.*code2wav.*|.*code_predictor.*|.*visual.*|.*audio_tower.*" \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=false \
    actor_rollout_ref.model.target_modules="['q_proj','k_proj','v_proj','o_proj']" \
    actor_rollout_ref.actor.freeze_vision_tower=true \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${ACTOR_MAX_TOKENS}" \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.clip_ratio_low=3e-4 \
    actor_rollout_ref.actor.clip_ratio_high=4e-4 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.fsdp_config.offload_policy=true \
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=false \
    actor_rollout_ref.actor.fsdp_config.entropy_from_logits_with_chunking=true \
    actor_rollout_ref.actor.fsdp_config.entropy_from_logits_chunk_size=2048 \
    actor_rollout_ref.rollout.n="${N_RESP_PER_PROMPT}" \
    actor_rollout_ref.rollout.nnodes=1 \
    actor_rollout_ref.rollout.n_gpus_per_node="${ROLLOUT_DIES}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.cudagraph_capture_sizes='[1,2,4,16,64,128,512,1024]' \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.prompt_length="${TEACHER_PROMPT_LENGTH}" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${ACTOR_MAX_TOKENS}" \
    actor_rollout_ref.rollout.enable_prefix_caching=false \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode="ar" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.rl_config.enabled=true \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${ACTOR_MAX_TOKENS}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.ref.fsdp_config.offload_policy=true \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    algorithm.trainer_type=policy_gradient \
    algorithm.sample_source=online \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=false \
    algorithm.filter_groups.enable=false \
    algorithm.rollout_correction.bypass_mode=false \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    reward.reward_model.enable=false \
    reward.reward_manager.source=register \
    reward.reward_manager.name=dapo \
    trainer.v1.trainer_mode=omni_separate_async \
    trainer.v1.separate_async.num_warmup_batches=1 \
    trainer.v1.separate_async.parameter_sync_step="${PARAM_SYNC_STEP}" \
    trainer.balance_batch=true \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=qwen3_omni_dapo_npu \
    trainer.experiment_name=qwen3_omni_thinker_gspo_lora_math_dapo_nitrobrew_opd_separate_async_npu \
    trainer.val_before_train=false \
    trainer.test_freq=10 \
    trainer.save_freq=50 \
    trainer.total_epochs=100 \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
    trainer.resume_mode=disable \
    trainer.n_gpus_per_node="${TRAINER_DIES}" \
    trainer.nnodes=1 \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni.experimental.nitrobrew_opd_agent_loop.NitrobrewOPDAgentLoopManagerTQ \
    distillation.enabled=true \
    distillation.nnodes=1 \
    distillation.n_gpus_per_node="${TEACHER_DIES}" \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL}" \
    distillation.teacher_models.teacher_model.inference.name=vllm_omni \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size="${TEACHER_TP}" \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.7 \
    distillation.teacher_models.teacher_model.inference.max_model_len="${TEACHER_MAX_MODEL_LEN}" \
    distillation.teacher_models.teacher_model.inference.prompt_length="${TEACHER_PROMPT_LENGTH}" \
    distillation.teacher_models.teacher_model.inference.response_length="${MAX_RESPONSE_LENGTH}" \
    distillation.teacher_models.teacher_model.inference.enable_chunked_prefill=false \
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=false \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens="${TEACHER_MAX_MODEL_LEN}" \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.block_size=128 \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.output_mode="ar" \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe" \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.additional_config='{weight_nz_mode: 0}' \
    distillation.distillation_loss.loss_mode=nitrobrew \
    distillation.distillation_loss.use_policy_gradient=false \
    distillation.distillation_loss.kd_temperature=1.0 \
    "$@"
