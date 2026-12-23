#!/usr/bin/env bash
# Qwen3-Omni Thinker GSPO + LoRA + on-policy distillation (OPD) e2e V1 smoke test.
#
# The omni_sync trainer scores every student rollout with a frozen vllm_omni
# teacher: the wiring of the MMK12 OPD recipe
# (examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_opd_npu.sh)
# over the GSPO smoke (run_gspo_qwen3_omni_thinker_lora_v1_smoke.sh). The
# teacher pool is a second resource pool, so the 2 GPUs split: the student
# keeps one (rollout, actor and ref collocated) and a TP=1 teacher replica
# takes the other.
#
# Student and teacher are tiny random checkpoints that share a tokenizer and
# differ in seed: the teacher must share the student's vocabulary, and its
# weights must differ so the distillation signal is not the student's own
# distribution.
#
# The actor runs on one GPU, so ppo_micro_batch_size_per_gpu equals the
# per-GPU batch: a smaller one enables FSDP2 no_sync, and torch then crashes
# on the unused vision and audio params.
#
# Step 1 must report a finite, nonzero distillation loss and gradient norm in
# the file logger, so a run whose teacher never scored the rollouts fails even
# though the trainer exits 0.
#
# Requires: verl, verl-omni, vllm-omni installed; exactly 2 GPUs.
#
# Override via env: NUM_GPUS, STUDENT_PATH, TEACHER_PATH, DATA_DIR, OUTPUT_DIR,
# TOTAL_TRAIN_STEPS. Arguments are appended as Hydra overrides.
set -xeuo pipefail

export NCCL_IB_DISABLE=1
export CPATH=/usr/include${CPATH:+:$CPATH}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

# V1 path: verl_omni only — pipeline registration is automatic.
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni

NUM_GPUS=${NUM_GPUS:-2}
if [[ "${NUM_GPUS}" -ne 2 ]]; then
    echo "The OPD smoke needs exactly 2 GPUs (one student, one teacher); got NUM_GPUS=${NUM_GPUS}." >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

STUDENT_PATH=${STUDENT_PATH:-}
TEACHER_PATH=${TEACHER_PATH:-}
DATA_DIR=${DATA_DIR:-${HOME}/data/gsm8k}
OUTPUT_DIR=${OUTPUT_DIR:-$(mktemp -d)}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-1}

# A checkpoint path given by the caller is used as is; only the tiny defaults
# are rebuilt.
if [[ -z "${STUDENT_PATH}" ]]; then
    STUDENT_PATH="${HOME}/models/tiny-random/Qwen3-Omni-opd-student"
    python3 "${REPO_ROOT}/tests/special_e2e/build_qwen3_omni_tiny_random.py" \
        --output-dir "${STUDENT_PATH}" --seed 0 --force
fi
if [[ -z "${TEACHER_PATH}" ]]; then
    TEACHER_PATH="${HOME}/models/tiny-random/Qwen3-Omni-opd-teacher"
    python3 "${REPO_ROOT}/tests/special_e2e/build_qwen3_omni_tiny_random.py" \
        --output-dir "${TEACHER_PATH}" --seed 1 --force
fi
if [[ "${STUDENT_PATH}" == "${TEACHER_PATH}" ]]; then
    echo "STUDENT_PATH and TEACHER_PATH are the same checkpoint (${STUDENT_PATH})." >&2
    echo "The teacher must differ from the student." >&2
    exit 2
fi

if [ ! -f "${DATA_DIR}/train.parquet" ]; then
    python3 "${REPO_ROOT}/tests/special_e2e/create_dummy_math_data.py" \
        --local_save_dir "${DATA_DIR}"
fi

# Same Thinker-only module filter as the V1 example recipe.
EXCLUDE_MODULES=".*talker.*|.*code2wav.*|.*code_predictor.*|.*visual.*|.*audio_tower.*"

# VERL_FILE_LOGGER_PATH routes the "file" logger's per-step metrics to JSONL.
VERL_FILE_LOGGER_PATH="${OUTPUT_DIR}/opd.jsonl" python3 -m verl_omni.trainer.main_omni \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size=4 \
    data.max_prompt_length=256 \
    data.max_response_length=512 \
    data.val_max_samples=4 \
    data.truncation='error' \
    data.filter_overlong_prompts=true \
    actor_rollout_ref.model.path="${STUDENT_PATH}" \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.exclude_modules="${EXCLUDE_MODULES}" \
    actor_rollout_ref.model.target_modules="['q_proj','k_proj','v_proj','o_proj']" \
    actor_rollout_ref.actor.freeze_vision_tower=true \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.clip_ratio_low=3e-4 \
    actor_rollout_ref.actor.clip_ratio_high=4e-4 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=20480 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode="ar" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe" \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=20480 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    reward.reward_manager.source=register \
    reward.reward_manager.name=naive \
    distillation.enabled=true \
    distillation.nnodes=1 \
    distillation.n_gpus_per_node=1 \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_PATH}" \
    distillation.teacher_models.teacher_model.inference.name=vllm_omni \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.6 \
    distillation.teacher_models.teacher_model.inference.max_model_len=1024 \
    distillation.teacher_models.teacher_model.inference.load_format=safetensors \
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=false \
    distillation.teacher_models.teacher_model.inference.temperature=1.0 \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.output_mode="ar" \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe" \
    distillation.distillation_loss.loss_mode=kl \
    distillation.distillation_loss.use_policy_gradient=true \
    trainer.val_before_train=false \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console","file"]' \
    trainer.project_name=verl-test \
    trainer.experiment_name=opd-qwen3-omni-thinker-lora-e2e-v1 \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_training_steps="${TOTAL_TRAIN_STEPS}" \
    "$@"

python3 - "${OUTPUT_DIR}/opd.jsonl" <<'PY'
import json
import math
import sys

with open(sys.argv[1]) as f:
    steps = {row["step"]: row["data"] for row in map(json.loads, f)}

metrics = steps[1]
abs_loss = metrics["actor/distillation/abs_loss"]
grad_norm = metrics["actor/grad_norm"]
assert math.isfinite(abs_loss) and abs_loss > 0, metrics
assert math.isfinite(grad_norm) and grad_norm > 0, metrics
print("step 1 actor/distillation/abs_loss:", abs_loss)
print("step 1 actor/grad_norm:", grad_norm)
PY

echo "Qwen3-Omni Thinker GSPO+LoRA+OPD e2e V1 smoke test passed."
