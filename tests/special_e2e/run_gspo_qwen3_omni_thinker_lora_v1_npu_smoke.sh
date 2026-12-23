#!/usr/bin/env bash
# Qwen3-Omni Thinker GSPO + LoRA e2e V1 smoke test for Ascend NPU (minimal runtime).
#
# Ascend port of run_gspo_qwen3_omni_thinker_lora_v1_smoke.sh: same V1 trainer
# (verl_omni.trainer.main_omni, pipeline_name=qwen3_omni_moe), tiny random model,
# LoRA, GSPO and vLLM-Omni AR rollout, with the Thinker-only module filter. Only
# the device plumbing (CANN env, weight_nz_mode, cudagraph mode), the Ascend
# attention backend and the tiny-model head dimension (128 for the vLLM Ascend
# attention kernel) are adapted.
#
# Requires: verl, verl-omni, vllm-omni, vllm-ascend installed; an even, >= 2
# number of visible NPUs (defaults to 4 when NUM_NPUS is unset).
#
# Override via env: NUM_NPUS, ROLLOUT_TP, MODEL_PATH, DATA_DIR, TOTAL_TRAIN_STEPS.
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# lib_npu_e2e.sh defaults NUM_NPUS to 8 and validates the visible device count
# immediately on source, so pin this smoke's 4-NPU default before sourcing it.
# Otherwise the later default never applies (the lib already set 8) and a
# standalone run on a 4-NPU host exits inside the lib before reaching it.
# Explicit NUM_NPUS overrides are preserved either way.
NUM_NPUS=${NUM_NPUS:-4}

source "${SCRIPT_DIR}/lib_npu_e2e.sh"

ROLLOUT_TP=${ROLLOUT_TP:-2}
MODEL_PATH=${MODEL_PATH:-${HOME}/.cache/verl-omni-npu-smoke/Qwen3-Omni-GSPO}
DATA_DIR=${DATA_DIR:-${HOME}/data/gsm8k-npu}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-2}

if (( NUM_NPUS % ROLLOUT_TP != 0 )); then
    echo "NUM_NPUS (${NUM_NPUS}) must be divisible by ROLLOUT_TP (${ROLLOUT_TP})." >&2
    exit 2
fi

# V1 path: verl_omni only — pipeline registration is automatic.
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni
export CPATH=/usr/include${CPATH:+:$CPATH}
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

# Same Thinker-only module filter as the V1 example recipe.
EXCLUDE_MODULES=".*talker.*|.*code2wav.*|.*code_predictor.*|.*visual.*|.*audio_tower.*"

# ── Build tiny model (128-dim heads for the Ascend vLLM attention kernel) ────
python3 "${REPO_ROOT}/tests/special_e2e/build_qwen3_omni_tiny_random.py" \
    --output-dir "${MODEL_PATH}" --head-dim 128 --force

# ── Build dummy math dataset if either parquet is missing ────────────────────
# The generator writes train.parquet before test.parquet, so a crash between the
# two writes leaves only train.parquet behind. Regenerate when either file is
# missing; reuse the dataset only when both exist.
if [ ! -f "${DATA_DIR}/train.parquet" ] || [ ! -f "${DATA_DIR}/test.parquet" ]; then
    python3 "${REPO_ROOT}/tests/special_e2e/create_dummy_math_data.py" \
        --local_save_dir "${DATA_DIR}"
fi

# ── Run NPU V1 training (2 steps, LoRA, GSPO, vLLM-Omni AR rollout) ───────────
# Mirrors examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh
# device settings (SDPA attention, disabled remove-padding, PIECEWISE graphs)
# with the smoke-scale batch/rollout knobs from the GPU GSPO LoRA smoke.
#
# The actor is FSDP2 with no tensor parallel, so its data-parallel size equals
# NUM_NPUS. engine_workers asserts ppo_mini_batch_size * rollout.n is divisible
# by that DP size, so size the batch by NUM_NPUS instead of hard-coding it: with
# batch == mini == NUM_NPUS and rollout.n=2 the per-rank mini-batch stays a
# constant 2 across any even NUM_NPUS (a fixed 4/2 split only works for DP | 8).
python3 -m verl_omni.trainer.main_omni \
    "${NPU_RUNTIME_ARGS[@]}" \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size="${NUM_NPUS}" \
    data.max_prompt_length=256 \
    data.max_response_length=512 \
    data.val_max_samples=4 \
    data.truncation='error' \
    data.filter_overlong_prompts=true \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.model.exclude_modules="${EXCLUDE_MODULES}" \
    actor_rollout_ref.model.target_modules="['q_proj','k_proj','v_proj','o_proj']" \
    actor_rollout_ref.actor.freeze_vision_tower=true \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${NUM_NPUS}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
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
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.max_num_seqs=16 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=20480 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode="ar" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name="qwen3_omni_moe" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.compilation_config.cudagraph_mode=PIECEWISE \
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
    trainer.val_before_train=false \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    trainer.logger=console \
    trainer.project_name=verl-test \
    trainer.experiment_name=gspo-qwen3-omni-thinker-lora-e2e-v1-npu \
    trainer.n_gpus_per_node="${NUM_NPUS}" \
    trainer.nnodes=1 \
    trainer.test_freq=1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_training_steps="${TOTAL_TRAIN_STEPS}" \
    "$@"

echo "Qwen3-Omni Thinker GSPO+LoRA NPU e2e V1 smoke test passed (training completed successfully)."
