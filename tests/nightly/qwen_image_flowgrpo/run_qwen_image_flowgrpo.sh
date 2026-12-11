#!/usr/bin/env bash
# Nightly Qwen-Image FlowGRPO regression on local tiny random weights.
# V1 sync trainer only (verl_omni.trainer.main_diffusion_v1).
set -xeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd)

export L3_TEST_CASE=${L3_TEST_CASE:-qwen_image_flowgrpo}
export L3_ALGORITHM=${L3_ALGORITHM:-flowgrpo}
export L3_CASE_LABEL=${L3_CASE_LABEL:-"Qwen-Image FlowGRPO single-sample"}
export L3_DATA_SOURCE=${L3_DATA_SOURCE:-qwen_image_flowgrpo}
export NUM_GPUS=${NUM_GPUS:-1}
export REWARD_TP=${REWARD_TP:-1}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
N_RESP_PER_PROMPT=${N_RESP_PER_PROMPT:-4}
MICRO_BSZ_PER_GPU=${MICRO_BSZ_PER_GPU:-4}
MICRO_BSZ=$((MICRO_BSZ_PER_GPU * NUM_GPUS))
MINI_BSZ=${MICRO_BSZ}
export TRAIN_BATCH_SIZE=$((MINI_BSZ * N_RESP_PER_PROMPT))

ENGINE=vllm_omni
REWARD_ENGINE=vllm
ATTN_BACKEND=${ATTN_BACKEND:-native}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}

run_flowgrpo() {
    bash "${REPO_ROOT}/tests/nightly/run_l3_case.sh" \
    algorithm.adv_estimator=flow_grpo \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.shuffle=false \
    data.seed=42 \
    actor_rollout_ref.model.path="${MODEL_PATH:-${HOME}/models/tiny-random/Qwen-Image}" \
    actor_rollout_ref.model.tokenizer_path="${TOKENIZER_PATH:-${MODEL_PATH:-${HOME}/models/tiny-random/Qwen-Image}/tokenizer}" \
    actor_rollout_ref.model.attn_backend=${ATTN_BACKEND} \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.target_modules=all-linear \
    actor_rollout_ref.model.pipeline.height=256 \
    actor_rollout_ref.model.pipeline.width=256 \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BSZ_PER_GPU} \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.shuffle=false \
    actor_rollout_ref.actor.data_loader_seed=42 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.seed=42 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_grpo \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BSZ_PER_GPU} \
    actor_rollout_ref.rollout.rollout_attn_backend=${ROLLOUT_ATTN_BACKEND} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=${ENGINE} \
    actor_rollout_ref.rollout.n=${N_RESP_PER_PROMPT} \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.pipeline.height=256 \
    actor_rollout_ref.rollout.pipeline.width=256 \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=${MAX_PROMPT_LENGTH} \
    actor_rollout_ref.rollout.algo.noise_level=0.0 \
    actor_rollout_ref.rollout.algo.sde_type=sde \
    actor_rollout_ref.rollout.algo.sde_window_size=2 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,2]" \
    actor_rollout_ref.rollout.algo.sde_window_seed=42 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MICRO_BSZ_PER_GPU} \
    reward.num_workers=$((NUM_GPUS / REWARD_TP)) \
    reward.reward_model.enable=False \
    reward.reward_manager.name=MultiVisualRewardManager \
    +reward.models.ocr.backend=engine \
    +reward.models.ocr.offload=True \
    +reward.models.ocr.model_path="${REWARD_MODEL_PATH:-${HOME}/models/tiny-random/qwen3-vl}" \
    +reward.models.ocr.n_gpus_per_node=${NUM_GPUS} \
    +reward.models.ocr.nnodes=1 \
    +reward.models.ocr.rollout.name=${REWARD_ENGINE} \
    +reward.models.ocr.rollout.tensor_model_parallel_size=${REWARD_TP} \
    +reward.models.ocr.rollout.gpu_memory_utilization=0.4 \
    +reward.models.ocr.rollout.enforce_eager=True \
    +reward.models.ocr.rollout.do_sample=False \
    +reward.models.ocr.rollout.temperature=0.0 \
    +reward.models.ocr.rollout.full_determinism=${NIGHTLY_REWARD_FULL_DETERMINISM:-False} \
    +reward.models.ocr.rollout.seed=${NIGHTLY_DETERMINISTIC_SEED:-42} \
    +reward.models.ocr.rollout.prompt_length=${MAX_PROMPT_LENGTH} \
    +reward.models.ocr.rollout.response_length=32 \
    +reward.reward_functions.ocr.path=pkg://verl_omni.utils.reward_score.genrm_ocr \
    +reward.reward_functions.ocr.name=compute_score_ocr \
    +reward.reward_functions.ocr.weight=1.0 \
    +reward.reward_functions.ocr.required=True \
    +reward.reward_functions.ocr.use_rollout_sampling_params=True \
    trainer.logger=console \
    trainer.project_name=verl-nightly \
    trainer.experiment_name=qwen-image-flowgrpo-nightly \
    trainer.log_val_generations=0 \
    trainer.n_gpus_per_node=${NUM_GPUS} \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_training_steps=${TOTAL_TRAIN_STEPS:-20} \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
}

if [[ "${L3_TRAJECTORY_AB_ONLY:-0}" != "1" ]]; then
    run_flowgrpo "$@"
fi
if [[ "${L3_REFRESH_BASELINE:-0}" == "1" ]]; then
    exit 0
fi

# Use the same rollout-side rule reward in both runs. The existing OCR
# baseline uses driver-side reward and is kept separate from this comparison.
ab_case="${L3_TEST_CASE}_trajectory"
ab_steps="${L3_TRAJECTORY_AB_STEPS:-6}"
output_root="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/debug_dumps}"
for projected in false true; do
    (
        export L3_TEST_CASE="${ab_case}_${projected}"
        export L3_DATA_SOURCE=jpeg_compressibility
        export CURRENT_DUMP_DIR="${output_root}/current/${L3_TEST_CASE}"
        export LOG_DIR="${output_root}/logs/${L3_TEST_CASE}"
        export TOTAL_TRAIN_STEPS="${ab_steps}" L3_METRICS_ONLY=1
        export DEBUG_DUMP_STEPS="" DEBUG_DUMP_TQ_TRAINING_READ=1
        run_flowgrpo \
            '~reward.models.ocr' \
            '~reward.reward_functions.ocr' \
            +reward.reward_functions.jpeg.path=pkg://verl_omni.utils.reward_score.jpeg_compressibility \
            +reward.reward_functions.jpeg.name=compute_score \
            +reward.reward_functions.jpeg.weight=1.0 \
            +reward.reward_functions.jpeg.required=True \
            actor_rollout_ref.rollout.algo.noise_level=0.7 \
            'actor_rollout_ref.model.trajectory_fields.required=[all_latents,prompt_embeds,prompt_embeds_mask]' \
            'actor_rollout_ref.model.trajectory_fields.optional=[negative_prompt_embeds,negative_prompt_embeds_mask]' \
            "trainer.v1.worker_side_trajectory=${projected}" \
            "$@"
    )
done
python3 "${REPO_ROOT}/tests/nightly/compare_trajectory_reads.py" \
    "${output_root}/current/${ab_case}_false/metrics.json" \
    "${output_root}/current/${ab_case}_true/metrics.json" \
    "${output_root}/logs/${ab_case}/comparison.json" \
    --steps "${ab_steps}"
