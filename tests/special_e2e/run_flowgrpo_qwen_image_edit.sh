#!/usr/bin/env bash
# FlowGRPO diffusion v1 sync e2e smoke test for Qwen-Image-Edit-Plus
# (vllm_omni rollout).
#
# Exercises the FlowGRPO pipeline with image editing model on the V1
# trainer (TransferQueue + StreamingDataloader, sync mode):
#   parquet load (with condition_image) -> vllm_omni rollout -> visual reward
#   (jpeg_compressibility, no reward model) -> flow_grpo -> FSDP LoRA -> sync.
#
# Requires: vllm-omni>=0.22, diffusers>=0.43.0,
#   tiny qwen-image-edit-plus at ~/models/tiny-random/qwen-image-edit-plus
set -xeuo pipefail

NUM_GPUS=${NUM_GPUS:-1}
MODEL_PATH=${MODEL_PATH:-${HOME}/models/tiny-random/qwen-image-edit-plus}
DATA_DIR=${DATA_DIR:-${HOME}/data/dummy_image_edit}
dummy_train_path=${TRAIN_FILES:-${DATA_DIR}/train.parquet}
dummy_test_path=${VAL_FILES:-${DATA_DIR}/test.parquet}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-1}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ACTOR_SP=${ACTOR_SP:-1}
ROLLOUT_WORKERS=${ROLLOUT_WORKERS:-$((NUM_GPUS / ROLLOUT_TP))}
if [[ "${ROLLOUT_WORKERS}" -lt 1 ]]; then
    echo "ROLLOUT_WORKERS must be >= 1 (NUM_GPUS=${NUM_GPUS}, ROLLOUT_TP=${ROLLOUT_TP})" >&2
    exit 2
fi

# Ulysses sequence parallelism needs the SP-capable native attention on both
# actor and rollout; FA3 (_flash_3_varlen_hub) does not support SP. Keep FA3 as
# the default for SP=1 (backward compatible).
if [[ "${ACTOR_SP}" -gt 1 ]]; then
    ATTN_BACKEND=${ATTN_BACKEND:-native}
    ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
else
    ATTN_BACKEND=${ATTN_BACKEND:-_flash_3_varlen_hub}
    ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-FLASH_ATTN}
fi

ENGINE=vllm_omni
max_prompt_length=512

# Target output resolution and condition-image resolution. Defaults are square
# (backward compatible); set both to a matching non-square aspect ratio (e.g.
# IMAGE_HEIGHT=144 IMAGE_WIDTH=256 COND_HEIGHT=288 COND_WIDTH=512 for 16:9) to
# exercise the fixed non-square condition path.
IMAGE_HEIGHT=${IMAGE_HEIGHT:-512}
IMAGE_WIDTH=${IMAGE_WIDTH:-512}
COND_HEIGHT=${COND_HEIGHT:-256}
COND_WIDTH=${COND_WIDTH:-256}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.5}

n_resp_per_prompt=2
micro_bsz_per_gpu=1
micro_bsz=$((micro_bsz_per_gpu * NUM_GPUS))
mini_bsz=${micro_bsz}
train_batch_size=$((mini_bsz * n_resp_per_prompt))

python3 tests/special_e2e/create_dummy_image_edit_data.py \
    --local_save_dir "${DATA_DIR}" \
    --train_size "${train_batch_size}" \
    --val_size 4 \
    --image-width "${COND_WIDTH}" \
    --image-height "${COND_HEIGHT}"

# FlowGRPO with jpeg_compressibility rule reward and no reward model.
python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="${dummy_train_path}" \
    data.val_files="${dummy_test_path}" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    actor_rollout_ref.model.algorithm=flow_grpo \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out']" \
    actor_rollout_ref.model.attn_backend=${ATTN_BACKEND} \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${ACTOR_SP} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.04 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.rollout_attn_backend=${ROLLOUT_ATTN_BACKEND} \
    actor_rollout_ref.rollout.name=${ENGINE} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.agent.num_workers=${ROLLOUT_WORKERS} \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.pipeline.height=${IMAGE_HEIGHT} \
    actor_rollout_ref.rollout.pipeline.width=${IMAGE_WIDTH} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=4.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=${max_prompt_length} \
    actor_rollout_ref.rollout.algo.noise_level=1.0 \
    actor_rollout_ref.rollout.algo.sde_type="sde" \
    actor_rollout_ref.rollout.algo.sde_window_size=2 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,4]" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    trainer.logger=console \
    trainer.project_name=verl-test \
    trainer.experiment_name=flowgrpo-qwen-image-edit-v1-sync-e2e \
    trainer.log_val_generations=0 \
    trainer.n_gpus_per_node=${NUM_GPUS} \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.resume_mode=disable \
    trainer.total_training_steps=${TOTAL_TRAIN_STEPS} \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"

echo "FlowGRPO Qwen-Image-Edit v1 sync e2e test passed (training completed successfully)."
