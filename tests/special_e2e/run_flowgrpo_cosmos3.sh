#!/usr/bin/env bash
# FlowGRPO V1 synchronous E2E GPU smoke test for Cosmos3 (T2I and first-frame I2V).
#
# Exercises synthetic tiny-random Cosmos3 checkpoints across both supported backbones
# (Edge relu2 / Cosmos3OmniPipeline and Qwen3 silu / Cosmos3OmniDiffusersPipeline),
# with real Karras UniPC scheduler JSON on disk, text_tokenizer/ formatting,
# FP32 FlowMatch SDE rollouts, worker-side TransferQueue trajectories, FSDP2 LoRA
# replay, and remapped LoRA rollout sync.
#
# Usage:
#   NUM_GPUS=1 bash tests/special_e2e/run_flowgrpo_cosmos3.sh
#   NUM_GPUS=1 VARIANT=edge TASK=t2i bash tests/special_e2e/run_flowgrpo_cosmos3.sh
set -xeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NUM_GPUS=${NUM_GPUS:-1}
VARIANT=${VARIANT:-all}
TASK=${TASK:-all}
TOTAL_TRAIN_STEPS=${TOTAL_TRAIN_STEPS:-1}
MODEL_ROOT=${MODEL_ROOT:-${HOME}/models/tiny-random}
DATA_ROOT=${DATA_ROOT:-${HOME}/data/dummy_cosmos3_flowgrpo}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.45}
ATTN_BACKEND=${ATTN_BACKEND:-native}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-TORCH_SDPA}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
HEIGHT=${HEIGHT:-64}
WIDTH=${WIDTH:-64}
I2V_NUM_FRAMES=${I2V_NUM_FRAMES:-9}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-4}
# V1 TransferQueue (9 CPUs) + 4-GPU colocated placement group (12 CPUs) + runner exceed 16 CPUs.
RAY_NUM_CPUS=${RAY_NUM_CPUS:-40}

EXTRA_ARGS=("$@")

if (( NUM_GPUS <= 0 )); then
    echo "NUM_GPUS must be a positive integer, got ${NUM_GPUS}" >&2
    exit 1
fi
if (( NUM_INFERENCE_STEPS < 4 )); then
    echo "NUM_INFERENCE_STEPS must be >= 4 for sde_window_range=[0,3], got ${NUM_INFERENCE_STEPS}" >&2
    exit 1
fi
case "${VARIANT}" in
    all|edge|qwen3) ;;
    *)
        echo "Unsupported VARIANT=${VARIANT}; expected one of: all, edge, qwen3" >&2
        exit 1
        ;;
esac
case "${TASK}" in
    all|t2i|i2v) ;;
    *)
        echo "Unsupported TASK=${TASK}; expected one of: all, t2i, i2v" >&2
        exit 1
        ;;
esac

n_resp_per_prompt=2
micro_bsz_per_gpu=1
micro_bsz=$((micro_bsz_per_gpu * NUM_GPUS))
mini_bsz=${micro_bsz}
train_batch_size=$((mini_bsz * n_resp_per_prompt))

run_case() {
    local variant="$1"
    local task="$2"
    local model_dir="${MODEL_ROOT}/cosmos3-${variant}"
    local data_dir="${DATA_ROOT}/${variant}_${task}"
    local reward_path="${REPO_ROOT}/tests/special_e2e/minimax_h3_dummy_reward.py"

    python3 "${REPO_ROOT}/tests/special_e2e/build_cosmos3_tiny_random.py" \
        --variant "${variant}" \
        --output-dir "${model_dir}"

    if [[ "${task}" == "t2i" ]]; then
        python3 "${REPO_ROOT}/tests/special_e2e/create_dummy_diffusion_data.py" \
            --local_save_dir "${data_dir}" \
            --train_size "${train_batch_size}" \
            --val_size 2
        local num_frames=1
        local flow_shift="3.0"
        local sde_type="sde"
        local output_type="image"
        local traj_required='[all_latents,all_next_latents,cond_input_ids,cond_attention_mask,uncond_input_ids,uncond_attention_mask]'
    elif [[ "${task}" == "i2v" ]]; then
        python3 "${REPO_ROOT}/tests/special_e2e/create_dummy_image_edit_data.py" \
            --local_save_dir "${data_dir}" \
            --train_size "${train_batch_size}" \
            --val_size 2 \
            --image-width "${WIDTH}" \
            --image-height "${HEIGHT}" \
            --negative-prompt-mode text-only
        local num_frames="${I2V_NUM_FRAMES}"
        local flow_shift="12.0"
        local sde_type="cps"
        local output_type="pt"
        local traj_required='[all_latents,all_next_latents,cond_input_ids,cond_attention_mask,uncond_input_ids,uncond_attention_mask,condition_image_latents]'
    else
        echo "Unsupported task=${task}; expected 't2i' or 'i2v'" >&2
        exit 1
    fi

    echo "===== Cosmos3 FlowGRPO smoke: variant=${variant}, task=${task}, num_gpus=${NUM_GPUS} ====="
    python3 -m verl_omni.trainer.main_diffusion_v1 \
        data.train_files="${data_dir}/train.parquet" \
        data.val_files="${data_dir}/test.parquet" \
        data.train_batch_size=${train_batch_size} \
        data.max_prompt_length=${MAX_PROMPT_LENGTH} \
        actor_rollout_ref.model.algorithm=flow_grpo \
        actor_rollout_ref.model.path="${model_dir}" \
        actor_rollout_ref.model.tokenizer_path="${model_dir}/text_tokenizer" \
        actor_rollout_ref.model.lora_rank=4 \
        actor_rollout_ref.model.lora_alpha=8 \
        actor_rollout_ref.model.target_modules="['add_q_proj','add_k_proj','add_v_proj','to_add_out']" \
        actor_rollout_ref.model.fsdp_layer_prefixes="['layers.']" \
        actor_rollout_ref.model.attn_backend=${ATTN_BACKEND} \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        "actor_rollout_ref.model.trajectory_fields.required=${traj_required}" \
        actor_rollout_ref.actor.strategy=fsdp2 \
        actor_rollout_ref.actor.optim.lr=1e-4 \
        actor_rollout_ref.actor.optim.weight_decay=0.0001 \
        actor_rollout_ref.actor.ppo_mini_batch_size=${mini_bsz} \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
        actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_coef=0.04 \
        actor_rollout_ref.rollout.name=vllm_omni \
        actor_rollout_ref.rollout.max_num_seqs=1 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.rollout_attn_backend=${ROLLOUT_ATTN_BACKEND} \
        actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
        actor_rollout_ref.rollout.seed=42 \
        actor_rollout_ref.rollout.agent.num_workers=${NUM_GPUS} \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.layered_summon=True \
        actor_rollout_ref.rollout.calculate_log_probs=True \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
        actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION} \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH} \
        actor_rollout_ref.rollout.pipeline.task="${task}" \
        actor_rollout_ref.rollout.pipeline.height=${HEIGHT} \
        actor_rollout_ref.rollout.pipeline.width=${WIDTH} \
        actor_rollout_ref.rollout.pipeline.num_frames=${num_frames} \
        actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
        actor_rollout_ref.rollout.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
        actor_rollout_ref.rollout.pipeline.guidance_scale=4.0 \
        actor_rollout_ref.rollout.pipeline.video_flow_shift=${flow_shift} \
        actor_rollout_ref.rollout.pipeline.max_sequence_length=${MAX_PROMPT_LENGTH} \
        +actor_rollout_ref.rollout.pipeline.output_type="${output_type}" \
        actor_rollout_ref.rollout.algo.noise_level=0.8 \
        actor_rollout_ref.rollout.algo.sde_type="${sde_type}" \
        actor_rollout_ref.rollout.algo.sde_window_size=2 \
        actor_rollout_ref.rollout.algo.sde_window_range="[0,3]" \
        actor_rollout_ref.rollout.algo.sde_window_seed=42 \
        actor_rollout_ref.rollout.val_kwargs.pipeline.task="${task}" \
        actor_rollout_ref.rollout.val_kwargs.pipeline.height=${HEIGHT} \
        actor_rollout_ref.rollout.val_kwargs.pipeline.width=${WIDTH} \
        actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=${num_frames} \
        actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate=24.0 \
        actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=${NUM_INFERENCE_STEPS} \
        actor_rollout_ref.rollout.val_kwargs.pipeline.guidance_scale=4.0 \
        actor_rollout_ref.rollout.val_kwargs.pipeline.video_flow_shift=${flow_shift} \
        +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type="${output_type}" \
        actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_bsz_per_gpu} \
        reward.num_workers=1 \
        reward.reward_model.enable=False \
        reward.custom_reward_function.path="${reward_path}" \
        reward.custom_reward_function.name=compute_score \
        trainer.logger=console \
        trainer.project_name=verl-test \
        trainer.experiment_name="flowgrpo-cosmos3-${variant}-${task}-v1-sync-e2e" \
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
        trainer.v1.worker_side_trajectory=true \
        ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS} \
        "${EXTRA_ARGS[@]}"
}

if [[ "${VARIANT}" == "all" ]]; then
    if [[ "${TASK}" == "all" ]]; then
        run_case edge t2i
        run_case edge i2v
        run_case qwen3 t2i
        run_case qwen3 i2v
    else
        run_case edge "${TASK}"
        run_case qwen3 "${TASK}"
    fi
else
    if [[ "${TASK}" == "all" ]]; then
        run_case "${VARIANT}" t2i
        run_case "${VARIANT}" i2v
    else
        run_case "${VARIANT}" "${TASK}"
    fi
fi

echo "Cosmos3 FlowGRPO V1 sync E2E smoke test passed."
