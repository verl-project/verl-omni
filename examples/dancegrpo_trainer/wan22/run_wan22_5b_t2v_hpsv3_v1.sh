#!/usr/bin/env bash
# Wan2.2 LoRA RL with DanceGRPO (V1 trainer: TransferQueue + ReplayBuffer + sync mode).
#
# Model: Wan-AI/Wan2.2-TI2V-5B-Diffusers (text+image-to-video, used in T2V mode)
# Algorithm: DanceGRPO (reuses FlowGRPO's advantage estimator and loss)
# Reward: HPSv3 (Human Preference Score v3) - custom reward model
#
# This is the default CUDA recipe for Wan2.2 DanceGRPO. It uses
# `verl_omni.trainer.main_diffusion_v1`, which selects
# `PolicyGradientDiffusionTrainerV1Sync` via `trainer.v1.trainer_mode=sync`.
# TransferQueue is force-enabled inside the runner, so it does not need to be
# set on the CLI. NPU auto-detect remains on the deprecated v0 script.
#
# Reference (deprecated v0 script):
# verl-omni/examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_auto.sh
# Reference: https://github.com/XueZeyue/DanceGRPO and https://github.com/verl-project/verl-recipe/blob/main/dance_grpo/dance_grpo_mindspeed_mm/
set -xo pipefail

DEVICE="gpu"
ATTENTION_BACKEND='native'
ROLLOUT_ATTN_BACKEND='TORCH_SDPA'
NUM_GPUS_ACTOR_ROLLOUT_REWARD=${NUM_GPUS_ACTOR_ROLLOUT_REWARD:-${NUM_GPUS:-8}}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-"wan22_5b_t2v_hpsv3_gpu_v1"}
PROJECT_NAME=${PROJECT_NAME:-"dance_grpo"}

WORKSPACE=${WORKSPACE:-$HOME}

train_files_path=${TRAIN_FILES_PATH:-$WORKSPACE/data/hpsv3/train.parquet}
val_files_path=${VAL_FILES_PATH:-$WORKSPACE/data/hpsv3/test.parquet}

model_name=${MODEL_NAME:-Wan-AI/Wan2.2-TI2V-5B-Diffusers}
reward_model_path=${CUSTOM_REWARD_MODEL_PATH:-$WORKSPACE/CKPT/HPSv3/HPSv3.safetensors}
HPSV3_BASE_MODEL_PATH=${HPSV3_BASE_MODEL_PATH:-Qwen/Qwen2-VL-7B-Instruct}
HPSV3_DEVICE_INDEX=${HPSV3_DEVICE_INDEX:-0}
HPSV3_REQUEST_BATCH_SIZE=${HPSV3_REQUEST_BATCH_SIZE:-64}
HPSV3_FRAME_BATCH_SIZE=${HPSV3_FRAME_BATCH_SIZE:-4}

legacy_reward=false
overrides=()
legacy_overrides=()
for override in "$@"; do
    key=${override%%=*}
    key=${key#++}
    key=${key#+}
    value=${override#*=}
    legacy_override=$override
    case "$key" in
        reward.custom_reward_function.reward_kwargs.max_batch_size)
            override="++reward.models.hpsv3.executor.kwargs.max_frames_per_forward=$value"
            legacy_override="++$key=$value"
            ;;
        reward.custom_reward_function.reward_kwargs.num_frames|reward.custom_reward_function.reward_kwargs.top_fraction|reward.custom_reward_function.reward_kwargs.score_cap|reward.custom_reward_function.reward_kwargs.reward_scale)
            override="++reward.reward_functions.hpsv3.${key##*.}=$value"
            ;;
        reward.custom_reward_function|reward.custom_reward_function.*|'~reward.custom_reward_function'|'~reward.custom_reward_function.'*)
            legacy_reward=true
            ;;
        reward|reward.reward_manager|reward.reward_manager.module|reward.reward_model|reward.accelerator_workers|trainer|trainer.v1)
            # Let Hydra resolve mapping overrides on the original reward path.
            legacy_reward=true
            ;;
        trainer.v1.worker_side_trajectory|reward.accelerator_workers.enabled|reward.reward_model.enable)
            case "$value" in
                [Ff][Aa][Ll][Ss][Ee]) ;;
                *) legacy_reward=true ;;
            esac
            ;;
        reward.reward_manager.name)
            [[ $value == MultiVisualRewardManager ]] || legacy_reward=true
            ;;
        reward.reward_manager.source)
            [[ $value == importlib ]] || legacy_reward=true
            ;;
        reward.reward_manager.module.path)
            [[ $value == pkg://verl_omni.reward_loop.reward_manager ]] || legacy_reward=true
            ;;
        reward.num_workers)
            [[ $value == 1 ]] || legacy_reward=true
            ;;
    esac
    overrides+=("$override")
    legacy_overrides+=("$legacy_override")
done

if [[ $legacy_reward == true ]]; then
    export custom_reward_model_path="$reward_model_path"
    reward_args=(
        reward.custom_reward_function.path=verl_omni/utils/reward_score/hpsv3_reward.py
        reward.custom_reward_function.name=compute_score_hpsv3
        +reward.custom_reward_function.reward_kwargs.max_batch_size=4
    )
    overrides=("${legacy_overrides[@]}")
else
    reward_args=(
        reward.reward_model.enable_resource_pool=False
        reward.reward_manager.name=MultiVisualRewardManager
        reward.reward_manager.source=importlib
        reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager
        +reward.models.hpsv3.backend=native
        +reward.models.hpsv3.offload=true
        "+reward.models.hpsv3.model_path=$reward_model_path"
        "+reward.models.hpsv3.placement.devices=[$HPSV3_DEVICE_INDEX]"
        +reward.models.hpsv3.executor.model=pkg://verl_omni.utils.reward_score.scorers.hpsv3:HPSv3Scorer
        "+reward.models.hpsv3.executor.kwargs.base_model_path=$HPSV3_BASE_MODEL_PATH"
        "+reward.models.hpsv3.executor.kwargs.max_batch_size=$HPSV3_REQUEST_BATCH_SIZE"
        "+reward.models.hpsv3.executor.kwargs.max_frames_per_forward=$HPSV3_FRAME_BATCH_SIZE"
        +reward.reward_functions.hpsv3.path=pkg://verl_omni.utils.reward_score.scorers.hpsv3
        +reward.reward_functions.hpsv3.name=compute_score_hpsv3_batched
        +reward.reward_functions.hpsv3.model=hpsv3
        +reward.reward_functions.hpsv3.weight=1.0
        +reward.reward_functions.hpsv3.required=true
        reward.aggregation=weighted_sum
    )
fi
set -- "${overrides[@]}"

ROLLOUT_TP=${ROLLOUT_TP:-1}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}

ENGINE=vllm_omni

python3 -m verl_omni.trainer.main_diffusion_v1 \
    trainer.device=$DEVICE \
    algorithm.adv_estimator=dance_grpo \
    actor_rollout_ref.model.algorithm=dance_grpo \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=dance_grpo \
    data.train_files=$train_files_path \
    data.val_files=$val_files_path \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=1024 \
    data.seed=42 \
    actor_rollout_ref.model.path=$model_name \
    'actor_rollout_ref.model.trajectory_fields.required=[all_latents,prompt_embeds]' \
    'actor_rollout_ref.model.trajectory_fields.optional=[prompt_embeds_mask,negative_prompt_embeds,negative_prompt_embeds_mask]' \
    actor_rollout_ref.model.attn_backend=$ATTENTION_BACKEND \
    actor_rollout_ref.model.custom_chat_template='"{% if messages %}{% for message in messages %}{% if message[\"role\"] == \"user\" %}{{ message[\"content\"] }}{% endif %}{% endfor %}{% endif %}</s>"' \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.wrap_policy.min_num_params=10000 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS_ACTOR_ROLLOUT_REWARD / ROLLOUT_TP)) \
    actor_rollout_ref.rollout.rollout_attn_backend=$ROLLOUT_ATTN_BACKEND \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=5.0 \
    actor_rollout_ref.rollout.pipeline.height=704 \
    actor_rollout_ref.rollout.pipeline.width=1280 \
    actor_rollout_ref.rollout.pipeline.num_frames=8 \
    +actor_rollout_ref.rollout.pipeline.output_type=np \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=5.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=1024 \
    +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=np \
    actor_rollout_ref.rollout.algo.noise_level=1.2 \
    actor_rollout_ref.rollout.algo.sde_type="dance_sde" \
    actor_rollout_ref.rollout.algo.sde_window_size=2 \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,5]" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=50 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    "${reward_args[@]}" \
    trainer.logger='["console", "tensorboard"]' \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.log_val_generations=8 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NUM_GPUS_ACTOR_ROLLOUT_REWARD \
    trainer.nnodes=1 \
    trainer.save_freq=30 \
    trainer.test_freq=30 \
    trainer.total_epochs=15 \
    trainer.total_training_steps=120 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync "$@" \
    2>&1 | tee run_wan22_5b_t2v_hpsv3_gpu_v1.log
