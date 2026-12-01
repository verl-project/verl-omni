#!/usr/bin/env bash
# Shared LTX-2.3 DualGRPO launcher. Wrappers set LTX_TASK and LTX_FREEZE_DIFFUSION.
# Composite training runs on the v0 trainer. The outcome reward matches LTX FlowGRPO:
# CLAP plus ImageBind, aggregated as one combined score. AR training uses the mean of
# that combined score over the n samples of each trace; there is no separate AR term.
set -euo pipefail
set -x

: "${LTX_TASK:?LTX_TASK must be t2av or ti2va}"
: "${LTX_FREEZE_DIFFUSION:?LTX_FREEZE_DIFFUSION must be true or false}"

export WANDB_MODE=${WANDB_MODE:-offline}

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-dg845/LTX-2.3-Diffusers}
NUM_GPUS=${NUM_GPUS:-8}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-100}

if [[ "$LTX_TASK" == "ti2va" ]]; then
    DATA_DIR=${DATA_DIR:-$WORKSPACE/data/ltx2_ti2va/verl_omni}
    ROLLOUT_TP=${ROLLOUT_TP:-1}
    task_args=(
        actor_rollout_ref.rollout.pipeline.task=ti2va
        actor_rollout_ref.rollout.val_kwargs.pipeline.task=ti2va
    )
elif [[ "$LTX_TASK" == "t2av" ]]; then
    DATA_DIR=${DATA_DIR:-$WORKSPACE/data/vid_prompt/verl_omni}
    ROLLOUT_TP=${ROLLOUT_TP:-2}
    task_args=()
else
    echo "LTX_TASK must be t2av or ti2va, got $LTX_TASK" >&2
    exit 1
fi

freeze_args=()
if [[ "$LTX_FREEZE_DIFFUSION" == "true" ]]; then
    freeze_args=(actor_rollout_ref.model.freeze_diffusion=True)
elif [[ "$LTX_FREEZE_DIFFUSION" != "false" ]]; then
    echo "LTX_FREEZE_DIFFUSION must be true or false, got $LTX_FREEZE_DIFFUSION" >&2
    exit 1
fi

train_path=$DATA_DIR/train.parquet
test_path=$DATA_DIR/test.parquet

script_path=$(readlink -f "$0")
script_name=$(basename "$script_path" .sh)
repo_root=$(dirname "$script_path")
while [[ "$repo_root" != "/" && ! -f "$repo_root/LICENSE" ]]; do
    repo_root=$(dirname "$repo_root")
done
if [[ ! -f "$repo_root/LICENSE" ]]; then
    echo "Unable to locate repo root from $script_path: no LICENSE found" >&2
    exit 1
fi

output_dir=${OUTPUT_DIR:-$repo_root/outputs/$script_name}
checkpoint_dir=$output_dir/checkpoints
run_timestamp=$(date +"%Y%m%d_%H%M")
log_file=$output_dir/logs/$run_timestamp/${NODE_RANK:-0}.log
mkdir -p "$checkpoint_dir" "$(dirname "$log_file")"
exec > >(tee -a "$log_file") 2>&1

ltx_lora_targets="['attn1.to_q','attn1.to_k','attn1.to_v','attn1.to_out.0','attn2.to_q','attn2.to_k','attn2.to_v','attn2.to_out.0','audio_attn1.to_q','audio_attn1.to_k','audio_attn1.to_v','audio_attn1.to_out.0','audio_attn2.to_q','audio_attn2.to_k','audio_attn2.to_v','audio_attn2.to_out.0','audio_to_video_attn.to_q','audio_to_video_attn.to_k','audio_to_video_attn.to_v','audio_to_video_attn.to_out.0','video_to_audio_attn.to_q','video_to_audio_attn.to_k','video_to_audio_attn.to_v','video_to_audio_attn.to_out.0','ff.net.0.proj','ff.net.2','audio_ff.net.0.proj','audio_ff.net.2']"

python3 -m verl_omni.trainer.main_diffusion \
    trainer.use_v1=false \
    data.train_files="$train_path" \
    data.val_files="$test_path" \
    data.train_batch_size=16 \
    data.val_max_samples=128 \
    data.max_prompt_length=1024 \
    data.truncation=error \
    data.seed=42 \
    algorithm.adv_estimator=flow_grpo \
    algorithm.global_std=True \
    actor_rollout_ref.model.model_type=diffusion_composite_model \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.algorithm=dual_grpo \
    actor_rollout_ref.model.train_ar=True \
    "${freeze_args[@]}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.model.target_modules="$ltx_lora_targets" \
    actor_rollout_ref.model.ar.target_modules=all-linear \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.ar.optim.lr=2e-6 \
    actor_rollout_ref.model.fsdp_layer_prefixes="['transformer_blocks.']" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.optim.weight_decay=1e-4 \
    actor_rollout_ref.actor.optim.betas="[0.9,0.999]" \
    actor_rollout_ref.actor.optim.override_optimizer_config="{eps: 1e-8}" \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=dual_grpo \
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-4 \
    actor_rollout_ref.actor.diffusion_loss.adv_clip_max=5.0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    +actor_rollout_ref.actor.fsdp_config.use_dynamic_bsz=False \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
    actor_rollout_ref.rollout.prompt_length=1024 \
    actor_rollout_ref.rollout.m=8 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS / ROLLOUT_TP)) \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni.agent_loop.composite_agent_loop.CompositeAgentLoopManager \
    actor_rollout_ref.rollout.agent.default_agent_loop=ltx2_composite_single_turn_agent \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.ar_calculate_log_probs=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.ar.response_length=512 \
    actor_rollout_ref.rollout.pipeline.height=256 \
    actor_rollout_ref.rollout.pipeline.width=384 \
    actor_rollout_ref.rollout.pipeline.num_frames=81 \
    actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=24 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=4.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=1024 \
    +actor_rollout_ref.rollout.pipeline.output_type=pt \
    "${task_args[@]}" \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    actor_rollout_ref.rollout.algo.sde_type=cps \
    actor_rollout_ref.rollout.algo.sde_window_range="[0,10]" \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    actor_rollout_ref.rollout.algo.sde_contiguous=False \
    actor_rollout_ref.rollout.algo.sde_window_seed=42 \
    actor_rollout_ref.rollout.val_kwargs.ar.response_length=512 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.height=256 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.width=384 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=81 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=50 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.guidance_scale=4.0 \
    +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=pt \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
    reward.custom_reward_function.name=_multi_reward_placeholder \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    '+reward.reward_functions.clap.path=pkg://verl_omni.utils.reward_score.clap' \
    '+reward.reward_functions.clap.name=compute_score' \
    '+reward.reward_functions.clap.weight=1.0' \
    '+reward.reward_functions.clap.device=cuda:0' \
    '+reward.reward_functions.clap.model_name_or_path=laion/larger_clap_general' \
    '+reward.models.imagebind.backend=native' \
    '+reward.models.imagebind.model_path=.checkpoints/imagebind_huge.pth' \
    '+reward.models.imagebind.offload=false' \
    '+reward.models.imagebind.placement.devices=[1]' \
    '+reward.models.imagebind.executor.model=verl_omni.utils.reward_score.imagebind:ImageBindModel' \
    '+reward.reward_functions.imagebind.path=pkg://verl_omni.utils.reward_score.imagebind' \
    '+reward.reward_functions.imagebind.name=compute_score_native' \
    '+reward.reward_functions.imagebind.weight=1.0' \
    '+reward.reward_functions.imagebind.model=imagebind' \
    '+reward.reward_functions.imagebind.mode=audio_video' \
    reward.aggregation=weighted_sum \
    trainer.logger='["console","tensorboard","wandb"]' \
    trainer.project_name=dual_grpo \
    trainer.experiment_name="$script_name" \
    trainer.default_local_dir="$checkpoint_dir" \
    trainer.log_val_generations=4 \
    trainer.video_fps=24 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=20 \
    trainer.total_epochs=15 \
    trainer.total_training_steps="$TOTAL_TRAINING_STEPS" \
    "$@"
