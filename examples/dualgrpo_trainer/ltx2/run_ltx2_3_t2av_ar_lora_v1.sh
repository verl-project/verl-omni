#!/usr/bin/env bash
set -euo pipefail

if (( $# != 0 )) && ! [[ ${1:-} == --cfg && ${2:-} == job &&
    ( $# == 2 || ( $# == 3 && ${3:-} == --resolve ) ) ]]; then
    echo "Usage: $0 [--cfg job [--resolve]]. Set sampling and paths through the environment." >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo_root"

: "${MODEL_PATH:?Set MODEL_PATH to the LTX-2.3 Diffusers checkpoint}"
: "${CLAP_MODEL_PATH:?Set CLAP_MODEL_PATH to the local CLAP checkpoint}"
: "${IMAGEBIND_MODEL_PATH:?Set IMAGEBIND_MODEL_PATH to the ImageBind checkpoint}"
: "${DATA_DIR:?Set DATA_DIR to the parquet splits built with --rewrite_prompts}"
output_dir=${OUTPUT_DIR:-$repo_root/outputs/ltx2_3_t2av_ar_lora_v1}
num_gpus=${NUM_GPUS:-4}
rollout_tp=${ROLLOUT_TP:-1}
rollout_m=4
ppo_mini_batch_size=4
ar_mini_batch_size=$((ppo_mini_batch_size * rollout_m))
if ! [[ "$num_gpus" =~ ^[1-9][0-9]*$ && "$rollout_tp" =~ ^[1-9][0-9]*$ ]] ||
    (( num_gpus < 2 || ar_mini_batch_size % num_gpus != 0 || num_gpus % rollout_tp != 0 )); then
    echo "NUM_GPUS must be at least 2, divide the AR mini-batch ($ar_mini_batch_size), and be divisible by ROLLOUT_TP." >&2
    exit 2
fi

ar_temperature=${AR_TEMPERATURE:-1.0}
if ! [[ "$ar_temperature" =~ ^[0-9]+([.][0-9]+)?$ && "$ar_temperature" == *[1-9]* ]]; then
    echo "AR_TEMPERATURE must be a positive decimal for training." >&2
    exit 2
fi

exec python3 -m verl_omni.trainer.main_diffusion_v1 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.v1.sampler.drop_incomplete_groups=True \
    trainer.device=cuda \
    algorithm.trainer_type=composite_policy_gradient \
    algorithm.sample_source=online \
    algorithm.adv_estimator=flow_grpo \
    algorithm.rollout_correction.bypass_mode=False \
    "data.train_files='$DATA_DIR/train.parquet'" \
    "data.val_files='$DATA_DIR/test.parquet'" \
    data.train_batch_size=4 \
    data.val_batch_size=4 \
    data.val_max_samples=8 \
    data.max_prompt_length=1024 \
    data.truncation=error \
    data.seed=42 \
    "actor_rollout_ref.model.path='$MODEL_PATH'" \
    actor_rollout_ref.model.model_type=diffusion_composite_model \
    actor_rollout_ref.model.algorithm=dual_grpo \
    actor_rollout_ref.model.train_ar=True \
    actor_rollout_ref.model.freeze_diffusion=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=8 \
    actor_rollout_ref.model.lora_alpha=16 \
    actor_rollout_ref.model.lora.merge=True \
    'actor_rollout_ref.model.ar.target_modules=[q_proj,k_proj,v_proj,o_proj]' \
    actor_rollout_ref.model.ar.optim.lr=2e-6 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=dual_grpo \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent \
    "actor_rollout_ref.rollout.agent.num_workers=$((num_gpus / rollout_tp))" \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$rollout_tp" \
    "actor_rollout_ref.rollout.m=$rollout_m" \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.ar_calculate_log_probs=True \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    "actor_rollout_ref.rollout.ar.temperature=$ar_temperature" \
    "actor_rollout_ref.rollout.ar.top_k=${AR_TOP_K:-0}" \
    "actor_rollout_ref.rollout.ar.top_p=${AR_TOP_P:-1.0}" \
    "actor_rollout_ref.rollout.ar.repetition_penalty=${AR_REPETITION_PENALTY:-1.0}" \
    "actor_rollout_ref.rollout.ar.response_length=${AR_RESPONSE_LENGTH:-256}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.pipeline.height=256 \
    actor_rollout_ref.rollout.pipeline.width=384 \
    actor_rollout_ref.rollout.pipeline.num_frames=33 \
    actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=20 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=4.0 \
    +actor_rollout_ref.rollout.pipeline.output_type=pt \
    actor_rollout_ref.rollout.algo.sde_type=cps \
    actor_rollout_ref.rollout.algo.noise_level=0.8 \
    'actor_rollout_ref.rollout.algo.sde_window_range=[0,12]' \
    actor_rollout_ref.rollout.algo.sde_window_size=3 \
    +actor_rollout_ref.rollout.val_kwargs.seed=42 \
    actor_rollout_ref.rollout.val_kwargs.m=1 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=20 \
    actor_rollout_ref.rollout.val_kwargs.ar.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.ar.top_k=0 \
    actor_rollout_ref.rollout.val_kwargs.ar.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.ar.repetition_penalty=1.0 \
    +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=pt \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    '+reward.scorers.clap.path=pkg://verl_omni.utils.reward_score.clap' \
    '+reward.scorers.clap.name=compute_score' \
    '+reward.scorers.clap.weight=1.0' \
    '+reward.scorers.clap.required=True' \
    '+reward.scorers.clap.model=clap' \
    '+reward.models.clap.backend=native' \
    "+reward.models.clap.model_path='$CLAP_MODEL_PATH'" \
    '+reward.models.clap.offload=false' \
    '+reward.models.clap.placement.devices=[0]' \
    '+reward.models.clap.executor.model=verl_omni.utils.reward_score.clap:CLAPModel' \
    '+reward.scorers.imagebind.path=pkg://verl_omni.utils.reward_score.imagebind' \
    '+reward.scorers.imagebind.name=compute_score_native' \
    '+reward.scorers.imagebind.required=True' \
    '+reward.scorers.imagebind.weight=1.0' \
    '+reward.scorers.imagebind.model=imagebind' \
    '+reward.scorers.imagebind.kwargs.mode=audio_video' \
    '+reward.models.imagebind.backend=native' \
    "+reward.models.imagebind.model_path='$IMAGEBIND_MODEL_PATH'" \
    '+reward.models.imagebind.offload=false' \
    '+reward.models.imagebind.placement.devices=[1]' \
    '+reward.models.imagebind.executor.model=verl_omni.utils.reward_score.imagebind:ImageBindModel' \
    reward.aggregation=weighted_sum \
    'trainer.logger=[console]' \
    trainer.project_name=dual_grpo \
    trainer.experiment_name=ltx2_3_t2av_ar_lora_v1 \
    "trainer.n_gpus_per_node=$num_gpus" \
    trainer.nnodes=1 \
    "trainer.default_local_dir='$output_dir/checkpoints'" \
    trainer.resume_mode=auto \
    trainer.val_before_train=True \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=1 \
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-20}" \
    "$@"
