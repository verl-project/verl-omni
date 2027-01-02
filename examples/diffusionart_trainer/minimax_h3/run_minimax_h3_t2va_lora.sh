#!/usr/bin/env bash
# MiniMax-H3 text-to-audio-video (t2va) DiffusionART LoRA recipe (V1 trainer).
set -xeo pipefail

export WANDB_MODE=${WANDB_MODE:-offline}

WORKSPACE=${WORKSPACE:-$HOME}
MODEL_PATH=${MODEL_PATH:-}
DATA_DIR=${DATA_DIR:-$WORKSPACE/data/vid_prompt/verl_omni}
NUM_GPUS=${NUM_GPUS:-8}
ACTOR_SP=${ACTOR_SP:-1}
if (( ACTOR_SP <= 0 || NUM_GPUS % ACTOR_SP != 0 )); then
    echo "NUM_GPUS (${NUM_GPUS}) must be a positive multiple of ACTOR_SP ($ACTOR_SP)." >&2
    exit 1
fi
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_USP=${ROLLOUT_USP:-1}
ROLLOUT_RING=${ROLLOUT_RING:-1}
ROLLOUT_GROUP_SIZE=$((ROLLOUT_TP * ROLLOUT_USP * ROLLOUT_RING))
# Encoder shards reuse the DiT group; set 1 for unsharded encoding.
TEXT_ENCODER_TP=${TEXT_ENCODER_TP:-$ROLLOUT_GROUP_SIZE}
VAE_PATCH_PARALLEL_SIZE=${VAE_PATCH_PARALLEL_SIZE:-1}
VAE_PARALLEL_MODE=${VAE_PARALLEL_MODE:-tile}
VAE_USE_TILING=${VAE_USE_TILING:-False}
if ((ROLLOUT_TP < 1 || ROLLOUT_USP < 1 || ROLLOUT_RING < 1 || NUM_GPUS % ROLLOUT_GROUP_SIZE != 0)); then
  echo "NUM_GPUS must be divisible by a positive TP * USP * Ring group size." >&2
  exit 1
fi
ROLLOUT_N=${ROLLOUT_N:-16}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1000}
HEIGHT=${HEIGHT:-256}
WIDTH=${WIDTH:-384}
NUM_FRAMES=${NUM_FRAMES:-121}
INFER_STEPS=${INFER_STEPS:-10}
VAL_HEIGHT=${VAL_HEIGHT:-512}
VAL_WIDTH=${VAL_WIDTH:-768}
ACTOR_ATTN_BACKEND=${ACTOR_ATTN_BACKEND:-_flash_3_varlen_hub}
ROLLOUT_ATTN_BACKEND=${ROLLOUT_ATTN_BACKEND:-FLASH_ATTN_3_HUB}

if [[ -z "$MODEL_PATH" || ! -d "$MODEL_PATH/FL2VA" || ! -d "$MODEL_PATH/transformer" ]]; then
    echo "MODEL_PATH must point to a local MiniMax-H3 repo root containing FL2VA/ and transformer/ (got: '${MODEL_PATH:-<unset>}')" >&2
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

# The five rewards of the LTX-2.3 recipe, downloaded as the LTX-2.3 OmniNFT README describes.
REWARD_ROOT=${REWARD_ROOT:-$repo_root/outputs/omninft-rewards}
DESYNC_SOURCE_ROOT=${DESYNC_SOURCE_ROOT:-$REWARD_ROOT/OmniNFT-reference}
VIDEOALIGN_DEVICES=${VIDEOALIGN_DEVICES:-'[0,1]'}
HPSV3_DEVICES=${HPSV3_DEVICES:-'[2,3]'}
AUDIOBOX_DEVICES=${AUDIOBOX_DEVICES:-'[4]'}
CLAP_DEVICES=${CLAP_DEVICES:-'[5]'}
DESYNC_DEVICES=${DESYNC_DEVICES:-'[6,7]'}

output_dir=${OUTPUT_DIR:-$repo_root/outputs/$script_name}
checkpoint_dir=$output_dir/checkpoints
run_timestamp=$(date +"%Y%m%d_%H%M")
log_file=$output_dir/logs/$run_timestamp/${NODE_RANK:-0}.log
mkdir -p "$checkpoint_dir" "$(dirname "$log_file")"
exec > >(tee -a "$log_file") 2>&1

export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

h3_lora_targets="['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']"

lora_warmstart_arg=()
if [[ -n "${LORA_WARMSTART_PATH:-}" ]]; then
    lora_warmstart_arg=(actor_rollout_ref.model.lora_adapter_path=$LORA_WARMSTART_PATH)
fi

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files=$train_path \
    data.val_files=$test_path \
    data.train_batch_size=32 \
    data.val_max_samples=128 \
    data.max_prompt_length=1024 \
    data.truncation=error \
    data.seed=42 \
    algorithm.trainer_type=direct_preference \
    algorithm.sample_source=online \
    algorithm.timestep_fraction=1.0 \
    algorithm.old_policy_decay_schedule=copy \
    algorithm.old_policy_update_interval=1 \
    actor_rollout_ref.model.path=$MODEL_PATH/FL2VA \
    actor_rollout_ref.model.config_path=$MODEL_PATH/transformer \
    +actor_rollout_ref.model.architecture=MiniMaxH3Pipeline \
    actor_rollout_ref.model.algorithm=diffusion_art \
    actor_rollout_ref.model.model_type=diffusion_nft_model \
    actor_rollout_ref.model.attn_backend=$ACTOR_ATTN_BACKEND \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    "${lora_warmstart_arg[@]}" \
    actor_rollout_ref.model.policy_state_adapters='["default","old"]' \
    actor_rollout_ref.model.target_modules="$h3_lora_targets" \
    actor_rollout_ref.model.fsdp_layer_prefixes="['transformer_blocks.','token_refiner.refiner_blocks.']" \
    '+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[MiniMaxH3TransformerBlock,MiniMaxH3TokenRefinerBlock]' \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-4 \
    actor_rollout_ref.actor.optim.weight_decay=1e-4 \
    actor_rollout_ref.actor.optim.betas="[0.9,0.999]" \
    actor_rollout_ref.actor.optim.override_optimizer_config="{eps: 1e-8}" \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_art \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$ACTOR_SP \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.max_num_seqs=1 \
    actor_rollout_ref.rollout.rollout_attn_backend=$ROLLOUT_ATTN_BACKEND \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.text_encoder_tp_size=$TEXT_ENCODER_TP \
    actor_rollout_ref.rollout.ulysses_degree=$ROLLOUT_USP \
    actor_rollout_ref.rollout.ring_degree=$ROLLOUT_RING \
    actor_rollout_ref.rollout.vae_patch_parallel_size=$VAE_PATCH_PARALLEL_SIZE \
    actor_rollout_ref.rollout.vae_parallel_mode=$VAE_PARALLEL_MODE \
    actor_rollout_ref.rollout.vae_use_tiling=$VAE_USE_TILING \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.agent.num_workers=$((NUM_GPUS / ROLLOUT_GROUP_SIZE)) \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.rollout_adapter=old \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.algo.noise_level=0.0 \
    actor_rollout_ref.rollout.pipeline.aspect_ratio=16:9 \
    actor_rollout_ref.rollout.pipeline.height=$HEIGHT \
    actor_rollout_ref.rollout.pipeline.width=$WIDTH \
    actor_rollout_ref.rollout.pipeline.num_frames=$NUM_FRAMES \
    actor_rollout_ref.rollout.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=$INFER_STEPS \
    actor_rollout_ref.rollout.pipeline.true_cfg_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=1024 \
    actor_rollout_ref.rollout.pipeline.video_flow_shift=12.0 \
    +actor_rollout_ref.rollout.pipeline.output_type=pt \
    actor_rollout_ref.rollout.val_kwargs.pipeline.height=$VAL_HEIGHT \
    actor_rollout_ref.rollout.val_kwargs.pipeline.width=$VAL_WIDTH \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_frames=$NUM_FRAMES \
    actor_rollout_ref.rollout.val_kwargs.pipeline.frame_rate=24.0 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=40 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.true_cfg_scale=1.0 \
    +actor_rollout_ref.rollout.val_kwargs.pipeline.output_type=pt \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    actor_rollout_ref.rollout.val_kwargs.algo.sde_window_size=0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    reward.num_workers=1 \
    reward.reward_model.enable=False \
    reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
    reward.custom_reward_function.name=_multi_reward_placeholder \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    +reward.models.video_align.backend=native \
    +reward.models.video_align.offload=true \
    +reward.models.video_align.model_path="$REWARD_ROOT/VideoReward/checkpoint-11352/model.pth" \
    +reward.models.video_align.placement.devices="$VIDEOALIGN_DEVICES" \
    +reward.models.video_align.executor.model=verl_omni.utils.reward_score.videoalign:VideoAlignModel \
    +reward.models.video_align.executor.kwargs.base_model_path="$REWARD_ROOT/Qwen2-VL-2B-Instruct" \
    +reward.models.hpsv3.backend=native \
    +reward.models.hpsv3.offload=true \
    +reward.models.hpsv3.model_path="$REWARD_ROOT/HPSv3/HPSv3.safetensors" \
    +reward.models.hpsv3.placement.devices="$HPSV3_DEVICES" \
    +reward.models.hpsv3.executor.model=verl_omni.utils.reward_score.hpsv3_reward:HPSv3Model \
    +reward.models.hpsv3.executor.kwargs.base_model_path="$REWARD_ROOT/Qwen2-VL-7B-Instruct" \
    +reward.models.hpsv3.executor.kwargs.use_sequential_position_ids=true \
    +reward.models.audiobox.backend=native \
    +reward.models.audiobox.offload=true \
    +reward.models.audiobox.model_path="$REWARD_ROOT/audiobox-aesthetics" \
    +reward.models.audiobox.placement.devices="$AUDIOBOX_DEVICES" \
    +reward.models.audiobox.executor.model=verl_omni.utils.reward_score.audiobox:AudioBoxModel \
    +reward.models.clap.backend=native \
    +reward.models.clap.offload=true \
    +reward.models.clap.model_path="$REWARD_ROOT/checkpoints/clap-htsat-unfused" \
    +reward.models.clap.placement.devices="$CLAP_DEVICES" \
    +reward.models.clap.executor.model=verl_omni.utils.reward_score.clap:CLAPModel \
    +reward.models.desync.backend=native \
    +reward.models.desync.offload=true \
    +reward.models.desync.model_path="$REWARD_ROOT/synchformer/synchformer_state_dict.pth" \
    +reward.models.desync.placement.devices="$DESYNC_DEVICES" \
    +reward.models.desync.executor.model=verl_omni.utils.reward_score.desync:DeSyncModel \
    +reward.models.desync.executor.kwargs.source_root="$DESYNC_SOURCE_ROOT" \
    +reward.reward_functions.video_align.path=pkg://verl_omni.utils.reward_score.videoalign \
    +reward.reward_functions.video_align.name=compute_score \
    +reward.reward_functions.video_align.model=video_align \
    '+reward.reward_functions.video_align.fps=${actor_rollout_ref.rollout.pipeline.frame_rate}' \
    '+reward.reward_functions.video_align.score_weights=[0.5,0.0,0.5]' \
    '+reward.reward_functions.video_align.score_means=[3.6757,0.0,2.8105]' \
    '+reward.reward_functions.video_align.score_stds=[2.2476,1.0,2.5121]' \
    +reward.reward_functions.video_align.weight=1.0 \
    +reward.reward_functions.video_align.required=true \
    '+reward.reward_functions.video_align.routing_weights={video:1.0,audio:0.0}' \
    +reward.reward_functions.hpsv3.path=pkg://verl_omni.utils.reward_score.hpsv3_reward \
    +reward.reward_functions.hpsv3.name=compute_score_hpsv3 \
    +reward.reward_functions.hpsv3.model=hpsv3 \
    +reward.reward_functions.hpsv3.num_frames=5 \
    +reward.reward_functions.hpsv3.top_fraction=0.3 \
    +reward.reward_functions.hpsv3.score_cap=15.0 \
    +reward.reward_functions.hpsv3.reward_scale=1.0 \
    +reward.reward_functions.hpsv3.max_batch_size=5 \
    +reward.reward_functions.hpsv3.weight=1.0 \
    +reward.reward_functions.hpsv3.required=true \
    '+reward.reward_functions.hpsv3.routing_weights={video:1.5,audio:0.0}' \
    +reward.reward_functions.audiobox.path=pkg://verl_omni.utils.reward_score.audiobox \
    +reward.reward_functions.audiobox.name=compute_score \
    +reward.reward_functions.audiobox.model=audiobox \
    +reward.reward_functions.audiobox.audio_layout=CT \
    '+reward.reward_functions.audiobox.axis_weights={CE:1.0,CU:1.0,PC:-1.0,PQ:1.0}' \
    +reward.reward_functions.audiobox.score_scale=0.025 \
    +reward.reward_functions.audiobox.weight=1.0 \
    +reward.reward_functions.audiobox.required=true \
    '+reward.reward_functions.audiobox.routing_weights={video:0.0,audio:0.5}' \
    +reward.reward_functions.clap.path=pkg://verl_omni.utils.reward_score.clap \
    +reward.reward_functions.clap.name=compute_score \
    +reward.reward_functions.clap.model=clap \
    +reward.reward_functions.clap.score_scale=0.5 \
    +reward.reward_functions.clap.score_offset=0.5 \
    +reward.reward_functions.clap.score_min=0.0 \
    +reward.reward_functions.clap.score_max=1.0 \
    +reward.reward_functions.clap.weight=1.0 \
    +reward.reward_functions.clap.required=true \
    '+reward.reward_functions.clap.routing_weights={video:0.0,audio:1.0}' \
    +reward.reward_functions.desync.path=pkg://verl_omni.utils.reward_score.desync \
    +reward.reward_functions.desync.name=compute_score \
    +reward.reward_functions.desync.model=desync \
    '+reward.reward_functions.desync.fps=${actor_rollout_ref.rollout.pipeline.frame_rate}' \
    +reward.reward_functions.desync.audio_layout=CT \
    +reward.reward_functions.desync.weight=1.0 \
    +reward.reward_functions.desync.required=true \
    '+reward.reward_functions.desync.routing_weights={video:1.0,audio:1.0}' \
    reward.aggregation=weighted_sum \
    trainer.logger='["console","tensorboard","wandb"]' \
    trainer.project_name=diffusion_art \
    trainer.experiment_name=minimax_h3_t2va_lora \
    trainer.default_local_dir=$checkpoint_dir \
    trainer.validation_data_dir=$output_dir/validation_data \
    trainer.rollout_data_dir=$output_dir/rollout_data \
    trainer.rollout_data_save_freq=10 \
    trainer.log_val_generations=8 \
    trainer.video_fps=24 \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.max_actor_ckpt_to_keep=5 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.v1.sampler.drop_incomplete_groups=True "$@"
