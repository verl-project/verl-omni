#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the full MAGI-2 repository root}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training parquet file}"
: "${VAL_FILE:?Set VAL_FILE to the validation parquet file}"
: "${IMAGEBIND_MODEL_PATH:?Set IMAGEBIND_MODEL_PATH to the ImageBind checkpoint}"
: "${IMAGEBIND_BUNDLE_INDEX:?Set IMAGEBIND_BUNDLE_INDEX to the reward-pool bundle index}"
: "${LORA_RANK:?Set LORA_RANK}"
: "${LORA_ALPHA:?Set LORA_ALPHA}"
: "${ROLLOUT_N:?Set ROLLOUT_N}"

[[ "$IMAGEBIND_BUNDLE_INDEX" =~ ^[0-9]+$ ]]

test -f "$TRAIN_FILE"
test -f "$VAL_FILE"
test -f "$IMAGEBIND_MODEL_PATH"
test -f "$MODEL_PATH/preview/model.safetensors.index.json"
test -f "$MODEL_PATH/text_encoder/model.safetensors.index.json"
test -f "$MODEL_PATH/vae/Wan2.2_VAE.pth"
test -f "$MODEL_PATH/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json"
test -f "$MODEL_PATH/turbo_vae/checkpoint.ckpt"
test -f "$MODEL_PATH/stable-audio-open-1.0/model_config.json"
test -f "$MODEL_PATH/stable-audio-open-1.0/model.safetensors"

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.tokenizer_path="$MODEL_PATH/text_encoder" \
    actor_rollout_ref.model.fsdp_layer_prefixes='["block.layers."]' \
    +actor_rollout_ref.model.architecture=Magi2PreviewTransformer \
    actor_rollout_ref.model.algorithm=magi2_diffusion_nft \
    actor_rollout_ref.model.model_type=diffusion_nft_model \
    actor_rollout_ref.model.external_lib=verl_omni.pipelines.magi2_diffusion_nft \
    actor_rollout_ref.model.lora_rank="$LORA_RANK" \
    actor_rollout_ref.model.lora_alpha="$LORA_ALPHA" \
    actor_rollout_ref.model.policy_state_adapters='["default","old"]' \
    actor_rollout_ref.model.target_modules='[]' \
    actor_rollout_ref.model.target_parameters="['linear_g.weight','linear_qkv.weight','linear_proj.weight','up_gate_proj.weight','down_proj.weight','split_linear.weight','merge_linear.weight','shared_expert_fc1.weight','shared_expert_fc2.weight','modality_specific_shared_expert_fc1.weight','modality_specific_shared_expert_fc2.weight']" \
    actor_rollout_ref.model.lora.merge=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.fsdp_config.wrap_policy.min_num_params=0 \
    +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Magi2TransformerLayer]' \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=magi2_diffusion_nft \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.rollout_adapter=old \
    actor_rollout_ref.rollout.agent.default_agent_loop=magi2_diffusion_nft_single_turn_agent \
    algorithm.trainer_type=direct_preference \
    algorithm.sample_source=online \
    algorithm.timestep_fraction=1.0 \
    algorithm.old_policy_decay_schedule=delayed_linear_to_0_999 \
    algorithm.old_policy_update_interval=2 \
    algorithm.adv_mode=continuous \
    reward.reward_model.enable=False \
    reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
    reward.custom_reward_function.name=_multi_reward_placeholder \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    +reward.models.imagebind.backend=native \
    +reward.models.imagebind.model_path="$IMAGEBIND_MODEL_PATH" \
    +reward.models.imagebind.offload=false \
    +reward.models.imagebind.placement.devices="[$IMAGEBIND_BUNDLE_INDEX]" \
    +reward.models.imagebind.executor.model=verl_omni.utils.reward_score.imagebind:ImageBindModel \
    +reward.reward_functions.imagebind.path=pkg://verl_omni.utils.reward_score.imagebind \
    +reward.reward_functions.imagebind.name=compute_score_native \
    +reward.reward_functions.imagebind.weight=1.0 \
    +reward.reward_functions.imagebind.required=true \
    +reward.reward_functions.imagebind.model=imagebind \
    +reward.reward_functions.imagebind.mode=audio_video \
    +reward.reward_functions.imagebind.routing_weights.video=1.0 \
    +reward.reward_functions.imagebind.routing_weights.audio=1.0 \
    reward.aggregation=weighted_sum \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
