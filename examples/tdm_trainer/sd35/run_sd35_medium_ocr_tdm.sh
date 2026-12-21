#!/usr/bin/env bash
# SD3.5-Medium TDM (demo objective) LoRA training on the OCR prompts.
#
# The student rollout is unguided and deterministic; its K+1 boundary states are
# captured for the TDM update. The frozen base checkpoint acts as the teacher
# with all LoRA adapters disabled, so the teacher CFG runs inside the shared
# engine and the rollout only needs to encode the negative prompt embeddings.
#
# This recipe is prompt-only (the OCR parquet prompts are reused); pass a
# prompt-only JSONL via data.train_files for a pure TDM convergence run.
#
# The recipe selects the "demo" objective variant (the official PixArt demo's
# unscaled clean target, elementwise Huber, student-teacher gap normalizer,
# and fake-score importance weighting). The config default is "norm_huber":
# norm-form Pseudo-Huber on the same unscaled clean target.
set -euo pipefail
set -x

WORKSPACE=${OCR_WORKSPACE:-${WORKSPACE:-$HOME}}
ocr_train_path=${TDM_TRAIN_PATH:-$WORKSPACE/data/ocr/sd3/train.parquet}
ocr_test_path=${TDM_TEST_PATH:-$WORKSPACE/data/ocr/sd3/test.parquet}
model_name=${MODEL_PATH:-stabilityai/stable-diffusion-3.5-medium}
NUM_GPUS=${NUM_GPUS:-1}
IMAGE_RESOLUTION=${IMAGE_RESOLUTION:-512}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
PPO_MINI_BATCH_SIZE=4
ATTN_BACKEND=native
custom_chat_template='{% for message in messages %}{% if message['\''role'\''] == '\''user'\'' %}{{ message['\''content'\''] }}{% endif %}{% endfor %}'

python3 -m verl_omni.trainer.main_diffusion_v1 \
    data.train_files=$ocr_train_path \
    data.val_files=$ocr_test_path \
    data.train_batch_size=$PPO_MINI_BATCH_SIZE \
    data.val_max_samples=8 \
    data.max_prompt_length=512 \
    data.truncation=error \
    data.seed=42 \
    algorithm.trainer_type=distillation \
    algorithm.distillation_method=tdm \
    actor_rollout_ref.model.algorithm=tdm \
    actor_rollout_ref.model.path=$model_name \
    actor_rollout_ref.model.custom_chat_template="\"$custom_chat_template\"" \
    'actor_rollout_ref.model.extra_tokenizers={clip: {path: tokenizer, max_length: 77}, t5: {path: tokenizer_3, max_length: 256}}' \
    actor_rollout_ref.model.attn_backend=$ATTN_BACKEND \
    actor_rollout_ref.model.pipeline.height=$IMAGE_RESOLUTION \
    actor_rollout_ref.model.pipeline.width=$IMAGE_RESOLUTION \
    actor_rollout_ref.model.pipeline.num_inference_steps=4 \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.target_modules="['to_q','to_k','to_v','to_out.0','add_q_proj','add_k_proj','add_v_proj','to_add_out']" \
    +actor_rollout_ref.model.policy_state_adapters=[default,fake,ema] \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=tdm \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.optim.lr=2e-5 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1 \
    tdm.objective_variant=demo \
    tdm.student_lr=2e-5 \
    tdm.fake_score_lr=1e-4 \
    tdm.fake_score_betas='[0.0, 0.95]' \
    tdm.teacher_guidance_scale=8.0 \
    tdm.ema_decay=0.999 \
    actor_rollout_ref.rollout.name=vllm_omni \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.seed=42 \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.agent.num_workers=$NUM_GPUS \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.pipeline.height=$IMAGE_RESOLUTION \
    actor_rollout_ref.rollout.pipeline.width=$IMAGE_RESOLUTION \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.pipeline.guidance_scale=1.0 \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.max_prompt_embed_length=333 \
    actor_rollout_ref.rollout.algo.noise_level=0.0 \
    actor_rollout_ref.rollout.algo.sde_window_size=4 \
    actor_rollout_ref.rollout.algo.sde_window_range=[0,4] \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
    actor_rollout_ref.rollout.val_kwargs.algo.noise_level=0.0 \
    reward.reward_model.enable=False \
    trainer.logger='["console"]' \
    trainer.project_name=tdm \
    trainer.experiment_name=sd35_medium_tdm_smoke \
    trainer.n_gpus_per_node=$NUM_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=${SAVE_FREQ:-100} \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.total_epochs=10000 \
    trainer.total_training_steps=$TOTAL_TRAINING_STEPS \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    "$@"
