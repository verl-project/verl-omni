#!/usr/bin/env bash
set -euo pipefail

data_dir=${DATA_DIR:-"$HOME/data/r2i_bench/qwen_image"}
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+$VERL_USE_EXTERNAL_MODULES,}verl_omni

"${PYTHON:-python}" -m verl_omni.trainer.main_omni --config-name prompt_enhancer \
    trainer.experiment_name=qwen3_vl_4b_sd35_pickscore \
    "data.train_files=$data_dir/train.parquet" \
    "data.val_files=$data_dir/test.parquet" \
    "actor_rollout_ref.model.path=${AR_MODEL:-Qwen/Qwen3-VL-4B-Instruct}" \
    actor_rollout_ref.model.lora_rank=16 \
    actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.model.target_modules=all-linear \
    'actor_rollout_ref.model.exclude_modules=".*visual.*"' \
    actor_rollout_ref.rollout.load_format=auto \
    "generator.model.path=${GENERATOR_MODEL:-stabilityai/stable-diffusion-3.5-medium}" \
    '+generator.sampling.size=1024x1024' \
    '+generator.sampling.num_inference_steps=28' \
    '+generator.sampling.guidance_scale=7.0' \
    '+reward.models.pickscore.backend=native' \
    "+reward.models.pickscore.model_path=${PICKSCORE_MODEL:-yuvalkirstain/PickScore_v1}" \
    '+reward.models.pickscore.offload=false' \
    '+reward.models.pickscore.placement.devices=[0]' \
    '+reward.models.pickscore.executor.model=verl_omni.utils.reward_score.scorers.pickscore:PickScoreScorer' \
    '+reward.reward_functions.pickscore.path=pkg://verl_omni.utils.reward_score.scorers.pickscore' \
    '+reward.reward_functions.pickscore.name=compute_score_pickscore_batched' \
    '+reward.reward_functions.pickscore.model=pickscore' \
    '+reward.reward_functions.pickscore.weight=1.0' \
    '+reward.reward_functions.pickscore.required=true' \
    "$@"
