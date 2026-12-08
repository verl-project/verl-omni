#!/usr/bin/env bash
set -euo pipefail

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
reward_model_path=${CUSTOM_REWARD_MODEL_PATH:-${WORKSPACE:-$HOME}/CKPT/HPSv3/HPSv3.safetensors}
base_model_path=${HPSV3_BASE_MODEL_PATH:-Qwen/Qwen2-VL-7B-Instruct}
request_limit=${HPSV3_REQUEST_BATCH_SIZE:-64}
if [[ ! $request_limit =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]]; then
    printf 'HPSV3_REQUEST_BATCH_SIZE must be an integer from 1 to 64, got %s\n' "$request_limit" >&2
    exit 2
fi

exec bash -o pipefail "$script_dir/run_wan22_5b_t2v_hpsv3_v1.sh" \
    reward.custom_reward_function.path=null \
    reward.custom_reward_function.name=compute_score \
    '~reward.custom_reward_function.reward_kwargs.max_batch_size' \
    reward.reward_model.enable_resource_pool=False \
    reward.reward_manager.name=MultiVisualRewardManager \
    reward.reward_manager.source=importlib \
    reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager \
    +reward.models.hpsv3.backend=native \
    +reward.models.hpsv3.offload=true \
    "+reward.models.hpsv3.model_path=$reward_model_path" \
    "+reward.models.hpsv3.placement.devices=[${HPSV3_DEVICE_INDEX:-0}]" \
    +reward.models.hpsv3.executor.model=pkg://verl_omni.utils.reward_score.scorers.hpsv3:HPSv3Scorer \
    "+reward.models.hpsv3.executor.kwargs.base_model_path=$base_model_path" \
    "+reward.models.hpsv3.executor.kwargs.max_batch_size=$request_limit" \
    "+reward.models.hpsv3.executor.kwargs.max_frames_per_forward=${HPSV3_FRAME_BATCH_SIZE:-4}" \
    +reward.reward_functions.hpsv3.path=pkg://verl_omni.utils.reward_score.scorers.hpsv3 \
    +reward.reward_functions.hpsv3.name=compute_score_hpsv3_batched \
    +reward.reward_functions.hpsv3.model=hpsv3 \
    +reward.reward_functions.hpsv3.weight=1.0 \
    +reward.reward_functions.hpsv3.required=true \
    reward.aggregation=weighted_sum "$@"
