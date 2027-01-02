#!/usr/bin/env bash
# ci-e2e-omni GPU smoke tests (2-GPU): end-to-end omni training paths.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_gpu_smoke.sh"
gpu_smoke_init "ci-e2e-omni" 2 "$@"

omni_trainer_args=()
if [[ -n "${RAY_MASTER_PORT_RANGE:-}" ]]; then
    omni_trainer_args+=("trainer.ray_master_port_range=[${RAY_MASTER_PORT_RANGE}]")
fi

# Fixed at 2 GPUs: FSDP/FSPD2 needs >1 GPU to shard (NO_SHARD can't run the
# offload_to_cpu LoRA-sync summon).
run_test 0 "Qwen3-Omni Thinker GSPO LoRA e2e (V1)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_smoke.sh "${omni_trainer_args[@]}"

run_test 1 "Qwen3-Omni multimodal offline MLLM DPO LoRA e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_qwen3_omni_multimodal_offline_mllm_dpo_lora_smoke.sh "${omni_trainer_args[@]}"

# Separate-async: 1 trainer GPU + 1 standalone TP=1 rollout replica.
run_test 2 "Qwen3-Omni Thinker GSPO LoRA separate-async e2e (V1)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_TRAIN_GPUS=1 NUM_ROLLOUT_GPUS=1 \
    bash tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_separate_async_smoke.sh "${omni_trainer_args[@]}"

run_test 3 "Qwen3-TTS Talker full-parameter GRPO e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_qwen3_tts_grpo_smoke.sh "${omni_trainer_args[@]}"

# MiniCPM-o 4.5 thinker, collocated sync: tiny random remote-code checkpoint; the
# frozen vpm/apm towers stay in the graph via exclude_modules + FSDP2 ignored params.
run_test 4 "MiniCPM-o 4.5 Thinker GSPO LoRA e2e (collocated sync, V1)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_gspo_minicpmo_thinker_lora_v1_smoke.sh "${omni_trainer_args[@]}"

# Colocate-async: FSDP2 trainer + TP=2 rollout engine collocated on the same 2
# GPUs; exercises warmup, per-step abort/sleep/weight-sync/resume, validation.
run_test 6 "Qwen3-Omni Thinker GSPO LoRA colocate-async e2e (V1)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_colocate_async_smoke.sh "${omni_trainer_args[@]}"

# Teacher-pool OPD: 1 student GPU (rollout, actor and ref collocated) + 1 TP=1
# vllm_omni teacher replica; a frozen teacher scores every rollout.
run_test 7 "Qwen3-Omni Thinker GSPO LoRA + on-policy distillation e2e (V1)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_opd_qwen3_omni_thinker_lora_v1_smoke.sh "${omni_trainer_args[@]}"

# MiniCPM-o 4.5 talker recipe: tiny random remote-code checkpoint WITH the talker
# stage; the frozen thinker answers on-policy, the talker speaks it, and the actor
# teacher-forces the codec frames through the packed talker forward (2+ samples
# per micro-batch, use_remove_padding=true).
run_test 8 "MiniCPM-o 4.5 talker OPD recipe LoRA e2e (collocated sync, V1, packed actor)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_talker_opd_minicpmo_lora_smoke.sh "${omni_trainer_args[@]}"
# MiniCPM-o 4.5 streaming duplex GRPO, collocated sync: the real recipe for two
# steps on a tiny random checkpoint (bundled reference clip included) over
# synthetic tone-burst episodes; asserts the step, reward, advantage, KL and
# weight-sync columns on the train log.
run_test 9 "MiniCPM-o 4.5 duplex GRPO e2e (2 steps, tiny random)" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS=2 \
    bash tests/special_e2e/run_minicpmo_duplex_grpo_smoke.sh "${omni_trainer_args[@]}"

gpu_smoke_summary
