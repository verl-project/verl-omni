#!/usr/bin/env bash

set -euo pipefail

export NPU_SMOKE_GROUP=e2e
source "$(dirname "${BASH_SOURCE[0]}")/lib_npu_smoke.sh" "$@"

print_header
trainer_args=()
if [[ -n "${RAY_MASTER_PORT_RANGE:-}" ]]; then
    trainer_args+=("trainer.ray_master_port_range=[${RAY_MASTER_PORT_RANGE}]")
fi
if [[ "${NPU_SMOKE_SKIP_GLOBAL_CLEANUP:-0}" == 1 ]]; then
    trainer_args+=("+ray_kwargs.ray_init.address=local")
fi
run_test 36 "Diffusion OPD V1 sync colocated teachers e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test36_data" \
    SMOKE=sync bash tests/special_e2e/run_diffusion_teacher_smoke_npu.sh
run_test 37 "Diffusion OPD V1 separate-async standalone teachers e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test37_data" \
    SMOKE=async bash tests/special_e2e/run_diffusion_teacher_smoke_npu.sh
run_test 25 "Bagel PickScore LoRA FlowGRPO e2e (v0)" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test25_data" \
    bash tests/special_e2e/run_flowgrpo_bagel_pickscore_npu.sh
run_test 26 "FlowGRPO synchronous separate trainer e2e (v0)" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test26_data" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_separate_npu.sh
run_test 34 "MiniMax-H3 T2VA FlowGRPO trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test34_data" \
    bash tests/special_e2e/run_flowgrpo_minimax_h3_npu.sh
run_test 1 "FlowGRPO trainer e2e" \
    env ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" NUM_NPUS="${NUM_NPUS}" \
        DATA_DIR="${DATA_DIR:-${LOG_DIR}/test_1_data}" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_npu.sh "${trainer_args[@]}"
run_test 2 "DanceGRPO Wan2.2 trainer e2e" \
    env ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" NUM_NPUS="${NUM_NPUS}" \
        DATA_DIR="${DATA_DIR:-${LOG_DIR}/test_2_data}" \
    bash tests/special_e2e/run_dancegrpo_wan22_npu.sh "${trainer_args[@]}"
run_test 18 "Qwen-Image FlowGRPO V1 sync trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test18_data" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_v1_npu.sh
run_test 19 "Qwen-Image-Edit FlowGRPO V1 sync trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test19_data" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_edit_npu.sh
run_test 20 "Qwen-Image online DPO V1 sync trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test20_data" \
    bash tests/special_e2e/run_online_dpo_qwen_image_npu.sh
run_test 21 "DiffusionNFT V1 sync trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test21_data" \
    bash tests/special_e2e/run_diffusionnft_qwen_image_npu.sh
run_test 22 "FlowGRPO V1 separate-async trainer e2e" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        DATA_DIR="${LOG_DIR}/test22_data" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_v1_separate_async_npu.sh
run_test 23 "MiniMax-H3 FlowGRPO T2VA with managed ImageBind v1 sync trainer e2e" \
    env -u MODEL_PATH NUM_NPUS="${NUM_NPUS}" ACTOR_SP=2 ROLLOUT_TP=2 \
    bash tests/special_e2e/run_minimax_h3_imagebind_smoke.sh npu
run_test 24 "Qwen3-Omni Thinker GSPO LoRA e2e (V1)" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        NUM_NPUS="${NUM_NPUS}" DATA_DIR="${LOG_DIR}/test24_data" \
    bash tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh
run_test 29 "Qwen3-TTS full-parameter GRPO" \
    env -u MODEL_PATH -u TOKENIZER_PATH -u TRAIN_FILES -u VAL_FILES \
        WORK_DIR="${LOG_DIR}/test29_work" \
    bash tests/special_e2e/run_qwen3_tts_grpo_npu.sh
cleanup_runtime
print_summary
