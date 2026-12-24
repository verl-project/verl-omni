#!/usr/bin/env bash
# ci-e2e-diffusion GPU smoke tests (4-GPU): end-to-end diffusion training paths.
# Models with a landed v1 recipe run on the V1 sync trainer (Qwen-Image-Edit,
# FlowGRPO, online DPO, DiffusionNFT, DualGRPO, MiniMax-H3 T2VA/FL2VA/Ref2VA) and the async V1
# trainers keep their dedicated tests (FlowGRPO separate_async, two-teacher
# OPD). Bagel PickScore stays on v0 until its v1 recipe lands (#511); the
# sync-separate smoke keeps the deprecated v0 distributed path covered
# (pinned trainer.use_v1=false) — its v1 counterpart is the separate_async test.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_gpu_smoke.sh"
gpu_smoke_init "ci-e2e-diffusion" 4 "$@"

diffusion_trainer_args=()
if [[ -n "${RAY_MASTER_PORT_RANGE:-}" ]]; then
    diffusion_trainer_args+=("trainer.ray_master_port_range=[${RAY_MASTER_PORT_RANGE}]")
fi
# The GPU smoke image may contain the ``kernels`` Python package while its
# installed Torch/CUDA combination has no compatible Hub FA3 build variant.
# Select the portable native/SDPA pair explicitly for these E2E tests so the
# production engine can keep its fail-fast attention-backend behavior.
diffusion_trainer_args+=(
    "actor_rollout_ref.model.attn_backend=native"
    "actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA"
)

run_qwen_image_edit_flowgrpo_e2e() {
    local model_path="${MODEL_PATH:-${HOME}/models/tiny-random/qwen-image-edit-plus}"
    if ! python tests/special_e2e/build_qwen_image_edit_plus_tiny_random.py \
        --output-dir "${model_path}"; then
        return 1
    fi
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" MODEL_PATH="${model_path}" \
        bash tests/special_e2e/run_flowgrpo_qwen_image_edit.sh "${diffusion_trainer_args[@]}" \
        trainer.v1.worker_side_trajectory=true \
        'actor_rollout_ref.model.trajectory_fields.required=[all_latents,condition_image_latents,prompt_embeds,prompt_embeds_mask,negative_prompt_embeds,negative_prompt_embeds_mask]'
}

run_test 0 "Qwen-Image-Edit FlowGRPO v1 sync with worker-side trajectories" \
    run_qwen_image_edit_flowgrpo_e2e

run_test 1 "FlowGRPO v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_flowgrpo_qwen_image.sh "${diffusion_trainer_args[@]}"

run_test 2 "Qwen-Image online DPO v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_online_dpo_qwen_image.sh "${diffusion_trainer_args[@]}"

run_test 3 "DiffusionNFT v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_diffusionnft_qwen_image.sh "${diffusion_trainer_args[@]}"

run_test 4 "FlowGRPO v1 separate_async trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_flowgrpo_qwen_image_v1_separate_async.sh "${diffusion_trainer_args[@]}"

run_test 5 "Bagel PickScore LoRA FlowGRPO e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_flowgrpo_bagel_pickscore.sh "${diffusion_trainer_args[@]}"

run_separate_flowgrpo_e2e() (
    local store_dir
    store_dir=$(mktemp -d /tmp/verl-gloo.XXXXXXXX) || return 1
    trap 'rm -rf -- "${store_dir}"' EXIT
    PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
        bash tests/special_e2e/run_flowgrpo_qwen_image_separate.sh "${diffusion_trainer_args[@]}" \
        +ray_kwargs.ray_init.address=local \
        +ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=tests.smoke_rendezvous.configure_gloo_file_store \
        "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_SMOKE_FILESTORE_DIR=${store_dir}"
)
run_test 6 "FlowGRPO synchronous separate trainer e2e" run_separate_flowgrpo_e2e

run_test 7 "MiniMax-H3 FlowGRPO T2VA FSDP-SP with managed ImageBind v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" ACTOR_SP=2 ROLLOUT_TP=2 \
    bash tests/special_e2e/run_minimax_h3_imagebind_smoke.sh cuda "${diffusion_trainer_args[@]}"

run_test 8 "Diffusion OPD v1 sync colocated teachers e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" SMOKE=sync \
    bash tests/special_e2e/run_diffusion_teacher_smoke.sh

run_test 9 "Diffusion OPD v1 separate_async standalone teachers e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" SMOKE=async \
    bash tests/special_e2e/run_diffusion_teacher_smoke.sh

run_test 10 "Boogu-Image DiffusionNFT trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" BOOGU_REQUIRED=1 \
    bash tests/special_e2e/run_diffusionnft_boogu_image.sh "${diffusion_trainer_args[@]}"

run_test 11 "Named image previews and MiniMax-H3 offload placeholders" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    pytest -q tests/trainer/diffusion/test_artifact_preview_dump.py tests/pipelines/test_minimax_h3_meta_output.py

run_test 12 "MiniMax-H3 FlowGRPO FL2VA FSDP-SP v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" ACTOR_SP=2 ROLLOUT_TP=2 \
    TOTAL_TRAINING_STEPS=1 python3 tests/special_e2e/run_flowgrpo_minimax_h3_tiny.py --task fl2va

run_test 13 "MiniMax-H3 FlowGRPO Ref2VA FSDP-SP v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" ACTOR_SP=2 ROLLOUT_TP=2 \
    TOTAL_TRAINING_STEPS=1 python3 tests/special_e2e/run_flowgrpo_minimax_h3_tiny.py --task ref2va

run_test 14 "Qwen-Image VeOmni LoRA FlowGRPO e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" BACKEND=veomni TOTAL_TRAIN_STEPS=2 \
    bash tests/special_e2e/run_flowgrpo_qwen_image_veomni_lora.sh "${diffusion_trainer_args[@]}" trainer.val_before_train=false

run_test 15 "SD3 FlowGRPO v1 colocate_async trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_flowgrpo_sd35_v1_colocate_async.sh "${diffusion_trainer_args[@]}"

run_test 16 "V1 colocate TransferQueue checkpoint recovery" \
    env CUDA_VISIBLE_DEVICES="" \
    pytest -q tests/trainer/diffusion/test_v1_checkpoint_recovery.py

run_test 17 "DiffusionART v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_diffusionart_qwen_image.sh "${diffusion_trainer_args[@]}"

# DualGRPO AR needs local flash-attn; skip the native/SDPA overrides.
dual_grpo_trainer_args=()
if [[ -n "${RAY_MASTER_PORT_RANGE:-}" ]]; then
    dual_grpo_trainer_args+=("trainer.ray_master_port_range=[${RAY_MASTER_PORT_RANGE}]")
fi
run_test 18 "DualGRPO v1 sync trainer e2e" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
    bash tests/special_e2e/run_dual_grpo_qwen_image_async_reward.sh "${dual_grpo_trainer_args[@]}"

gpu_smoke_summary
