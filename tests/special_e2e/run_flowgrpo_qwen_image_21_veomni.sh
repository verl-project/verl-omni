#!/usr/bin/env bash
# Two optimizer steps cover rollout -> rule reward -> replay -> update -> weight sync.
# Requires the VeOmni qwen-image-21-adaptation branch in the training environment.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"
case "${DEVICE_NAME:-cuda}" in
    cuda)
        export NUM_GPUS=${NUM_GPUS:-4}
        recipe=run_qwen_image_21_veomni.sh
        ;;
    npu)
        export NUM_NPUS=${NUM_NPUS:-2}
        export NUM_GPUS=$NUM_NPUS
        recipe=run_qwen_image_21_veomni_npu.sh
        ;;
    *)
        echo "Qwen-Image-2.1 VeOmni smoke requires DEVICE_NAME=cuda or npu." >&2
        exit 1
        ;;
esac
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_GPUS/NUM_NPUS must be a positive integer." >&2
    exit 1
fi
fixture_root=${DATA_DIR:-${TMPDIR:-/tmp}}
mkdir -p -- "$fixture_root"
smoke_dir=$(mktemp -d -- "$fixture_root/qwen-image-21-smoke.XXXXXX")
trap 'rm -rf -- "$smoke_dir"' EXIT
export MODEL_PATH=${MODEL_PATH:-${smoke_dir}/model}
export OUTPUT_DIR=${OUTPUT_DIR:-${smoke_dir}/outputs}
export TRAIN_FILES=${TRAIN_FILES:-${smoke_dir}/data/train.parquet}
export VAL_FILES=${VAL_FILES:-${smoke_dir}/data/test.parquet}
export TRAIN_BATCH_SIZE=$NUM_GPUS
export PPO_MINI_BATCH_SIZE=$NUM_GPUS
export ROLLOUT_N=2
export IMAGE_RESOLUTION=64
export NUM_INFERENCE_STEPS=4
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2}

python3 tests/special_e2e/build_qwen_image_21_tiny_random.py --output-dir "$MODEL_PATH"
python3 tests/special_e2e/create_dummy_diffusion_data.py \
    --local_save_dir "$smoke_dir/data" --train_size "$((NUM_GPUS * 2))" --val_size "$NUM_GPUS"
bash "examples/flowgrpo_trainer/qwen_image_21/$recipe" \
    'actor_rollout_ref.rollout.algo.sde_window_range=[0,3]' \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    trainer.resume_mode=disable trainer.save_freq=-1 trainer.test_freq=-1 "$@"
