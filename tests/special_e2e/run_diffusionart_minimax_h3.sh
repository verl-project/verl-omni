#!/usr/bin/env bash
# DiffusionART on the tiny random MiniMax-H3 checkpoint through the production recipe launcher
# (V1 sync trainer, vllm_omni rollout, NFT engine): validation before training, then two steps.
#
# Each step runs two disjoint updates (train_batch_size = 2 * ppo_mini_batch_size prompts). The
# recipe's five model-backed rewards are replaced by a checkpoint-free scorer registered once per
# modality, so video and audio tokens each get their own routed guidance and their own flow time.
#
# Requires: vllm-omni and Hub access for the pinned tiny-random/minimax-h3 snapshot.
set -xeuo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "$script_dir/../.."
export NUM_GPUS=${NUM_GPUS:-4}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2}
model_root=${MODEL_PATH:-$HOME/models/tiny-random/minimax-h3}
export OUTPUT_DIR
OUTPUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/h3-diffusionart.XXXXXX")
export DATA_DIR="$OUTPUT_DIR/data" VERL_FILE_LOGGER_PATH="$OUTPUT_DIR/metrics.jsonl"

python3 "$script_dir/build_minimax_h3_tiny_random.py" --output-dir "$model_root"
# Use the venv's cuDNN, as in the existing H3 tiny trainer smoke.
cudnn_dir=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia/cudnn/lib")')
if [[ -d "$cudnn_dir" ]]; then
    export LD_LIBRARY_PATH="$cudnn_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

export MODEL_PATH="$model_root"
export VERL_OMNI_MINIMAX_H3_TINY_TEXT_CONFIG="$model_root/FL2VA/text_encoder/config.json"
export PYTHONPATH="$script_dir/minimax_h3_tiny_patch:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HEIGHT=160 WIDTH=288 VAL_HEIGHT=160 VAL_WIDTH=288 NUM_FRAMES=97 INFER_STEPS=4 ROLLOUT_N=2 TEXT_ENCODER_TP=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0 FLASHINFER_DISABLE_VERSION_CHECK=1

mini_bsz=$NUM_GPUS
train_batch_size=$((2 * mini_bsz))
python3 "$script_dir/create_dummy_h3_data.py" --task t2va --local-save-dir "$DATA_DIR" \
    --train-size $((train_batch_size * TOTAL_TRAINING_STEPS)) --val-size 2

reward_stub="$script_dir/minimax_h3_dummy_reward.py"
reward_args=()
for name in video_align hpsv3 audiobox clap desync; do
    reward_args+=("~reward.reward_functions.$name" "~reward.models.$name")
done
for modality in video audio; do
    [[ "$modality" == video ]] && routing='{video:1.0,audio:0.0}' || routing='{video:0.0,audio:1.0}'
    reward_args+=(
        "+reward.reward_functions.${modality}_stub.path=$reward_stub"
        "+reward.reward_functions.${modality}_stub.name=compute_score"
        "+reward.reward_functions.${modality}_stub.weight=1.0"
        "+reward.reward_functions.${modality}_stub.required=true"
        "+reward.reward_functions.${modality}_stub.routing_weights=$routing"
    )
done

bash examples/diffusionart_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh \
    "${reward_args[@]}" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True \
    actor_rollout_ref.model.lora_rank=8 actor_rollout_ref.model.lora_alpha=16 \
    "data.train_batch_size=$train_batch_size" "actor_rollout_ref.actor.ppo_mini_batch_size=$mini_bsz" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    data.max_prompt_length=256 actor_rollout_ref.rollout.pipeline.max_sequence_length=256 \
    actor_rollout_ref.rollout.pipeline.task=t2va \
    data.val_max_samples=2 actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=4 \
    'trainer.logger=[console,file]' trainer.val_before_train=True trainer.test_freq=-1 trainer.save_freq=-1 \
    trainer.resume_mode=disable trainer.log_val_generations=0 trainer.rollout_data_save_freq=0 \
    "ray_kwargs.ray_init.num_cpus=${RAY_NUM_CPUS:-40}" "hydra.run.dir=$OUTPUT_DIR" hydra.output_subdir=.hydra \
    "$@"

python3 - "$OUTPUT_DIR" "$TOTAL_TRAINING_STEPS" <<'PY'
import json
import math
import sys
from pathlib import Path

output, last_step = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
assert any(key.startswith("val-") for row in rows for key in row["data"]), "validation before training logged nothing"
trained = {row["step"]: row["data"] for row in rows if "actor/grad_norm" in row["data"]}
assert sorted(trained) == list(range(1, last_step + 1)), f"expected steps 1..{last_step}, got {sorted(trained)}"
for step, metrics in trained.items():
    for key in ("actor/video/policy_loss", "actor/audio/policy_loss", "actor/policy_loss", "actor/grad_norm"):
        assert math.isfinite(metrics[key]), (step, key, metrics[key])
    for name in ("video_stub", "audio_stub"):
        assert f"critic/reward/{name}/mean" in metrics, (step, name)
        assert not metrics.get(f"critic/reward/{name}/errors/count", 0), (step, name)
    assert metrics["critic/rewards/zero_std_ratio"] < 1, "Every rollout group received identical rewards"
assert trained[last_step]["actor/grad_norm"] > 0, trained[last_step]["actor/grad_norm"]
print(f"Steps 1..{last_step}: per-modality DiffusionART losses and rewards are finite.")
PY

echo "DiffusionART MiniMax-H3 e2e test passed (training completed successfully)."
