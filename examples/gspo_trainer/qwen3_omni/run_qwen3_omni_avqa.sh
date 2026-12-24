#!/usr/bin/env bash
# Run the eight-GPU Qwen3-Omni image-and-audio AVQA recipe.
set -euo pipefail

backend=${1:?Choose megatron or fsdp2}
shift
case "$backend" in
  megatron) config=omni_megatron_trainer ;;
  fsdp2) config=omni_trainer ;;
  *) printf 'Unknown actor backend %s\n' "$backend" >&2; exit 2 ;;
esac

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3-Omni checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the decontaminated AVQA train parquet}"
: "${VAL_FILE:?Set VAL_FILE to the original AVQA validation parquet}"
[[ $TRAIN_FILE == /* ]] || TRAIN_FILE="$PWD/$TRAIN_FILE"
[[ $VAL_FILE == /* ]] || VAL_FILE="$PWD/$VAL_FILE"
if [[ $MODEL_PATH != /* && ( -e $MODEL_PATH || $MODEL_PATH == ./* || $MODEL_PATH == ../* ) ]]; then
  MODEL_PATH="$PWD/$MODEL_PATH"
fi
if [[ ${AVQA_CONFIG_ONLY:-0} != 1 ]]; then
  [[ -f $TRAIN_FILE && -f $VAL_FILE ]] || { echo "AVQA parquet missing" >&2; exit 2; }
  [[ ! "$TRAIN_FILE" -ef "$VAL_FILE" ]] || { echo "Use distinct train and validation data" >&2; exit 2; }
fi

output=${OUTPUT_DIR:-${TMPDIR:-/tmp}/qwen3-omni-avqa}
[[ $output == /* ]] || output="$PWD/$output"
mkdir -p "$output"
run_dir=$(mktemp -d "$output/run.XXXXXX")
export TENSORBOARD_DIR="$run_dir/tensorboard"
export VERL_USE_EXTERNAL_MODULES=verl_omni
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export PYTHONUNBUFFERED=1
cd "$repo_root"

hydra_path() {
  local path=$1
  # Hydra only unescapes backslashes before an embedded or closing quote.
  if [[ $path == *\\* ]]; then
    path=$(printf '%s"\n' "$path" | sed -E 's/(\\+)"/\1\1"/g')
    path=${path%\"}
  fi
  printf '"%s"' "${path//\"/\\\"}"
}

args=(
  --config-name "$config"
  "+recipe=qwen3_omni_avqa_$backend"
  "actor_rollout_ref.model.path=$(hydra_path "$MODEL_PATH")"
  "data.train_files=$(hydra_path "$TRAIN_FILE")"
  "data.val_files=$(hydra_path "$VAL_FILE")"
  "trainer.experiment_name=avqa_$backend"
  "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-40}"
  "trainer.test_freq=${TEST_FREQ:-10}"
  "trainer.default_local_dir=$(hydra_path "$run_dir/checkpoints")"
  "trainer.rollout_data_dir=$(hydra_path "$run_dir/samples/rollouts")"
  "trainer.validation_data_dir=$(hydra_path "$run_dir/samples/validation")"
  '++ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR=${oc.env:TENSORBOARD_DIR}'
  '++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=verl_omni'
  '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO="0"'
  "$@"
)
python=${PYTHON:-python3}
printf 'AVQA artifacts: %s\n' "$run_dir"
"$python" -m verl_omni.trainer.main_omni "${args[@]}" --cfg job --resolve > "$run_dir/config-compose.log"
sed -n '/^actor_rollout_ref:/,$p' "$run_dir/config-compose.log" > "$run_dir/config.yaml"
test -s "$run_dir/config.yaml"
if [[ ${AVQA_CONFIG_ONLY:-0} != 1 ]]; then
  "$python" -m verl_omni.trainer.main_omni "${args[@]}" 2>&1 | tee "$run_dir/train.log"
fi
