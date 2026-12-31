#!/usr/bin/env bash
# Source CANN and ATB first; install the adapted VeOmni and pinned vllm-ascend stack.
set -euo pipefail

export NUM_GPUS=${NUM_NPUS:-4} # The trainer uses n_gpus_per_node for either accelerator.
export DEVICE_NAME=npu
export VLLM_PLUGINS=${VLLM_PLUGINS:-ascend}
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES-1}
export OUTPUT_DIR=${OUTPUT_DIR:-outputs/qwen_image_21_flowgrpo_veomni_npu}
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

exec bash "$SCRIPT_DIR/run_qwen_image_21_veomni.sh" \
    trainer.device=npu \
    actor_rollout_ref.model.attn_backend=_native_npu \
    "$@"
