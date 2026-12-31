#!/usr/bin/env bash
# Core GPU smoke tests (2-GPU): rollout, engines, agent loop, and reward loop.

set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib_gpu_smoke.sh"
gpu_smoke_init "ci-core" 2 "$@"

# Agent-loop (esp. step_execution + TP=2) is the memory-sensitive case; run it
# before the rollout generate smoke so workers start on a clean GPU.
run_test 0 "diffusion agent loop" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/agent_loop/test_diffusion_agent_loop.py

run_test 1 "vllm-omni rollout" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/workers/rollout/vllm/test_vllm_omni_generate.py

run_test 2 "diffusers FSDP engine" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/workers/test_diffusers_fsdp_engine.py

run_test 3 "diffusers VeOmni engine" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/workers/test_diffusers_veomni_engine.py

run_test 4 "diffusion rollout seed multi-worker" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/agent_loop/test_diffusion_rollout_seed_gpu.py

run_test 5 "visual reward manager" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/reward_loop/test_visual_reward_manager.py

run_test 6 "diffusion composite agent loop" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/agent_loop/test_composite_agent_loop.py

run_test 7 "OmniAgentLoopWorker image_gen tool agent loop" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/agent_loop/test_omni_agent_loop_worker_gpu.py

# Ulysses sequence-parallel equivalence tests (torchrun; the file parametrizes
# SP degrees to the torchrun world size, so this 2-GPU lane runs sp=2 and a
# 4-GPU lane would additionally run sp=4).
run_test 8 "diffusers ulysses sp" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    torchrun --nproc_per_node="${NUM_GPUS}" --local-ranks-filter=0 tests/workers/test_diffusers_ulysses.py

run_test 9 "trainable FSDP2 snapshot restore" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" REQUIRE_TRAINABLE_SNAPSHOT_GPU=1 \
    python3 -m pytest -s tests/workers/test_trainable_snapshot_gpu.py

run_test 10 "Qwen3-Omni vLLM fused MoE experts" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -s tests/models/test_qwen3_omni_vllm_fused_moe_experts_gpu.py

# Boogu-Image is a GPU-image stack: these adapter tests run only in this lane.
run_test 11 "Boogu-Image adapter tests" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -q -p no:cacheprovider --timeout=300 \
        tests/model_merger/test_boogu_image_merger.py \
        tests/model_merger/test_boogu_image_lora_fusion.py \
        tests/utils/test_boogu_image_flops_counter.py \
        tests/workers/test_fsdp_lora_collection_gpu.py

run_test 12 "MiniCPM-o 4.5 duplex streaming encoder" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -q -p no:cacheprovider --timeout=300 tests/models/test_minicpm_o_duplex_encoder.py

run_test 13 "MiniMax-H3 offload placeholders with GPU tensors" \
    env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" \
    python3 -m pytest -q -p no:cacheprovider --timeout=300 tests/pipelines/test_minimax_h3_meta_output.py

gpu_smoke_summary
