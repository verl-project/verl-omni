# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPU integration test for deterministic rollout seeding through vLLM-omni."""

import os
import shutil
import tempfile

import numpy as np
import pytest
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.protocol import DataProto

from verl_omni.agent_loop import DiffusionAgentLoopWorker
from verl_omni.workers.rollout.replica import DiffusionLLMServerManager as LLMServerManager

from ..utils.gpu_test_topology import enabled_gpu_count, resolve_diffusion_agent_loop_gpu_topology

MODEL_PATH = os.path.expanduser("~/models/tiny-random/Qwen-Image")

pytestmark = [
    pytest.mark.skipif(not enabled_gpu_count(), reason="requires a GPU"),
    pytest.mark.skipif(not os.path.isdir(MODEL_PATH), reason=f"tiny model missing at {MODEL_PATH}"),
]


def _create_tp_compatible_model(parent_dir, src_model_path, num_attention_heads=2):
    from diffusers import QwenImageTransformer2DModel

    dst = os.path.join(parent_dir, "Qwen-Image")
    shutil.copytree(src_model_path, dst)
    transformer = QwenImageTransformer2DModel(
        num_attention_heads=num_attention_heads,
        attention_head_dim=32,
        num_layers=2,
        in_channels=64,
        out_channels=16,
        patch_size=2,
        joint_attention_dim=32,
        axes_dims_rope=(8, 12, 12),
        guidance_embeds=False,
    )
    transformer.save_pretrained(os.path.join(dst, "transformer"))
    return dst


def _make_prompt_batch(num_prompts: int = 1) -> DataProto:
    system_prompt = (
        "Describe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:"
    )
    user_prompts = [
        "A photo of cute cat with long fur and big eyes.",
        "A photo of cute dog with short hair.",
    ][:num_prompts]

    raw_prompts = []
    raw_negative_prompts = []
    for user_prompt in user_prompts:
        raw_prompts.append(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        raw_negative_prompts.append(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": " "},
            ]
        )

    return DataProto(
        non_tensor_batch={
            "raw_prompt": np.array(raw_prompts),
            "raw_negative_prompt": np.array(raw_negative_prompts),
            "data_source": np.array(["jpeg_compressibility"] * len(raw_prompts)),
            "reward_model": np.array([{"style": "rule", "ground_truth": ""}] * len(raw_prompts)),
        },
    )


def _build_seed_rollout_config(tmp_dir: str, *, default_num_gpus: int, num_workers: int) -> DictConfig:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config")):
        config = compose(config_name="diffusion_trainer")

    requested_gpus, tp_size, attention_heads = resolve_diffusion_agent_loop_gpu_topology(
        default_num_gpus=default_num_gpus
    )
    model_path = _create_tp_compatible_model(tmp_dir, MODEL_PATH, num_attention_heads=attention_heads)
    config.actor_rollout_ref.model.path = model_path
    config.actor_rollout_ref.model.tokenizer_path = os.path.join(model_path, "tokenizer")
    config.actor_rollout_ref.rollout.name = "vllm_omni"
    config.actor_rollout_ref.rollout.mode = "async"
    config.actor_rollout_ref.rollout.enforce_eager = True
    config.actor_rollout_ref.rollout.n = 4
    config.actor_rollout_ref.rollout.pipeline.num_inference_steps = 10
    config.actor_rollout_ref.rollout.calculate_log_probs = True
    config.actor_rollout_ref.rollout.agent.num_workers = num_workers
    config.actor_rollout_ref.rollout.agent.default_agent_loop = "diffusion_single_turn_agent"
    tokenizer_max_length = 1024
    prompt_template_encode_start_idx = 34
    max_length = tokenizer_max_length + prompt_template_encode_start_idx

    config.actor_rollout_ref.rollout.algo.noise_level = 1.0
    config.actor_rollout_ref.rollout.algo.sde_window_size = 2
    config.actor_rollout_ref.rollout.algo.sde_window_range = [0, 5]
    config.actor_rollout_ref.rollout.pipeline.true_cfg_scale = 4.0
    config.actor_rollout_ref.rollout.pipeline.max_sequence_length = max_length
    config.actor_rollout_ref.rollout.nnodes = 1
    config.reward.reward_manager.name = "image"
    config.trainer.n_gpus_per_node = requested_gpus
    config.data.max_prompt_length = max_length
    config.actor_rollout_ref.rollout.max_model_len = max_length
    config.actor_rollout_ref.rollout.tensor_model_parallel_size = tp_size
    # Serial requests only: packing changes pre-window ODE batch shapes and breaks
    # bit-equality for window-start latents until vLLM-Omni is batch-invariant.
    config.actor_rollout_ref.rollout.step_execution = False
    config.actor_rollout_ref.rollout.max_num_seqs = 1

    # Smoke: prefer local FLASH_ATTN over product-default Hub FA3 (cf. FSDP engine test).
    from tests.utils.smoke_attention import resolve_smoke_attention_backends

    attn_backend, rollout_attn_backend = resolve_smoke_attention_backends()
    config.actor_rollout_ref.model.attn_backend = attn_backend
    config.actor_rollout_ref.rollout.rollout_attn_backend = rollout_attn_backend
    OmegaConf.resolve(config)
    return config


@pytest.fixture
def multi_worker_seed_rollout_config() -> DictConfig:
    if enabled_gpu_count() < 2:
        pytest.skip("requires >= 2 GPUs for multi-worker agent loop")
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield _build_seed_rollout_config(tmp_dir, default_num_gpus=2, num_workers=2)


def _initial_latents(result: DataProto) -> torch.Tensor:
    """Return the SDE-window-start latent (``all_latents[:, 0]``) for every row."""
    return result.batch["all_latents"][:, 0].detach().cpu()


def run_rollout_without_seed(multi_worker_seed_rollout_config):
    """Check unseeded multi-worker latent diversity on the selected accelerator."""
    AgentLoopManager.agent_loop_workers_class = ray.remote(DiffusionAgentLoopWorker)
    llm_server_manager = LLMServerManager.create(config=multi_worker_seed_rollout_config)
    ray.get(llm_server_manager.init_standalone_pool.remote(config=multi_worker_seed_rollout_config))
    agent_loop_manager = AgentLoopManager.create(
        config=multi_worker_seed_rollout_config,
        llm_client=LLMServerManager.build_client(llm_server_manager, multi_worker_seed_rollout_config),
    )

    n = multi_worker_seed_rollout_config.actor_rollout_ref.rollout.n
    batch = _make_prompt_batch(num_prompts=1).repeat(n)
    batch.meta_info["global_steps"] = 1
    # Deliberately omit rollout_seed — the default behaviour.

    first = agent_loop_manager.generate_sequences(prompts=batch)
    second = agent_loop_manager.generate_sequences(prompts=batch)

    latents_first = _initial_latents(first)
    latents_second = _initial_latents(second)
    assert latents_first.shape[0] == n
    assert not torch.equal(latents_first, latents_second), (
        "identical batch without rollout_seed must produce different initial latents across reruns"
    )

    for i in range(n):
        for j in range(i + 1, n):
            assert not torch.equal(latents_first[i], latents_first[j]), (
                f"rollout indices {i} and {j} must not share the same initial latent"
            )


def test_rollout_without_seed_produces_different_initial_latents(multi_worker_seed_rollout_config):
    """When ``rollout_seed`` is not provided, initial latents must differ across reruns.

    This is the default training behaviour when the rollout config does not set a seed.
    Uses a multi-worker setup which also covers the single-worker path.
    """
    ray.init(
        runtime_env={
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "INFO",
            }
        }
    )
    try:
        run_rollout_without_seed(multi_worker_seed_rollout_config)
    finally:
        ray.shutdown()


def run_rollout_seed_reproducibility(multi_worker_seed_rollout_config):
    """Check seeded multi-worker reproducibility and per-rollout latent diversity."""
    AgentLoopManager.agent_loop_workers_class = ray.remote(DiffusionAgentLoopWorker)
    llm_server_manager = LLMServerManager.create(config=multi_worker_seed_rollout_config)
    ray.get(llm_server_manager.init_standalone_pool.remote(config=multi_worker_seed_rollout_config))
    agent_loop_manager = AgentLoopManager.create(
        config=multi_worker_seed_rollout_config,
        llm_client=LLMServerManager.build_client(llm_server_manager, multi_worker_seed_rollout_config),
    )

    n = multi_worker_seed_rollout_config.actor_rollout_ref.rollout.n
    batch = _make_prompt_batch(num_prompts=1).repeat(n)
    # Stable global indices so multi-worker chunking cannot remap seed derivation.
    batch.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(len(batch), dtype=np.int64)
    batch.meta_info["global_steps"] = 1
    batch.meta_info["rollout_seed"] = 42

    first = agent_loop_manager.generate_sequences(prompts=batch)
    second = agent_loop_manager.generate_sequences(prompts=batch)

    latents_first = _initial_latents(first)
    latents_second = _initial_latents(second)
    assert latents_first.shape[0] == n
    assert torch.equal(latents_first, latents_second), (
        "identical rollout_seed and batch must bit-reproduce window-start latents "
        f"(max abs diff={(latents_first - latents_second).abs().max().item():.4g})"
    )

    for i in range(n):
        for j in range(i + 1, n):
            assert not torch.equal(latents_first[i], latents_first[j]), (
                f"rollout indices {i} and {j} must not share the same initial latent"
            )


def test_rollout_seeds_unique_across_agent_loop_workers(multi_worker_seed_rollout_config):
    """Rollout seeds are bit-reproducible and diverse with serial multi-worker rollout.

    - Same ``rollout_seed`` + batch -> bit-equal window-start latents across reruns.
    - Distinct rollout indices within one step -> distinct latents.
    - Uses ``max_num_seqs=1`` so pack-shape bf16 drift cannot affect reproducibility.

    TODO: After vLLM-Omni supports batch-invariant inference, add a request-level
    packing variant (``max_num_seqs>1``) with the same bit-equality check.
    """
    ray.init(
        runtime_env={
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "INFO",
            }
        }
    )
    try:
        run_rollout_seed_reproducibility(multi_worker_seed_rollout_config)
    finally:
        ray.shutdown()


def _run_full_determinism_rollout_once(config: DictConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Spin up a fresh Ray cluster and rollout server, returning latents, responses, and log probs."""
    ray.init(
        runtime_env={
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "INFO",
                "VERL_FULL_DETERMINISM": "1",
                "PYTHONHASHSEED": str(config.actor_rollout_ref.rollout.seed),
            }
        }
    )
    try:
        AgentLoopManager.agent_loop_workers_class = ray.remote(DiffusionAgentLoopWorker)
        llm_server_manager = LLMServerManager.create(config=config)
        ray.get(llm_server_manager.init_standalone_pool.remote(config=config))
        agent_loop_manager = AgentLoopManager.create(
            config=config,
            llm_client=LLMServerManager.build_client(llm_server_manager, config),
        )

        n = config.actor_rollout_ref.rollout.n
        batch = _make_prompt_batch(num_prompts=1).repeat(n)
        batch.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(len(batch), dtype=np.int64)
        batch.meta_info["global_steps"] = 1
        batch.meta_info["rollout_seed"] = int(config.actor_rollout_ref.rollout.seed)

        result = agent_loop_manager.generate_sequences(prompts=batch)
        return (
            result.batch["all_latents"].detach().cpu(),
            result.batch["responses"].detach().cpu(),
            result.batch["rollout_log_probs"].detach().cpu(),
        )
    finally:
        ray.shutdown()


def test_rollout_full_determinism_bitwise_replay(multi_worker_seed_rollout_config):
    """Two independent server spawns with ``full_determinism=True`` bit-reproduce latents and decoded outputs."""
    multi_worker_seed_rollout_config.actor_rollout_ref.rollout.full_determinism = True
    multi_worker_seed_rollout_config.actor_rollout_ref.rollout.seed = 42

    latents_first, responses_first, log_probs_first = _run_full_determinism_rollout_once(
        multi_worker_seed_rollout_config
    )
    latents_second, responses_second, log_probs_second = _run_full_determinism_rollout_once(
        multi_worker_seed_rollout_config
    )

    n = multi_worker_seed_rollout_config.actor_rollout_ref.rollout.n
    for i in range(n):
        for j in range(i + 1, n):
            assert not torch.equal(latents_first[i], latents_first[j]), (
                f"full_determinism must preserve intra-batch rollout diversity (indices {i} and {j} collapsed)"
            )

    assert torch.equal(latents_first, latents_second), (
        "independent full_determinism runs must bit-reproduce all denoising latents "
        f"(max abs diff={(latents_first - latents_second).abs().max().item():.4g})"
    )
    assert torch.equal(responses_first, responses_second), (
        "independent full_determinism runs must bit-reproduce decoded rollout responses "
        f"(max abs diff={(responses_first.to(torch.int32) - responses_second.to(torch.int32)).abs().max().item()})"
    )
    assert torch.equal(log_probs_first, log_probs_second), (
        "independent full_determinism runs must bit-reproduce rollout log probs "
        f"(max abs diff={(log_probs_first - log_probs_second).abs().max().item():.4g})"
    )
