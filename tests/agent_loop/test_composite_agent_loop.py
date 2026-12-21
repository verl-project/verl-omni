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

"""
Smoke-test ``CompositeAgentLoopWorker`` end-to-end on Qwen-Image.

``generate_sequences`` returns two ``DataProto`` objects:

- AR part: ``m`` rows of token ``responses`` and ``rollout_ar_log_probs``, with no named media fields.
- Diffusion part: ``n * m`` rows of image ``responses`` and DiT trajectory fields,
  using named image artifacts. ``responses`` is the decoded ``image_preview``.
"""

import gc
import os
import shutil
import tempfile

import numpy as np
import pytest
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from verl.protocol import DataProto

from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopManager
from verl_omni.workers.rollout.replica import DiffusionLLMServerManager as LLMServerManager

from ..utils.gpu_test_topology import empty_gpu_cache, resolve_diffusion_agent_loop_gpu_topology


class _FakeRemoteComputeScore:
    def __init__(self):
        self.received_data: DataProto | None = None

    async def remote(self, data: DataProto) -> dict:
        self.received_data = data
        return {  # fix to use weights dit:1.0, ar: 0.0 for combined score
            "reward_score": 1.5,
            "reward_extra_info": {
                "reward/combined": 1.5,
                "reward/dit": 1.5,
                "reward/dit/dit_msg": "dummy_dit_reward_info",
                "reward/ar": 1.0,
                "reward/ar/ar_msg": "dummy_ar_reward_info",
            },
        }


class _FakeRewardLoopWorkerHandle:
    def __init__(self):
        self.compute_score = _FakeRemoteComputeScore()


def _assert_non_empty_tensor(value, field_name: str) -> None:
    assert value is not None, f"{field_name} should not be None"
    assert isinstance(value, torch.Tensor), f"{field_name} should be a torch.Tensor, got {type(value).__name__}"
    assert value.numel() > 0, f"{field_name} should not be empty"


def _assert_ar_outputs(result: DataProto, *, batch_size: int, prompt_len: int, max_token_len: int) -> None:
    """Validate Qwen-Image (AR) text-encoder returns by rollout."""
    ar_input_ids = result.batch["input_ids"]
    ar_attention_mask = result.batch["attention_mask"]
    ar_response_ids = result.batch["responses"]
    ar_response_mask = result.batch["response_mask"]
    ar_all_log_probs = result.batch.get("rollout_ar_log_probs")
    text_encoder_responses = result.non_tensor_batch["text_encoder_responses"]
    _assert_non_empty_tensor(ar_input_ids, "input_ids")
    _assert_non_empty_tensor(ar_response_ids, "responses")
    _assert_non_empty_tensor(ar_all_log_probs, "rollout_ar_log_probs")
    _assert_non_empty_tensor(ar_attention_mask, "attention_mask")
    _assert_non_empty_tensor(ar_response_mask, "response_mask")

    # check padding
    assert ar_input_ids.shape == (batch_size, prompt_len + max_token_len)
    assert ar_response_ids.shape == (batch_size, max_token_len)
    if ar_all_log_probs is not None:
        assert ar_all_log_probs.shape == (batch_size, max_token_len)
    assert ar_attention_mask.shape == (batch_size, prompt_len + max_token_len)
    assert ar_attention_mask.dtype == torch.long
    assert ar_attention_mask.min() >= 0 and ar_attention_mask.max() <= 1
    assert ar_response_mask.shape == (batch_size, max_token_len)
    assert ar_response_mask.dtype == torch.long
    assert ar_response_mask.min() >= 0 and ar_response_mask.max() <= 1
    assert len(text_encoder_responses) == batch_size
    assert not any(str(key).startswith("media_artifact__") for key in result.batch.keys())
    for key in ("primary_artifact", "preview_artifact", "media_artifact_specs", "media_artifact_context"):
        assert key not in result.non_tensor_batch, f"AR batch should not carry {key}"


def _assert_diffusion_outputs(result: DataProto, *, batch_size: int, height: int, width: int) -> None:
    """Validate Qwen-Image diffusion output is the named decoded preview."""
    responses = result.batch["responses"]
    preview = result.batch["media_artifact__image_preview"]
    latent = result.batch["media_artifact__image_latent"]
    _assert_non_empty_tensor(responses, "responses")
    _assert_non_empty_tensor(preview, "media_artifact__image_preview")
    _assert_non_empty_tensor(latent, "media_artifact__image_latent")
    assert responses.shape == (batch_size, 3, height, width), (
        f"Expected responses shape {(batch_size, 3, height, width)}, got {tuple(responses.shape)}"
    )
    assert responses.dtype == torch.uint8, f"Generated image tensor should be uint8, got {responses.dtype}"
    assert responses.min() >= 0 and responses.max() <= 255, (
        f"Generated image pixels should be in [0, 255], got [{responses.min()}, {responses.max()}]"
    )
    torch.testing.assert_close(responses, preview)
    assert latent.shape[0] == batch_size
    assert latent.dtype.is_floating_point
    assert list(result.non_tensor_batch["primary_artifact"]) == ["image_preview"] * batch_size
    assert list(result.non_tensor_batch["preview_artifact"]) == ["image_preview"] * batch_size
    assert len(result.non_tensor_batch["media_artifact_specs"]) == batch_size


def _create_tp_compatible_model(parent_dir, src_model_path, num_attention_heads=2):
    """Copy base model and recreate transformer on-the-fly with TP-compatible head count.

    The tiny-random Qwen-Image model has num_attention_heads=1 in its transformer config,
    which is not divisible by tensor_model_parallel_size=2. This helper copies the full
    model directory (vae, text_encoder, tokenizer, scheduler) and overwrites only the
    transformer component with a freshly-initialized one that has the desired head count.
    """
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


@pytest.fixture
def init_config() -> DictConfig:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config")):
        config = compose(config_name="diffusion_trainer")

    requested_gpus, tp_size, attention_heads = resolve_diffusion_agent_loop_gpu_topology()
    base_model_path = os.path.expanduser("~/models/tiny-random/Qwen-Image")
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_path = _create_tp_compatible_model(tmp_dir, base_model_path, num_attention_heads=attention_heads)
        config.actor_rollout_ref.model.path = model_path
        config.actor_rollout_ref.model.tokenizer_path = os.path.join(model_path, "tokenizer")
        config.actor_rollout_ref.model.algorithm = "dual_grpo"  # change rollout pipeline
        config.actor_rollout_ref.rollout.name = "vllm_omni"
        config.actor_rollout_ref.rollout.mode = "async"
        config.actor_rollout_ref.rollout.enforce_eager = True
        config.actor_rollout_ref.rollout.step_execution = False
        # Keep the 2-GPU TP smoke light; CI EOFError on worker launch is usually OOM.
        # Keep enough inference steps for sde_window_range=[0, 5] / sde_window_size=2.
        config.actor_rollout_ref.rollout.n = 2  # dit samples per AR row
        config.actor_rollout_ref.rollout.m = 2  # ar part
        config.actor_rollout_ref.rollout.pipeline.height = 256
        config.actor_rollout_ref.rollout.pipeline.width = 256
        config.actor_rollout_ref.rollout.pipeline.num_inference_steps = 10
        config.actor_rollout_ref.rollout.calculate_log_probs = True
        config.actor_rollout_ref.rollout.ar_calculate_log_probs = True  # ar part
        config.actor_rollout_ref.rollout.ar.response_length = 20  # ar part
        config.actor_rollout_ref.rollout.ar.temperature = 0.8  # ar part
        config.actor_rollout_ref.rollout.ar.top_k = 0  # ar part
        config.actor_rollout_ref.rollout.ar.top_p = 1.0  # ar part
        config.actor_rollout_ref.rollout.agent.num_workers = min(2, requested_gpus)
        config.actor_rollout_ref.rollout.agent.default_agent_loop = (
            "composite_single_turn_agent"  # new single-turn agent
        )
        tokenizer_max_length = 1024
        prompt_template_encode_start_idx = 34
        max_length = tokenizer_max_length + prompt_template_encode_start_idx

        config.actor_rollout_ref.rollout.algo.noise_level = 1.0
        config.actor_rollout_ref.rollout.algo.sde_window_size = 2
        config.actor_rollout_ref.rollout.algo.sde_window_range = [0, 5]

        config.actor_rollout_ref.rollout.pipeline.true_cfg_scale = 4.0
        config.actor_rollout_ref.rollout.pipeline.max_sequence_length = max_length
        config.actor_rollout_ref.rollout.nnodes = 1

        config.reward.reward_manager.name = "MultiVisualRewardManager"
        # CompositeAgentLoopWorker requires AR weight 0 so MultiVisualRewardManager
        # does not double-count AR into the combined DiT score.
        OmegaConf.update(config, "reward.reward_functions.ar.weight", 0.0, force_add=True)
        config.trainer.n_gpus_per_node = requested_gpus

        config.data.max_prompt_length = max_length
        config.actor_rollout_ref.rollout.max_model_len = max_length

        config.actor_rollout_ref.rollout.tensor_model_parallel_size = tp_size

        # Smoke: prefer local FLASH_ATTN over product-default Hub FA3 (cf. FSDP engine test).
        from tests.utils.smoke_attention import resolve_smoke_attention_backends

        attn_backend, rollout_attn_backend = resolve_smoke_attention_backends()
        config.actor_rollout_ref.model.attn_backend = attn_backend
        config.actor_rollout_ref.rollout.rollout_attn_backend = rollout_attn_backend
        OmegaConf.resolve(config)

        yield config


@pytest.mark.parametrize("agent_reward_loop", [False, True])
def test_single_turn(init_config, agent_reward_loop: bool):
    """Smoke-test CompositeAgentLoopWorker end-to-end on Qwen-Image."""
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
        dit_reward_handle = _FakeRewardLoopWorkerHandle()
        llm_server_manager = LLMServerManager.create(config=init_config)
        ray.get(llm_server_manager.init_standalone_pool.remote(config=init_config))
        agent_loop_manager = CompositeAgentLoopManager.create(
            config=init_config,
            llm_client=LLMServerManager.build_client(llm_server_manager, init_config),
            reward_loop_worker_handles=[dit_reward_handle] if agent_reward_loop else None,
        )

        system_prompt = (
            "Describe the image by detailing the color, shape, size, texture, "
            "quantity, text, spatial relationships of the objects and background:"
        )
        user_prompts = [
            "Generate a traffic light where none of the lights are green.",
            "A fruit basket containing only apples, no oranges.",
        ]

        raw_prompts = []
        for user_prompt in user_prompts:
            raw_prompts.append(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )

        raw_negative_prompts = []
        for user_prompt in user_prompts:
            raw_negative_prompts.append(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": " "},
                ]
            )

        batch = DataProto(
            non_tensor_batch={
                "raw_prompt": np.array(raw_prompts),
                "raw_negative_prompt": np.array(raw_negative_prompts),
                "data_source": np.array(["jpeg_compressibility"] * len(raw_prompts)),
                "reward_model": np.array([{"style": "rule", "ground_truth": ""}] * len(raw_prompts)),
            },
        )
        batch.meta_info["global_steps"] = 0
        ar_n = init_config.actor_rollout_ref.rollout.m
        diffusion_n = init_config.actor_rollout_ref.rollout.n
        batch = batch.repeat(ar_n)

        ar_result, diffusion_result = agent_loop_manager.generate_sequences(prompts=batch)
        ar_batch_size = len(raw_prompts) * ar_n
        diffusion_batch_size = len(raw_prompts) * ar_n * diffusion_n
        assert len(ar_result) == ar_batch_size
        assert len(diffusion_result) == diffusion_batch_size

        ar_expected_batch_keys = [
            "prompts",
            "responses",
            "input_ids",
            "position_ids",
            "attention_mask",
            "response_mask",
            "rollout_ar_log_probs",
        ]
        ar_expected_non_tensor_batch_keys = ["text_encoder_responses"]
        diffusion_expected_batch_keys = [
            "responses",
            "media_artifact__image_preview",
            "media_artifact__image_latent",
            "all_latents",
            "all_timesteps",
            "prompt_embeds",
            "prompt_embeds_mask",
            "negative_prompt_embeds",
            "negative_prompt_embeds_mask",
            "rollout_log_probs",
        ]
        diffusion_expected_non_tensor_batch_keys = [
            "primary_artifact",
            "preview_artifact",
            "media_artifact_specs",
            "media_artifact_context",
        ]
        if agent_reward_loop:
            ar_expected_batch_keys += ["rm_scores"]
            ar_expected_non_tensor_batch_keys += ["reward/ar", "reward/ar/ar_msg"]
            diffusion_expected_batch_keys += ["rm_scores"]
            diffusion_expected_non_tensor_batch_keys += ["reward/dit/dit_msg"]

        for key in ar_expected_batch_keys:
            assert key in ar_result.batch, (
                f"Key {key} not found in AR result batch with keys {list(ar_result.batch.keys())}."
            )

        for key in ar_expected_non_tensor_batch_keys:
            assert key in ar_result.non_tensor_batch, (
                f"Key {key} not found in AR non-tensor batch with keys {list(ar_result.non_tensor_batch.keys())}."
            )

        for key in diffusion_expected_batch_keys:
            assert key in diffusion_result.batch, (
                f"Key {key} not found in diffusion result batch with keys {list(diffusion_result.batch.keys())}."
            )

        for key in diffusion_expected_non_tensor_batch_keys:
            assert key in diffusion_result.non_tensor_batch, (
                "Key "
                f"{key} not found in diffusion non-tensor batch with keys "
                f"{list(diffusion_result.non_tensor_batch.keys())}."
            )

        if agent_reward_loop:
            # Fake scores reward/ar=1.0 vs reward/combined=1.5. AR must use the AR
            # extras (mean of identical 1.0s), not the combined/DiT score.
            torch.testing.assert_close(
                ar_result.batch["rm_scores"],
                torch.full((ar_batch_size, 1), 1.0, dtype=torch.float32),
            )
            torch.testing.assert_close(
                diffusion_result.batch["rm_scores"],
                torch.full((diffusion_batch_size, 1), 1.5, dtype=torch.float32),
            )
            np.testing.assert_allclose(
                np.asarray(ar_result.non_tensor_batch["reward/ar"], dtype=np.float64),
                np.full(ar_batch_size, 1.0),
            )
            assert list(ar_result.non_tensor_batch["reward/ar/ar_msg"]) == ["dummy_ar_reward_info"] * ar_batch_size
            assert "reward/combined" not in ar_result.non_tensor_batch
            assert "reward/dit" not in ar_result.non_tensor_batch
            assert "reward/ar" not in diffusion_result.non_tensor_batch
            assert "reward/ar/ar_msg" not in diffusion_result.non_tensor_batch
            assert list(diffusion_result.non_tensor_batch["reward/dit/dit_msg"]) == (
                ["dummy_dit_reward_info"] * diffusion_batch_size
            )

        height = init_config.actor_rollout_ref.rollout.pipeline.height
        width = init_config.actor_rollout_ref.rollout.pipeline.width
        prompt_len = init_config.actor_rollout_ref.rollout.prompt_length
        max_new_tokens = init_config.actor_rollout_ref.rollout.ar.response_length

        _assert_ar_outputs(ar_result, batch_size=ar_batch_size, prompt_len=prompt_len, max_token_len=max_new_tokens)
        _assert_diffusion_outputs(
            diffusion_result,
            batch_size=diffusion_batch_size,
            height=height,
            width=width,
        )

        ar_num_turns = ar_result.non_tensor_batch["__num_turns__"]
        diffusion_num_turns = diffusion_result.non_tensor_batch["__num_turns__"]
        assert np.all(ar_num_turns == 2)
        assert np.all(diffusion_num_turns == 2)
    finally:
        ray.shutdown()
        gc.collect()
        empty_gpu_cache()
