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
"""Manual one-GPU parity of the SD3.5 TempFlow-GRPO actor and rollout, built from the same random weights.

Run: python -m pytest -q tests/pipelines/test_sd3_tempflow_parity.py
"""

from types import SimpleNamespace

import pytest
import torch
from diffusers import SD3Transformer2DModel
from tensordict import TensorDict
from verl.utils.distributed.device import get_device_name, get_nccl_backend
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.sd3.sd3_transformer import SD3Transformer2DModel as OmniTransformer

from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.pipelines.sd3_tempflow_grpo import SD3TempFlow, TempFlowPipelineWithLogProb
from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.config.diffusion.rollout import DiffusionPipelineConfig, DiffusionRolloutAlgoConfig


@pytest.fixture(autouse=True)
def policies():
    assert enabled_gpu_count(), "The parity check requires one GPU."
    torch.manual_seed(42)
    actor = SD3Transformer2DModel(
        sample_size=32,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=64,
        caption_projection_dim=64,
        pooled_projection_dim=32,
        dual_attention_layers=(0,),
        qk_norm="rms_norm",
    ).to(get_device_name())
    od_config = OmniDiffusionConfig(
        tf_model_config=TransformerConfig.from_dict(dict(actor.config)),
        dtype=torch.float32,
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
    )
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{od_config.master_port}",
            backend=get_nccl_backend(),
        )
        try:
            initialize_model_parallel()
            with set_current_diffusion_config(od_config), torch.device(get_device_name()):
                rollout = OmniTransformer(od_config)
            assert rollout.load_weights(actor.state_dict().items()) >= dict(rollout.named_parameters()).keys()
            pipeline = object.__new__(TempFlowPipelineWithLogProb)
            torch.nn.Module.__init__(pipeline)
            pipeline.device = actor.device
            pipeline.od_config = od_config
            pipeline.transformer = rollout
            pipeline._interrupt = False
            with set_forward_context(omni_diffusion_config=od_config):
                yield actor, pipeline
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_rollout_parity(policies):
    actor, pipeline = policies
    device = actor.device
    settings = SimpleNamespace(
        algo=DiffusionRolloutAlgoConfig(noise_level=0.8, sde_window_size=1, sde_window_range=[0, 6]),
        pipeline=DiffusionPipelineConfig(num_inference_steps=6, guidance_scale=4.5),
    )
    scheduler = FlowMatchSDEDiscreteScheduler(shift=3.0)
    SD3TempFlow.set_timesteps(scheduler, settings, device)
    pipeline.scheduler = scheduler
    embeds, negative_embeds = torch.randn(2, 6, 8, 64, device=device)
    pooled, negative_pooled = torch.randn(2, 6, 32, device=device)
    with torch.no_grad():
        _, latents, log_probs, timesteps = pipeline.diffuse(
            prompt_embeds=embeds,
            pooled_prompt_embeds=pooled,
            negative_prompt_embeds=negative_embeds,
            negative_pooled_prompt_embeds=negative_pooled,
            latents=torch.randn(6, 16, 16, 16, device=device),
            timesteps=scheduler.timesteps,
            do_cfg=True,
            guidance_scale=4.5,
            noise_level=0.8,
            sde_window=[(step, step + 1) for step in range(6)],
            sde_type="sde",
            generator=torch.Generator(device).manual_seed(42),
            logprobs=True,
        )

        batch = TensorDict(
            {
                "all_latents": latents,
                "all_timesteps": timesteps,
                "pooled_prompt_embeds": pooled,
                "negative_pooled_prompt_embeds": negative_pooled,
                "old_log_probs": log_probs.squeeze(1),
                "advantages": torch.linspace(-1, 1, 6, device=device),
                "rollout_is_weights": SD3TempFlow.noise_weights(scheduler, settings, timesteps).squeeze(1),
            },
            batch_size=6,
        )
        inputs, negative_inputs = SD3TempFlow.prepare_model_inputs(
            actor, settings, latents, timesteps, embeds, None, negative_embeds, None, batch, 0
        )
        for arguments in (inputs, negative_inputs):
            expected = actor(**arguments)[0]
            assert expected.isfinite().all() and expected.std() > 0
            torch.testing.assert_close(pipeline.transformer(**arguments)[0], expected, atol=1e-5, rtol=1e-5)

    replayed, *_ = SD3TempFlow.forward_and_sample_previous_step(
        actor, scheduler, settings, inputs, negative_inputs, batch, 0
    )
    torch.testing.assert_close(replayed, batch["old_log_probs"], atol=1e-5, rtol=1e-5)
    actor_config = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=6, diffusion_loss=DiffusionLossConfig(loss_mode="tempflow_grpo")
    )
    loss = get_diffusion_loss_fn("tempflow_grpo")(
        config=actor_config, model_output={"log_probs": replayed}, data=batch
    ).loss
    loss.backward()
    assert loss.isfinite()
    norm = torch.nn.utils.get_total_norm(
        parameter.grad for parameter in actor.parameters() if parameter.grad is not None
    )
    assert norm.isfinite() and norm > 0
