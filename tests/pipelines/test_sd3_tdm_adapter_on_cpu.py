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
import torch
from tensordict import TensorDict

import verl_omni.pipelines  # noqa: F401  (runs adapter registration)
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb
from verl_omni.pipelines.sd3_tdm import StableDiffusion3PipelineTDM, StableDiffusion3TDM


def test_training_adapter_is_registered():
    assert DiffusionModelBase.peek_class("StableDiffusion3Pipeline", "tdm") is StableDiffusion3TDM


def test_rollout_adapter_is_registered():
    assert VllmOmniPipelineBase.get_class("StableDiffusion3Pipeline", "tdm") is StableDiffusion3PipelineTDM
    assert issubclass(StableDiffusion3PipelineTDM, StableDiffusion3PipelineWithLogProb)


def test_prepare_microbatch_maps_interval_to_boundary_sigma(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from verl_omni.pipelines.sd3_tdm import actor_update

    scheduler = SimpleNamespace(sigmas=torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]))
    engine = SimpleNamespace(
        scheduler=scheduler,
        module=None,
        model_config=None,
        use_adapter=lambda _name: nullcontext(),
        prepare_model_inputs=lambda batch, step: (
            {"latent": batch["all_latents"][:, 0], "timestep": batch["all_timesteps"][:, 0]},
            None,
        ),
    )
    batch = TensorDict(
        {
            "all_latents": torch.zeros(2, 5, 1, 2, 2),
            "all_timesteps": torch.tensor([[1000.0, 750.0, 500.0, 250.0], [1000.0, 750.0, 500.0, 250.0]]),
        },
        batch_size=[2],
    )
    index = torch.tensor([1, 2])
    tau = torch.tensor([600.0, 400.0])
    low = torch.tensor([500.0, 250.0])
    high = torch.tensor([750.0, 500.0])
    monkeypatch.setattr(
        actor_update,
        "sample_interval",
        lambda grid, batch_size, generator: (index, tau, low, high),
    )
    monkeypatch.setattr(actor_update, "diffusion_forward", lambda *args: torch.zeros(2, 1, 2, 2))

    prepared = actor_update._prepare_microbatch(engine, batch, seed=0)

    torch.testing.assert_close(prepared["boundary_t"], torch.tensor([750.0, 500.0]))
    torch.testing.assert_close(prepared["sigma_boundary"], torch.tensor([0.75, 0.5]))
    torch.testing.assert_close(prepared["sigma_tau"], torch.tensor([0.6, 0.4]))


def test_training_adapter_builds_negatives_without_student_cfg():
    batch = TensorDict(
        {
            "pooled_prompt_embeds": torch.zeros(2, 8),
            "negative_pooled_prompt_embeds": torch.ones(2, 8),
        },
        batch_size=[2],
    )
    latents = torch.zeros(2, 1, 4, 4)
    timesteps = torch.zeros(2, 1)
    positive = torch.zeros(2, 8, 16)
    negative = torch.ones(2, 8, 16)
    model_inputs, negative_inputs = StableDiffusion3TDM.prepare_model_inputs(
        None, None, latents, timesteps, positive, None, negative, None, batch, 0
    )
    assert model_inputs["hidden_states"].shape == (2, 4, 4)
    assert negative_inputs is not None
    assert torch.equal(negative_inputs["encoder_hidden_states"], negative)
    assert torch.equal(negative_inputs["pooled_projections"], batch["negative_pooled_prompt_embeds"])


def test_training_adapter_returns_none_negatives_when_absent():
    batch = TensorDict({"pooled_prompt_embeds": torch.zeros(2, 8)}, batch_size=[2])
    model_inputs, negative_inputs = StableDiffusion3TDM.prepare_model_inputs(
        None, None, torch.zeros(2, 1, 4, 4), torch.zeros(2, 1), torch.zeros(2, 8, 16), None, None, None, batch, 0
    )
    assert model_inputs["hidden_states"].shape == (2, 4, 4)
    assert negative_inputs is None
