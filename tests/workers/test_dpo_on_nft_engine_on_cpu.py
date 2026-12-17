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
"""CPU tests for diffusion DPO on ``NFTDiffusersFSDPEngine``.

Necessity: DPO's reference prediction is computed on the ``noise``/``timesteps`` the
adapter-disabled pass samples, and the trainer copies both into the actor batch. If the
training pass resampled them instead of reusing the batch's, ``noise_pred`` and
``ref_noise_pred`` would be taken on different noise and nothing would raise. These tests
pin the reuse by value, and that the engine touches no LoRA adapter for DPO.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.qwen_image_dpo.diffusers_training_adapter import QwenImageDPO
from verl_omni.pipelines.sd3_awm.diffusers_training_adapter import StableDiffusion3AWM
from verl_omni.pipelines.sd3_dgpo.diffusers_training_adapter import StableDiffusion3DGPO
from verl_omni.pipelines.sd3_dpo.common import DiffusionDPOModelBase
from verl_omni.pipelines.sd3_dpo.diffusers_training_adapter import StableDiffusion3DPO
from verl_omni.pipelines.utils import prepare_noisy_latents
from verl_omni.workers.engine.fsdp.diffusers_impl import NFTDiffusersFSDPEngine


def _scale_noise(latents, timesteps, noise):
    t = timesteps.view(-1, 1, 1, 1)
    return (1.0 - t) * latents + t * noise


class TinyPolicy(torch.nn.Module):
    """A full-weight module: records every forward and predicts ``2 * hidden_states + 1``."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, timestep, **kwargs):
        self.calls.append((torch.is_grad_enabled(), hidden_states.clone(), timestep.clone()))
        return (2.0 * hidden_states + 1.0,)


class TinyLoRAPolicy(TinyPolicy):
    """The same module with PEFT adapter selection, recording every adapter event."""

    def __init__(self):
        super().__init__()
        self.active = "default"
        self.adapter_events = []

    def set_adapter(self, name):
        self.adapter_events.append(("set", name))
        self.active = name

    def disable_adapters(self):
        self.adapter_events.append(("disable",))
        self.active = "reference"

    def enable_adapters(self):
        self.adapter_events.append(("enable",))
        self.active = "default"


def _engine(module: torch.nn.Module) -> NFTDiffusersFSDPEngine:
    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine.module = module
    engine.scheduler = SimpleNamespace(
        config=SimpleNamespace(num_train_timesteps=1000),
        timesteps=torch.linspace(999, 1, 1000),
        scale_noise=_scale_noise,
    )
    engine.model_config = SimpleNamespace(
        architecture="StableDiffusion3Pipeline",
        algorithm="dpo",
        external_lib=None,
        pipeline=SimpleNamespace(guidance_scale=1.0),
    )
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.get_data_parallel_group = lambda: None
    return engine


def _pair_shared(values: torch.Tensor) -> torch.Tensor:
    return values.repeat_interleave(2, dim=0)


def _micro_batch(*, noise: torch.Tensor | None, timesteps: torch.Tensor | None) -> TensorDict:
    batch = TensorDict(
        {
            "latents_clean": torch.randn(4, 2, 2, 2, generator=torch.Generator().manual_seed(7)),
            "prompt_embeds": torch.ones(4, 1, 1),
            "prompt_embeds_mask": torch.ones(4, 1),
            "pooled_prompt_embeds": torch.ones(4, 1),
            "sample_level_rewards": torch.tensor([1.0, 0.0, 1.0, 0.0]),
            "ref_noise_pred": torch.randn(4, 2, 2, 2, generator=torch.Generator().manual_seed(11)),
        },
        batch_size=4,
    )
    if noise is not None:
        batch["noise"] = noise
    if timesteps is not None:
        batch["timesteps"] = timesteps
    tu.assign_non_tensor(
        batch, uid=np.array(["p", "p", "q", "q"], dtype=object), sp_size=1, gradient_accumulation_steps=4
    )
    return batch


def _batch_noise_and_timesteps() -> tuple[torch.Tensor, torch.Tensor]:
    noise = _pair_shared(torch.randn(2, 2, 2, 2, generator=torch.Generator().manual_seed(3)))
    timesteps = torch.tensor([200.0, 200.0, 800.0, 800.0])
    return noise, timesteps


def _capturing_loss(captured):
    def loss_function(model_output, data, dp_group):
        captured["model_output"] = model_output
        captured["data"] = data
        return torch.tensor(0.5, requires_grad=True), {"loss/m": 1.0}

    return loss_function


def test_forward_step_reuses_batch_noise_and_timesteps_by_value():
    module = TinyLoRAPolicy()
    engine = _engine(module)
    noise, timesteps = _batch_noise_and_timesteps()
    batch = _micro_batch(noise=noise, timesteps=timesteps)

    captured = {}
    loss, output = engine.forward_step(batch, _capturing_loss(captured), forward_only=False, step=0)

    model_output = captured["model_output"]
    assert set(model_output) == {"noise_pred", "noise", "latent", "timesteps"}
    assert torch.equal(model_output["noise"], noise)
    assert model_output["noise"].dtype == noise.dtype and model_output["noise"].device == noise.device
    assert torch.equal(model_output["timesteps"], timesteps)
    assert torch.equal(model_output["latent"], batch["latents_clean"])
    assert model_output["latent"].dtype == model_output["noise"].dtype

    expected_noisy = _scale_noise(batch["latents_clean"], timesteps, noise)
    assert len(module.calls) == 1
    grad_enabled, hidden_states, spied_timesteps = module.calls[0]
    assert grad_enabled is True
    torch.testing.assert_close(hidden_states, expected_noisy)
    torch.testing.assert_close(spied_timesteps, timesteps)
    torch.testing.assert_close(model_output["noise_pred"], 2.0 * expected_noisy + 1.0)
    assert module.adapter_events == []

    data = captured["data"]
    assert torch.equal(data["sample_level_rewards"], batch["sample_level_rewards"])
    assert torch.equal(data["ref_noise_pred"], batch["ref_noise_pred"])
    assert tu.get_non_tensor_data(data, "uid").tolist() == ["p", "p", "q", "q"]
    assert tu.get_non_tensor_data(data, "sp_size") == 1
    assert tu.get_non_tensor_data(data, "gradient_accumulation_steps") == 4
    assert loss.item() == pytest.approx(0.5)
    assert output["loss"] == pytest.approx(0.5)


def test_forward_step_samples_pair_shared_noise_when_batch_carries_none():
    module = TinyLoRAPolicy()
    engine = _engine(module)
    batch = _micro_batch(noise=None, timesteps=None)

    captured = {}
    torch.manual_seed(0)
    engine.forward_step(batch, _capturing_loss(captured), forward_only=False, step=0)

    model_output = captured["model_output"]
    assert len(module.calls) == 1
    _, hidden_states, spied_timesteps = module.calls[0]
    torch.testing.assert_close(spied_timesteps, model_output["timesteps"])
    for key in ("noise", "timesteps"):
        torch.testing.assert_close(model_output[key][0::2], model_output[key][1::2])
    noisy_from_output = prepare_noisy_latents(
        batch["latents_clean"], engine.scheduler, noise=model_output["noise"], timesteps=model_output["timesteps"]
    )[0]
    torch.testing.assert_close(hidden_states, noisy_from_output)
    torch.testing.assert_close(model_output["noise_pred"], 2.0 * noisy_from_output + 1.0)


def test_forward_only_returns_model_output_without_a_loss_function():
    module = TinyLoRAPolicy()
    engine = _engine(module)
    noise, timesteps = _batch_noise_and_timesteps()
    batch = _micro_batch(noise=noise, timesteps=timesteps)

    loss, output = engine.forward_step(batch, None, forward_only=True, step=0)

    assert loss.item() == pytest.approx(1.0)
    assert torch.equal(output["model_output"]["noise"], noise)
    assert len(module.calls) == 1


@pytest.mark.parametrize("policy_cls", [TinyLoRAPolicy, TinyPolicy], ids=["lora", "full_weight"])
def test_forward_step_runs_one_policy_forward_and_touches_no_adapter(policy_cls):
    """DPO has no ``old`` adapter and full-weight modules have none at all.

    An adapter switch would silently re-select a LoRA adapter or raise on a module
    without ``set_adapter``; the single policy forward must do neither.
    """
    module = policy_cls()
    engine = _engine(module)
    noise, timesteps = _batch_noise_and_timesteps()
    batch = _micro_batch(noise=noise, timesteps=timesteps)

    engine.forward_step(batch, _capturing_loss({}), forward_only=False, step=0)

    assert len(module.calls) == 1 and module.calls[0][0] is True
    if isinstance(module, TinyLoRAPolicy):
        assert module.adapter_events == []


@pytest.mark.parametrize("adapter_cls", [StableDiffusion3DPO, QwenImageDPO], ids=["sd3", "qwen_image"])
def test_dpo_adapters_declare_a_single_policy_forward(adapter_cls):
    """The engine reads these flags to skip the ``old`` and reference forwards."""
    assert adapter_cls.uses_old_prediction is False
    assert adapter_cls.uses_reference_prediction is False


def test_dpo_hooks_reach_only_the_dpo_adapters():
    """The DPO hooks must not leak into adapters that share SD3 architecture code.

    ``StableDiffusion3DGPO``, ``StableDiffusion3AWM`` and ``StableDiffusion3CRD`` subclass the
    SD3 architecture base. Through it they keep the base NFT hooks: the old and reference
    forwards stay enabled and the base training, output and loss-input hooks stay in effect.
    """
    for (architecture, algorithm), adapter in DiffusionModelBase._registry.items():
        assert issubclass(adapter, DiffusionDPOModelBase) == (algorithm == "dpo"), (
            architecture,
            algorithm,
            adapter.__name__,
        )
    assert StableDiffusion3DGPO.uses_old_prediction is True
    assert StableDiffusion3DGPO.uses_reference_prediction is True
    assert StableDiffusion3AWM.prepare_training_inputs.__func__ is DiffusionModelBase.prepare_training_inputs.__func__
    assert StableDiffusion3AWM.prepare_model_outputs is DiffusionModelBase.prepare_model_outputs
    assert StableDiffusion3AWM.prepare_loss_inputs is DiffusionModelBase.prepare_loss_inputs
