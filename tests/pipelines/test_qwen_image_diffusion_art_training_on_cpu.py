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
"""DiffusionART trains on the NFT engine through the Qwen-Image adapter hooks.

The engine must hand the model the state the ODE rollout visited (not a re-noised endpoint), recompute
``v_old`` there with the ``old`` adapter, skip the reference forward, and give the loss ``sigma_next`` on the
scheduler's scale. A wrong gather here trains without any error, so the hooks and the engine path are pinned
with a toy module.
"""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.qwen_image_diffusion_art.diffusers_training_adapter import QwenImageDiffusionART
from verl_omni.pipelines.qwen_image_diffusion_nft.diffusers_training_adapter import QwenImageDiffusionNFT
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.utils.losses import diffusion_loss

B, T, TOKENS, C = 4, 2, 6, 4
SCHEDULER = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))


def make_micro_batch(with_anchor: bool = False) -> TensorDict:
    generator = torch.Generator().manual_seed(0)
    data = {
        "train_latents": torch.randn(B, T, TOKENS, C, generator=generator),
        "train_timesteps": torch.tensor([[900.0, 500.0]] * B),
        "train_timesteps_next": torch.tensor([[500.0, 0.0]] * B),
        "art_guidance": torch.randn(B, TOKENS, C, generator=generator),
        "latents_clean": torch.randn(B, TOKENS, C, generator=generator),
        "prompt_embeds": torch.zeros(B, 3, C),
        "prompt_embeds_mask": torch.ones(B, 3, dtype=torch.bool),
    }
    if with_anchor:
        data["art_anchor"] = torch.tensor([False, True, False, False])
        data["art_guidance"][1] = 0.0
    return TensorDict(data, batch_size=[B])


def test_adapter_is_registered_and_reuses_the_nft_forward():
    assert DiffusionModelBase.get_class_by_name("QwenImagePipeline", "diffusion_art") is QwenImageDiffusionART
    assert issubclass(QwenImageDiffusionART, QwenImageDiffusionNFT)
    for name in ("prepare_model_inputs", "forward", "prepare_model_outputs"):
        assert name not in QwenImageDiffusionART.__dict__, name
    assert DiffusionModelBase.uses_reference_prediction and not QwenImageDiffusionART.uses_reference_prediction


@pytest.mark.parametrize("step", [0, 1])
def test_training_inputs_are_the_cached_rollout_state(step):
    micro_batch = make_micro_batch()
    latents, timesteps, context = QwenImageDiffusionART.prepare_training_inputs(micro_batch, step, SCHEDULER)
    torch.testing.assert_close(latents, micro_batch["train_latents"][:, step])
    torch.testing.assert_close(timesteps, micro_batch["train_timesteps"][:, step])
    assert set(context) == {"xt", "t_expanded"}
    assert context["xt"] is latents
    assert context["t_expanded"].shape == (B, 1, 1)
    torch.testing.assert_close(context["t_expanded"].flatten(), micro_batch["train_timesteps"][:, step] / 1000)


def test_loss_inputs_take_sigma_next_from_the_scheduler_scale():
    micro_batch = make_micro_batch(with_anchor=True)
    QwenImageDiffusionART.prepare_training_inputs(micro_batch, 0, SCHEDULER)
    inputs = QwenImageDiffusionART.prepare_loss_inputs(micro_batch, 0)
    assert set(inputs) == {"art_guidance", "sigma_next", "art_anchor"}
    torch.testing.assert_close(inputs["sigma_next"], torch.full((B,), 0.5))
    assert inputs["art_guidance"] is micro_batch["art_guidance"]
    torch.testing.assert_close(QwenImageDiffusionART.prepare_loss_inputs(micro_batch, 1)["sigma_next"], torch.zeros(B))
    plain = make_micro_batch()
    QwenImageDiffusionART.prepare_training_inputs(plain, 0, SCHEDULER)
    assert set(QwenImageDiffusionART.prepare_loss_inputs(plain, 0)) == {"art_guidance", "sigma_next"}


class _Policies(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.tensor(value)) for name, value in (("old", 1.0), ("current", 1.5))}
        )
        self.active = "current"

    @contextmanager
    def select(self, name):
        previous = self.active
        self.active = name
        try:
            yield
        finally:
            self.active = previous

    def forward(self, latents):
        return latents * self.weights[self.active]


@pytest.mark.parametrize("backend", ["fsdp", "fsdp2"])
def test_nft_engine_runs_art_at_cached_states_without_a_reference_forward(monkeypatch, backend):
    class Adapter(QwenImageDiffusionART):
        @classmethod
        def prepare_model_inputs(cls, module, model_config, latents, *args, **kwargs):
            return {"latents": latents}, None

        @classmethod
        def forward(cls, module, model_config, model_inputs, negative_model_inputs=None):
            return module(**model_inputs)

    engine_cls = EngineRegistry.get_engine_cls(model_type="diffusion_nft_model", backend=backend)
    assert engine_cls is diffusers_impl.NFTDiffusersFSDPEngine
    monkeypatch.setitem(DiffusionModelBase._registry, ("_ARTTest", "diffusion_art"), Adapter)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "_init_device_mesh", lambda self: None)
    model_config = SimpleNamespace(
        architecture="_ARTTest", algorithm="diffusion_art", external_lib=None, lora_rank=0, condition_row_fields=[]
    )
    engine_config = SimpleNamespace(
        strategy=backend, full_determinism=False, param_offload=False, optimizer_offload=False, forward_only=False
    )
    engine = engine_cls(model_config, engine_config, None, None)
    engine.scheduler = SCHEDULER
    engine.use_ulysses_sp = False
    engine.module = _Policies()
    engine.use_adapter = lambda name: engine.module.select("old" if name == "old" else "current")
    engine.disable_adapter = Mock(side_effect=AssertionError("DiffusionART must not run the reference forward"))
    engine._set_adapter = Mock()
    engine.get_data_parallel_group = lambda: None
    batch = make_micro_batch(with_anchor=True)
    tu.assign_non_tensor(batch, gradient_accumulation_steps=1, sp_size=1)
    actor = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="diffusion_art")
    )

    loss, output = engine.forward_step(batch, partial(diffusion_loss, config=actor), False, step=1)

    model_output = output["model_output"]
    assert set(model_output) == {"xt", "t_expanded", "old_prediction", "forward_prediction"}
    torch.testing.assert_close(model_output["xt"], batch["train_latents"][:, 1])
    torch.testing.assert_close(model_output["old_prediction"], batch["train_latents"][:, 1])
    assert not model_output["old_prediction"].requires_grad
    torch.testing.assert_close(model_output["t_expanded"].flatten(), torch.full((B,), 0.5))
    assert output["metrics"]["actor/anchor_frac"].values == [pytest.approx(0.25)]
    loss.backward()
    assert engine.module.weights["current"].grad.abs().item() > 0
    assert engine.module.weights["old"].grad is None
    engine.disable_adapter.assert_not_called()
    engine._set_adapter.assert_not_called()
    assert engine.module.active == "current"
