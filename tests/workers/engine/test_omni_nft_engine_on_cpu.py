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
"""CPU regression coverage for the default NFT model-adapter contract."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan
from verl_omni.workers.engine.fsdp import diffusers_impl


class _Policies(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = torch.nn.ParameterDict(
            {
                name: torch.nn.Parameter(torch.tensor(value))
                for name, value in (("old", 1.0), ("current", 2.0), ("reference", 3.0))
            }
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


def _make_engine(monkeypatch, algorithm, lora_rank):
    class Adapter(DiffusionModelBase):
        @classmethod
        def prepare_model_inputs(cls, module, model_config, latents, *args, **kwargs):
            return {"latents": latents}, None

        @classmethod
        def forward(cls, module, model_config, model_inputs, negative_model_inputs=None):
            return module(**model_inputs)

    monkeypatch.setitem(DiffusionModelBase._registry, ("_NFTTest", algorithm), Adapter)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "_init_device_mesh", lambda self: None)
    model_config = SimpleNamespace(
        architecture="_NFTTest",
        algorithm=algorithm,
        external_lib=None,
        lora_rank=lora_rank,
        policy_state_adapters=("default", "old"),
        condition_row_fields=[],
    )
    engine_config = SimpleNamespace(
        strategy="fsdp2", full_determinism=False, param_offload=False, optimizer_offload=False, forward_only=False
    )
    engine = diffusers_impl.NFTDiffusersFSDPEngine(model_config, engine_config, None, None)
    engine.scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    engine.use_ulysses_sp = False
    engine.get_data_parallel_group = lambda: None
    return engine


@pytest.fixture
def batch():
    batch = TensorDict(
        {
            "latents_clean": torch.full((2, 3, 4), 2.0),
            "forward_noise": torch.full((2, 3, 4), -1.0),
            "train_timesteps": torch.tensor([[500.0, 250.0], [500.0, 750.0]]),
            "prompt_embeds": torch.zeros(2, 3, 4),
            "prompt_embeds_mask": torch.ones(2, 3, dtype=torch.bool),
            "reward_prob": torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
            "advantages": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "group_index": torch.zeros(2, dtype=torch.long),
            "group_size": torch.full((2,), 2, dtype=torch.long),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(batch, gradient_accumulation_steps=3, sp_size=1)
    return batch


@pytest.mark.parametrize("algorithm", ["diffusion_nft", "dgpo"])
@pytest.mark.parametrize("forward_only", [False, True])
def test_default_adapter_keeps_nft_forward_and_loss_inputs(monkeypatch, batch, algorithm, forward_only):
    engine = _make_engine(monkeypatch, algorithm, lora_rank=2)
    engine.module = _Policies()
    engine.use_adapter = lambda name: engine.module.select("old" if name == "old" else "current")
    engine.disable_adapter = lambda: engine.module.select("reference")
    engine._set_adapter = Mock()

    def loss_function(*, model_output, data, dp_group):
        for key in ("reward_prob", "advantages"):
            torch.testing.assert_close(data[key], batch[key][:, 1])
        for key in ("group_index", "group_size"):
            torch.testing.assert_close(data[key], batch[key])
        assert tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=None) == 3
        assert not model_output["old_prediction"].requires_grad
        assert not model_output["ref_forward_prediction"].requires_grad
        torch.testing.assert_close(model_output["old_prediction"], model_output["xt"])
        torch.testing.assert_close(model_output["ref_forward_prediction"], model_output["xt"] * 3)
        return model_output["forward_prediction"].square().mean(), {}

    loss, output = engine.forward_step(batch, None if forward_only else loss_function, forward_only, step=1)
    if forward_only:
        assert loss.item() == 1.0
        assert loss.device == batch["latents_clean"].device
    else:
        loss.backward()
        assert engine.module.weights["current"].grad.item() > 0
    assert engine.module.weights["old"].grad is None
    assert engine.module.weights["reference"].grad is None
    assert output["loss"] == pytest.approx(loss.item())
    engine._set_adapter.assert_not_called()
    assert engine.module.active == "current"


@pytest.fixture
def full_engine(monkeypatch):
    class TinyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(2.0))
            self.register_buffer("scale", torch.tensor(1))
            self.set_reshard_after_forward = Mock()

        def forward(self, latents):
            return latents * self.weight * self.scale

    engine = _make_engine(monkeypatch, "diffusion_nft", lora_rank=0)
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "initialize", lambda self: None)
    monkeypatch.setattr(engine, "_build_module", TinyDiT)
    monkeypatch.setattr(engine, "_build_fsdp_module", lambda module: module)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    engine.module = TinyDiT()
    engine.module.weight.detach().fill_(3.0)
    return engine


@pytest.mark.parametrize("lora_rank", [0, 2])
def test_single_policy_skips_snapshots_and_adapter_switches(monkeypatch, batch, lora_rank):
    engine = _make_engine(monkeypatch, "single_policy", lora_rank)
    engine.model_config.policy_state_adapters = ("default",)
    adapter = DiffusionModelBase.get_class(engine.model_config)
    monkeypatch.setattr(adapter, "uses_old_prediction", False, raising=False)
    monkeypatch.setattr(adapter, "uses_reference_prediction", False)
    initialize = Mock()
    monkeypatch.setattr(diffusers_impl.DiffusersFSDPEngine, "initialize", initialize)
    engine.initialize()
    initialize.assert_called_once()
    assert engine._old_module is None and engine._reference_module is None

    engine.module = Mock(spec=torch.nn.Module, side_effect=lambda latents: latents * 2)
    _, output = engine.forward_step(batch, None, forward_only=True, step=1)
    engine.module.assert_called_once()
    predictions = output["model_output"]
    torch.testing.assert_close(predictions["forward_prediction"], predictions["xt"] * 2)
    assert "old_prediction" not in predictions and "ref_forward_prediction" not in predictions


def test_full_weight_snapshots_reject_load_plan_before_loading(monkeypatch):
    engine = _make_engine(monkeypatch, "diffusion_nft", lora_rank=0)
    adapter = DiffusionModelBase.get_class(engine.model_config)
    plan = FSDP2LoadPlan(build_module=Mock(), load_local_state=Mock())
    monkeypatch.setattr(adapter, "fsdp2_load_plan", lambda config: plan)
    monkeypatch.setattr(engine, "_build_model_optimizer", lambda: pytest.fail("started loading the current policy"))

    with pytest.raises(ValueError, match="Full-weight policy snapshots.*FSDP2 load plan"):
        engine.initialize()


def test_full_weight_without_reference(full_engine, batch, monkeypatch):
    adapter = DiffusionModelBase.get_class(full_engine.model_config)
    monkeypatch.setattr(adapter, "uses_reference_prediction", False)
    full_engine.initialize()
    full_engine.copy_adapter()
    assert full_engine._reference_module is None
    _, output = full_engine.forward_step(batch, None, forward_only=True, step=1)
    assert "ref_forward_prediction" not in output["model_output"]


def test_full_weight_policy_update_and_export(full_engine, batch):
    engine = full_engine
    optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.1)
    engine.initialize()
    engine.copy_adapter()
    old, reference = engine._old_module, engine._reference_module
    for policy in (old, reference):
        policy.set_reshard_after_forward.assert_called_once_with(True)
        assert not policy.training and not policy.weight.requires_grad
        torch.testing.assert_close(policy.weight, engine.module.weight)

    engine.module.weight.detach().fill_(1.0)
    engine.copy_adapter()
    engine.module.weight.detach().fill_(2.0)

    def loss_function(*, model_output, data, dp_group):
        xt = model_output["xt"]
        torch.testing.assert_close(model_output["forward_prediction"], xt * 2)
        torch.testing.assert_close(model_output["old_prediction"], xt)
        torch.testing.assert_close(model_output["ref_forward_prediction"], xt * 3)
        return model_output["forward_prediction"].square().mean(), {}

    loss, _ = engine.forward_step(batch, loss_function, forward_only=False, step=1)
    loss.backward()
    assert engine.module.weight.grad.item() > 0
    assert old.weight.grad is None and reference.weight.grad is None
    optimizer.step()
    assert engine.module.weight.item() < 2.0
    assert old.weight.item() == 1.0
    engine.ema_update_adapter(decay=0.75)
    expected = 0.75 + 0.25 * engine.module.weight.detach()
    torch.testing.assert_close(old.weight, expected)
    assert reference.weight.item() == 3.0

    weights, peft_config = engine.get_per_tensor_param(base_sync_done=True, adapter_name="old")
    assert peft_config is None
    torch.testing.assert_close(dict(weights), {"transformer.weight": expected, "transformer.scale": old.scale})
    with pytest.raises(ValueError, match="default -> old"):
        engine.copy_adapter(target="reference")
    with pytest.raises(ValueError, match="decay"):
        engine.ema_update_adapter(decay=1.1)


@pytest.mark.parametrize("rank, fail_next_save", [(1, False), (0, True)], ids=["restore", "failed-save"])
def test_full_weight_checkpoint_roundtrip(full_engine, monkeypatch, tmp_path, rank, fail_next_save):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "barrier", Mock())
    engine = full_engine
    engine.initialize()
    engine._uses_fsdp2_cpu_offload_policy = True
    for model in (engine.module, engine._old_module):
        model.config = SimpleNamespace(save_pretrained=Mock())
        model.can_generate = Mock(return_value=False)
    engine.checkpoint_manager = diffusers_impl.FSDPCheckpointManager(
        model=engine.module,
        checkpoint_config=diffusers_impl.CheckpointConfig(save_contents=["model"], load_contents=["model"]),
    )
    manager = engine._old_checkpoint_manager
    assert manager.model is engine._old_module and manager.optimizer is None
    assert manager.checkpoint_save_contents == manager.checkpoint_load_contents == ["model"]

    engine.copy_adapter()
    engine.module.weight.detach().fill_(5.0)
    engine.ema_update_adapter(decay=0.0075)
    expected_old = engine._old_module.weight.detach().clone()
    torch.testing.assert_close(expected_old, torch.tensor(0.0075 * 3 + 0.9925 * 5))
    previous = tmp_path / "step_20"
    engine.save_checkpoint(str(previous), global_step=20, max_ckpt_to_keep=1)
    assert list((previous / "old_policy").glob("model_*.pt"))

    engine.copy_adapter()
    torch.testing.assert_close(engine._old_module.weight, engine.module.weight)
    engine.module.weight.detach().fill_(7.0)
    if fail_next_save:
        monkeypatch.setattr(manager, "save_checkpoint", Mock(side_effect=OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            engine.save_checkpoint(str(tmp_path / "step_40"), global_step=40, max_ckpt_to_keep=1)

    engine.load_checkpoint(str(previous), del_local_after_load=False)
    torch.testing.assert_close(engine.module.weight, torch.tensor(5.0))
    torch.testing.assert_close(engine._old_module.weight, expected_old, rtol=0, atol=0)
    torch.testing.assert_close(engine._reference_module.weight, torch.tensor(3.0))
