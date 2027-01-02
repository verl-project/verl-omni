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

import json
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from transformers import PretrainedConfig
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.non_diffusers_model_base import NonDiffusersModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan, fsdp2_load_step, load_indexed_safetensors
from verl_omni.workers.engine.fsdp.diffusers_impl import NFTDiffusersFSDPEngine


class _Layer(nn.Module):
    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.proj = nn.Linear(3, 5, bias=False, dtype=dtype)
        self.scale = nn.Parameter(torch.empty(1, dtype=torch.float32))
        self.register_buffer("offset", torch.empty((), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.to(self.proj.weight.dtype)).float() * self.scale + self.offset


class _Transformer(NonDiffusersModelBase):
    _no_split_modules = ["_Layer"]

    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.config = PretrainedConfig(tie_word_embeddings=False)
        self.layer = _Layer(dtype)
        self.register_buffer("residual", torch.empty(3), persistent=False)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise AssertionError("legacy model loader called")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x + self.residual)


def _base_state() -> dict[str, torch.Tensor]:
    return {
        "layer.proj.weight": torch.arange(15, dtype=torch.bfloat16).reshape(5, 3),
        "layer.scale": torch.tensor([2.0]),
        "layer.offset": torch.tensor(3.0),
    }


def test_load_plan_rejects_conflicting_param_dtype():
    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine._is_lora = False
    engine.model_config = SimpleNamespace(enable_gradient_checkpointing=False)
    engine.engine_config = FSDPEngineConfig(
        strategy="fsdp2", model_dtype="bf16", mixed_precision={"param_dtype": "float16"}
    )
    plan = FSDP2LoadPlan(_Transformer, lambda module, mesh, seed: None)
    with pytest.raises(ValueError, match=r"mixed_precision.param_dtype.*model_dtype"):
        engine._prepare_sharded_load_module(plan)


def _write_checkpoint(directory: Path) -> Path:
    state = _base_state()
    weights = {}
    for name, keys in (
        ("part-1.safetensors", ["layer.proj.weight"]),
        ("part-2.safetensors", ["layer.scale", "layer.offset"]),
    ):
        save_file({key: state[key] for key in keys}, directory / name)
        weights.update(dict.fromkeys(keys, name))
    path = directory / "model.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": weights}), encoding="utf-8")
    return path


def _run_rank(rank: int, directory: Path, backend: str, device_type: str) -> None:
    if device_type != "cpu":
        torch.get_device_module(device_type).set_device(rank)
    dist.init_process_group(
        backend, init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        _check_sharded_load(rank, directory, device_type)
    finally:
        dist.destroy_process_group()


def _checkpoint_destinations(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key.replace(".base_layer.", "."): tensor for key, tensor in module.state_dict().items() if ".lora_" not in key
    }


def _check_sharded_load(rank: int, directory: Path, device_type: str) -> None:
    mesh = init_device_mesh(device_type, (2,))
    index = directory / "model.safetensors.index.json"
    expected = _base_state()

    def load(module: nn.Module, load_mesh: DeviceMesh, seed: int) -> None:
        assert seed == 36
        state = _checkpoint_destinations(module)
        assert all(
            isinstance(state[k], DTensor) and state[k].placements == (Shard(0),)
            for k in expected
            if k != "layer.offset"
        )
        load_indexed_safetensors(index, state, load_mesh, max_chunk_bytes=6)
        for name, param in module.named_parameters():
            if ".lora_A." in name:
                param.to_local().fill_(0.125)
            elif ".lora_B." in name:
                param.to_local().zero_()
        module.residual.fill_(1.0)

    class _Adapter(DiffusionModelBase):
        @classmethod
        def fsdp2_load_plan(cls, model_config) -> FSDP2LoadPlan:
            return FSDP2LoadPlan(_Transformer, load)

    engine = object.__new__(NFTDiffusersFSDPEngine)
    engine.rank = rank
    engine.device_mesh = mesh
    engine._is_lora = True
    engine.use_ulysses_sp = False
    engine.engine_config = FSDPEngineConfig(
        strategy="fsdp2", model_dtype="bf16", mixed_precision={"param_dtype": "bfloat16"}, seed=36
    )
    engine.optimizer_config = FSDPOptimizerConfig(lr=0.01)
    engine.model_config = SimpleNamespace(
        enable_gradient_checkpointing=False,
        use_regional_compile=False,
        lora_rank=2,
        lora_alpha=4,
        lora_init_weights=False,
        lora_dtype="fp32",
        target_modules=["proj"],
        target_parameters=None,
        exclude_modules=None,
        policy_state_adapters=("default", "old"),
    )
    with (
        patch.object(DiffusionModelBase, "get_class", return_value=_Adapter),
        patch.object(engine, "_build_scheduler", return_value=None),
        patch("verl_omni.workers.engine.fsdp.diffusers_impl.log_gpu_memory_usage")
        if device_type == "cpu"
        else nullcontext(),
        patch.object(engine, "_build_module", side_effect=AssertionError("legacy model loader called")),
        patch(
            "verl_omni.workers.engine.fsdp.diffusers_impl.fsdp2_load_full_state_dict",
            side_effect=AssertionError("full state loader called"),
        ),
    ):
        engine._build_model_optimizer()

    model = engine.module
    state = _checkpoint_destinations(model)
    assert tuple(state["layer.proj.weight"].to_local().shape) == ((3, 3) if rank == 0 else (2, 3))
    assert state["layer.scale"].to_local().numel() == (1 if rank == 0 else 0)
    for key, tensor in state.items():
        full = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        torch.testing.assert_close(full.cpu(), expected[key], rtol=0, atol=0)
    torch.testing.assert_close(model.residual.cpu(), torch.ones(3))

    adapter_b = model.layer.proj.lora_B
    assert adapter_b["default"].weight.dtype == torch.float32
    assert not adapter_b["old"].weight.requires_grad

    x = torch.ones(1, 3, device=device_type)
    y = model(x)
    torch.testing.assert_close(y.detach().cpu(), torch.tensor([[15.0, 51.0, 87.0, 123.0, 159.0]]))
    y.mean().backward()
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad.to_local().isfinite().all()
        else:
            assert param.grad is None
    engine.optimizer.step()
    assert adapter_b["default"].weight.to_local().count_nonzero().item() > 0
    assert adapter_b["old"].weight.to_local().count_nonzero().item() == 0

    # Check that a local failure reaches every rank before any can start training.
    if rank == 1:
        state["layer.offset"] = torch.empty((), device=device_type, dtype=torch.int64)
    message = "checkpoint dtype" if rank == 1 else "failed on a peer rank"
    with pytest.raises((ValueError, RuntimeError), match=message), fsdp2_load_step(mesh):
        load_indexed_safetensors(index, state, mesh)

    state = _checkpoint_destinations(model)
    scale = state.pop("layer.scale")
    with pytest.raises(ValueError, match="unexpected keys.*layer.scale"):
        load_indexed_safetensors(index, state, mesh)
    state.update({"layer.scale": scale, "layer.proj.weight": torch.empty(6, 3)})
    with pytest.raises(ValueError, match="checkpoint shape"):
        load_indexed_safetensors(index, state, mesh)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_load_checkpoint_directly_into_fsdp2_shards(tmp_path: Path) -> None:
    _write_checkpoint(tmp_path)
    torch.multiprocessing.spawn(_run_rank, args=(tmp_path, "gloo", "cpu"), nprocs=2)
