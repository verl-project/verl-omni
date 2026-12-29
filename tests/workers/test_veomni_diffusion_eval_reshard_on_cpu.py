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
"""CPU checks for EngineEvalModeCtx resharding in VeOmniDiffusionEngine."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

pytest.importorskip("veomni")
from veomni.distributed.parallel_state import use_parallel_state  # noqa: E402

import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl  # noqa: E402
from verl_omni.workers.config import VeOmniDiffusionEngineConfig  # noqa: E402


def _make_engine(
    module: torch.nn.Module,
    *,
    fsdp_enabled: bool,
    fsdp_size: int = -1,
    param_offload: bool = False,
) -> veomni_impl.VeOmniDiffusionEngine:
    engine = object.__new__(veomni_impl.VeOmniDiffusionEngine)
    engine.module = module
    engine.mode = None
    engine._is_offload_param = param_offload
    engine._is_offload_optimizer = False
    engine._parallel_state = SimpleNamespace(fsdp_enabled=fsdp_enabled)
    engine.engine_config = VeOmniDiffusionEngineConfig(
        fsdp_size=fsdp_size,
        param_offload=param_offload,
        model_dtype="float32",
    )
    engine.to = MagicMock()
    return engine


class _FakeFSDPModule(torch.nn.Linear):
    def __init__(self) -> None:
        super().__init__(4, 4, bias=False)
        self.reshard = MagicMock()


class _FailOnceBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        self.fail_next = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("mid-forward failure in block 1")
        return self.linear(hidden_states)


class _ToyFSDPModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.root_scale = torch.nn.Parameter(torch.ones(4))
        self.block0 = torch.nn.Linear(4, 4, bias=False)
        self.block1 = _FailOnceBlock()
        self.block2 = torch.nn.Linear(4, 4, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(self.block0(hidden_states))) * self.root_scale


def _assert_all_param_groups_sharded(model: torch.nn.Module) -> None:
    for name, sub in model.named_modules():
        if isinstance(sub, FSDPModule):
            for param_group in sub._get_fsdp_state()._fsdp_param_groups:
                assert param_group.is_sharded, f"{name or '<root>'} remained unsharded after eval_mode"


def _check_child_blocks_reshard(engine: veomni_impl.VeOmniDiffusionEngine, inputs: torch.Tensor) -> None:
    with pytest.raises(RuntimeError, match="before lazy init"):
        with engine.eval_mode():
            raise RuntimeError("before lazy init")
    assert engine.mode is None

    with engine.eval_mode(), torch.no_grad():
        _ = engine.module(inputs)
    _assert_all_param_groups_sharded(engine.module)


def _check_mid_forward_error_surfaces(engine: veomni_impl.VeOmniDiffusionEngine, inputs: torch.Tensor) -> None:
    engine.module.block1.fail_next = True
    with pytest.raises(RuntimeError, match="mid-forward failure in block 1"):
        with engine.eval_mode(), torch.no_grad():
            _ = engine.module(inputs)
    assert engine.mode is None


def _check_hsdp_mixed_precision_reshard(world_size: int, inputs: torch.Tensor) -> None:
    mesh = init_device_mesh("cpu", (world_size, 1), mesh_dim_names=("dp_replicate", "dp_shard"))
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    for block in model:
        fully_shard(block, mesh=mesh, reshard_after_forward=False, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, mp_policy=mp_policy)
    engine = _make_engine(model, fsdp_size=1, fsdp_enabled=True)

    with engine.eval_mode(), torch.no_grad():
        _ = model(inputs)
    _assert_all_param_groups_sharded(model)


def _check_failed_lazy_init_keeps_error(shard_mesh: DeviceMesh, inputs: torch.Tensor) -> None:
    child = torch.nn.Linear(4, 4, bias=False)
    model = torch.nn.Sequential(child, torch.nn.Linear(4, 4, bias=False))
    fully_shard(child, mesh=shard_mesh)
    fully_shard(model, mesh=shard_mesh)
    with torch.no_grad():
        _ = child(inputs)
    engine = _make_engine(model, fsdp_enabled=True)

    with pytest.raises(RuntimeError, match="already been lazily initialized"):
        with engine.eval_mode(), torch.no_grad():
            _ = model(inputs)
    assert engine.mode is None


def _run_two_rank_fsdp2_eval_worker(rank: int, world_size: int, init_method: str) -> None:
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
    try:
        shard_mesh = init_device_mesh("cpu", (world_size,))
        model = _ToyFSDPModel()
        with torch.no_grad():
            model.block0.weight.copy_(torch.eye(4))
            model.block1.linear.weight.copy_(torch.eye(4))
            model.block2.weight.fill_(1.0)
        for block in (model.block0, model.block1, model.block2):
            fully_shard(block, mesh=shard_mesh, reshard_after_forward=False)
        fully_shard(model, mesh=shard_mesh)
        model.block0.set_modules_to_forward_prefetch([model.block1])
        model.block1.set_modules_to_forward_prefetch([model.block2])
        engine = _make_engine(model, fsdp_enabled=True)
        inputs = torch.ones((2, 4), dtype=torch.float32)

        _check_child_blocks_reshard(engine, inputs)
        _check_mid_forward_error_surfaces(engine, inputs)
        _check_hsdp_mixed_precision_reshard(world_size, inputs)
        _check_failed_lazy_init_keeps_error(shard_mesh, inputs)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("fsdp_size", "fsdp_enabled", "expected_reshard_calls"),
    [
        (-1, True, 1),
        (2, True, 1),
        (-1, False, 0),
        (8, False, 0),
    ],
)
def test_eval_mode_reshard_follows_resolved_parallel_state(
    monkeypatch: pytest.MonkeyPatch,
    fsdp_size: int,
    fsdp_enabled: bool,
    expected_reshard_calls: int,
) -> None:
    monkeypatch.setattr(veomni_impl, "FSDPModule", _FakeFSDPModule)
    module = _FakeFSDPModule()
    engine = _make_engine(module, fsdp_size=fsdp_size, fsdp_enabled=fsdp_enabled)

    with engine.eval_mode():
        assert engine.mode == "eval"
        assert not module.training

    assert engine.mode is None
    assert module.reshard.call_count == expected_reshard_calls


def test_eval_mode_reads_engine_parallel_state_not_ambient_global(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(veomni_impl, "FSDPModule", _FakeFSDPModule)
    ref_module = _FakeFSDPModule()
    actor_module = _FakeFSDPModule()
    ref_engine = _make_engine(ref_module, fsdp_enabled=True)
    actor_engine = _make_engine(actor_module, fsdp_size=1, fsdp_enabled=False)

    with use_parallel_state(actor_engine._parallel_state):
        with ref_engine.eval_mode():
            pass

    with use_parallel_state(ref_engine._parallel_state):
        with actor_engine.eval_mode():
            pass

    assert ref_module.reshard.call_count == 1
    assert actor_module.reshard.call_count == 0


def test_eval_mode_reshards_and_offloads_on_body_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(veomni_impl, "FSDPModule", _FakeFSDPModule)
    module = _FakeFSDPModule()
    engine = _make_engine(module, fsdp_enabled=True, param_offload=True)

    with pytest.raises(RuntimeError, match="eval body boom"):
        with engine.eval_mode():
            raise RuntimeError("eval body boom")

    assert module.reshard.call_count == 1
    assert engine.mode is None
    assert engine.to.call_args_list[-1].kwargs == {
        "device": "cpu",
        "model": True,
        "optimizer": False,
        "grad": False,
    }


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_eval_mode_reshards_real_fsdp2_submodules_and_keeps_body_errors(tmp_path) -> None:
    mp.spawn(_run_two_rank_fsdp2_eval_worker, args=(2, (tmp_path / "gloo").as_uri()), nprocs=2)
