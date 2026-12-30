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
"""CPU transition tests; distributed shard semantics are exercised separately on GPUs."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from verl.workers.config import FSDPEngineConfig

from verl_omni.workers import detach_actor_worker as snapshots


class _ShardParameter(torch.nn.Parameter):
    device_mesh = SimpleNamespace(device_type="cpu", mesh=torch.tensor([0, 1]), mesh_dim_names=("fsdp",))
    placements = ("shard-0",)

    def to_local(self):
        return self.detach()


@pytest.fixture(
    params=("QwenImagePipeline", "StableDiffusion3Pipeline", "OtherPipeline", None),
    ids=("qwen-image", "stable-diffusion-3", "other", "architecture-absent"),
)
def worker(monkeypatch, request):
    monkeypatch.setattr(snapshots, "DTensor", _ShardParameter)
    monkeypatch.setattr(snapshots, "get_device_name", lambda: "cpu")
    model = torch.nn.Module()
    model.base = torch.nn.Parameter(torch.arange(32.0), requires_grad=False)
    model.adapter = _ShardParameter(torch.tensor([1.0, 2.0]))
    model.extra = torch.nn.Parameter(torch.tensor([3.0]))
    model.tied = model.adapter
    model.peft_config = {"default": object()}
    transitions = []
    calls = []

    def move(device, *, model, optimizer, grad):
        transitions.append((device, model, optimizer, grad))

    def save(view):
        calls.append(tuple(id(param) for param in view.parameters()))
        return {name: param.detach() for name, param in view.named_parameters()}, "spec"

    def restore(view, state, _spec=None):
        if _spec is None:
            state, _spec = state
        with torch.no_grad():
            for name, param in view.named_parameters():
                param.copy_(state[name])

    instance = object.__new__(snapshots.DiffusionDetachActorWorker)
    instance.config = OmegaConf.create({"actor": {"strategy": "fsdp2"}})
    model_config = {
        "lora_rank": 2,
        "policy_state_adapters": ("default",),
    }
    if request.param is not None:
        model_config["architecture"] = request.param
    instance.actor = SimpleNamespace(
        engine=SimpleNamespace(
            module=model,
            model_config=SimpleNamespace(**model_config),
            engine_config=FSDPEngineConfig(strategy="fsdp2", ulysses_sequence_parallel_size=1),
            is_param_offload_enabled=False,
            _uses_fsdp2_cpu_offload_policy=False,
            to=move,
        )
    )
    instance._strategy_handlers = (save, restore)
    instance.cpu_saved_models = {}
    instance.test_calls = calls
    instance.test_transitions = transitions
    return instance


def _use_veomni(worker):
    worker.config.actor.strategy = "veomni"
    engine = worker.actor.engine
    engine.engine_config = SimpleNamespace(ulysses_parallel_size=1)
    del engine.module.peft_config
    engine.module.veomni_lora_config = {"default": object()}


@pytest.mark.parametrize("strategy, path_only", [("fsdp2", False), ("veomni", False), ("veomni", True)])
@pytest.mark.parametrize("offload", [False, True])
def test_snapshot_is_trainable_only_independent_and_preserves_parameter_identity(worker, offload, path_only, strategy):
    engine = worker.actor.engine
    if strategy == "veomni":
        _use_veomni(worker)
    if path_only:
        engine.model_config.lora_rank = 0
        engine.model_config.lora_adapter_path = "adapter"
    engine.is_param_offload_enabled = offload
    model = engine.module
    parameters = tuple(model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    rng = torch.get_rng_state().clone()
    worker.save_model_to_cpu(0)
    snapshot = worker.cpu_saved_models[0]
    assert isinstance(snapshot, snapshots._TrainableSnapshot)
    assert snapshot.names == ("adapter", "extra")
    assert worker.test_calls == [(id(model.adapter), id(model.extra))]
    assert sum(t.numel() for t in snapshot.state[0].values()) == 3
    with torch.no_grad():
        model.adapter.add_(10)
        model.extra.add_(20)
        model.base.add_(30)
    model.adapter.grad = torch.ones_like(model.adapter)
    worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.adapter, torch.tensor([1.0, 2.0]), rtol=0, atol=0)
    torch.testing.assert_close(model.extra, torch.tensor([3.0]), rtol=0, atol=0)
    torch.testing.assert_close(model.base, torch.arange(32.0) + 30, rtol=0, atol=0)
    torch.testing.assert_close(model.adapter.grad, torch.ones(2), rtol=0, atol=0)
    assert all(a is b for a, b in zip(parameters, model.parameters(), strict=True))
    assert all(a is b for a, b in zip(parameters, optimizer.param_groups[0]["params"], strict=True))
    assert model.tied is model.adapter
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert worker.test_transitions == [("cpu", True, False, False)] * (4 if offload else 0)
    worker.clear_cpu_model(0)
    worker.clear_cpu_model(0)
    assert worker.cpu_saved_models == {}


@pytest.mark.parametrize(
    "unsupported", ["peft_only", "extra_adapter", "invalid_adapter", "sp", "missing_sp", "offload_policy"]
)
def test_veomni_requires_a_single_native_adapter_and_unsharded_sequence(worker, unsupported):
    _use_veomni(worker)
    engine = worker.actor.engine
    model = engine.module
    if unsupported == "peft_only":
        del model.veomni_lora_config
        model.peft_config = {"default": object()}
    elif unsupported == "extra_adapter":
        model.veomni_lora_config["old"] = object()
    elif unsupported == "invalid_adapter":
        model.veomni_lora_config = ["default"]
    elif unsupported == "sp":
        engine.engine_config.ulysses_parallel_size = 2
        engine.engine_config.ulysses_sequence_parallel_size = 1
    elif unsupported == "missing_sp":
        del engine.engine_config.ulysses_parallel_size
    else:
        engine._uses_fsdp2_cpu_offload_policy = True

    worker.save_model_to_cpu(0)
    assert worker.test_calls == [tuple(id(param) for param in model.parameters())]
    with torch.no_grad():
        model.base.add_(1)
    worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.base, torch.arange(32.0), rtol=0, atol=0)


def test_veomni_rechecks_native_adapter_before_restore(worker):
    _use_veomni(worker)
    model = worker.actor.engine.module
    worker.save_model_to_cpu(0)
    model.veomni_lora_config["old"] = object()
    with torch.no_grad():
        model.adapter.add_(1)
    with pytest.raises(RuntimeError, match="parameter mapping changed"):
        worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.adapter, torch.tensor([2.0, 3.0]), rtol=0, atol=0)


@pytest.mark.parametrize(
    "unsupported",
    [
        "fsdp",
        "veomni",
        "no_lora",
        "fsdp2_path_only",
        "multi_adapter",
        "module_adapter",
        "sp",
        "native_offload",
        "full",
        "empty",
        "unsharded",
    ],
)
def test_unsupported_combinations_keep_full_snapshot(worker, unsupported):
    engine = worker.actor.engine
    model = engine.module
    if unsupported in ("fsdp", "veomni"):
        worker.config.actor.strategy = unsupported
    elif unsupported == "no_lora":
        engine.model_config.lora_rank = 0
    elif unsupported == "fsdp2_path_only":
        engine.model_config.lora_rank = 0
        engine.model_config.lora_adapter_path = "adapter"
    elif unsupported == "multi_adapter":
        engine.model_config.policy_state_adapters = ("default", "old")
    elif unsupported == "module_adapter":
        model.peft_config["old"] = object()
    elif unsupported == "sp":
        engine.engine_config.ulysses_sequence_parallel_size = 2
    elif unsupported == "native_offload":
        engine._uses_fsdp2_cpu_offload_policy = True
    elif unsupported == "full":
        model.requires_grad_(True)
    elif unsupported == "empty":
        model.requires_grad_(False)
    else:
        model.adapter = torch.nn.Parameter(model.adapter.detach().clone())
        model.tied = model.adapter

    worker.save_model_to_cpu(0)
    assert not isinstance(worker.cpu_saved_models[0], snapshots._TrainableSnapshot)
    assert worker.test_calls == [tuple(id(param) for param in model.parameters())]
    original = model.base.detach().clone()
    with torch.no_grad():
        model.base.add_(1)
    worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.base, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    "drift", ["new", "freeze", "dtype", "shape", "placement", "module", "config", "replace", "alias"]
)
def test_mapping_drift_rejected_before_any_restore(worker, drift):
    model = worker.actor.engine.module
    worker.save_model_to_cpu(0)
    with torch.no_grad():
        model.extra.add_(10)
    if drift == "new":
        model.new = torch.nn.Parameter(torch.ones(1))
    elif drift == "freeze":
        model.adapter.requires_grad_(False)
    elif drift == "dtype":
        model.adapter.data = model.adapter.data.double()
    elif drift == "shape":
        model.adapter.data = torch.ones(3)
    elif drift == "placement":
        model.adapter.placements = ("replicate",)
    elif drift == "replace":
        model.adapter = _ShardParameter(model.adapter.detach().clone())
        model.tied = model.adapter
    elif drift == "alias":
        model.tied = model.base
    elif drift == "module":
        replacement = torch.nn.Module()
        replacement.base = model.base
        replacement.adapter = model.adapter
        replacement.extra = model.extra
        replacement.peft_config = model.peft_config
        worker.actor.engine.module = replacement
    else:
        worker.actor.engine.model_config.lora_rank = 0
    with pytest.raises(RuntimeError, match="parameter mapping changed"):
        worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.extra, torch.tensor([13.0]), rtol=0, atol=0)


def test_remote_rank_ineligibility_uses_full_snapshot_on_every_rank(worker, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def remote_ineligible(flag, op):
        assert op == torch.distributed.ReduceOp.MIN
        if flag.numel() == 2:
            assert flag.tolist() == [1, 1]
            flag[1] = 0

    monkeypatch.setattr(torch.distributed, "all_reduce", remote_ineligible)
    worker.save_model_to_cpu(0)
    assert not isinstance(worker.cpu_saved_models[0], snapshots._TrainableSnapshot)
    assert worker.test_calls == [tuple(id(param) for param in worker.actor.engine.module.parameters())]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    worker.restore_model_from_cpu(0)


def test_remote_rank_mapping_failure_is_collective(worker, monkeypatch):
    worker.save_model_to_cpu(0)
    model = worker.actor.engine.module
    with torch.no_grad():
        model.extra.add_(10)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    calls = []

    def remote_failure(flag, op):
        assert op == torch.distributed.ReduceOp.MIN
        calls.append(flag.tolist())
        if len(calls) == 3:
            flag.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", remote_failure)
    with pytest.raises(RuntimeError, match="at least one actor rank"):
        worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.extra, torch.tensor([13.0]), rtol=0, atol=0)
    assert len(calls) == 3


def test_equivalent_mesh_recreation_is_accepted_and_signature_is_not_live(worker):
    model = worker.actor.engine.module
    model.adapter.device_mesh = SimpleNamespace(device_type="cpu", mesh=torch.tensor([0, 1]), mesh_dim_names=("fsdp",))
    worker.save_model_to_cpu(0)
    original = worker.cpu_saved_models[0].layouts
    model.adapter.device_mesh.mesh[0] = 9
    assert worker.cpu_saved_models[0].layouts == original
    model.adapter.device_mesh = SimpleNamespace(device_type="cpu", mesh=torch.tensor([0, 1]), mesh_dim_names=("fsdp",))
    worker.restore_model_from_cpu(0)
    model.adapter.device_mesh.mesh = torch.tensor([1, 0])
    with pytest.raises(RuntimeError, match="parameter mapping changed"):
        worker.restore_model_from_cpu(0)


@pytest.mark.parametrize("stage", ["eligibility", "enumeration", "layout", "aliases"])
@pytest.mark.parametrize("operation", ["save", "restore"])
def test_local_preparation_exception_still_participates(worker, monkeypatch, stage, operation):
    worker.save_model_to_cpu(0)
    model = worker.actor.engine.module
    before = model.extra.detach().clone()
    collectives = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda flag, op: collectives.append(flag.tolist()))

    def fail(*args, **kwargs):
        raise ValueError("injected preparation failure")

    if stage == "eligibility":
        monkeypatch.setattr(worker, "_supports_trainable_snapshot", fail)
    elif stage == "enumeration":
        monkeypatch.setattr(model, "named_parameters", fail)
    elif stage == "layout":
        monkeypatch.setattr(snapshots, "_parameter_layout", fail)
    else:
        monkeypatch.setattr(snapshots, "_trainable_aliases", fail)
    old = worker.cpu_saved_models[0]
    with pytest.raises(RuntimeError, match="at least one actor rank") as caught:
        if operation == "save":
            worker.save_model_to_cpu(0)
        else:
            worker.restore_model_from_cpu(0)
    assert isinstance(caught.value.__cause__, ValueError)
    assert collectives[-1][0] == 0
    assert worker.cpu_saved_models[0] is old
    torch.testing.assert_close(model.extra, before, rtol=0, atol=0)


@pytest.mark.parametrize("remote_flags, message", [([0, 0, 0], "Unknown"), ([1, 0, 0], "representation differs")])
@pytest.mark.parametrize("strategy", ["fsdp2", "veomni", "fsdp"])
def test_missing_or_mixed_remote_snapshot_rejected_before_materialization(
    worker, monkeypatch, remote_flags, message, strategy
):
    worker.config.actor.strategy = strategy
    worker.save_model_to_cpu(0)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def disagree(flag, op):
        assert flag.numel() == 3
        flag.copy_(torch.tensor(remote_flags))

    monkeypatch.setattr(torch.distributed, "all_reduce", disagree)
    with pytest.raises((KeyError, RuntimeError), match=message):
        worker.restore_model_from_cpu(0)
    assert worker.test_transitions == []


@pytest.mark.parametrize("local_failure", [False, True])
def test_clone_failure_preserves_previous_snapshot_on_every_rank(worker, monkeypatch, local_failure):
    worker.save_model_to_cpu(0)
    old = worker.cpu_saved_models[0]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    calls = []

    def capture(flag, op):
        calls.append(flag.tolist())
        if len(calls) == 3:
            assert flag.tolist() == [int(not local_failure)]
            flag.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", capture)
    if local_failure:

        def fail(_state):
            raise MemoryError("injected CPU clone failure")

        monkeypatch.setattr(snapshots, "_clone_cpu_tensors", fail)
    with pytest.raises(RuntimeError, match="CPU capture failed"):
        worker.save_model_to_cpu(0)
    assert worker.cpu_saved_models[0] is old
    assert len(calls) == 3


@pytest.mark.parametrize(
    ("strategy", "copy_name"),
    [
        ("fsdp", "fsdp1_sharded_save_to_cpu"),
        ("fsdp2", "fsdp2_sharded_save_to_cpu"),
        ("veomni", "fsdp2_sharded_save_to_cpu"),
    ],
)
def test_strategy_selects_upstream_copy_and_noncollective_restore(strategy, copy_name):
    worker = object.__new__(snapshots.DiffusionDetachActorWorker)
    worker.config = OmegaConf.create({"actor": {"strategy": strategy}})
    worker._strategy_handlers = None

    copy_handler, restore_handler = worker._get_strategy_handlers()

    assert copy_handler.__name__ == copy_name
    assert restore_handler is snapshots._restore_local_shards
    assert worker._get_strategy_handlers() == (copy_handler, restore_handler)


def test_injected_strategy_handlers_bypass_default_selection(worker):
    assert worker._get_strategy_handlers() is worker._strategy_handlers


def test_restore_local_shards_copies_plain_fsdp1_tensors_and_checks_shape():
    module = torch.nn.Linear(2, 1)
    state = {
        "weight": torch.tensor([[3.0, 4.0]]),
        "bias": torch.tensor([5.0]),
    }

    snapshots._restore_local_shards(module, state)

    torch.testing.assert_close(module.weight, state["weight"], rtol=0, atol=0)
    torch.testing.assert_close(module.bias, state["bias"], rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="local shard shape changed"):
        snapshots._restore_local_shards(module, {"weight": torch.ones(2)})


@pytest.mark.parametrize("failure", [None, "shape", "mesh", "placement"])
def test_restore_local_shards_copies_mock_fsdp2_dtensors_and_validates_layout(monkeypatch, failure):
    monkeypatch.setattr(snapshots, "DTensor", _ShardParameter)
    mesh = SimpleNamespace(device_type="cpu", mesh=torch.tensor([0, 1]), mesh_dim_names=("fsdp",))
    module = torch.nn.Module()
    module.first = _ShardParameter(torch.zeros(2))
    module.second = _ShardParameter(torch.zeros(1))
    module.first.device_mesh = mesh
    module.second.device_mesh = mesh
    module.first.placements = ("shard-0",)
    module.second.placements = ("shard-0",)
    target_spec = SimpleNamespace(device_mesh=mesh, placements=("shard-0",))
    saved_spec = SimpleNamespace(placements=("shard-0",))
    state = {
        "first": (torch.tensor([1.0, 2.0]), saved_spec),
        "second": (torch.tensor([3.0]), saved_spec),
    }
    if failure == "shape":
        state["first"] = (torch.ones(3), saved_spec)
    elif failure == "mesh":
        target_spec = SimpleNamespace(device_mesh=object(), placements=("shard-0",))
    elif failure == "placement":
        state["first"] = (torch.ones(2), SimpleNamespace(placements=("replicate",)))

    if failure is None:
        snapshots._restore_local_shards(module, state, target_spec)
        torch.testing.assert_close(module.first, torch.tensor([1.0, 2.0]), rtol=0, atol=0)
        torch.testing.assert_close(module.second, torch.tensor([3.0]), rtol=0, atol=0)
    else:
        messages = {
            "shape": "local shard shape changed",
            "mesh": "device mesh changed",
            "placement": "shard placements changed",
        }
        with pytest.raises(RuntimeError, match=messages[failure]):
            snapshots._restore_local_shards(module, state, target_spec)


@pytest.mark.parametrize(
    ("operation", "failure_rank", "offload", "full_fallback"),
    [
        ("save", "local", False, False),
        ("save", "remote", True, True),
        ("restore", "local", True, False),
        ("restore", "remote", False, True),
    ],
)
def test_helper_failure_is_agreed_for_trainable_and_full_snapshots(
    worker, monkeypatch, operation, failure_rank, offload, full_fallback
):
    engine = worker.actor.engine
    engine.is_param_offload_enabled = offload
    if full_fallback:
        engine._uses_fsdp2_cpu_offload_policy = True
    worker.save_model_to_cpu(0)
    old = worker.cpu_saved_models[0]
    assert isinstance(old, snapshots._TrainableSnapshot) is not full_fallback
    copy_handler, restore_handler = worker._strategy_handlers
    worker.test_transitions.clear()

    def fail(*_args, **_kwargs):
        raise ValueError("injected local helper failure")

    if failure_rank == "local":
        worker._strategy_handlers = (
            fail if operation == "save" else copy_handler,
            fail if operation == "restore" else restore_handler,
        )
    else:
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        calls = []
        failure_call = 3 if operation == "save" else 4

        def fail_remote(flag, op):
            assert op == torch.distributed.ReduceOp.MIN
            calls.append(flag.tolist())
            if len(calls) == failure_call:
                flag.zero_()

        monkeypatch.setattr(torch.distributed, "all_reduce", fail_remote)

    message = "CPU capture failed" if operation == "save" else "restore failed"
    with pytest.raises(RuntimeError, match=message) as caught:
        if operation == "save":
            worker.save_model_to_cpu(0)
        else:
            worker.restore_model_from_cpu(0)
    if failure_rank == "local":
        assert isinstance(caught.value.__cause__, ValueError)
    else:
        assert caught.value.__cause__ is None
        assert len(calls) == failure_call
    assert worker.cpu_saved_models[0] is old
    assert worker.test_transitions == [("cpu", True, False, False)] * (2 if offload else 0)


def test_snapshot_save_failure_does_not_publish_and_reoffloads(worker):
    worker.actor.engine.is_param_offload_enabled = True

    def fail(_view):
        raise RuntimeError("injected copy failure")

    worker._strategy_handlers = (fail, worker.restore_handler)
    with pytest.raises(RuntimeError, match="Actor snapshot CPU capture failed") as caught:
        worker.save_model_to_cpu(0)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "injected copy failure" in str(caught.value.__cause__)
    assert worker.cpu_saved_models == {}
    assert worker.test_transitions == [("cpu", True, False, False)] * 2


def test_repeated_snapshots_and_missing_id(worker):
    model = worker.actor.engine.module
    worker.save_model_to_cpu(0)
    with torch.no_grad():
        model.extra.add_(1)
    worker.save_model_to_cpu(1)
    worker.restore_model_from_cpu(0)
    torch.testing.assert_close(model.extra, torch.tensor([3.0]), rtol=0, atol=0)
    worker.restore_model_from_cpu(1)
    torch.testing.assert_close(model.extra, torch.tensor([4.0]), rtol=0, atol=0)
    worker.clear_cpu_model(0)
    worker.clear_cpu_model(1)
    with pytest.raises(KeyError, match="Unknown actor CPU snapshot"):
        worker.restore_model_from_cpu(1)


def test_old_log_prob_failure_restores_current_actor_and_clears_cycle(worker, monkeypatch):
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import PolicyGradientDiffusionTrainerV1SeparateAsync

    model = worker.actor.engine.module
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.parameter_sync_step = 2
    trainer.actor_rollout_wg = worker
    trainer.local_trigger_step = 0

    def compute_old(_trainer, _data):
        torch.testing.assert_close(model.extra, torch.tensor([3.0]), rtol=0, atol=0)
        if trainer.local_trigger_step == 1:
            raise RuntimeError("injected inference failure")

    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "_compute_old_log_prob", compute_old)
    trainer._compute_old_log_prob(None)
    with torch.no_grad():
        model.extra.add_(1)
    trainer.local_trigger_step = 1
    with pytest.raises(RuntimeError, match="injected inference failure"):
        trainer._compute_old_log_prob(None)
    torch.testing.assert_close(model.extra, torch.tensor([4.0]), rtol=0, atol=0)
    assert worker.cpu_saved_models == {}
