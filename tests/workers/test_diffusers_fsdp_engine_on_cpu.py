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
"""CPU-only wiring tests for Diffusers FSDP engines."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from tensordict import TensorDict
from verl.workers.config.optimizer import FSDPOptimizerConfig
from verl.workers.engine.base import EngineRegistry

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.workers.engine.fsdp import diffusers_impl


class _GroupedAdapter(DiffusionModelBase):
    @classmethod
    def get_optimizer_param_groups(cls, module, model_config):
        return [{"params": [module.weight]}, {"params": [module.bias], "lr": 0.02}]


@pytest.mark.parametrize("strategy,use_orig_params", [("fsdp2", False), ("fsdp", True), ("fsdp", False)])
def test_optimizer_param_groups(strategy, use_orig_params):
    module = torch.nn.Linear(2, 1)
    engine = SimpleNamespace(
        model_config=SimpleNamespace(),
        engine_config=SimpleNamespace(strategy=strategy, use_orig_params=use_orig_params),
        optimizer_config=FSDPOptimizerConfig(lr=0.01),
    )
    build = diffusers_impl.DiffusersFSDPEngine._build_optimizer
    with patch.object(DiffusionModelBase, "get_class", return_value=DiffusionModelBase):
        default = build(engine, module)
    assert len(default.param_groups) == 1
    assert default.param_groups[0]["params"] == list(module.parameters())

    with patch.object(DiffusionModelBase, "get_class", return_value=_GroupedAdapter):
        if strategy == "fsdp" and not use_orig_params:
            with pytest.raises(ValueError, match="use_orig_params=True"):
                build(engine, module)
            return
        grouped = build(engine, module)
    assert [group["lr"] for group in grouped.param_groups] == [0.01, 0.02]
    assert [group["params"] for group in grouped.param_groups] == [[module.weight], [module.bias]]


@pytest.mark.parametrize(
    "model_type,expected_class_name",
    [
        ("diffusion_model", "PPODiffusersFSDPEngine"),
        ("diffusion_dpo_model", "DPODiffusersFSDPEngine"),
        ("diffusion_nft_model", "NFTDiffusersFSDPEngine"),
    ],
)
def test_engine_registered_via_decorator(model_type, expected_class_name):
    """``@EngineRegistry.register`` decorator metadata via AST inspection."""
    tree = ast.parse(Path(diffusers_impl.__file__).read_text())
    class_def = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == expected_class_name:
            class_def = node
            break

    assert class_def is not None, f"{expected_class_name} class not found"

    decorator_found = False
    for decorator in class_def.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue
        func = decorator.func
        if not (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "EngineRegistry"
            and func.attr == "register"
        ):
            continue
        kwargs_found = 0
        for kw in decorator.keywords:
            if kw.arg == "model_type" and isinstance(kw.value, ast.Constant):
                if kw.value.value == model_type:
                    kwargs_found += 1
            if kw.arg == "backend" and isinstance(kw.value, ast.List):
                vals = [e.value for e in kw.value.elts if isinstance(e, ast.Constant)]
                if set(vals) == {"fsdp", "fsdp2"}:
                    kwargs_found += 1
            if kw.arg == "device" and isinstance(kw.value, ast.List):
                vals = [e.value for e in kw.value.elts if isinstance(e, ast.Constant)]
                if set(vals) == {"cuda", "npu", "xpu", "mlu"}:
                    kwargs_found += 1
        assert kwargs_found == 3, (
            f"@EngineRegistry.register missing expected kwargs (model_type/backend/device); found {kwargs_found}/3"
        )
        decorator_found = True
        break

    assert decorator_found, f"@EngineRegistry.register decorator not found on {expected_class_name}"


@pytest.mark.parametrize(
    "model_type,expected_class_name",
    [
        ("diffusion_model", "PPODiffusersFSDPEngine"),
        ("diffusion_dpo_model", "DPODiffusersFSDPEngine"),
        ("diffusion_nft_model", "NFTDiffusersFSDPEngine"),
    ],
)
def test_engine_registered_for_fsdp_and_fsdp2_backends(model_type, expected_class_name):
    """``EngineRegistry`` has each diffusion model registered for fsdp and fsdp2."""
    engines = EngineRegistry._engines
    assert model_type in engines, f"'{model_type}' not in EngineRegistry._engines. Keys: {list(engines)}"
    diffusion_registry = engines[model_type]

    for backend in ("fsdp", "fsdp2"):
        assert backend in diffusion_registry, (
            f"'{backend}' not registered for {model_type}; registered: {list(diffusion_registry)}"
        )
        for device in ("cuda", "npu", "xpu", "mlu"):
            entry = diffusion_registry[backend].get(device)
            assert entry is not None, f"No engine for {model_type}/{backend}/{device}"
            assert entry.__name__ == expected_class_name, (
                f"Engine for {model_type}/{backend}/{device} is {entry.__name__}, expected {expected_class_name}"
            )


@pytest.mark.parametrize(
    "model_type,expected_class_name",
    [
        ("diffusion_model", "PPODiffusersFSDPEngine"),
        ("diffusion_dpo_model", "DPODiffusersFSDPEngine"),
        ("diffusion_nft_model", "NFTDiffusersFSDPEngine"),
    ],
)
@pytest.mark.parametrize("device", ["cuda", "npu", "xpu", "mlu"])
def test_engine_get_engine_cls_resolves_to_diffusers_fsdp_engine(model_type, expected_class_name, device):
    """``EngineRegistry.get_engine_cls`` returns the expected Diffusers FSDP engine."""
    with patch("verl.workers.engine.base.get_device_name", return_value=device):
        for backend in ("fsdp", "fsdp2"):
            cls = EngineRegistry.get_engine_cls(model_type, backend)
            assert cls.__name__ == expected_class_name, (
                f"get_engine_cls('{model_type}', '{backend}') returned {cls.__name__}, expected {expected_class_name}"
            )


def test_dpo_restores_ragged_prompts_before_sp_padding():
    engine = object.__new__(diffusers_impl.DPODiffusersFSDPEngine)
    engine.use_ulysses_sp = True
    engine.ulysses_sequence_parallel_size = 4
    prompts = torch.nested.as_nested_tensor([torch.ones(1, 1), torch.full((3, 1), 2.0)], layout=torch.jagged)
    prompt_mask = torch.nested.as_nested_tensor([torch.ones(n, dtype=torch.bool) for n in (1, 3)], layout=torch.jagged)

    embeds, mask, negative, negative_mask = engine._prepare_prompt_embeds(prompts, prompt_mask, None, None)

    expected = torch.tensor([[1.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 0.0]])
    torch.testing.assert_close(embeds.squeeze(-1), expected)
    torch.testing.assert_close(mask, expected.bool())
    assert negative is None and negative_mask is None


def test_dpo_ignores_non_tensor_optional_prompt_fields():
    engine = object.__new__(diffusers_impl.DPODiffusersFSDPEngine)
    engine.use_ulysses_sp = False
    prompts = torch.ones(2, 3, 4)
    placeholders = [None, None]
    embeds, mask, negative, negative_mask = engine._prepare_prompt_embeds(
        prompts, placeholders, placeholders, placeholders
    )
    assert embeds is prompts
    assert mask is negative is negative_mask is None


@pytest.mark.parametrize("engine_cls", [diffusers_impl.DPODiffusersFSDPEngine, diffusers_impl.NFTDiffusersFSDPEngine])
@pytest.mark.parametrize("key", ["prompt_embeds", "negative_prompt_embeds"])
def test_preference_engines_reject_nested_mask_for_dense_prompt(monkeypatch, engine_cls, key):
    engine = object.__new__(engine_cls)
    engine.use_ulysses_sp = False
    engine.model_config = object()
    engine.module = torch.nn.Identity()
    engine.scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", lambda _: diffusers_impl.DiffusionModelBase)
    latents = torch.zeros(2, 3, 4)
    if engine_cls is diffusers_impl.DPODiffusersFSDPEngine:
        monkeypatch.setattr(engine, "_prepare_noisy_latents", lambda _: (latents, latents, torch.ones(2)))
    batch = TensorDict(
        {
            "latents_clean": latents,
            "forward_noise": latents,
            "train_timesteps": torch.full((2, 1), 500.0),
            "prompt_embeds": torch.ones(2, 3, 4),
            "prompt_embeds_mask": torch.ones(2, 3, dtype=torch.bool),
            "negative_prompt_embeds": torch.ones(2, 3, 4),
        },
        batch_size=[2],
    )
    mask_key = f"{key}_mask"
    batch[mask_key] = torch.nested.as_nested_tensor(list(batch["prompt_embeds_mask"]), layout=torch.jagged)
    with pytest.raises(ValueError, match=mask_key):
        engine.prepare_model_inputs(batch, step=0)


class _DummyScheduler:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def get_last_lr(self):
        return [0.1]

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, state):
        self.steps = state["steps"]


def _aux_engine():
    engine = object.__new__(diffusers_impl.PPODiffusersFSDPEngine)
    engine.module = torch.nn.Linear(2, 2)
    engine._aux_param = torch.nn.Parameter(torch.ones(1))
    engine.optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.1)
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.aux_optimizers = {}
    engine.aux_lr_schedulers = {}
    engine.expected_aux_optimizers = ()
    engine._pending_aux_optimizer_state = None
    engine._uses_fsdp2_cpu_offload_policy = True
    engine.raise_on_non_finite_optimizer_step = False
    return engine


def test_train_mode_preserves_accumulated_gradients_only_on_success(monkeypatch):
    engine = _aux_engine()
    engine.model_config = object()
    monkeypatch.setattr(diffusers_impl.DiffusionModelBase, "get_class", lambda _: diffusers_impl.DiffusionModelBase)
    weight = engine.module.weight
    with engine.train_mode(disable_auto_offload=True, zero_grad_on_exit=False):
        weight.grad = torch.ones_like(weight)
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))

    with pytest.raises(RuntimeError, match="failed step"):
        with engine.train_mode(disable_auto_offload=True, zero_grad_on_exit=False):
            raise RuntimeError("failed step")
    assert weight.grad is None
    assert engine.mode is None

    with engine.train_mode(disable_auto_offload=True):
        weight.grad = torch.ones_like(weight)
    assert weight.grad is None


def test_optimizer_zero_grad_clears_aux_optimizer():
    engine = _aux_engine()
    engine.aux_optimizers["fake"] = torch.optim.SGD([engine._aux_param], lr=0.1)
    engine._aux_param.grad = torch.ones_like(engine._aux_param)

    engine.optimizer_zero_grad()

    assert engine._aux_param.grad is None


def test_aux_optimizer_step_updates_and_zeros():
    engine = _aux_engine()
    engine.aux_optimizers["fake"] = torch.optim.SGD([engine._aux_param], lr=0.1)
    before = engine._aux_param.detach().clone()
    engine._aux_param.grad = torch.ones_like(engine._aux_param)

    grad_norm = engine.aux_optimizer_step("fake", 1.0)

    assert grad_norm > 0
    assert not torch.equal(engine._aux_param, before)
    assert engine._aux_param.grad is None


def test_aux_optimizer_step_rejects_non_finite_gradients():
    engine = _aux_engine()
    engine.aux_optimizers["fake"] = torch.optim.SGD([engine._aux_param], lr=0.1)
    engine._aux_param.grad = torch.full_like(engine._aux_param, float("nan"))

    with pytest.raises(FloatingPointError, match="non-finite"):
        engine.aux_optimizer_step("fake", 1.0)


def test_primary_optimizer_step_can_fail_closed():
    engine = _aux_engine()
    engine.raise_on_non_finite_optimizer_step = True
    for parameter in engine.module.parameters():
        parameter.grad = torch.full_like(parameter, float("nan"))

    with pytest.raises(FloatingPointError, match="non-finite"):
        engine.optimizer_step()


def test_lr_scheduler_step_advances_aux_scheduler():
    engine = _aux_engine()
    engine.lr_scheduler = _DummyScheduler()
    engine.aux_lr_schedulers["fake"] = _DummyScheduler()

    assert engine.lr_scheduler_step() == 0.1
    assert engine.lr_scheduler.steps == 1
    assert engine.aux_lr_schedulers["fake"].steps == 1


def test_aux_optimizer_checkpoint_sidecar(tmp_path, monkeypatch):
    engine = _aux_engine()
    engine.aux_optimizers["fake"] = torch.optim.SGD([engine._aux_param], lr=0.1, momentum=0.9)
    engine.aux_lr_schedulers["fake"] = _DummyScheduler()
    engine.aux_lr_schedulers["fake"].step()
    engine._aux_param.grad = torch.ones_like(engine._aux_param)
    engine.aux_optimizers["fake"].step()
    engine.checkpoint_manager = MagicMock()
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(diffusers_impl, "aggressive_empty_cache", lambda **kwargs: None)

    engine.save_checkpoint(str(tmp_path))

    assert (tmp_path / "aux_optim_world_size_1_rank_0.pt").exists()
    restored = _aux_engine()
    restored.checkpoint_manager = MagicMock()
    restored.checkpoint_manager.should_load_optimizer = True
    restored.checkpoint_manager.should_load_extra = True
    restored._is_offload_param = False
    restored._is_offload_optimizer = False
    restored.load_checkpoint(str(tmp_path))
    assert restored._pending_aux_optimizer_state["fake"]["optimizer"] is not None
    assert restored._pending_aux_optimizer_state["fake"]["lr_scheduler"] == {"steps": 1}

    already_built = _aux_engine()
    already_built.checkpoint_manager = MagicMock()
    already_built.checkpoint_manager.should_load_optimizer = True
    already_built.checkpoint_manager.should_load_extra = True
    already_built._is_offload_param = False
    already_built._is_offload_optimizer = False
    already_built.aux_optimizers["fake"] = torch.optim.SGD([already_built._aux_param], lr=0.1, momentum=0.9)
    already_built.aux_lr_schedulers["fake"] = _DummyScheduler()
    already_built.load_checkpoint(str(tmp_path))
    assert already_built.aux_optimizers["fake"].state_dict()["state"]
    assert already_built.aux_lr_schedulers["fake"].steps == 1


def test_ensure_aux_optimizer_restores_pending_state(monkeypatch):
    engine = _aux_engine()
    source = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1, momentum=0.9)
    source.param_groups[0]["params"][0].grad = torch.ones(1)
    source.step()
    engine._pending_aux_optimizer_state = {"fake": {"optimizer": source.state_dict(), "lr_scheduler": {"steps": 3}}}
    engine._build_lr_scheduler = lambda optimizer: _DummyScheduler()
    monkeypatch.setattr(
        "verl.workers.config.optimizer.build_optimizer",
        lambda params, config: torch.optim.SGD(params, lr=0.1, momentum=0.9),
    )

    engine.ensure_aux_optimizer("fake", [engine._aux_param], None)

    assert engine.aux_optimizers["fake"].state_dict()["state"]
    assert engine.aux_lr_schedulers["fake"].steps == 3
    assert engine._pending_aux_optimizer_state is None


def test_save_checkpoint_skips_aux_sidecar_when_contents_exclude_aux(tmp_path, monkeypatch):
    engine = _aux_engine()
    engine.aux_optimizers["fake"] = torch.optim.SGD([engine._aux_param], lr=0.1)
    engine.aux_lr_schedulers["fake"] = _DummyScheduler()
    engine.checkpoint_manager = MagicMock()
    engine.checkpoint_manager.should_save_optimizer = False
    engine.checkpoint_manager.should_save_extra = False
    engine._is_offload_param = False
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(diffusers_impl, "aggressive_empty_cache", lambda **kwargs: None)

    engine.save_checkpoint(str(tmp_path))

    assert not (tmp_path / "aux_optim_world_size_1_rank_0.pt").exists()


def test_load_checkpoint_fails_closed_when_aux_sidecar_is_missing(tmp_path, monkeypatch):
    engine = _aux_engine()
    engine.expected_aux_optimizers = ("fake",)
    engine.checkpoint_manager = MagicMock()
    engine.checkpoint_manager.should_load_optimizer = True
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)

    with pytest.raises(FileNotFoundError):
        engine.load_checkpoint(str(tmp_path))


def test_load_checkpoint_without_aux_optimizers_ignores_missing_sidecar(tmp_path, monkeypatch):
    engine = _aux_engine()
    engine.checkpoint_manager = MagicMock()
    engine.checkpoint_manager.should_load_optimizer = True
    engine._is_offload_param = False
    engine._is_offload_optimizer = False
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)

    engine.load_checkpoint(str(tmp_path))
    assert engine._pending_aux_optimizer_state is None


def test_train_batch_runs_after_optimizer_step(monkeypatch):
    from verl.workers.engine.base import BaseEngine

    from verl_omni.pipelines.model_base import DiffusionModelBase

    calls = []
    monkeypatch.setattr(
        BaseEngine,
        "train_batch",
        lambda self, data, loss_function: calls.append("step") or {"metrics": {}},
    )

    class Adapter:
        @classmethod
        def after_optimizer_step(cls, engine, data):
            calls.append("after")

    monkeypatch.setattr(DiffusionModelBase, "get_class", lambda config: Adapter)
    engine = object.__new__(diffusers_impl.PPODiffusersFSDPEngine)
    engine.model_config = None

    assert engine.train_batch({}, None) == {"metrics": {}}
    assert calls == ["step", "after"]


@pytest.mark.parametrize("adapter_result", [{"metrics": {"custom": [1.0]}}, {}])
def test_nft_engine_forward_backward_batch_uses_adapter_override(monkeypatch, adapter_result):
    from verl_omni.pipelines.model_base import DiffusionModelBase

    recorded = []
    model_config = SimpleNamespace(architecture="DummyArch")
    data = {"batch": 1}
    loss_fn = MagicMock()

    class Adapter:
        @classmethod
        def forward_backward_batch(cls, eng, batch, fn, forward_only=False):
            recorded.append((eng, batch, fn, forward_only))
            return adapter_result

    def get_adapter(config):
        assert config is model_config
        return Adapter

    def unexpected_fallback(*args, **kwargs):
        raise AssertionError("_run_forward_backward_batch should not be called when adapter returns output")

    monkeypatch.setattr(DiffusionModelBase, "get_class", get_adapter)
    engine = object.__new__(diffusers_impl.NFTDiffusersFSDPEngine)
    engine.model_config = model_config
    monkeypatch.setattr(engine, "_run_forward_backward_batch", unexpected_fallback)

    out = engine.forward_backward_batch(data, loss_fn, forward_only=True)
    assert out is adapter_result
    assert recorded == [(engine, data, loss_fn, True)]


def test_nft_engine_forward_backward_batch_falls_back_when_adapter_returns_none(monkeypatch):
    from verl_omni.pipelines.model_base import DiffusionModelBase

    adapter_calls = []
    fallback_calls = []
    model_config = SimpleNamespace(architecture="DummyArch")
    data = {"batch": 1}
    loss_fn = MagicMock()

    class Adapter:
        @classmethod
        def forward_backward_batch(cls, eng, batch, fn, forward_only=False):
            adapter_calls.append((eng, batch, fn, forward_only))
            return None

    def get_adapter(config):
        assert config is model_config
        return Adapter

    def fake_fallback(batch, fn, forward_only, *, timesteps_key):
        fallback_calls.append((batch, fn, forward_only, timesteps_key))
        return {"metrics": {"default": [2.0]}}

    monkeypatch.setattr(DiffusionModelBase, "get_class", get_adapter)
    engine = object.__new__(diffusers_impl.NFTDiffusersFSDPEngine)
    engine.model_config = model_config
    monkeypatch.setattr(engine, "_run_forward_backward_batch", fake_fallback)

    out = engine.forward_backward_batch(data, loss_fn, forward_only=False)
    assert out == {"metrics": {"default": [2.0]}}
    assert adapter_calls == [(engine, data, loss_fn, False)]
    assert fallback_calls == [(data, loss_fn, False, "train_timesteps")]
