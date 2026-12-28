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
"""CPU checks for activation offload context wiring in VeOmniDiffusionEngine."""

import logging
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint
from verl.utils.tensor import tensordict_utils as tu

pytest.importorskip("veomni")
from veomni.distributed.offloading import (  # noqa: E402
    OffloadPolicy,
    build_activation_offloading_context,
    custom_save_on_cpu,
)

import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl  # noqa: E402
from verl_omni.workers.config import (  # noqa: E402
    DiffusionModelConfig,
    VeOmniDiffusionEngineConfig,
    VeOmniDiffusionOptimizerConfig,
)


class _CheckpointedMLP(torch.nn.Module):
    def __init__(self, *, gradient_checkpointing: bool, use_reentrant: bool) -> None:
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.use_reentrant = use_reentrant
        self.first_proj = torch.nn.Linear(128, 128, bias=False)
        self.second_proj = torch.nn.Linear(128, 128, bias=False)
        self.output_proj = torch.nn.Linear(128, 1, bias=False)

    def _run_block(self, layer: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing:
            return checkpoint(lambda tensor: torch.relu(layer(tensor)), hidden_states, use_reentrant=self.use_reentrant)
        return torch.relu(layer(hidden_states))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden_states = self._run_block(self.first_proj, features)
        hidden_states = self._run_block(self.second_proj, hidden_states)
        return self.output_proj(hidden_states).squeeze(-1)


class _TrackingContext:
    def __init__(self) -> None:
        self.enters = 0
        self.exits = 0

    def __enter__(self):
        self.enters += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.exits += 1
        return False


def _make_runtime_engine(
    module: torch.nn.Module,
    *,
    model_fwd_context=None,
    model_bwd_context=None,
) -> veomni_impl.VeOmniDiffusionEngine:
    engine = object.__new__(veomni_impl.VeOmniDiffusionEngine)
    engine.module = module
    engine.scheduler = None
    engine._adapter = veomni_impl.DiffusionModelBase
    engine._fp32_modules = set()
    engine._is_lora = False
    engine.ulysses_sequence_parallel_size = 1
    engine._parallel_state = SimpleNamespace(dp_group=None)
    engine.model_config = object.__new__(DiffusionModelConfig)
    if model_fwd_context is not None:
        engine.model_fwd_context = model_fwd_context
    if model_bwd_context is not None:
        engine.model_bwd_context = model_bwd_context
    return engine


def _patch_batch_runtime(monkeypatch: pytest.MonkeyPatch, micro_batch_size: int) -> None:
    monkeypatch.setattr(veomni_impl, "use_parallel_state", lambda _ps: nullcontext())
    monkeypatch.setattr(veomni_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        veomni_impl,
        "prepare_micro_batches",
        lambda data, dp_group, same_micro_num_in_dp: (list(data.split(micro_batch_size, dim=0)), None),
    )


def _select_step_features(micro_batch: TensorDict, step: int) -> tuple[dict[str, torch.Tensor], None]:
    return {"features": micro_batch["features"][:, step].requires_grad_(True)}, None


def _fake_forward_and_sample(*, module, model_inputs, **_kwargs):
    predicted_log_probs = module(model_inputs["features"])
    ones = torch.ones_like(predicted_log_probs)
    return predicted_log_probs, predicted_log_probs.unsqueeze(-1), ones, ones


def _log_prob_loss(*, model_output, data, dp_group):
    del dp_group
    grad_accum = tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=1)
    return (model_output["log_probs"] ** 2).mean() / grad_accum, {}


def _instrument_offload_context(ctx, stats: dict[str, list | int], prefix: str) -> None:
    if not isinstance(ctx, custom_save_on_cpu):
        return
    orig_pack = ctx.pack_hook
    orig_unpack = ctx.unpack_hook

    def tracked_pack(tensor: torch.Tensor):
        packed = orig_pack(tensor)
        stats[f"{prefix}_pack"] += 1
        stats[f"{prefix}_policies"].append(packed[0])
        return packed

    def tracked_unpack(packed):
        stats[f"{prefix}_unpack"] += 1
        return orig_unpack(packed)

    ctx.pack_hook = tracked_pack
    ctx.unpack_hook = tracked_unpack


@pytest.mark.parametrize(
    ("gradient_checkpointing", "use_reentrant", "expect_bwd_hooks"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_activation_offload_contexts_run_during_training_and_preserve_gradients(
    monkeypatch: pytest.MonkeyPatch,
    gradient_checkpointing: bool,
    use_reentrant: bool,
    expect_bwd_hooks: bool,
) -> None:
    _patch_batch_runtime(monkeypatch, micro_batch_size=8)

    with torch.random.fork_rng():
        torch.manual_seed(23)
        batch_features = torch.randn((16, 2, 128), dtype=torch.float32)

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)

    def run_pass(*, enable_activation_offload: bool):
        with torch.random.fork_rng():
            torch.manual_seed(31)
            network = _CheckpointedMLP(gradient_checkpointing=gradient_checkpointing, use_reentrant=use_reentrant)
        fwd_ctx, bwd_ctx = build_activation_offloading_context(
            enable_activation=enable_activation_offload,
            enable_gradient_checkpointing=gradient_checkpointing,
            activation_gpu_limit=0.0,
        )
        stats = {
            "fwd_pack": 0,
            "fwd_unpack": 0,
            "fwd_policies": [],
            "bwd_pack": 0,
            "bwd_unpack": 0,
            "bwd_policies": [],
        }
        _instrument_offload_context(fwd_ctx, stats, "fwd")
        _instrument_offload_context(bwd_ctx, stats, "bwd")

        engine = _make_runtime_engine(network, model_fwd_context=fwd_ctx, model_bwd_context=bwd_ctx)
        engine.prepare_model_inputs = _select_step_features
        batch = TensorDict(
            {
                "all_timesteps": torch.arange(2).expand(16, -1),
                "features": batch_features.clone(),
                "old_log_probs": torch.zeros((16, 2), dtype=torch.float32),
                "advantages": torch.ones((16, 2), dtype=torch.float32),
            },
            batch_size=[16],
        )

        engine.forward_backward_batch(batch, loss_function=_log_prob_loss, forward_only=False)
        grads = [param.grad.detach().clone() for param in network.parameters()]
        return stats, grads, fwd_ctx, bwd_ctx

    baseline_stats, baseline_grads, _, _ = run_pass(enable_activation_offload=False)
    offload_stats, offload_grads, fwd_ctx, bwd_ctx = run_pass(enable_activation_offload=True)

    assert baseline_stats["fwd_pack"] == 0
    assert baseline_stats["bwd_pack"] == 0
    assert offload_stats["fwd_pack"] > 0
    assert offload_stats["fwd_unpack"] == offload_stats["fwd_pack"]
    assert OffloadPolicy.OFFLOAD in offload_stats["fwd_policies"]
    if expect_bwd_hooks:
        assert offload_stats["bwd_pack"] > 0
        assert offload_stats["bwd_unpack"] == offload_stats["bwd_pack"]
    assert fwd_ctx.cur_gpu_ram_in_mb == pytest.approx(0.0)
    if isinstance(bwd_ctx, custom_save_on_cpu):
        assert bwd_ctx.cur_gpu_ram_in_mb == pytest.approx(0.0)
    for expected_grad, actual_grad in zip(baseline_grads, offload_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_activation_offload_resets_gpu_budget_across_timesteps_when_branch_is_unvisited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_batch_runtime(monkeypatch, micro_batch_size=16)

    with torch.random.fork_rng():
        torch.manual_seed(37)
        backbone = torch.nn.Linear(128, 128, bias=False)
        features = torch.randn((32, 4, 128), dtype=torch.float32)
    # Each saved (16, 128) float32 tensor is 8 KiB. The ~31 KiB budget keeps the three that backward visits plus
    # the first of the unvisited log_prob branch, and offloads the rest.
    fwd_ctx, bwd_ctx = build_activation_offloading_context(
        enable_activation=True,
        enable_gradient_checkpointing=False,
        activation_gpu_limit=0.00003,
    )
    # Seed a dirty positive counter before batch entry (e.g. from a prior direct forward_step call).
    fwd_ctx.cur_gpu_ram_in_mb = 0.5
    budget_at_step_entry: list[float] = []
    policies_per_step: list[list[OffloadPolicy]] = []
    current_step_policies: list[OffloadPolicy] = []
    kept_on_device: list[weakref.ref] = []
    live_kept_at_step_entry: list[int] = []

    orig_pack = fwd_ctx.pack_hook

    def per_step_pack(tensor: torch.Tensor):
        packed = orig_pack(tensor)
        current_step_policies.append(packed[0])
        # Leaf inputs are views of the micro-batch; track only the activations each timestep creates.
        if packed[0] == OffloadPolicy.KEEP_ON_GPU and not packed[2].is_leaf:
            kept_on_device.append(weakref.ref(packed[2]))
        return packed

    fwd_ctx.pack_hook = per_step_pack

    def branched_forward_and_sample(*, module, model_inputs, **_kwargs):
        budget_at_step_entry.append(fwd_ctx.cur_gpu_ram_in_mb)
        live_kept_at_step_entry.append(sum(ref() is not None for ref in kept_on_device))
        current_step_policies.clear()
        hidden_states = torch.relu(module(model_inputs["features"]))
        prev_sample_mean = torch.tanh(hidden_states)
        # Save an extra >1 KiB tensor on the log_prob branch that prev_sample_mean-only losses never unpack.
        unvisited_log_prob = (prev_sample_mean.square() * hidden_states).mean(dim=-1)
        ones = torch.ones_like(unvisited_log_prob)
        return unvisited_log_prob, prev_sample_mean, ones, ones

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", branched_forward_and_sample)

    engine = _make_runtime_engine(backbone, model_fwd_context=fwd_ctx, model_bwd_context=bwd_ctx)
    engine.prepare_model_inputs = _select_step_features
    batch = TensorDict(
        {
            "all_timesteps": torch.arange(4).expand(32, -1),
            "features": features,
        },
        batch_size=[32],
    )

    def mean_only_loss(*, model_output, data, dp_group):
        del dp_group
        policies_per_step.append(list(current_step_policies))
        grad_accum = tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=1)
        return model_output["prev_sample_mean"].square().mean() / grad_accum, {}

    engine.forward_backward_batch(batch, loss_function=mean_only_loss, forward_only=False)

    assert len(budget_at_step_entry) == 8
    assert budget_at_step_entry == [pytest.approx(0.0)] * 8
    assert live_kept_at_step_entry == [0] * 8
    assert all(OffloadPolicy.KEEP_ON_GPU in step_policies for step_policies in policies_per_step)
    assert all(OffloadPolicy.OFFLOAD in step_policies for step_policies in policies_per_step)


def test_activation_offload_recovers_gpu_budget_on_loss_and_forward_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_batch_runtime(monkeypatch, micro_batch_size=16)

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)

    with torch.random.fork_rng():
        torch.manual_seed(41)
        network = _CheckpointedMLP(gradient_checkpointing=False, use_reentrant=False)
        features = torch.randn((16, 2, 128), dtype=torch.float32)
    fwd_ctx, bwd_ctx = build_activation_offloading_context(
        enable_activation=True,
        enable_gradient_checkpointing=False,
        activation_gpu_limit=0.00001,
    )
    stats = {"fwd_pack": 0, "fwd_unpack": 0, "fwd_policies": []}
    _instrument_offload_context(fwd_ctx, stats, "fwd")

    engine = _make_runtime_engine(network, model_fwd_context=fwd_ctx, model_bwd_context=bwd_ctx)
    engine.prepare_model_inputs = _select_step_features
    batch = TensorDict(
        {
            "all_timesteps": torch.arange(2).expand(16, -1),
            "features": features,
        },
        batch_size=[16],
    )

    def failing_loss(*, model_output, data, dp_group):
        del model_output, data, dp_group
        assert fwd_ctx.cur_gpu_ram_in_mb > 0.0
        raise RuntimeError("loss failure before backward")

    with pytest.raises(RuntimeError, match="loss failure before backward"):
        engine.forward_backward_batch(batch, loss_function=failing_loss, forward_only=False)
    assert OffloadPolicy.KEEP_ON_GPU in stats["fwd_policies"]
    assert OffloadPolicy.OFFLOAD in stats["fwd_policies"]

    def partial_forward_then_raise(*, module, model_inputs, **_kwargs):
        _ = torch.relu(module.first_proj(model_inputs["features"]))
        assert fwd_ctx.cur_gpu_ram_in_mb > 0.0
        raise RuntimeError("mid-forward failure")

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", partial_forward_then_raise)
    with pytest.raises(RuntimeError, match="mid-forward failure"):
        engine.forward_backward_batch(batch, loss_function=_log_prob_loss, forward_only=False)

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)
    stats["fwd_policies"].clear()

    engine.forward_backward_batch(batch, loss_function=_log_prob_loss, forward_only=False)
    assert OffloadPolicy.KEEP_ON_GPU in stats["fwd_policies"]
    assert OffloadPolicy.OFFLOAD in stats["fwd_policies"]
    assert fwd_ctx.cur_gpu_ram_in_mb == pytest.approx(0.0)


def test_activation_offload_contexts_skip_forward_only_and_unwind_on_fwd_or_bwd_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_batch_runtime(monkeypatch, micro_batch_size=2)
    monkeypatch.setattr(veomni_impl, "device_name", "cpu")

    fwd_tracker = _TrackingContext()
    bwd_tracker = _TrackingContext()
    linear = torch.nn.Linear(4, 1, bias=False)
    engine = _make_runtime_engine(
        linear,
        model_fwd_context=fwd_tracker,
        model_bwd_context=bwd_tracker,
    )
    engine.prepare_model_inputs = lambda micro_batch, step: ({}, None)
    monkeypatch.setattr(
        veomni_impl,
        "forward_and_sample_previous_step",
        lambda **_kwargs: (linear.weight.sum().expand(2), torch.ones(2, 1), torch.ones(2), torch.ones(2)),
    )

    batch = TensorDict({"all_timesteps": torch.arange(2).expand(2, -1)}, batch_size=[2])
    engine.forward_backward_batch(batch, loss_function=None, forward_only=True)
    assert (fwd_tracker.enters, fwd_tracker.exits) == (0, 0)
    assert (bwd_tracker.enters, bwd_tracker.exits) == (0, 0)

    # Bare object.__new__ stubs without _build_model_optimizer fall back to class-level nullcontext defaults.
    bare_stub = _make_runtime_engine(linear)
    bare_stub.prepare_model_inputs = lambda micro_batch, step: ({}, None)
    bare_stub.forward_backward_batch(
        batch,
        loss_function=lambda *, model_output, data, dp_group: (model_output["log_probs"].sum(), {}),
        forward_only=False,
    )

    def raise_in_backward_hook(_grad):
        raise RuntimeError("backward failure")

    def loss_that_fails_in_backward(*, model_output, data, dp_group):
        del data, dp_group
        loss = model_output["log_probs"].sum()
        loss.register_hook(raise_in_backward_hook)
        return loss, {}

    with pytest.raises(RuntimeError, match="backward failure"):
        engine.forward_backward_batch(batch, loss_function=loss_that_fails_in_backward, forward_only=False)
    assert (fwd_tracker.enters, fwd_tracker.exits) == (1, 1)
    assert (bwd_tracker.enters, bwd_tracker.exits) == (1, 1)

    def raise_in_forward(**_kwargs):
        raise RuntimeError("forward failure")

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", raise_in_forward)
    with pytest.raises(RuntimeError, match="forward failure"):
        engine.forward_step(batch, loss_function=None, forward_only=False, step=0)
    assert (fwd_tracker.enters, fwd_tracker.exits) == (2, 2)


def test_non_reentrant_gc_with_positive_gpu_limit_logs_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    transformer_dir = tmp_path / "transformer"
    transformer_dir.mkdir()
    module = torch.nn.Linear(4, 4, bias=False)

    monkeypatch.setattr(veomni_impl, "use_parallel_state", lambda _ps: nullcontext())
    monkeypatch.setattr(veomni_impl, "build_foundation_model", lambda **_kwargs: module)
    monkeypatch.setattr(veomni_impl, "build_parallelize_model", lambda model, **_kwargs: model)
    monkeypatch.setattr(veomni_impl, "build_scheduler", lambda _cfg: None)

    engine = _make_runtime_engine(module)
    engine.engine_config = VeOmniDiffusionEngineConfig(
        forward_only=True,
        enable_activation_offload=True,
        enable_reentrant=False,
        activation_gpu_limit=1.5,
    )
    engine.model_config = SimpleNamespace(
        local_path=str(tmp_path),
        transformer_subfolder="transformer",
        config_path=None,
        enable_gradient_checkpointing=True,
    )
    engine.optimizer_config = VeOmniDiffusionOptimizerConfig(total_training_steps=4)

    with caplog.at_level(logging.WARNING, logger=veomni_impl.logger.name):
        engine._build_model_optimizer()

    assert any(
        "activation_gpu_limit" in record.message
        and "enable_reentrant=False" in record.message
        and "bypasses model_bwd_context" in record.message
        for record in caplog.records
    )
