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
"""CPU checks for decoupled rollout_is_weights forwarding in VeOmniDiffusionEngine."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

pytest.importorskip("veomni")
import verl_omni.workers.engine.fsdp.diffusers_impl as fsdp_impl  # noqa: E402
import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl  # noqa: E402
from verl_omni.workers.config import DiffusionActorConfig, DiffusionModelConfig  # noqa: E402
from verl_omni.workers.utils.losses import diffusion_loss  # noqa: E402


def _make_veomni_engine(module: torch.nn.Module) -> veomni_impl.VeOmniDiffusionEngine:
    engine = object.__new__(veomni_impl.VeOmniDiffusionEngine)
    engine.module = module
    engine.scheduler = None
    engine.model_config = object.__new__(DiffusionModelConfig)
    engine.ulysses_sequence_parallel_size = 1
    engine._parallel_state = SimpleNamespace(dp_group=None, sp_enabled=False, sp_rank=0)
    engine.prepare_model_inputs = lambda micro_batch, step: (
        {"features": micro_batch["features"][:, step]},
        None,
    )
    return engine


def _make_fsdp_engine(module: torch.nn.Module) -> fsdp_impl.PPODiffusersFSDPEngine:
    engine = object.__new__(fsdp_impl.PPODiffusersFSDPEngine)
    engine.module = module
    engine.scheduler = None
    engine.model_config = SimpleNamespace(
        architecture="StableDiffusion3Pipeline", algorithm="flow_grpo", external_lib=None
    )
    engine.ulysses_sequence_parallel_size = 1
    engine.get_data_parallel_group = lambda: None
    engine.prepare_model_inputs = lambda micro_batch, step: (
        {"features": micro_batch["features"][:, step]},
        None,
    )
    return engine


def _build_batch(
    *,
    features: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    rollout_is_weights: torch.Tensor | None = None,
    micro_batch_size: int | None = None,
) -> TensorDict:
    num_samples, num_steps = old_log_probs.shape
    tensors = {
        "features": features,
        "all_timesteps": torch.arange(num_steps).expand(num_samples, -1),
        "old_log_probs": old_log_probs,
        "advantages": advantages,
    }
    if rollout_is_weights is not None:
        tensors["rollout_is_weights"] = rollout_is_weights
    batch = TensorDict(tensors, batch_size=[num_samples])
    non_tensors = {"gradient_accumulation_steps": 1, "sp_size": 1}
    if micro_batch_size is not None:
        non_tensors["micro_batch_size_per_gpu"] = micro_batch_size
    tu.assign_non_tensor(batch, **non_tensors)
    return batch


def _fake_forward_and_sample(*, module, model_inputs, **_kwargs):
    predicted_log_probs = (model_inputs["features"] @ module.weight.T).squeeze(-1)
    prev_sample_mean = predicted_log_probs.unsqueeze(-1)
    ones = torch.ones_like(predicted_log_probs)
    return predicted_log_probs, prev_sample_mean, ones, ones


@pytest.mark.parametrize(
    ("step", "rollout_is_weights"),
    [
        (0, torch.tensor([[1.8, 0.25], [0.0, 1.5], [0.5, 0.0], [0.0, 2.0]], dtype=torch.float32)),
        (1, torch.tensor([[1.8, 0.25], [0.0, 1.5], [0.5, 0.0], [0.0, 2.0]], dtype=torch.float32)),
        (0, torch.zeros((4, 2), dtype=torch.float32)),
    ],
)
def test_forward_step_matches_fsdp_loss_and_gradients_with_rollout_is_weights(
    monkeypatch: pytest.MonkeyPatch,
    step: int,
    rollout_is_weights: torch.Tensor,
) -> None:
    with torch.random.fork_rng():
        torch.manual_seed(17)
        base_weight = torch.randn((1, 6), dtype=torch.float32)
        step_features = torch.randn((4, 2, 6), dtype=torch.float32)
    advantages = torch.tensor([[1.2, -0.7], [-1.5, 0.9], [0.6, 1.1], [-0.8, -1.4]], dtype=torch.float32)
    # Perturb old_log_probs across FlowGRPO's default clip_ratio (1e-4) to hit both clipped and unclipped branches.
    log_prob_offsets = torch.tensor(
        [[-2.5e-4, 2.5e-4], [-4e-5, 4e-5], [4e-5, -2.5e-4], [2.5e-4, -4e-5]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        old_log_probs = torch.einsum("btd,od->bt", step_features, base_weight) + log_prob_offsets

    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)
    monkeypatch.setattr(fsdp_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)

    actor_config = DiffusionActorConfig(strategy="veomni", rollout_n=4)
    valid_trajectory = torch.tensor([True, False, True, False])

    def loss_function(*, model_output, data, dp_group):
        torch.testing.assert_close(data["valid_trajectory"], valid_trajectory)
        return diffusion_loss(config=actor_config, model_output=model_output, data=data, dp_group=dp_group)

    results = {}
    for backend in ("fsdp", "veomni", "veomni_unweighted"):
        linear = torch.nn.Linear(6, 1, bias=False, dtype=torch.float32)
        with torch.no_grad():
            linear.weight.copy_(base_weight)
        engine = _make_fsdp_engine(linear) if backend == "fsdp" else _make_veomni_engine(linear)
        weights = None if backend == "veomni_unweighted" else rollout_is_weights.clone()
        micro_batch = _build_batch(
            features=step_features.clone(),
            old_log_probs=old_log_probs.clone(),
            advantages=advantages.clone(),
            rollout_is_weights=weights,
        )
        micro_batch["valid_trajectory"] = valid_trajectory.clone()
        loss, _output = engine.forward_step(micro_batch, loss_function=loss_function, forward_only=False, step=step)
        loss.backward()
        results[backend] = (loss.detach().clone(), linear.weight.grad.detach().clone())

    fsdp_loss, fsdp_grad = results["fsdp"]
    veomni_loss, veomni_grad = results["veomni"]
    unweighted_loss, unweighted_grad = results["veomni_unweighted"]

    torch.testing.assert_close(veomni_loss, fsdp_loss, rtol=0, atol=0)
    torch.testing.assert_close(veomni_grad, fsdp_grad, rtol=0, atol=0)
    assert not torch.allclose(veomni_loss, unweighted_loss)
    assert not torch.allclose(veomni_grad, unweighted_grad)
    if torch.all(rollout_is_weights[:, step] == 0):
        assert veomni_loss.item() == pytest.approx(0.0)
        torch.testing.assert_close(veomni_grad, torch.zeros_like(veomni_grad), rtol=0, atol=0)


def test_forward_backward_batch_matches_fsdp_across_micro_batches_and_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def split_micro_batches(data, dp_group, same_micro_num_in_dp):
        del dp_group, same_micro_num_in_dp
        micro_bsz = tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=2)
        return list(data.split(micro_bsz, dim=0)), None

    monkeypatch.setattr(veomni_impl, "use_parallel_state", lambda _ps: nullcontext())
    monkeypatch.setattr(veomni_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(veomni_impl, "prepare_micro_batches", split_micro_batches)
    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)
    monkeypatch.setattr(fsdp_impl, "get_device_id", lambda: torch.device("cpu"))
    monkeypatch.setattr(fsdp_impl, "prepare_micro_batches", split_micro_batches)
    monkeypatch.setattr(fsdp_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)

    with torch.random.fork_rng():
        torch.manual_seed(29)
        base_weight = torch.randn((1, 6), dtype=torch.float32)
        step_features = torch.randn((4, 2, 6), dtype=torch.float32)
    advantages = torch.tensor([[1.1, -0.8], [-1.3, 0.7], [0.9, 1.4], [-0.6, -1.2]], dtype=torch.float32)
    log_prob_offsets = torch.tensor(
        [[-2.5e-4, 2.5e-4], [-4e-5, 4e-5], [4e-5, -2.5e-4], [2.5e-4, -4e-5]],
        dtype=torch.float32,
    )
    rollout_is_weights = torch.tensor([[1.6, 0.0], [0.4, 1.8], [0.0, 1.2], [0.9, 0.0]], dtype=torch.float32)

    with torch.no_grad():
        old_log_probs = torch.einsum("btd,od->bt", step_features, base_weight) + log_prob_offsets

    actor_config = DiffusionActorConfig(strategy="veomni", rollout_n=4)
    valid_trajectory = torch.tensor([True, True, False, True])

    def loss_function(*, model_output, data, dp_group):
        masks.append(data["valid_trajectory"].clone())
        return diffusion_loss(config=actor_config, model_output=model_output, data=data, dp_group=dp_group)

    results = {}
    for backend in ("fsdp", "veomni", "veomni_bypass"):
        linear = torch.nn.Linear(6, 1, bias=False, dtype=torch.float32)
        with torch.no_grad():
            linear.weight.copy_(base_weight)
        engine = _make_fsdp_engine(linear) if backend == "fsdp" else _make_veomni_engine(linear)
        weights = None if backend == "veomni_bypass" else rollout_is_weights.clone()
        batch = _build_batch(
            features=step_features.clone(),
            old_log_probs=old_log_probs.clone(),
            advantages=advantages.clone(),
            rollout_is_weights=weights,
            micro_batch_size=2,
        )
        batch["valid_trajectory"] = valid_trajectory.clone()
        masks = []
        output = engine.forward_backward_batch(batch, loss_function=loss_function, forward_only=False)
        expected = valid_trajectory.view(2, 2).repeat_interleave(step_features.size(1), dim=0)
        torch.testing.assert_close(torch.stack(masks), expected)
        results[backend] = (output["loss"], linear.weight.grad.detach().clone())

    fsdp_losses, fsdp_grad = results["fsdp"]
    veomni_losses, veomni_grad = results["veomni"]
    bypass_losses, bypass_grad = results["veomni_bypass"]

    torch.testing.assert_close(torch.tensor(veomni_losses), torch.tensor(fsdp_losses), rtol=0, atol=0)
    torch.testing.assert_close(veomni_grad, fsdp_grad, rtol=0, atol=0)
    assert not torch.allclose(torch.tensor(veomni_losses), torch.tensor(bypass_losses))
    assert not torch.allclose(veomni_grad, bypass_grad)


def test_forward_step_omits_rollout_is_weights_when_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    linear = torch.nn.Linear(4, 1, bias=False, dtype=torch.float32)
    engine = _make_veomni_engine(linear)
    monkeypatch.setattr(veomni_impl, "forward_and_sample_previous_step", _fake_forward_and_sample)

    seen_keys: list[set[str]] = []

    def capture_loss(*, model_output, data, dp_group):
        del dp_group
        seen_keys.append(set(data.keys()))
        return model_output["log_probs"].mean(), {}

    micro_batch = _build_batch(
        features=torch.ones((2, 2, 4), dtype=torch.float32),
        old_log_probs=torch.zeros((2, 2), dtype=torch.float32),
        advantages=torch.ones((2, 2), dtype=torch.float32),
        rollout_is_weights=None,
    )
    engine.forward_step(micro_batch, loss_function=capture_loss, forward_only=False, step=1)
    assert seen_keys == [{"old_log_probs", "advantages", "gradient_accumulation_steps", "sp_size"}]
