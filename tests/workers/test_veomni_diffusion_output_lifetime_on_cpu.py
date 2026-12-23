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
"""Exercise VeOmniDiffusionEngine output lifetime through train_batch and infer_batch."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

pytest.importorskip("veomni")
import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl  # noqa: E402


def _make_engine(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(veomni_impl, "use_parallel_state", lambda _ps: nullcontext())
    monkeypatch.setattr(veomni_impl, "get_device_id", lambda: torch.device("cpu"))

    def prepare_micro_batches(data, dp_group, same_micro_num_in_dp):
        assert dp_group is None
        assert same_micro_num_in_dp
        assert tu.get_non_tensor_data(data, "use_dynamic_bsz", default=None) is False
        assert tu.get_non_tensor_data(data, "sp_size", default=None) == 1
        return list(data.split(tu.get_non_tensor_data(data, "micro_batch_size_per_gpu", default=None), dim=0)), None

    monkeypatch.setattr(veomni_impl, "prepare_micro_batches", prepare_micro_batches)

    engine = object.__new__(veomni_impl.VeOmniDiffusionEngine)
    engine.ulysses_sequence_parallel_size = 1
    engine._parallel_state = SimpleNamespace(dp_group=None, sp_enabled=False, sp_rank=0)
    engine.module = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    with torch.no_grad():
        engine.module.weight.copy_(torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float64))
    engine.optimizer = torch.optim.SGD(engine.module.parameters(), lr=0.01)
    engine.optimizer_config = SimpleNamespace(clip_grad=1000.0)
    observed = SimpleNamespace(refs=[], live_before_step=[], calls=[], backward_calls=0)

    def forward_step(micro_batch, loss_function, forward_only, step):
        observed.live_before_step.append(sum(ref() is not None for ref in observed.refs))
        observed.calls.append((micro_batch["sample_id"].tolist(), step, torch.is_grad_enabled()))
        prev_sample_mean = engine.module(micro_batch["features"] + step)
        log_probs = prev_sample_mean.mean(dim=-1)
        model_output = {
            "log_probs": log_probs,
            "prev_sample_mean": prev_sample_mean,
            "std_dev_t": torch.ones_like(log_probs),
            "sqrt_dt": torch.ones_like(log_probs),
        }
        output_refs = (weakref.ref(log_probs), weakref.ref(prev_sample_mean))
        observed.refs.extend(output_refs)

        if loss_function is None:
            assert forward_only
            loss = prev_sample_mean.new_tensor(1.0)
            metrics = {}
        else:
            loss, metrics = loss_function(model_output, micro_batch)

        if loss.requires_grad:

            def check_backward(gradient):
                assert all(ref() is not None for ref in output_refs)
                observed.backward_calls += 1
                return gradient

            loss.register_hook(check_backward)

        return loss, {"model_output": model_output, "loss": loss.detach().item(), "metrics": metrics}

    engine.forward_step = forward_step
    return engine, observed


def _batch(num_steps: int, micro_batch_size: int, return_model_output: bool | None = None) -> TensorDict:
    batch = TensorDict(
        {
            "features": torch.arange(12, dtype=torch.float64).reshape(6, 2) / 10,
            "sample_id": torch.arange(6),
            "all_timesteps": torch.arange(num_steps).expand(6, -1),
        },
        batch_size=[6],
    )
    tu.assign_non_tensor(batch, micro_batch_size_per_gpu=micro_batch_size)
    if return_model_output is not None:
        tu.assign_non_tensor(batch, return_model_output=return_model_output)
    return batch


def _loss(model_output, data):
    loss = (model_output["prev_sample_mean"] - 1).square().mean()
    loss = loss / tu.get_non_tensor_data(data, "gradient_accumulation_steps", default=None)
    return loss, {"objective": loss.detach().item()}


@pytest.mark.parametrize("num_steps", [1, 4])
@pytest.mark.parametrize("micro_batch_size", [2, 6])
@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("return_model_output", [None, False, True])
def test_output_retention_contract(
    monkeypatch: pytest.MonkeyPatch,
    num_steps: int,
    micro_batch_size: int,
    forward_only: bool,
    return_model_output: bool | None,
) -> None:
    engine, observed = _make_engine(monkeypatch)
    batch = _batch(num_steps, micro_batch_size, return_model_output)
    initial_weight = engine.module.weight.detach().clone()

    if forward_only:
        output = engine.infer_batch(batch, loss_function=_loss)
    else:
        output = engine.train_batch(batch, loss_function=_loss)

    num_micro_batches = 6 // micro_batch_size
    num_calls = num_micro_batches * num_steps
    assert observed.calls == [
        (list(range(start, start + micro_batch_size)), step, not forward_only)
        for start in range(0, 6, micro_batch_size)
        for step in range(num_steps)
    ]
    assert observed.backward_calls == (0 if forward_only else num_calls)
    assert len(output["loss"]) == num_micro_batches
    assert all(len(losses) == num_steps for losses in output["loss"])
    assert output["metrics"]["objective"] == [loss for losses in output["loss"] for loss in losses]

    keep_outputs = forward_only or return_model_output is True
    assert observed.live_before_step == [2 * index if keep_outputs else 0 for index in range(num_calls)]
    # Postprocessing creates new stacked tensors; no per-step tensor should survive it.
    assert all(ref() is None for ref in observed.refs)

    if keep_outputs:
        expected_mean = torch.cat(
            [
                torch.stack(
                    [torch.nn.functional.linear(features + step, initial_weight) for step in range(num_steps)],
                    dim=1,
                )
                for features in batch["features"].split(micro_batch_size)
            ],
            dim=0,
        )
        torch.testing.assert_close(output["model_output"]["prev_sample_mean"], expected_mean, rtol=0, atol=0)
        torch.testing.assert_close(output["model_output"]["log_probs"], expected_mean.mean(dim=-1), rtol=0, atol=0)
    else:
        assert output["model_output"] == {}
    if forward_only:
        assert engine.module.weight.grad is None
        torch.testing.assert_close(engine.module.weight, initial_weight, rtol=0, atol=0)


def test_training_update_matches_retained_outputs_across_repeated_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    optimized, _ = _make_engine(monkeypatch)
    reference, _ = _make_engine(monkeypatch)

    for _ in range(2):
        previous_weight = optimized.module.weight.detach().clone()
        actual = optimized.train_batch(_batch(4, 2), loss_function=_loss)
        expected = reference.train_batch(_batch(4, 2, True), loss_function=_loss)

        assert actual["model_output"] == {}
        assert expected["model_output"]
        assert actual["loss"] == expected["loss"]
        assert actual["metrics"] == expected["metrics"]
        torch.testing.assert_close(optimized.module.weight.grad, reference.module.weight.grad, rtol=0, atol=0)
        torch.testing.assert_close(optimized.module.weight, reference.module.weight, rtol=0, atol=0)
        assert not torch.equal(optimized.module.weight, previous_weight)


def test_inference_without_loss_preserves_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    engine, observed = _make_engine(monkeypatch)
    output = engine.infer_batch(_batch(3, 2))

    assert output["model_output"]["prev_sample_mean"].shape == (6, 3, 2)
    assert output["loss"] == [[1.0] * 3] * 3
    assert output["metrics"] == {}
    assert observed.backward_calls == 0
    assert engine.module.weight.grad is None
