# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Test the one-update output contract without importing a Megatron engine."""

from contextlib import nullcontext
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.profiler import DistProfiler
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.workers.engine_workers import TrainingWorker


@pytest.fixture
def worker():
    worker = object.__new__(TrainingWorker)
    worker.config = None
    worker.device_name = "cpu"
    worker.flops_counter = None
    worker.model_config = {}
    worker.engine_config = SimpleNamespace(
        forward_only=False,
        use_dynamic_bsz=False,
        max_token_len_per_gpu=None,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.set_loss_fn(Mock())
    worker.profiler = DistProfiler(rank=0)
    worker.engine = SimpleNamespace(
        get_data_parallel_group=lambda: None,
        get_data_parallel_size=lambda: 1,
        get_data_parallel_rank=lambda: 0,
        is_mp_src_rank_with_outputs=lambda: True,
        lr_scheduler_step=Mock(return_value=0.1),
        supports_training_model_output=True,
        train_mode=lambda **kwargs: nullcontext(),
    )

    def train_batch(batch, loss_function):
        assert loss_function is worker.loss_fn
        return {"loss": [1.0], "metrics": {}, "model_output": {"log_probs": batch["rows"], "hidden": batch["rows"]}}

    worker.engine.train_batch = Mock(side_effect=train_batch)
    return worker


@pytest.mark.parametrize("entrypoint", ["train_mini_batch", "train_batch", "infer_batch"])
def test_positions_are_token_aligned_before_iteration_or_engine_call(worker, monkeypatch, entrypoint):
    tokens = torch.nested.as_nested_tensor([torch.arange(5), torch.arange(5)], layout=torch.jagged)
    positions = torch.arange(30).reshape(2, 3, 5)
    batch = TensorDict(
        {"input_ids": tokens, "position_ids": torch.nested.as_nested_tensor(list(positions), layout=torch.jagged)},
        batch_size=[2],
    )
    received = []

    def capture(data, **kwargs):
        received.append(data["position_ids"])
        return []

    worker.engine.is_mp_src_rank_with_outputs = lambda: False
    if entrypoint == "train_mini_batch":
        tu.assign_non_tensor(batch, mini_batch_size=1)
        monkeypatch.setattr(tu, "make_iterator", capture)
    elif entrypoint == "infer_batch":
        worker.engine_config.infer_max_token_len_per_gpu = None
        worker.engine_config.infer_micro_batch_size_per_gpu = 1
        worker.engine.eval_mode = lambda **kwargs: nullcontext()
        worker.engine.infer_batch = capture
    else:
        worker.engine.train_batch = capture

    unwrap(getattr(TrainingWorker, entrypoint))(worker, batch)
    (aligned,) = received
    torch.testing.assert_close(aligned.offsets(), tokens.offsets())
    torch.testing.assert_close(aligned.values(), torch.cat(positions.unbind(), dim=1))


@pytest.mark.parametrize("return_model_output", [False, True])
def test_train_mini_batch_outputs_and_metrics(worker, return_model_output):
    rows = torch.tensor([3.0, 1.0, 4.0])
    batch = TensorDict({"rows": rows}, batch_size=[3])
    tu.assign_non_tensor(batch, mini_batch_size=3, return_model_output=return_model_output)

    output = unwrap(TrainingWorker.train_mini_batch)(worker, batch)

    worker.engine.train_batch.assert_called_once()
    worker.engine.lr_scheduler_step.assert_called_once()
    assert output["metrics"] == {"loss": [1.0], "lr": [0.1]}
    assert "hidden" not in output
    if return_model_output:
        torch.testing.assert_close(output["log_probs"], rows)
        assert not output["log_probs"].requires_grad
    else:
        assert set(output.keys()) == {"metrics"}


@pytest.mark.parametrize(
    "settings",
    [{"epochs": 2}, {"dataloader_kwargs": {"shuffle": True}}, {"mini_batch_size": 1}],
)
def test_reject_ambiguous_output_before_update(worker, settings):
    batch = TensorDict({"rows": torch.arange(3)}, batch_size=[3])
    tu.assign_non_tensor(batch, **({"mini_batch_size": 3, "return_model_output": True} | settings))

    with pytest.raises(ValueError, match="one sequential optimizer batch"):
        unwrap(TrainingWorker.train_mini_batch)(worker, batch)
    worker.engine.train_batch.assert_not_called()


def test_reject_engine_without_detached_outputs_before_update(worker):
    worker.engine.supports_training_model_output = False
    batch = TensorDict({"rows": torch.arange(3)}, batch_size=[3])
    tu.assign_non_tensor(batch, mini_batch_size=3, return_model_output=True)

    with pytest.raises(ValueError, match="does not support returning detached"):
        unwrap(TrainingWorker.train_mini_batch)(worker, batch)
    worker.engine.train_batch.assert_not_called()
