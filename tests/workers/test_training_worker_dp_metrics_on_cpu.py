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
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.profiler import DistProfiler
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, _aggregate_dp_metrics


def _rank_metric(values: tuple[float, ...], aggregation: AggregationType) -> Metric:
    metrics = {}
    for value in values:
        append_to_dict(metrics, {"metric": Metric(value=value, aggregation=aggregation)})
    return metrics["metric"]


@pytest.mark.parametrize(
    ("aggregation", "ragged_expected"),
    [
        (AggregationType.SUM, 4.5),
        (AggregationType.MEAN, 3.0),
        (AggregationType.MIN, 1.0),
        (AggregationType.MAX, 5.0),
    ],
)
def test_dp_metric_aggregation_equal_and_ragged_lengths(aggregation: AggregationType, ragged_expected: float) -> None:
    metrics = [_rank_metric((1.0, 3.0), aggregation), _rank_metric((5.0, 7.0), aggregation)]
    assert _aggregate_dp_metrics(metrics, dp_size=2) == Metric.aggregate_dp(metrics)
    metrics[1] = _rank_metric((5.0,), aggregation)
    assert _aggregate_dp_metrics(metrics, dp_size=2) == ragged_expected


@pytest.fixture
def worker():
    worker = object.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(
        get_data_parallel_size=lambda: 2,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_group=Mock(return_value=object()),
        train_mode=lambda **kwargs: nullcontext(),
        is_mp_src_rank_with_outputs=lambda: True,
        train_batch=Mock(),
        lr_scheduler_step=lambda: None,
    )
    worker.engine_config = SimpleNamespace(
        forward_only=False,
        use_dynamic_bsz=False,
        max_token_len_per_gpu=64,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.model_config = {}
    worker.flops_counter = None
    worker.device_name = "cpu"
    worker.prepare_batch_fn = None
    worker.profiler = DistProfiler(rank=0)
    worker._postprocess_output = lambda output, **kwargs: tu.get_tensordict(
        tensor_dict={}, non_tensor_dict={"metrics": output["metrics"]}
    )
    return worker


def test_train_mini_batch_prepares_loss_before_micro_batch_split(worker) -> None:
    prepared = []
    loss = Mock()

    def prepare_batch(data, *, dp_group, dp_size):
        assert dp_group is worker.engine.get_data_parallel_group.return_value
        assert dp_size == 2
        sample_ids = tuple(data["sample_id"].tolist())
        prepared.append(sample_ids)
        return {"sample_ids": sample_ids}

    def run_batch(batch, loss_function):
        assert loss_function is loss
        batch_info = tu.get_non_tensor_data(batch, "loss_batch_info", None)
        assert batch_info == {"sample_ids": tuple(batch["sample_id"].tolist())}
        micro_batches, _ = prepare_micro_batches(batch)
        assert len(micro_batches) == 2
        for micro_batch in micro_batches:
            assert tu.get_non_tensor_data(micro_batch, "loss_batch_info", None) == batch_info
        return {"model_output": {}, "metrics": {}}

    worker.set_loss_fn(loss, prepare_batch_fn=prepare_batch)
    worker.engine.train_batch.side_effect = run_batch
    data = TensorDict({"sample_id": torch.arange(4)}, batch_size=[4])
    tu.assign_non_tensor(data, num_mini_batch=2)

    worker.train_mini_batch(data)

    assert prepared == [(0, 1), (2, 3)]
    assert worker.engine.train_batch.call_count == 2


def test_set_loss_fn_without_prepare_batch_fn_clears_hook(worker) -> None:
    prepare_batch = Mock(return_value={"count": 2})
    worker.set_loss_fn(Mock(), prepare_batch_fn=prepare_batch)
    loss = Mock()
    worker.set_loss_fn(loss)
    worker.engine.train_batch.return_value = {"model_output": {}, "metrics": {}}
    data = TensorDict({"sample_id": torch.arange(2)}, batch_size=[2])

    worker.train_batch(data)

    assert worker.prepare_batch_fn is None
    prepare_batch.assert_not_called()
    worker.engine.train_batch.assert_called_once_with(data, loss_function=loss)
    assert tu.get_non_tensor_data(data, "loss_batch_info", None) is None


def test_actor_set_loss_fn_forwards_prepare_batch_fn() -> None:
    worker = object.__new__(ActorRolloutRefWorker)
    worker.actor = Mock()
    loss = Mock()
    prepare_batch = Mock()

    worker.set_loss_fn(loss, prepare_batch_fn=prepare_batch)

    worker.actor.set_loss_fn.assert_called_once_with(loss_fn=loss, prepare_batch_fn=prepare_batch)


def test_train_mini_batch_aggregates_ragged_dp_metrics(worker) -> None:
    def loss():
        pass

    worker.loss_fn = loss
    worker.engine.train_batch.return_value = {
        "model_output": {},
        "metrics": {
            "sum": [_rank_metric((1.0, 3.0), AggregationType.SUM)],
            "mean": [_rank_metric((1.0, 3.0), AggregationType.MEAN), _rank_metric((5.0,), AggregationType.MEAN)],
            "min": [_rank_metric((1.0, 3.0), AggregationType.MIN), _rank_metric((5.0,), AggregationType.MIN)],
            "max": [_rank_metric((1.0, 3.0), AggregationType.MAX), _rank_metric((5.0,), AggregationType.MAX)],
            "flat": [1.0, 2.0],
            "nested": [[1.0, 2.0], [3.0]],
            "empty": [],
        },
    }
    data = TensorDict({"sample_id": torch.arange(2)}, batch_size=[2])
    tu.assign_non_tensor(data, num_mini_batch=1)

    output = worker.train_mini_batch(data)

    assert tu.get(output, "metrics") == {
        "sum": [2.0],
        "mean": [3.0],
        "min": [1.0],
        "max": [5.0],
        "flat": [1.0, 2.0],
        "nested": [1.0, 2.0, 3.0],
        "empty": [],
    }
