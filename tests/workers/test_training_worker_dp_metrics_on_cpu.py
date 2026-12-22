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
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.utils.profiler import DistProfiler
from verl.utils.py_functional import append_to_dict

from verl_omni.workers.engine_workers import TrainingWorker, _aggregate_dp_metrics, _prepare_loss_batch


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


def test_prepare_loss_batch_without_hook() -> None:
    data = TensorDict({"sample_id": torch.arange(2)}, batch_size=[2])

    def loss() -> None:
        pytest.fail("batch preparation called the loss")

    _prepare_loss_batch(partial(loss), data, None, "cpu")
    _prepare_loss_batch(None, data, None, "cpu")
    assert list(data.keys()) == ["sample_id"]


@pytest.fixture
def worker():
    worker = object.__new__(TrainingWorker)
    worker.engine = SimpleNamespace(
        get_data_parallel_size=lambda: 2,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_group=Mock(return_value=object()),
        train_mode=lambda **kwargs: nullcontext(),
        eval_mode=lambda **kwargs: nullcontext(),
        is_mp_src_rank_with_outputs=lambda: True,
        train_batch=Mock(),
        infer_batch=Mock(),
        lr_scheduler_step=lambda: None,
    )
    worker.engine_config = SimpleNamespace(
        forward_only=False,
        use_dynamic_bsz=False,
        max_token_len_per_gpu=64,
        micro_batch_size_per_gpu=1,
        infer_max_token_len_per_gpu=64,
        infer_micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.model_config = {}
    worker.flops_counter = None
    worker.device_name = "cpu"
    worker.profiler = DistProfiler(rank=0)
    worker._postprocess_output = lambda output, **kwargs: tu.get_tensordict(
        tensor_dict={}, non_tensor_dict={"metrics": output["metrics"]}
    )
    return worker


@pytest.mark.parametrize("entry_point", ["train_mini_batch", "infer_batch"])
def test_worker_prepares_loss_before_micro_batch_split(worker, entry_point: str) -> None:
    prepared = []

    def loss(data, offset):
        return int(data["sample_id"].item()) + offset

    def prepare_batch(data, dp_group, device):
        assert dp_group is worker.engine.get_data_parallel_group.return_value
        assert device == "cpu"
        sample_ids = tuple(data["sample_id"].tolist())
        prepared.append(sample_ids)
        tu.assign_non_tensor(data, prepared_ids=sample_ids)

    def run_batch(data, loss_function):
        assert loss_function is worker.loss_fn
        assert data["prepared_ids"] == tuple(data["sample_id"].tolist())
        scores = []
        for micro_batch in tu.make_iterator(data, mini_batch_size=1, epochs=1, seed=0, dataloader_kwargs={}):
            assert micro_batch["prepared_ids"] == data["prepared_ids"]
            scores.append(loss_function(micro_batch))
        return {"model_output": {}, "metrics": {"score": scores}}

    loss.prepare_batch = prepare_batch
    worker.loss_fn = partial(loss, offset=1)
    worker.engine.train_batch.side_effect = run_batch
    worker.engine.infer_batch.side_effect = run_batch
    data = TensorDict({"sample_id": torch.arange(4)}, batch_size=[4])
    tu.assign_non_tensor(data, num_mini_batch=2)

    output = getattr(worker, entry_point)(data)

    assert tu.get(output, "metrics")["score"] == [1, 2, 3, 4]
    assert prepared == ([(0, 1), (2, 3)] if entry_point == "train_mini_batch" else [(0, 1, 2, 3)])


def test_infer_batch_skips_preparation_without_loss(worker) -> None:
    worker.loss_fn = Mock()
    worker.engine.infer_batch.return_value = {"metrics": {}}
    data = TensorDict({"sample_id": torch.arange(2)}, batch_size=[2])
    tu.assign_non_tensor(data, compute_loss=False)

    worker.infer_batch(data)

    worker.engine.infer_batch.assert_called_once_with(data, loss_function=None)
    worker.loss_fn.prepare_batch.assert_not_called()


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
