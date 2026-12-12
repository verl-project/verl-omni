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
"""CPU tests for omni distillation loss dispatch and DP aggregation."""

import math
import time
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tensordict import NonTensorData, NonTensorStack, TensorDict
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig

from verl_omni.trainer.distillation.losses import (
    _clone_data_with_response_mask,
    _get_non_tensor_value,
    attach_self_distillation_batch_stats,
    count_self_distillation_targets,
    omni_distillation_ppo_loss,
)
from verl_omni.workers.config.omni.distillation import (
    HIDDEN_STATE_LOSS_MODES,
    OmniDistillationConfig,
    OmniDistillationLossConfig,
    SelfDistillationConfig,
)
from verl_omni.workers.engine_workers import (
    DistProfiler,
    TrainingWorker,
    _aggregate_dp_metrics,
    append_to_dict,
    tu,
)


class _LossConfig:
    def __init__(self, loss_mode="nitrobrew", use_policy_gradient=False, use_hidden_states=True, topk=True):
        self.loss_mode = loss_mode
        self.use_policy_gradient = use_policy_gradient
        self.loss_settings = type("S", (), {"use_topk": topk, "use_hidden_states": use_hidden_states})()


class _DistillConfig:
    def __init__(self, loss_mode="nitrobrew"):
        self.distillation_loss = _LossConfig(loss_mode=loss_mode)


class TestLogitsProcessorDispatch:
    def test_nitrobrew_goes_to_kernel(self, monkeypatch):
        called = {}

        def fake_multi_kl(
            student_logits=None,
            teacher_hidden_states=None,
            teacher_key_ids=None,
            teacher_unembeds=None,
            config=None,
            data_format=None,
        ):
            called["called"] = True
            assert student_logits.shape == (1, 4, 32)
            assert teacher_key_ids.shape[0] == 4
            assert set(teacher_unembeds.keys()) == {0}
            return {"distillation_losses": torch.zeros(1, 4)}

        monkeypatch.setattr("verl_omni.trainer.distillation.losses.compute_nitrobrew_multi_kl", fake_multi_kl)

        hidden = torch.randn(1, 4, 8)
        student_logits = torch.randn(1, 4, 32)
        data = TensorDict(
            {
                "teacher_hidden_states": hidden,
                "teacher_unembeds": NonTensorData({"t0": torch.randn(32, 8)}),
                "teacher_key_to_id": NonTensorData({"t0": 0}),
            },
            batch_size=[1],
        )

        out = omni_distillation_ppo_loss(
            config=None,
            distillation_config=_DistillConfig("nitrobrew"),
            data=data,
            student_logits=student_logits,
            data_format="thd",
        )
        assert called["called"]
        assert "distillation_losses" in out

    def test_estimator_mode_delegates(self, monkeypatch):
        """non-hidden loss_mode must fall through to verl's distillation_ppo_loss."""

        # provide a stub to prove delegation
        def fake_verl_ppo_loss(config, distillation_config, model_output, data, dp_group, student_logits, data_format):
            return "DELEGATED"

        monkeypatch.setattr("verl_omni.trainer.distillation.losses.distillation_ppo_loss", fake_verl_ppo_loss)
        out = omni_distillation_ppo_loss(
            config=None,
            distillation_config=_DistillConfig("kl"),
            student_logits=torch.randn(1, 2, 4),
            data_format="thd",
        )
        assert out == "DELEGATED"


class TestSingleTeacherRouting:
    def test_zero_key_ids_with_single_teacher(self):
        from verl_omni.trainer.distillation.losses import _per_token_teacher_key_ids

        hidden = torch.randn(1, 4, 8)
        data = TensorDict({"teacher_hidden_states": hidden}, batch_size=[1])
        ids = _per_token_teacher_key_ids(data, hidden, {"t0": 0})
        assert ids.shape[0] == 4
        assert torch.all(ids == 0)

    def test_single_teacher_ignores_teacher_key(self):
        from verl_omni.trainer.distillation.losses import _per_token_teacher_key_ids

        hidden = torch.randn(1, 4, 8)
        data = TensorDict({"teacher_hidden_states": hidden, "teacher_key": NonTensorStack("t1")}, batch_size=[1])
        ids = _per_token_teacher_key_ids(data, hidden, {"t0": 0})
        assert torch.all(ids == 0)


class TestMultiTeacherRouting:
    def _ids(self, data, hidden, key_to_id):
        from verl_omni.trainer.distillation.losses import _per_token_teacher_key_ids

        return _per_token_teacher_key_ids(data, hidden, key_to_id)

    def test_nested_hidden_expands_over_jagged_offsets(self):
        hidden = torch.nested.nested_tensor([torch.randn(3, 8), torch.randn(2, 8)])
        data = TensorDict({"teacher_hidden_states": hidden, "teacher_key": NonTensorStack("a", "b")}, batch_size=[2])
        ids = self._ids(data, hidden, {"a": 0, "b": 1})
        assert ids.tolist() == [0, 0, 0, 1, 1]

    def test_flat_hidden_repeats_over_seq_axis(self):
        hidden = torch.randn(2, 2, 8)
        data = TensorDict({"teacher_hidden_states": hidden, "teacher_key": NonTensorStack("a", "b")}, batch_size=[2])
        ids = self._ids(data, hidden, {"a": 0, "b": 1})
        assert ids.tolist() == [0, 0, 1, 1]

    def test_unknown_teacher_key_raises(self):
        hidden = torch.randn(1, 4, 8)
        data = TensorDict({"teacher_hidden_states": hidden, "teacher_key": NonTensorStack("t9")}, batch_size=[1])
        with pytest.raises(ValueError, match="no id mapping"):
            self._ids(data, hidden, {"a": 0, "b": 1})

    def test_missing_teacher_key_falls_back_to_id_zero(self):
        hidden = torch.randn(1, 4, 8)
        data = TensorDict({"teacher_hidden_states": hidden}, batch_size=[1])
        ids = self._ids(data, hidden, {"a": 0, "b": 1})
        assert torch.all(ids == 0)

    def test_dispatch_resolves_ids_through_key_to_id(self, monkeypatch):
        """The logits-processor dispatch maps teacher_key strings to unembed ids."""
        from verl_omni.trainer.distillation.losses import omni_distillation_ppo_loss

        received = {}

        def fake_multi_kl(
            student_logits=None,
            teacher_hidden_states=None,
            teacher_key_ids=None,
            teacher_unembeds=None,
            config=None,
            data_format=None,
        ):
            received["key_ids"] = teacher_key_ids
            received["unembeds"] = teacher_unembeds
            return {"distillation_losses": torch.zeros(1, 4)}

        monkeypatch.setattr("verl_omni.trainer.distillation.losses.compute_nitrobrew_multi_kl", fake_multi_kl)

        hidden = torch.nested.nested_tensor([torch.randn(2, 8), torch.randn(2, 8)])
        student_logits = torch.randn(1, 4, 32)
        data = TensorDict(
            {
                "teacher_hidden_states": hidden,
                "teacher_unembeds": NonTensorData({"a": torch.randn(32, 8), "b": torch.randn(32, 8)}),
                "teacher_key_to_id": NonTensorData({"a": 0, "b": 1}),
                "teacher_key": NonTensorStack("a", "b"),
            },
            batch_size=[2],
        )

        out = omni_distillation_ppo_loss(
            config=None,
            distillation_config=_DistillConfig("nitrobrew"),
            data=data,
            student_logits=student_logits,
            data_format="thd",
        )
        assert received["key_ids"].tolist() == [0, 0, 1, 1]
        assert set(received["unembeds"].keys()) == {0, 1}
        assert "distillation_losses" in out


class TestAggregateRegistered:
    def test_nitrobrew_in_verl_registry(self):
        """importing the module must register nitrobrew aggregate into verl's registry."""
        from verl.trainer.distillation.losses import get_distillation_loss_fn, get_distillation_loss_settings

        for mode in HIDDEN_STATE_LOSS_MODES:
            fn = get_distillation_loss_fn(mode)
            settings = get_distillation_loss_settings(mode)
            assert callable(fn)
            assert set(settings.names) == set(HIDDEN_STATE_LOSS_MODES)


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


def test_dp_metric_aggregation_rejects_invalid_inputs() -> None:
    metric = _rank_metric((1.0,), AggregationType.SUM)
    with pytest.raises(ValueError):
        _aggregate_dp_metrics([], dp_size=2)
    with pytest.raises(ValueError):
        _aggregate_dp_metrics([metric], dp_size=0)
    with pytest.raises(ValueError):
        _aggregate_dp_metrics([metric, _rank_metric((1.0,), AggregationType.MEAN)], dp_size=2)
    metric.values.clear()
    with pytest.raises(ValueError):
        _aggregate_dp_metrics([metric], dp_size=2)


def _jagged(pieces: list[torch.Tensor]) -> torch.Tensor:
    return torch.nested.as_nested_tensor(pieces, layout=torch.jagged)


@pytest.mark.parametrize("nested", [False, True])
def test_count_self_distillation_targets(nested: bool) -> None:
    responses = [torch.tensor([1, 1, 0]), torch.tensor([1, 1]), torch.tensor([0])]
    samples = [torch.tensor([True, False, True]), torch.tensor([True, True]), torch.tensor([True])]
    if nested:
        response_mask, sample_mask = _jagged(responses), _jagged(samples)
    else:
        response_mask = torch.nn.utils.rnn.pad_sequence(responses, batch_first=True)
        sample_mask = torch.nn.utils.rnn.pad_sequence(samples, batch_first=True)
    assert count_self_distillation_targets(response_mask, sample_mask) == (3, 2)
    assert count_self_distillation_targets(response_mask, torch.tensor([True, False, True])) == (2, 1)
    data = _make_self_distill_batch((2, 1, 0), (True,) * 4)
    data["response_mask"] = _jagged(responses)
    data["self_distill_mask"] = sample_mask
    tu.assign_non_tensor(data, batch_num_tokens=4, global_batch_size=2)
    attach_self_distillation_batch_stats(data, None, "cpu")
    assert data["self_distill_batch_num_tokens"] == 3
    assert data["self_distill_global_batch_size"] == 2
    actor, distillation = _self_distill_configs("kl", "seq-mean-token-mean", False, False)
    log_probs = torch.full((4, 5), -1.0, requires_grad=True)
    loss, metrics = omni_distillation_ppo_loss(
        actor, distillation, _self_distill_model_output(data, log_probs, "kl"), data
    )
    assert metrics["self_distillation/distilled_tokens"].aggregate() == 3.0
    loss.backward()
    assert torch.isfinite(log_probs.grad).all()
    assert torch.count_nonzero(log_probs.grad[0]) == 0
    assert torch.count_nonzero(log_probs.grad[1]) == 2
    assert torch.count_nonzero(log_probs.grad[2]) == 1
    batch = next(iter(tu.make_iterator(data, mini_batch_size=1, epochs=1, seed=0, dataloader_kwargs={})))
    assert (batch["self_distill_batch_num_tokens"], batch["self_distill_global_batch_size"]) == (3, 2)
    attach_self_distillation_batch_stats(batch, None, "cpu")
    assert (batch["self_distill_batch_num_tokens"], batch["self_distill_global_batch_size"]) == (1, 1)
    assert (data["self_distill_batch_num_tokens"], data["self_distill_global_batch_size"]) == (3, 2)
    data["self_distill_mask"] = torch.zeros(3, dtype=torch.bool)
    attach_self_distillation_batch_stats(data, None, "cpu")
    assert data["self_distill_batch_num_tokens"] == data["self_distill_global_batch_size"] == 0


@pytest.mark.parametrize("tensordict", [False, True])
def test_subset_metadata_does_not_mutate_full_batch(tensordict: bool) -> None:
    data = {"response_mask": torch.ones(2, 3), "batch_num_tokens": 6, "global_batch_size": 2}
    if tensordict:
        data = TensorDict(
            {**data, "batch_num_tokens": NonTensorData(6), "global_batch_size": NonTensorData(2)},
            batch_size=[2],
        )
    assert _get_non_tensor_value(data, "batch_num_tokens") == 6
    assert _get_non_tensor_value(data, "dp_size", 1) == 1
    assert _get_non_tensor_value({"dp_size": NonTensorData(2)}, "dp_size") == 2
    cloned = _clone_data_with_response_mask(
        data, torch.tensor([[1, 1, 0], [0, 0, 0]]), batch_num_tokens=2, global_batch_size=1
    )
    assert cloned["batch_num_tokens"] == 2 and isinstance(cloned["batch_num_tokens"], int)
    assert cloned["global_batch_size"] == 1 and isinstance(cloned["global_batch_size"], int)
    assert data["batch_num_tokens"] == 6
    assert data["global_batch_size"] == 2
    assert data["response_mask"].sum().item() == 6


_RESPONSE_LENGTHS = (1, 2, 3, 2)
_INDICES = (0, 1, 2, 3)


def _self_distill_configs(
    loss_mode: str, loss_agg_mode: str, fallback_to_pg: bool, use_task_rewards: bool
) -> tuple[ActorConfig, OmniDistillationConfig]:
    actor = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_mini_batch_size=4,
        ppo_micro_batch_size_per_gpu=1,
        use_dynamic_bsz=False,
        loss_agg_mode=loss_agg_mode,
        loss_scale_factor=4.0,
        clip_ratio=0.75,
        clip_ratio_low=0.75,
        clip_ratio_high=0.75,
    )
    distillation = OmniDistillationConfig(
        enabled=True,
        distillation_loss=OmniDistillationLossConfig(
            loss_mode=loss_mode,
            use_policy_gradient=loss_mode == "kl",
            use_task_rewards=use_task_rewards,
            distillation_loss_coef=2.0,
        ),
        self_teacher=SelfDistillationConfig(
            enabled=True,
            mode="sdpo" if loss_mode == "kl" else "opsd",
            fallback_to_pg=fallback_to_pg,
        ),
    )
    return actor, distillation


def _make_self_distill_batch(
    indices: tuple[int, ...],
    sample_mask: tuple[bool, ...],
    *,
    dp_size: int = 1,
    full_indices: tuple[int, ...] | None = None,
    advantage: float = 2.0,
    old_log_prob: float = -1.0,
) -> TensorDict:
    full_indices = indices if full_indices is None else full_indices
    response_lens = [_RESPONSE_LENGTHS[i] for i in indices]
    seq_lens = [2 + length for length in response_lens]
    return TensorDict(
        {
            "sample_index": torch.tensor(indices),
            "prompts": _jagged([torch.ones(2, dtype=torch.long) for _ in indices]),
            "responses": _jagged([torch.ones(length, dtype=torch.long) for length in response_lens]),
            "response_mask": _jagged([torch.ones(length, dtype=torch.long) for length in response_lens]),
            "position_ids": _jagged([torch.arange(length) for length in seq_lens]),
            "old_log_probs": _jagged([torch.full((length,), old_log_prob) for length in response_lens]),
            "rollout_log_probs": _jagged([torch.full((length,), -3.0) for length in response_lens]),
            "advantages": _jagged([torch.full((length,), advantage) for length in response_lens]),
            "teacher_ids": _jagged([torch.ones((length, 1), dtype=torch.int32) for length in seq_lens]),
            "teacher_logprobs": _jagged(
                [torch.full((length, 1), -2.0 - i) for i, length in zip(indices, seq_lens, strict=True)]
            ),
            "self_distill_mask": torch.tensor([sample_mask[i] for i in indices]),
            "dp_size": NonTensorData(dp_size),
            "batch_num_tokens": NonTensorData(sum(_RESPONSE_LENGTHS[i] for i in full_indices)),
            "global_batch_size": NonTensorData(len(full_indices)),
        },
        batch_size=[len(indices)],
    )


def _self_distill_model_output(data: TensorDict, log_probs: torch.Tensor, loss_mode: str) -> dict[str, torch.Tensor]:
    indices = data["sample_index"].tolist()
    pieces = [log_probs[i, : 2 + _RESPONSE_LENGTHS[i]] for i in indices]
    output = {"log_probs": _jagged(pieces)}
    if loss_mode == "forward_kl_topk":
        output["distillation_losses"] = _jagged([piece + 2.0 + i for i, piece in zip(indices, pieces, strict=True)])
        output["student_mass"] = _jagged([piece.exp() for piece in pieces])
        output["teacher_mass"] = _jagged([torch.full_like(piece, 0.5) for piece in pieces])
    return output


@pytest.mark.parametrize("loss_agg_mode", ["token-mean", "seq-mean-token-mean"])
@pytest.mark.parametrize(("full_denominator", "subset_denominator"), [(None, 10), (4, 0)])
def test_subset_denominator_override_guards(
    loss_agg_mode: str, full_denominator: int | None, subset_denominator: int
) -> None:
    actor, distillation = _self_distill_configs("kl", loss_agg_mode, False, False)
    data = _make_self_distill_batch(_INDICES, (True, False, False, False))
    tu.assign_non_tensor(data, batch_num_tokens=full_denominator, global_batch_size=full_denominator)
    model_output = _self_distill_model_output(data, torch.full((4, 5), -1.0), "kl")
    reference, _ = omni_distillation_ppo_loss(actor, distillation, model_output, data)
    tu.assign_non_tensor(
        data, self_distill_batch_num_tokens=subset_denominator, self_distill_global_batch_size=subset_denominator
    )
    loss, _ = omni_distillation_ppo_loss(actor, distillation, model_output, data)
    torch.testing.assert_close(loss, reference)


def _assert_dp_metrics(rank: int, loss_mode: str, sample_mask: tuple[bool, ...], use_task_rewards: bool) -> None:
    actor, distillation = _self_distill_configs(loss_mode, "token-mean", True, use_task_rewards)
    group = dist.group.WORLD
    log_probs = torch.full((4, 5), -1.0, requires_grad=True)
    data = _make_self_distill_batch(
        _INDICES[rank * 2 : rank * 2 + 2],
        sample_mask,
        dp_size=2,
        full_indices=_INDICES,
        old_log_prob=-1.0 + math.log(2),
    )

    def run_batch(batch: TensorDict, loss_function) -> dict:
        rank_indices = [None, None]
        dist.all_gather_object(rank_indices, batch["sample_index"].tolist(), group=group)
        indices = [i for local_indices in rank_indices for i in local_indices]
        assert batch["self_distill_batch_num_tokens"] == sum(_RESPONSE_LENGTHS[i] for i in indices if sample_mask[i])
        assert batch["self_distill_global_batch_size"] == sum(sample_mask[i] for i in indices)
        tu.assign_non_tensor(
            batch, batch_num_tokens=sum(_RESPONSE_LENGTHS[i] for i in indices), global_batch_size=len(indices)
        )
        losses = []
        metrics = {}
        for micro_batch in tu.make_iterator(batch, mini_batch_size=1, epochs=1, seed=0, dataloader_kwargs={}):
            loss, micro_metrics = loss_function(
                model_output=_self_distill_model_output(micro_batch, log_probs, loss_mode),
                data=micro_batch,
                dp_group=group,
            )
            losses.append(loss.detach())
            append_to_dict(metrics, micro_metrics)
        metrics["flat_scalar"] = float(rank + 1)
        return {"model_output": {}, "loss": losses, "metrics": metrics}

    engine = SimpleNamespace(
        get_data_parallel_size=lambda: 1,  # Aggregation must use the process group size.
        get_data_parallel_rank=lambda: rank,
        get_data_parallel_group=lambda: group,
        train_mode=lambda **kwargs: nullcontext(),
        eval_mode=lambda **kwargs: nullcontext(),
        is_mp_src_rank_with_outputs=lambda: True,
        train_batch=run_batch,
        infer_batch=run_batch,
        lr_scheduler_step=lambda: None,
    )
    worker = SimpleNamespace(
        engine=engine,
        engine_config=SimpleNamespace(
            forward_only=False,
            use_dynamic_bsz=False,
            max_token_len_per_gpu=64,
            micro_batch_size_per_gpu=1,
            infer_max_token_len_per_gpu=64,
            infer_micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        model_config={},
        flops_counter=None,
        device_name="cpu",
        loss_fn=partial(omni_distillation_ppo_loss, config=actor, distillation_config=distillation),
        profiler=DistProfiler(rank=rank),
    )
    worker.train_batch = partial(TrainingWorker.train_batch, worker)
    worker._postprocess_output = partial(TrainingWorker._postprocess_output, worker)
    if rank == 0:
        tu.assign_non_tensor(data, self_distill_batch_num_tokens=99, self_distill_global_batch_size=99)
    train_data = data.clone(recurse=False)
    tu.assign_non_tensor(train_data, num_mini_batch=1)
    result = tu.get(TrainingWorker.train_mini_batch(worker, train_data), "metrics")
    infer_data = data.clone(recurse=False)
    tu.assign_non_tensor(infer_data, compute_loss=True)
    gathered = tu.get(TrainingWorker.infer_batch(worker, infer_data), "metrics")

    total_tokens = sum(_RESPONSE_LENGTHS)
    distilled_tokens = sum(_RESPONSE_LENGTHS[i] for i in _INDICES if sample_mask[i])
    fallback_tokens = 0 if use_task_rewards else total_tokens - distilled_tokens
    pg_tokens = total_tokens if use_task_rewards else fallback_tokens
    distill_loss = sum(_RESPONSE_LENGTHS[i] * (i + 1) for i in _INDICES if sample_mask[i]) / (
        distilled_tokens if use_task_rewards else total_tokens
    )
    if loss_mode == "kl":
        distill_loss *= max(0.5, 1 - distillation.distillation_loss.clip_ratio_low)
    expected = {
        "self_distillation/distilled_tokens": distilled_tokens,
        "self_distillation/fallback_tokens": fallback_tokens,
        "actor/pg_loss": -pg_tokens / total_tokens,
        "actor/old_logprobs_mismatch_count": pg_tokens,
        "actor/ppo_kl": math.log(2),
        "distillation/loss": distill_loss,
        "distillation/loss_min": 1.0,
        "distillation/loss_max": float(max(i + 1 for i, mask in enumerate(sample_mask) if mask)),
    }
    for key, value in expected.items():
        actual = _aggregate_dp_metrics(gathered[key], dp_size=2)
        assert actual == pytest.approx(value), (key, actual, value)
        assert result[key] == pytest.approx([value]), (key, result[key], value)
    assert result["flat_scalar"] == [1.0, 2.0], result["flat_scalar"]
    for key in ("self_distillation/distilled_tokens", "self_distillation/fallback_tokens"):
        before = [_rank_metric(tuple(v / 2 for v in metric.values), metric.aggregation) for metric in gathered[key]]
        assert Metric.aggregate_dp(before) == expected[key] / 2

    if sample_mask == (True, True, True, False):
        for key in ("distillation/loss_min", "distillation/loss_max"):
            assert [len(metric.values) for metric in gathered[key]] == [2, 1]
            with pytest.raises(ValueError, match="same number of values"):
                Metric.aggregate_dp(gathered[key])
        if not use_task_rewards:
            for key in ("actor/pg_loss", "actor/old_logprobs_mismatch_count"):
                assert len(gathered[key]) == 1
                assert Metric.aggregate_dp(gathered[key]) == pytest.approx(2 * expected[key])
    else:
        if not use_task_rewards:
            for key in ("actor/pg_loss", "actor/old_logprobs_mismatch_count"):
                assert [len(metric.values) for metric in gathered[key]] == [1, 2]
                with pytest.raises(ValueError, match="same number of values"):
                    Metric.aggregate_dp(gathered[key])
        assert len(gathered["distillation/loss_min"]) == len(gathered["distillation/loss_max"]) == 1

    if use_task_rewards:
        tu.assign_non_tensor(
            data,
            num_mini_batch=2,
            self_distill_batch_num_tokens=distilled_tokens,
            self_distill_global_batch_size=sum(sample_mask),
        )
        result = tu.get(TrainingWorker.train_mini_batch(worker, data), "metrics")
        assert sum(result["self_distillation/distilled_tokens"]) == distilled_tokens
        assert result["self_distillation/fallback_tokens"] == [0.0, 0.0]
        assert result["flat_scalar"] == [1.0, 2.0, 1.0, 2.0], result["flat_scalar"]


def _loss_and_grad(
    actor: ActorConfig,
    distillation: OmniDistillationConfig,
    sample_mask: tuple[bool, ...],
    *,
    indices: tuple[int, ...] = _INDICES,
    dp_group: dist.ProcessGroup | None = None,
    micro_batches: int = 1,
    advantage: float = 2.0,
    attach_stats: bool = True,
) -> torch.Tensor:
    dp_size = dist.get_world_size(dp_group) if dp_group is not None else 1
    rank = dist.get_rank(dp_group) if dp_group is not None else 0
    local_size = len(indices) // dp_size
    data = _make_self_distill_batch(
        indices[rank * local_size : (rank + 1) * local_size],
        sample_mask,
        dp_size=dp_size,
        full_indices=indices,
        advantage=advantage,
    )
    if attach_stats:
        attach_self_distillation_batch_stats(data, dp_group, "cpu")
        assert data["self_distill_batch_num_tokens"] == sum(_RESPONSE_LENGTHS[i] for i in indices if sample_mask[i])
        assert data["self_distill_global_batch_size"] == sum(sample_mask[i] for i in indices)

    log_probs = torch.full((4, 5), -1.0, requires_grad=True)
    total = torch.zeros(())
    for batch in tu.make_iterator(
        data, mini_batch_size=local_size // micro_batches, epochs=1, seed=0, dataloader_kwargs={}
    ):
        model_output = _self_distill_model_output(batch, log_probs, distillation.distillation_loss.loss_mode)
        loss, _ = omni_distillation_ppo_loss(actor, distillation, model_output, batch, dp_group)
        total += loss.detach()
        loss.backward()
    result = torch.cat((total.reshape(1), log_probs.grad.flatten()))
    if dp_group is not None:
        dist.all_reduce(result, op=dist.ReduceOp.SUM, group=dp_group)
    return result / dp_size


def _assert_subset_normalization(
    loss_mode: str, loss_agg_mode: str, fallback_to_pg: bool, use_task_rewards: bool
) -> None:
    actor, distillation = _self_distill_configs(loss_mode, loss_agg_mode, fallback_to_pg, use_task_rewards)
    sample_mask = (True, True, False, False)
    full = _loss_and_grad(actor, distillation, sample_mask)
    for group, micro_batches in ((None, 2), (dist.group.WORLD, 1), (dist.group.WORLD, 2)):
        split = _loss_and_grad(actor, distillation, sample_mask, dp_group=group, micro_batches=micro_batches)
        torch.testing.assert_close(split, full)

    distilled = _loss_and_grad(actor, distillation, sample_mask, indices=(0, 1), advantage=0.0)
    expected_distill_loss, expected_grad_norm = {
        "token-mean": (5 / 3, 1.0),
        "seq-mean-token-mean": (1.5, 1.0),
        "seq-mean-token-sum": (2.5, 1.5),
        "seq-mean-token-sum-norm": (2.5 / actor.loss_scale_factor, 1.5 / actor.loss_scale_factor),
    }[loss_agg_mode]
    if loss_mode == "kl":
        expected_grad_norm = expected_distill_loss
    coef = 2.0 if use_task_rewards else 1.0
    assert distilled[0].item() == pytest.approx(coef * expected_distill_loss)
    assert distilled[1:].abs().sum().item() == pytest.approx(coef * expected_grad_norm)
    mixed = _loss_and_grad(actor, distillation, sample_mask, advantage=0.0)
    ratio = 3 / 8 if loss_agg_mode == "token-mean" else 1 / 2
    before = _loss_and_grad(actor, distillation, sample_mask, advantage=0.0, attach_stats=False)
    torch.testing.assert_close(before, distilled * ratio)
    if use_task_rewards or not fallback_to_pg:
        torch.testing.assert_close(mixed, distilled)
    else:
        fallback = _loss_and_grad(actor, distillation, sample_mask, indices=(2, 3))
        torch.testing.assert_close(mixed, distilled * ratio)
        torch.testing.assert_close(full, distilled * ratio + fallback * (1 - ratio))


def _self_distillation_dp_worker(rank: int, init_method: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        for loss_mode in ("kl", "forward_kl_topk"):
            for mask in ((True, True, True, False), (True, False, False, False)):
                for use_task_rewards in (False, True):
                    _assert_dp_metrics(rank, loss_mode, mask, use_task_rewards)
            for loss_agg_mode in ("token-mean", "seq-mean-token-mean", "seq-mean-token-sum", "seq-mean-token-sum-norm"):
                for fallback_to_pg, use_task_rewards in ((True, False), (False, False), (True, True)):
                    _assert_subset_normalization(loss_mode, loss_agg_mode, fallback_to_pg, use_task_rewards)
            actor, distillation = _self_distill_configs(loss_mode, "token-mean", False, False)
            zero = _loss_and_grad(actor, distillation, (False,) * 4, dp_group=dist.group.WORLD, micro_batches=2)
            assert torch.equal(zero, torch.zeros_like(zero))
    finally:
        dist.destroy_process_group()


def test_self_distillation_dp_metrics_and_normalization(tmp_path: Path) -> None:
    context = torch.multiprocessing.spawn(
        _self_distillation_dp_worker, args=(f"file://{tmp_path / 'gloo'}",), nprocs=2, join=False
    )
    deadline = time.monotonic() + 180
    try:
        while not context.join(timeout=max(0.0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                pytest.fail("Timed out waiting for self-distillation DP workers")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
