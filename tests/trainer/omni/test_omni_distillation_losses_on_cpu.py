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
from contextlib import nullcontext
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from tensordict import NonTensorData, NonTensorStack, TensorDict
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.profiler import DistProfiler
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_functional import allgather_dict_into_dict
from verl.workers.config import ActorConfig
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.trainer.distillation.losses import (
    _clone_data_with_response_mask,
    count_self_distillation_targets,
    omni_distillation_ppo_loss,
    prepare_self_distillation_batch_info,
)
from verl_omni.workers import engine_workers
from verl_omni.workers.config.omni.distillation import (
    HIDDEN_STATE_LOSS_MODES,
    OmniDistillationConfig,
    OmniDistillationLossConfig,
    SelfDistillationConfig,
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
            response_rows=None,
            student_logit_scale=1.0,
        ):
            assert response_rows is None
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
            response_rows=None,
            student_logit_scale=1.0,
        ):
            assert response_rows is None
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
    info = prepare_self_distillation_batch_info(data)
    assert info == {"self_distill_batch_num_tokens": 3, "self_distill_global_batch_size": 2}
    assert "loss_batch_info" not in data
    tu.assign_non_tensor(data, loss_batch_info=info)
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
    assert batch["loss_batch_info"] == info
    assert prepare_self_distillation_batch_info(batch) == {
        "self_distill_batch_num_tokens": 1,
        "self_distill_global_batch_size": 1,
    }
    assert data["loss_batch_info"] == info
    data["self_distill_mask"] = torch.zeros(3, dtype=torch.bool)
    assert prepare_self_distillation_batch_info(data) == {
        "self_distill_batch_num_tokens": 0,
        "self_distill_global_batch_size": 0,
    }


@pytest.mark.parametrize("tensordict", [False, True])
def test_subset_metadata_does_not_mutate_full_batch(tensordict: bool) -> None:
    data = {"response_mask": torch.ones(2, 3), "batch_num_tokens": 6, "global_batch_size": 2}
    if tensordict:
        data = TensorDict(
            {**data, "batch_num_tokens": NonTensorData(6), "global_batch_size": NonTensorData(2)},
            batch_size=[2],
        )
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
def test_subset_denominator_override_guards(loss_agg_mode: str) -> None:
    actor, distillation = _self_distill_configs("kl", loss_agg_mode, False, False)
    data = _make_self_distill_batch(_INDICES, (True, False, False, False))
    tu.assign_non_tensor(data, batch_num_tokens=None, global_batch_size=None)
    model_output = _self_distill_model_output(data, torch.full((4, 5), -1.0), "kl")
    reference, _ = omni_distillation_ppo_loss(actor, distillation, model_output, data)
    tu.assign_non_tensor(
        data, loss_batch_info={"self_distill_batch_num_tokens": 10, "self_distill_global_batch_size": 10}
    )
    loss, _ = omni_distillation_ppo_loss(actor, distillation, model_output, data)
    torch.testing.assert_close(loss, reference)


@pytest.mark.parametrize("missing_key", ["response_mask", "self_distill_mask"])
def test_prepare_batch_info_without_masks(missing_key: str) -> None:
    data = _make_self_distill_batch(_INDICES, (True,) * 4)
    del data[missing_key]
    assert prepare_self_distillation_batch_info(data) == {}


@pytest.mark.parametrize("fallback_to_pg,use_task_rewards", [(False, False), (True, True)])
@pytest.mark.parametrize("missing_key", [None, "self_distill_batch_num_tokens", "self_distill_global_batch_size"])
def test_subset_normalization_requires_batch_stats(
    missing_key: str | None, fallback_to_pg: bool, use_task_rewards: bool
) -> None:
    actor, distillation = _self_distill_configs("kl", "token-mean", fallback_to_pg, use_task_rewards)
    data = _make_self_distill_batch(_INDICES, (True, False, False, False))
    if missing_key is None:
        missing_key = "self_distill_batch_num_tokens"
    else:
        info = prepare_self_distillation_batch_info(data)
        del info[missing_key]
        tu.assign_non_tensor(data, loss_batch_info=info)
    model_output = _self_distill_model_output(data, torch.full((4, 5), -1.0), "kl")

    with pytest.raises(ValueError, match=rf"{missing_key}.*loss_batch_info.*prepare_self_distillation_batch_info"):
        omni_distillation_ppo_loss(actor, distillation, model_output, data)


@pytest.mark.parametrize("use_dynamic_bsz", [False, True])
def test_training_worker_prepares_each_mini_batch(use_dynamic_bsz: bool) -> None:
    actor, distillation = _self_distill_configs("forward_kl_topk", "token-mean", False, False)
    worker = object.__new__(engine_workers.TrainingWorker)
    worker.engine = Mock()
    worker.engine.get_data_parallel_size.return_value = 1
    worker.engine.get_data_parallel_rank.return_value = 0
    worker.engine.get_data_parallel_group.return_value = None
    worker.engine.train_mode.return_value = nullcontext()
    worker.engine.is_mp_src_rank_with_outputs.return_value = True
    worker.engine_config = SimpleNamespace(
        forward_only=False,
        use_dynamic_bsz=use_dynamic_bsz,
        max_token_len_per_gpu=5,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.model_config = {}
    worker.flops_counter = None
    worker.profiler = DistProfiler(rank=0)
    worker._postprocess_output = lambda output, **kwargs: tu.get_tensordict(
        tensor_dict={}, non_tensor_dict={"metrics": output["metrics"]}
    )
    loss_fn = partial(omni_distillation_ppo_loss, config=actor, distillation_config=distillation)
    worker.set_loss_fn(loss_fn, prepare_batch_fn=prepare_self_distillation_batch_info)

    losses = {}

    def train_batch(batch, loss_function):
        batch["input_ids"] = batch["position_ids"]
        micro_batches, _ = prepare_micro_batches(batch)
        assert len(micro_batches) == 2
        for micro in micro_batches:
            index = micro["sample_index"].item()
            assert micro["loss_batch_info"] == {
                "self_distill_batch_num_tokens": 3 if index < 2 else 5,
                "self_distill_global_batch_size": 2,
            }
            output = _self_distill_model_output(micro, torch.full((4, 5), -1.0), "forward_kl_topk")
            loss, _ = loss_function(model_output=output, data=micro)
            losses[index] = loss.item()
        return {"model_output": {}, "metrics": {}}

    worker.engine.train_batch.side_effect = train_batch
    data = _make_self_distill_batch(_INDICES, (True,) * 4)
    tu.assign_non_tensor(data, num_mini_batch=2)
    worker.train_mini_batch(data)
    assert losses == pytest.approx({0: 1 / 3, 1: 4 / 3, 2: 9 / 5, 3: 8 / 5})


@pytest.mark.parametrize("mode", ["self", "nitrobrew", "disabled"])
def test_actor_sets_prepare_batch_fn(monkeypatch, mode: str) -> None:
    actor, distillation = _self_distill_configs("kl", "token-mean", False, False)
    if mode == "nitrobrew":
        distillation = _DistillConfig()
    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker.role = "actor"
    worker.distillation_enabled = mode != "disabled"
    worker.distillation_config = distillation
    worker.config = SimpleNamespace(
        model={},
        actor=actor,
        rollout=SimpleNamespace(
            get={"log_prob_micro_batch_size_per_gpu": 1}.get,
            checkpoint_engine=Mock(update_weights_bucket_megabytes=1, engine_kwargs={}),
        ),
    )
    worker.set_dispatch_collect = Mock()
    worker._init_weight_sync_knobs = Mock()
    monkeypatch.setattr(engine_workers, "omega_conf_to_dataclass", lambda config: config)
    training_worker = Mock()
    training_worker.return_value.get_dispatch_collect.return_value = {}
    monkeypatch.setattr(engine_workers, "TrainingWorker", training_worker)
    monkeypatch.setattr(engine_workers, "TrainingWorkerConfig", Mock())
    monkeypatch.setattr(engine_workers, "CheckpointEngineRegistry", Mock())
    monkeypatch.setattr(engine_workers, "import_external_libs", Mock())
    monkeypatch.setattr(engine_workers, "aggressive_empty_cache", Mock())
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    worker.init_model()

    expected = prepare_self_distillation_batch_info if mode == "self" else None
    worker.actor.set_loss_fn.assert_called_once_with(worker.loss_fn, prepare_batch_fn=expected)
    if mode != "disabled":
        assert worker.loss_fn.func is omni_distillation_ppo_loss


@pytest.mark.parametrize(
    "loss_agg_mode,expected_distillation,expected_policy",
    [("token-mean", 1 / 8, -14 / 8), ("seq-mean-token-mean", 1 / 4, -6 / 4)],
)
def test_disjoint_fallback_keeps_full_batch_denominators(
    loss_agg_mode: str, expected_distillation: float, expected_policy: float
) -> None:
    actor, distillation = _self_distill_configs("forward_kl_topk", loss_agg_mode, True, False)
    data = _make_self_distill_batch(_INDICES, (True, False, False, False))
    model_output = _self_distill_model_output(data, torch.full((4, 5), -1.0), "forward_kl_topk")

    loss, metrics = omni_distillation_ppo_loss(actor, distillation, model_output, data)

    assert metrics["distillation/loss"].aggregate() == pytest.approx(expected_distillation)
    assert metrics["actor/pg_loss"].aggregate() == pytest.approx(expected_policy)
    assert loss.item() == pytest.approx(expected_distillation + expected_policy)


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

    tu.assign_non_tensor(data, loss_batch_info=prepare_self_distillation_batch_info(data, dp_group=group, dp_size=2))
    metrics = {}
    for batch in tu.make_iterator(data, mini_batch_size=1, epochs=1, seed=0, dataloader_kwargs={}):
        _, batch_metrics = omni_distillation_ppo_loss(
            actor, distillation, _self_distill_model_output(batch, log_probs, loss_mode), batch, group
        )
        append_to_dict(metrics, batch_metrics)
    gathered = allgather_dict_into_dict(data=metrics, group=group)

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
        rank_metrics = gathered[key]
        aggregation = rank_metrics[0].aggregation
        merged = Metric(aggregation=aggregation)
        merged.extend([value for metric in rank_metrics for value in metric.values])
        actual = merged.aggregate()
        if aggregation == AggregationType.SUM:
            actual /= dist.get_world_size(group)
        assert actual == pytest.approx(value), key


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
        info = prepare_self_distillation_batch_info(data, dp_group=dp_group, dp_size=dp_size)
        tu.assign_non_tensor(data, loss_batch_info=info)
        assert info["self_distill_batch_num_tokens"] == sum(_RESPONSE_LENGTHS[i] for i in indices if sample_mask[i])
        assert info["self_distill_global_batch_size"] == sum(sample_mask[i] for i in indices)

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
    if use_task_rewards or not fallback_to_pg:
        torch.testing.assert_close(mixed, distilled)
    else:
        fallback = _loss_and_grad(actor, distillation, sample_mask, indices=(2, 3))
        without_stats = _loss_and_grad(actor, distillation, sample_mask, advantage=0.0, attach_stats=False)
        torch.testing.assert_close(without_stats, distilled * ratio)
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


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_self_distillation_dp_metrics_and_normalization(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_self_distillation_dp_worker, args=(f"file://{tmp_path / 'gloo'}",), nprocs=2)


@pytest.mark.parametrize("mode", ["nitrobrew", "nitrobrew_reverse_kl"])
@pytest.mark.parametrize("multi_teacher", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_nitrobrew_only_projects_rows_predicting_responses(mode, multi_teacher, padded, monkeypatch):
    import verl_omni.trainer.distillation.nitrobrew_loss as nl

    generator = torch.Generator().manual_seed(5)
    hidden = torch.randn(10, 8, generator=generator)
    logits = torch.randn(1, 10, 23, generator=generator, requires_grad=True)
    teachers = {"a": torch.randn(23, 8, generator=generator)}
    if multi_teacher:
        teachers["b"] = torch.randn(23, 8, generator=generator)
    data = {
        "teacher_hidden_states": torch.nested.as_nested_tensor(hidden.split([5, 2, 3]), layout=torch.jagged),
        "temperature": torch.tensor([0.7, 1.0, 1.3]),
        "teacher_unembeds": teachers,
        "teacher_key_to_id": {key: i for i, key in enumerate(teachers)},
        "teacher_key": ["a", "a", "b" if multi_teacher else "a"],
    }
    config = _DistillConfig(mode)
    config.distillation_loss.kd_temperature = 0.8
    config.distillation_loss.log_prob_min_clamp = -4.0
    monkeypatch.setattr(nl, "_CHUNK_V", 7)

    def run():
        return omni_distillation_ppo_loss(None, config, data=data, student_logits=logits)["distillation_losses"][0]

    dense = run()
    if padded:
        data["prompts"] = torch.zeros(3, 3, dtype=torch.long)
        data["responses"] = torch.zeros(3, 2, dtype=torch.long)
        data["attention_mask"] = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 0, 0], [0, 0, 1, 1, 1]])
    else:
        data["prompts"] = torch.nested.as_nested_tensor([torch.arange(n) for n in (3, 2, 1)], layout=torch.jagged)
        data["responses"] = torch.nested.as_nested_tensor([torch.arange(n) for n in (2, 0, 2)], layout=torch.jagged)
    projected = []
    kernel_name = "_chunked_kl_forward" if mode == "nitrobrew" else "_chunked_reverse_kl_forward"
    kernel = getattr(nl, kernel_name)

    def record(z, weight, student, *args, **kwargs):
        projected.append(z)
        assert student.data_ptr() == logits.data_ptr()
        return kernel(z, weight, student, *args, **kwargs)

    monkeypatch.setattr(nl, kernel_name, record)
    actual = run()
    rows = [2, 3, 7, 8]
    torch.testing.assert_close(torch.cat(projected), hidden[rows])
    expected = torch.zeros_like(dense)
    expected[rows] = dense[rows]
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn(10, generator=generator)
    grad = torch.autograd.grad(actual, logits, upstream)[0]
    reference = torch.autograd.grad(expected, logits, upstream)[0]
    torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize("mode", ["nitrobrew", "nitrobrew_reverse_kl"])
def test_nitrobrew_final_loss_consumes_packed_response_rows(mode):
    actor = SimpleNamespace(strategy="fsdp2", global_batch_info={}, loss_agg_mode="token-mean", loss_scale_factor=None)
    config = _DistillConfig(mode)
    config.distillation_loss.use_task_rewards = False
    config.distillation_loss.loss_max_clamp = None
    packed = torch.tensor([5.0, 1.0, 3.0, 7.0, 4.0, 9.0], requires_grad=True)
    data = {
        "prompts": torch.nested.as_nested_tensor([torch.arange(2), torch.arange(1)], layout=torch.jagged),
        "responses": torch.nested.as_nested_tensor([torch.arange(2), torch.arange(1)], layout=torch.jagged),
        "response_mask": torch.tensor([[1, 1], [1, 0]]),
        "global_batch_size": 2,
        "batch_num_tokens": 3,
        "dp_size": 1,
    }
    loss, _ = omni_distillation_ppo_loss(actor, config, {"distillation_losses": packed}, data)
    torch.testing.assert_close(loss, torch.tensor(8 / 3))
    loss.backward()
    torch.testing.assert_close(packed.grad, torch.tensor([0, 1, 1, 0, 1, 0]) / 3)
