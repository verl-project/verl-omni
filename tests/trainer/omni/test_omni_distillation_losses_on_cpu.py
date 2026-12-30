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
"""CPU tests for the omni hidden-state distillation loss dispatch (Task 3)."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl_omni.trainer.distillation.losses import (
    omni_distillation_ppo_loss,
)
from verl_omni.workers.config.omni.distillation import HIDDEN_STATE_LOSS_MODES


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
