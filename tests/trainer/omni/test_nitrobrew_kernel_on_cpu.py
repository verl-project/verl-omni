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
"""CPU correctness tests for the omni nitrobrew chunked-vocab KL kernels.

Compares the chunked online-softmax forward (and autograd backward) against a
naive reference that materializes the full [N, V] teacher logits, and checks
the multi-teacher grouping path against per-group references.

Ports verl PR 6194's test structure (Tilde Research) and adds a moped
grouping case.
"""

import os
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import MethodType, SimpleNamespace

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tensordict import NonTensorData, NonTensorStack, TensorDict
from verl.workers.engine.fsdp.utils.ulysses import set_ulysses_sequence_parallel_group

from verl_omni.trainer.distillation.losses import _per_token_rollout_temperature, omni_distillation_ppo_loss
from verl_omni.trainer.distillation.nitrobrew_loss import (
    _chunked_kl_forward,
    _chunked_reverse_kl_forward,
    _NitrobrewKL,
    _NitrobrewReverseKL,
    compute_nitrobrew_multi_kl,
    compute_nitrobrew_multi_reverse_kl,
)

# Re-export single-teacher internals needed for reference comparisons.


def _naive_forward_kl(z, w, s, temperature=1.0):
    zt = (z @ w.T).float() / temperature
    s = s.float() / temperature
    log_pt = F.log_softmax(zt, dim=-1)
    log_ps = F.log_softmax(s, dim=-1)
    pt = log_pt.exp()
    return (pt * (log_pt - log_ps)).sum(dim=-1)


def _naive_reverse_kl(z, w, s, temperature=1.0):
    zt = (z @ w.T).float() / temperature
    s = s.float() / temperature
    log_pt = F.log_softmax(zt, dim=-1)
    log_ps = F.log_softmax(s, dim=-1)
    ps = log_ps.exp()
    return (ps * (log_ps - log_pt)).sum(dim=-1)


def _naive_clamped_forward_kl(z, w, s, temperature=1.0, clamp=-10.0):
    """Naive reference for the clamped forward: KL(p_T || p_S) with student
    log-probs floored at ``clamp``."""
    zt = (z @ w.T).float() / temperature
    s = s.float() / temperature
    log_pt = F.log_softmax(zt, dim=-1)
    log_ps = F.log_softmax(s, dim=-1)
    pt = log_pt.exp()
    return (pt * (log_pt - log_ps.clamp_min(clamp))).sum(dim=-1)


def _make_inputs(seed=0, n=4, v=32, d=8):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, d, generator=g)
    w = torch.randn(v, d, generator=g) * 0.1
    s = torch.randn(n, v, generator=g)
    return z, w, s


class TestSingleTeacher:
    def test_forward_matches_naive(self):
        z, w, s = _make_inputs()
        kl_chunked, _, _, _ = _chunked_kl_forward(z, w, s, chunk_V=4)
        kl_naive = _naive_forward_kl(z, w, s)
        assert torch.allclose(kl_chunked, kl_naive, atol=1e-5, rtol=1e-4)

    def test_reverse_matches_naive(self):
        z, w, s = _make_inputs(seed=1)
        kl_chunked, _, _ = _chunked_reverse_kl_forward(z, w, s, chunk_V=4)
        kl_naive = _naive_reverse_kl(z, w, s)
        assert torch.allclose(kl_chunked, kl_naive, atol=1e-5, rtol=1e-4)

    def test_forward_with_temperature(self):
        z, w, s = _make_inputs(seed=2)
        kl_chunked, _, _, _ = _chunked_kl_forward(z, w, s, chunk_V=8, temperature=0.7)
        kl_naive = _naive_forward_kl(z, w, s, temperature=0.7)
        assert torch.allclose(kl_chunked, kl_naive, atol=1e-5, rtol=1e-4)

    def test_forward_backward_matches_autograd(self):
        z, w, s = _make_inputs(seed=3)
        s_chunked = s.clone().requires_grad_(True)
        s_naive = s.clone().requires_grad_(True)

        kl_chunked = _NitrobrewKL.apply(z, w, s_chunked, 4, 1.0, None)
        kl_naive = _naive_forward_kl(z, w, s_naive)
        grad_out = torch.randn_like(kl_chunked)
        kl_chunked.backward(grad_out)
        kl_naive.backward(grad_out)
        assert torch.allclose(s_chunked.grad, s_naive.grad, atol=1e-5, rtol=1e-4)

    def test_reverse_backward_matches_autograd(self):
        z, w, s = _make_inputs(seed=4)
        s_chunked = s.clone().requires_grad_(True)
        s_naive = s.clone().requires_grad_(True)
        kl_chunked = _NitrobrewReverseKL.apply(z, w, s_chunked, 4, 1.0)
        kl_naive = _naive_reverse_kl(z, w, s_naive)
        grad_out = torch.randn_like(kl_chunked)
        kl_chunked.backward(grad_out)
        kl_naive.backward(grad_out)
        assert torch.allclose(s_chunked.grad, s_naive.grad, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("rollout_temperature", [1.0, 0.7])
    def test_clamped_forward_backward_match_autograd(self, rollout_temperature):
        # Push some student logits far down so the -10 log-prob floor binds:
        # the backward must differentiate the clamped loss, not the exact KL.
        clamp = -10.0
        z, w, s = _make_inputs(seed=12)
        s[1, 3] = -50.0
        s[3, 7] = -60.0
        assert (F.log_softmax(s, dim=-1)[[1, 3], [3, 7]] < clamp).all()  # floor binds

        s_chunked = s.clone().requires_grad_(True)
        s_naive = s.clone().requires_grad_(True)
        kl_chunked = _NitrobrewKL.apply(z, w, s_chunked / rollout_temperature, 4, 1.0, clamp, rollout_temperature)
        kl_naive = _naive_clamped_forward_kl(z, w, s_naive, clamp=clamp)
        assert torch.allclose(kl_chunked, kl_naive, atol=1e-5, rtol=1e-4)

        grad_out = torch.randn_like(kl_chunked)
        kl_chunked.backward(grad_out)
        kl_naive.backward(grad_out)
        assert torch.allclose(s_chunked.grad, s_naive.grad, atol=1e-5, rtol=1e-4)


class _LossConfig:
    def __init__(self, temperature=1.0, log_prob_min_clamp=-10.0):
        self.kd_temperature = temperature
        self.log_prob_min_clamp = log_prob_min_clamp


class TestMultiTeacherGrouping:
    def _config(self):
        return type("C", (), {"distillation_loss": _LossConfig()})()

    def test_forward_groups_by_teacher(self):
        # Two teachers; tokens 0,1 -> t0; tokens 2,3 -> t1.
        z, w, s = _make_inputs(seed=7, n=4)
        w0, w1 = w, w * 0.9  # distinct unembeddings
        key_ids = torch.tensor([0, 0, 1, 1])
        unembeds = {0: w0, 1: w1}

        out = compute_nitrobrew_multi_kl(s[None], z[None], key_ids, unembeds, self._config(), "thd")
        kl = out["distillation_losses"][0]

        expected0 = _naive_forward_kl(z[:2], w0, s[:2])
        expected1 = _naive_forward_kl(z[2:], w1, s[2:])
        assert torch.allclose(kl[:2], expected0, atol=1e-5, rtol=1e-4)
        assert torch.allclose(kl[2:], expected1, atol=1e-5, rtol=1e-4)
        assert not torch.isnan(kl).any()

    def test_reverse_groups_by_teacher(self):
        z, w, s = _make_inputs(seed=8, n=4)
        w0, w1 = w, w * 1.1
        key_ids = torch.tensor([0, 1, 0, 1])
        unembeds = {0: w0, 1: w1}
        out = compute_nitrobrew_multi_reverse_kl(s[None], z[None], key_ids, unembeds, self._config(), "thd")
        kl = out["distillation_losses"][0]
        assert torch.allclose(kl[[0, 2]], _naive_reverse_kl(z[[0, 2]], w0, s[[0, 2]]), atol=1e-5, rtol=1e-4)
        assert torch.allclose(kl[[1, 3]], _naive_reverse_kl(z[[1, 3]], w1, s[[1, 3]]), atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("student_logit_scale", [1.0, 0.75, (0.5, 1.0, 1.5, 0.75, 1.25, 2.0, 0.625)])
    @pytest.mark.parametrize("response_rows", [None, torch.tensor([False, True, True, False, True, False, True])])
    def test_grouped_gradients_without_saved_logit_copies(self, reverse, dtype, response_rows, student_logit_scale):
        z, w, s = _make_inputs(seed=15, n=7, v=2051)
        s[4, 1024] = -60.0
        z, w, s = z.to(dtype), w.to(dtype), s.to(dtype).requires_grad_()
        key_ids = torch.tensor([3, 9, 3, 9, 9, 3, 9])
        unembeds = {9: w * 0.7, 5: w * 0.3, 3: w}
        temperature, clamp = 0.8, -9.0
        cfg = type("C", (), {"distillation_loss": _LossConfig(temperature, clamp)})()
        upstream = torch.linspace(-1.0, 1.0, steps=len(key_ids))
        compute = compute_nitrobrew_multi_reverse_kl if reverse else compute_nitrobrew_multi_kl
        if isinstance(student_logit_scale, tuple):
            student_logit_scale = torch.tensor(student_logit_scale)

        def check_storage(tensor):
            if tensor.ndim == 2 and tensor.shape[1] == s.shape[1]:
                assert tensor.untyped_storage().data_ptr() == s.untyped_storage().data_ptr()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(check_storage, lambda tensor: tensor):
            output = compute(s[None], z[None], key_ids, unembeds, cfg, "thd", response_rows, student_logit_scale)
            loss = output["distillation_losses"][0]
        (gradient,) = torch.autograd.grad(loss, s, upstream)

        expected_loss = torch.zeros_like(loss)
        expected_grad = torch.zeros_like(gradient)
        for key in (3, 9):
            mask = key_ids == key
            if response_rows is not None:
                mask &= response_rows
            group_logits = s.detach()[mask].requires_grad_()
            group_scale = (
                student_logit_scale[mask, None]
                if isinstance(student_logit_scale, torch.Tensor)
                else student_logit_scale
            )
            inv_T_student = group_scale / temperature
            if reverse:
                group_loss = _NitrobrewReverseKL.apply(
                    z[mask], unembeds[key], group_logits, 1024, temperature, inv_T_student
                )
            else:
                group_loss = _NitrobrewKL.apply(
                    z[mask], unembeds[key], group_logits, 1024, temperature, clamp, inv_T_student
                )
            (group_grad,) = torch.autograd.grad(group_loss, group_logits, upstream[mask])
            expected_loss[mask] = group_loss.detach()
            expected_grad[mask] = group_grad

        torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(gradient, expected_grad, rtol=0, atol=0)

    def test_single_teacher_equivalent(self):
        z, w, s = _make_inputs(seed=9, n=4)
        key_ids = torch.zeros(4, dtype=torch.long)
        out = compute_nitrobrew_multi_kl(s[None], z[None], key_ids, {0: w}, self._config(), "thd")
        expected = _naive_forward_kl(z, w, s)
        assert torch.allclose(out["distillation_losses"][0], expected, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize(
        "response_rows", [None, torch.tensor([True, True, False, False]), torch.zeros(4, dtype=torch.bool)]
    )
    def test_missing_teacher_raises(self, response_rows):
        z, w, s = _make_inputs(seed=10, n=4)
        key_ids = torch.tensor([0, 0, 5, 5])  # no unembed for id 5
        with pytest.raises(RuntimeError, match="no registered teacher unembedding"):
            compute_nitrobrew_multi_kl(s[None], z[None], key_ids, {0: w}, self._config(), "thd", response_rows)

    def test_kd_temperature_applied(self):
        z, w, s = _make_inputs(seed=11, n=4)
        key_ids = torch.zeros(4, dtype=torch.long)
        cfg = type("C", (), {"distillation_loss": _LossConfig(temperature=0.7)})()
        out = compute_nitrobrew_multi_kl(s[None], z[None], key_ids, {0: w}, cfg, "thd")
        expected = _naive_forward_kl(z, w, s, temperature=0.7)
        assert torch.allclose(out["distillation_losses"][0], expected, atol=1e-5, rtol=1e-4)


class TestUlyssesSharding:
    def test_key_ids_shard_with_hidden_states(self, monkeypatch):
        # Under sequence parallelism the hidden states are sliced to the local
        # rank in _unpack_hidden_states; the full-length key ids must be sliced
        # on the same boundary or the row-count assert fires.
        import verl_omni.trainer.distillation.nitrobrew_loss as nl

        monkeypatch.setattr(nl, "get_ulysses_sequence_parallel_world_size", lambda: 2)

        def _fake_slice(x, dim, padding=True):
            return x.narrow(dim, 0, x.size(dim) // 2)

        monkeypatch.setattr(nl, "slice_input_tensor", _fake_slice)

        z, w, s = _make_inputs(seed=14, n=4)
        key_ids = torch.tensor([1, 0, 0, 1])
        cfg = type("C", (), {"distillation_loss": _LossConfig()})()
        out = nl.compute_nitrobrew_multi_kl(s[:2][None], z[None], key_ids, {0: w, 1: w * 1.1}, cfg, "thd")
        kl = out["distillation_losses"][0]
        expected = torch.cat(
            [
                _naive_clamped_forward_kl(z[:1], w * 1.1, s[:1]),
                _naive_clamped_forward_kl(z[1:2], w, s[1:2]),
            ]
        )
        assert torch.allclose(kl, expected, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("rank", [0, 1])
    def test_shards_response_rows_with_padding(self, monkeypatch, rank):
        import verl_omni.trainer.distillation.nitrobrew_loss as nl

        def shard(tensor, dim):
            if tensor.size(dim) % 2:
                tensor = torch.cat([tensor, torch.zeros_like(tensor.narrow(dim, 0, 1))], dim=dim)
            return tensor.chunk(2, dim=dim)[rank]

        monkeypatch.setattr(nl, "get_ulysses_sequence_parallel_world_size", lambda: 2)
        monkeypatch.setattr(nl, "slice_input_tensor", shard)
        z, w, s = _make_inputs(seed=7, n=5)
        logits = shard(s[None], 1).requires_grad_()
        cfg = type("C", (), {"distillation_loss": _LossConfig(log_prob_min_clamp=None)})()
        result = nl.compute_nitrobrew_multi_kl(
            logits,
            z[None],
            torch.zeros(5, dtype=torch.long),
            {0: w},
            cfg,
            "thd",
            response_rows=torch.tensor([False, False, False, True, False]),
            student_logit_scale=torch.tensor([0.5, 1.0, 1.5, 0.75, 2.0]),
        )["distillation_losses"]
        reference = logits.detach().clone().requires_grad_()
        selected = torch.tensor([rank == 1, False, False])
        expected = _naive_forward_kl(shard(z, 0), w, reference[0] * 0.75) * selected
        torch.testing.assert_close(result[0], expected, atol=1e-5, rtol=1e-4)
        result.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad, reference.grad, atol=1e-5, rtol=1e-4)
        assert torch.count_nonzero(logits.grad[0, ~selected]) == 0


def _processor_kl(data, student_logits, loss_mode, kd_temperature):
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(loss_mode=loss_mode, kd_temperature=kd_temperature, log_prob_min_clamp=None)
    )
    output = omni_distillation_ppo_loss(None, config, data=data, student_logits=student_logits[None])
    return output["distillation_losses"][0]


def _assert_rollout_matches_dense(data, raw_logits, teacher_logits, rollout_temperature, kd_temperature, loss_mode):
    raw = raw_logits.clone().requires_grad_()
    reference_raw = raw_logits.clone().requires_grad_()
    actual = _processor_kl(data, raw / rollout_temperature, loss_mode, kd_temperature)
    log_t = F.log_softmax(teacher_logits / (kd_temperature or 1.0), dim=-1)
    log_s = F.log_softmax(reference_raw / (kd_temperature or 1.0), dim=-1)
    p, q = (log_t, log_s) if loss_mode == "nitrobrew" else (log_s, log_t)
    expected = (p.exp() * (p - q)).sum(dim=-1)
    grad = torch.linspace(0.5, 1.5, actual.numel())
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(raw.grad, reference_raw.grad, atol=2e-7, rtol=1e-4)


@pytest.mark.parametrize("loss_mode", ["nitrobrew", "nitrobrew_reverse_kl"])
@pytest.mark.parametrize("student_logit_scale", [1e-50, torch.tensor([1e-50, 1e-50], dtype=torch.float64)])
def test_tiny_student_logit_scale(loss_mode, student_logit_scale):
    hidden = torch.ones(2, 1, 1, dtype=torch.float32)
    torch.testing.assert_close(
        _per_token_rollout_temperature({"temperature": [1e-50, 1e-50]}, hidden),
        torch.full((2,), 1e-8, dtype=torch.float32),
        atol=0,
        rtol=0,
    )
    w = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    raw = (hidden @ w.T).flatten(0, 1).unsqueeze(0).requires_grad_()
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(loss_mode=loss_mode, kd_temperature=1.0, log_prob_min_clamp=None)
    )
    fn = compute_nitrobrew_multi_reverse_kl if loss_mode == "nitrobrew_reverse_kl" else compute_nitrobrew_multi_kl
    kl = fn(
        raw / 1e-8,
        hidden,
        torch.zeros(2, dtype=torch.long),
        {0: w},
        config,
        data_format="thd",
        student_logit_scale=student_logit_scale,
    )["distillation_losses"]
    assert kl.shape == (1, 2)
    kl.sum().backward()
    torch.testing.assert_close(kl, torch.zeros_like(kl), atol=0, rtol=0)
    torch.testing.assert_close(raw.grad, torch.zeros_like(raw), atol=0, rtol=0)


@pytest.mark.parametrize("loss_mode", ["nitrobrew", "nitrobrew_reverse_kl"])
class TestRolloutTemperature:
    @pytest.mark.parametrize("kd_temperature", [1.0, 2.0])
    def test_identical_logits(self, loss_mode, kd_temperature):
        hidden = torch.ones(1, 1, 1)
        w = torch.tensor([[0.0], [1.0]])
        data = TensorDict(
            {
                "teacher_hidden_states": hidden,
                "teacher_unembeds": NonTensorData({"t0": w}),
                "teacher_key_to_id": NonTensorData({"t0": 0}),
                "temperature": NonTensorData(0.7),
            },
            batch_size=[1],
        )
        raw = (hidden[0] @ w.T).requires_grad_()
        kl = _processor_kl(data, raw / 0.7, loss_mode, kd_temperature)
        kl.sum().backward()
        torch.testing.assert_close(kl, torch.zeros_like(kl), atol=0, rtol=0)
        torch.testing.assert_close(raw.grad, torch.zeros_like(raw), atol=0, rtol=0)

    @pytest.mark.parametrize(
        "per_sequence_temperature,dtype,rollout_temperature,temperature_dtype",
        [
            (True, torch.float32, 0.7, torch.float32),
            (True, torch.float32, 1e-10, torch.float32),
            (True, torch.float32, 1e-50, torch.float64),
            (True, torch.bfloat16, 0.7, torch.float32),
            (False, torch.float32, 0.7, torch.float32),
        ],
    )
    def test_prepare_model_outputs_identical_logits(
        self, loss_mode, per_sequence_temperature, dtype, rollout_temperature, temperature_dtype
    ):
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

        hidden = torch.ones(2, 2, 1, dtype=dtype)
        w = torch.tensor([[0.0], [1.0]], dtype=dtype)
        input_ids = torch.nested.nested_tensor((torch.tensor([0, 1]), torch.tensor([0])), layout=torch.jagged)
        temperature = torch.full((2,), rollout_temperature, dtype=temperature_dtype)
        data = TensorDict(
            {
                "input_ids": input_ids,
                "teacher_hidden_states": torch.nested.nested_tensor((hidden[0], hidden[1, :1]), layout=torch.jagged),
                "teacher_unembeds": NonTensorData({"t0": w}),
                "teacher_key_to_id": NonTensorData({"t0": 0}),
                "temperature": temperature if per_sequence_temperature else NonTensorData(rollout_temperature),
                "use_remove_padding": NonTensorData(True),
                "distillation_use_topk": NonTensorData(True),
                "distillation_only": NonTensorData(True),
            },
            batch_size=[2],
        )
        raw = (hidden @ w.T).flatten(0, 1)[:3].unsqueeze(0)
        output_args = {
            "input_ids_rmpad_rolled": input_ids.values().roll(-1),
            "temperature_rmpad": temperature.repeat_interleave(input_ids.offsets().diff()),
            "pad_size": 0,
        }
        raw.requires_grad_()

        config = SimpleNamespace(
            distillation_loss=SimpleNamespace(loss_mode=loss_mode, kd_temperature=1.0, log_prob_min_clamp=None)
        )
        engine = SimpleNamespace(
            engine_config=SimpleNamespace(batch_invariant=False),
            _gather_and_unpad_packed=lambda values, pad_size: values,
        )
        output = FSDPEngineWithLMHead.prepare_model_outputs(
            engine, SimpleNamespace(logits=raw), output_args, data, partial(omni_distillation_ppo_loss, None, config)
        )
        kl = output["distillation_losses"].values()
        assert kl.shape == (3,)
        kl.sum().backward()
        kl_atol, grad_atol = (0, 0) if dtype == torch.float32 else (2e-7, 1e-4)
        torch.testing.assert_close(kl, torch.zeros_like(kl), atol=kl_atol, rtol=0)
        torch.testing.assert_close(raw.grad, torch.zeros_like(raw), atol=grad_atol, rtol=0)

    @pytest.mark.parametrize(
        "kd_temperature,temperature,rollout_temperature",
        [
            (1.0, 0.7, 0.7),
            (2.0, NonTensorData(0.7), 0.7),
            (0.0, 0.7, 0.7),
            (1.0, torch.tensor(0.7), 0.7),
            (2.0, 2, 2.0),
            (2.0, None, 1.0),
        ],
    )
    def test_near_converged_logits(self, loss_mode, kd_temperature, temperature, rollout_temperature):
        z, w, perturbation = _make_inputs(seed=15, n=3, v=2053)
        teacher_logits = z @ w.T
        raw = teacher_logits + 0.02 * perturbation
        data = {
            "teacher_hidden_states": z[None],
            "teacher_unembeds": {"t0": w},
            "teacher_key_to_id": {"t0": 0},
        }
        if temperature is not None:
            data["temperature"] = temperature
        _assert_rollout_matches_dense(data, raw, teacher_logits, rollout_temperature, kd_temperature, loss_mode)

    @pytest.mark.parametrize("layout", ["flat", "jagged", "non_tensor_stack", "ulysses", "ulysses_scalar"])
    def test_heterogeneous_temperatures(self, loss_mode, layout, monkeypatch):
        seq_lens = [2, 2] if layout == "flat" else [2, 3]
        z, w, perturbation = _make_inputs(seed=16, n=sum(seq_lens), v=37)
        z0, z1 = z.split(seq_lens)
        w1 = w * 1.2
        hidden = (
            torch.stack((z0, z1)) if layout == "flat" else torch.nested.nested_tensor((z0, z1), layout=torch.jagged)
        )
        temperature = torch.tensor([0.7, 1.3])
        packed_temperature = temperature.repeat_interleave(torch.tensor(seq_lens)).unsqueeze(1)
        if layout == "ulysses_scalar":
            temperature = NonTensorData(0.7)
            packed_temperature = torch.full_like(packed_temperature, 0.7)
        elif layout == "non_tensor_stack":
            temperature = NonTensorStack(0.7, 1.3)
        data = TensorDict(
            {
                "teacher_hidden_states": hidden,
                "teacher_unembeds": NonTensorData({"a": w, "b": w1}),
                "teacher_key_to_id": NonTensorData({"a": 0, "b": 1}),
                "teacher_key": NonTensorStack("a", "b"),
                "temperature": temperature,
            },
            batch_size=[2],
        )
        teacher_logits = torch.cat((z0 @ w.T, z1 @ w1.T))
        raw = teacher_logits + 0.02 * perturbation
        if layout.startswith("ulysses"):
            import verl_omni.trainer.distillation.nitrobrew_loss as nl

            monkeypatch.setattr(nl, "get_ulysses_sequence_parallel_world_size", lambda: 2)

            def _fake_slice(x, dim, padding=True):
                if x.size(dim) % 2:
                    shape = list(x.shape)
                    shape[dim] = 1
                    x = torch.cat((x, x.new_zeros(shape)), dim=dim)
                return x.narrow(dim, x.size(dim) // 2, x.size(dim) // 2)

            monkeypatch.setattr(nl, "slice_input_tensor", _fake_slice)
            raw = torch.cat((raw, perturbation[:1]))[3:]
            teacher_logits = torch.cat((teacher_logits, torch.zeros_like(teacher_logits[:1])))[3:]
            pad_temperature = (
                packed_temperature[:1] if layout == "ulysses_scalar" else torch.ones_like(packed_temperature[:1])
            )
            packed_temperature = torch.cat((packed_temperature, pad_temperature))[3:]
        _assert_rollout_matches_dense(data, raw, teacher_logits, packed_temperature, 2.0, loss_mode)

    @pytest.mark.parametrize("temperature", [0.0, -0.7, torch.tensor(0.0), torch.tensor([0.7, -1.3])])
    def test_nonpositive_temperature_rejected(self, loss_mode, temperature):
        z, w, s = _make_inputs()
        data = {
            "teacher_hidden_states": z.reshape(2, 2, -1),
            "teacher_unembeds": {"t0": w},
            "teacher_key_to_id": {"t0": 0},
            "temperature": temperature,
        }
        with pytest.raises(ValueError, match="rollout temperature must be finite and positive"):
            _processor_kl(data, s, loss_mode, 1.0)


@pytest.mark.parametrize("temperature", [float("inf"), float("-inf"), float("nan"), 0.0, -0.7, 1e40])
@pytest.mark.parametrize("layout", ["scalar", "scalar_tensor", "per_sequence"])
def test_invalid_rollout_temperature(temperature, layout):
    if layout == "scalar_tensor":
        temperature = torch.tensor(temperature, dtype=torch.float64)
    elif layout == "per_sequence":
        temperature = torch.tensor([0.7, temperature], dtype=torch.float64)

    hidden = torch.ones(2, 1, 1)
    with pytest.raises(ValueError, match="rollout temperature must be finite and positive"):
        _per_token_rollout_temperature({"temperature": temperature}, hidden)
    if layout != "scalar_tensor":
        config = SimpleNamespace(distillation_loss=SimpleNamespace(kd_temperature=1.0, log_prob_min_clamp=None))
        with pytest.raises(ValueError, match="student_logit_scale must be finite and positive"):
            compute_nitrobrew_multi_kl(
                student_logits=torch.zeros(1, 2, 2),
                teacher_hidden_states=hidden,
                teacher_key_ids=torch.zeros(2, dtype=torch.long),
                teacher_unembeds={0: torch.ones(2, 1)},
                config=config,
                data_format="thd",
                student_logit_scale=temperature,
            )


@pytest.mark.parametrize("dtype,scale", [(torch.bfloat16, 1e40), (torch.float16, 1e5), (torch.float16, 1e-8)])
@pytest.mark.parametrize("per_seq", [False, True])
def test_converted_scale_overflow_and_underflow_rejected(dtype, scale, per_seq):
    z, w, s = _make_inputs()
    s = s.to(dtype=dtype)
    student_scale = torch.tensor([1.0, scale, 1.0, 1.0], dtype=torch.float64) if per_seq else scale
    config = SimpleNamespace(distillation_loss=SimpleNamespace(kd_temperature=1.0, log_prob_min_clamp=None))

    with pytest.raises(ValueError, match="rollout temperature"):
        compute_nitrobrew_multi_kl(
            student_logits=s[None],
            teacher_hidden_states=z[None],
            teacher_key_ids=torch.zeros(s.shape[0], dtype=torch.long),
            teacher_unembeds={0: w},
            config=config,
            data_format="bshd",
            student_logit_scale=student_scale,
        )


def _assert_input_packer_distillation(loss_mode: str, ulysses_rank: int | None = None) -> None:
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    z, w0, perturbation = _make_inputs(seed=16, n=5, v=37)
    z0, z1 = z.split((2, 3))
    w1 = w0 * 1.2
    teacher_logits = torch.cat((z0 @ w0.T, z1 @ w1.T))
    pad_logits = torch.linspace(-2.0, 2.0, teacher_logits.shape[-1]).unsqueeze(0)
    raw_table = torch.cat((pad_logits, teacher_logits + 0.02 * perturbation))

    use_ulysses_sp = ulysses_rank is not None
    data = TensorDict(
        {
            "input_ids": torch.nested.nested_tensor(
                (torch.tensor([1, 2]), torch.tensor([3, 4, 5])), layout=torch.jagged
            ),
            "position_ids": torch.nested.nested_tensor(
                (torch.tensor([0, 1]), torch.tensor([0, 1, 2])), layout=torch.jagged
            ),
            "teacher_hidden_states": torch.nested.nested_tensor((z0, z1), layout=torch.jagged),
            "teacher_unembeds": NonTensorData({"a": w0, "b": w1}),
            "teacher_key_to_id": NonTensorData({"a": 0, "b": 1}),
            "teacher_key": NonTensorStack("a", "b"),
            "temperature": torch.tensor([0.7, 1.3]),
            "use_remove_padding": NonTensorData(True),
            "pad_token_id": NonTensorData(0),
            "distillation_use_topk": NonTensorData(True),
            "distillation_only": NonTensorData(True),
        },
        batch_size=[2],
    )
    engine = SimpleNamespace(
        pad_to_length=None,
        use_ulysses_sp=use_ulysses_sp,
        ulysses_sequence_parallel_size=2 if use_ulysses_sp else 1,
        module=SimpleNamespace(config=SimpleNamespace()),
        engine_config=SimpleNamespace(batch_invariant=False),
        _get_packed_pad_size=lambda n: 0,
    )
    engine._gather_and_unpad_packed = MethodType(FSDPEngineWithLMHead._gather_and_unpad_packed, engine)

    model_inputs, output_args = FSDPEngineWithLMHead.prepare_model_inputs(engine, data)
    input_ids = model_inputs["input_ids"]
    if ulysses_rank is None:
        expected_ids = torch.tensor([[1, 2, 3, 4, 5]])
        expected_temperature = torch.tensor([0.7, 0.7, 1.3, 1.3, 1.3])
    else:
        assert output_args["pad_size"] == 1
        expected_ids = torch.tensor([[1, 2, 3], [4, 5, 0]])[ulysses_rank].unsqueeze(0)
        expected_temperature = torch.tensor([[0.7, 0.7, 1.3], [1.3, 1.3, 1.0]])[ulysses_rank]
    torch.testing.assert_close(output_args["temperature_rmpad"], expected_temperature)
    torch.testing.assert_close(input_ids, expected_ids)

    kd_temperature = 2.0
    config = SimpleNamespace(
        distillation_loss=SimpleNamespace(loss_mode=loss_mode, kd_temperature=kd_temperature, log_prob_min_clamp=None)
    )
    raw_logits = raw_table[input_ids].clone().requires_grad_()
    output = FSDPEngineWithLMHead.prepare_model_outputs(
        engine, SimpleNamespace(logits=raw_logits), output_args, data, partial(omni_distillation_ppo_loss, None, config)
    )
    torch.testing.assert_close(output["distillation_losses"].offsets(), data["input_ids"].offsets())
    actual = output["distillation_losses"].values()

    reference_raw = raw_table[1:].clone().requires_grad_()
    dense_kl = _naive_forward_kl if loss_mode == "nitrobrew" else _naive_reverse_kl
    expected = torch.cat(
        (dense_kl(z0, w0, reference_raw[:2], kd_temperature), dense_kl(z1, w1, reference_raw[2:], kd_temperature))
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
    grad = torch.linspace(0.5, 1.5, 5)
    actual.backward(grad)
    reference_grad = torch.autograd.grad(expected, reference_raw, grad)[0]
    real_tokens = expected_ids != 0
    expected_grad = engine.ulysses_sequence_parallel_size * reference_grad[expected_ids[real_tokens] - 1]
    torch.testing.assert_close(raw_logits.grad[real_tokens], expected_grad, atol=2e-7, rtol=1e-4)
    assert torch.count_nonzero(raw_logits.grad[~real_tokens]).item() == 0


@pytest.mark.parametrize("loss_mode", ["nitrobrew", "nitrobrew_reverse_kl"])
def test_packed_input_distillation(loss_mode: str) -> None:
    _assert_input_packer_distillation(loss_mode)


def _check_ulysses_input_packer(rank: int, init_method: str) -> None:
    torch.set_num_threads(1)
    try:
        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        for loss_mode in ("nitrobrew", "nitrobrew_reverse_kl"):
            _assert_input_packer_distillation(loss_mode, ulysses_rank=rank)
    finally:
        set_ulysses_sequence_parallel_group(None)
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_ulysses_input_packer_distillation(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_check_ulysses_input_packer, args=(f"file://{tmp_path / 'gloo'}",), nprocs=2)
