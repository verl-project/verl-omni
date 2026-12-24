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

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")

import pytest
import torch
import torch.nn.functional as F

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

    def test_clamped_forward_backward_match_autograd(self):
        # Push some student logits far down so the -10 log-prob floor binds:
        # the backward must differentiate the clamped loss, not the exact KL.
        clamp = -10.0
        z, w, s = _make_inputs(seed=12)
        s[1, 3] = -50.0
        s[3, 7] = -60.0
        assert (F.log_softmax(s, dim=-1)[[1, 3], [3, 7]] < clamp).all()  # floor binds

        s_chunked = s.clone().requires_grad_(True)
        s_naive = s.clone().requires_grad_(True)
        kl_chunked = _NitrobrewKL.apply(z, w, s_chunked, 4, 1.0, clamp)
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
    @pytest.mark.parametrize("response_rows", [None, torch.tensor([False, True, True, False, True, False, True])])
    def test_grouped_gradients_without_saved_logit_copies(self, reverse, dtype, response_rows):
        z, w, s = _make_inputs(seed=15, n=7, v=2051)
        s[4, 1024] = -60.0
        z, w, s = z.to(dtype), w.to(dtype), s.to(dtype).requires_grad_()
        key_ids = torch.tensor([3, 9, 3, 9, 9, 3, 9])
        unembeds = {9: w * 0.7, 5: w * 0.3, 3: w}
        temperature, clamp = 0.8, -9.0
        cfg = type("C", (), {"distillation_loss": _LossConfig(temperature, clamp)})()
        upstream = torch.linspace(-1.0, 1.0, steps=len(key_ids))
        compute = compute_nitrobrew_multi_reverse_kl if reverse else compute_nitrobrew_multi_kl

        def check_storage(tensor):
            if tensor.ndim == 2 and tensor.shape[1] == s.shape[1]:
                assert tensor.untyped_storage().data_ptr() == s.untyped_storage().data_ptr()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(check_storage, lambda tensor: tensor):
            loss = compute(s[None], z[None], key_ids, unembeds, cfg, "thd", response_rows)["distillation_losses"][0]
        (gradient,) = torch.autograd.grad(loss, s, upstream)

        expected_loss = torch.zeros_like(loss)
        expected_grad = torch.zeros_like(gradient)
        for key in (3, 9):
            mask = key_ids == key
            if response_rows is not None:
                mask &= response_rows
            group_logits = s.detach()[mask].requires_grad_()
            if reverse:
                group_loss = _NitrobrewReverseKL.apply(z[mask], unembeds[key], group_logits, 1024, temperature)
            else:
                group_loss = _NitrobrewKL.apply(z[mask], unembeds[key], group_logits, 1024, temperature, clamp)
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
            return torch.cat([tensor, torch.zeros_like(tensor.narrow(dim, 0, 1))], dim=dim).chunk(2, dim=dim)[rank]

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
        )["distillation_losses"]
        reference = logits.detach().clone().requires_grad_()
        selected = torch.tensor([rank == 1, False, False])
        expected = _naive_forward_kl(shard(z, 0), w, reference[0]) * selected
        torch.testing.assert_close(result[0], expected, atol=1e-5, rtol=1e-4)
        result.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad, reference.grad, atol=1e-5, rtol=1e-4)
        assert torch.count_nonzero(logits.grad[0, ~selected]) == 0
