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
import math

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from verl_omni.pipelines.magi2_anyflow2.dtr import DTRInterval, velocity_to_score
from verl_omni.pipelines.magi2_anyflow2.export import load_readouts, save_readouts
from verl_omni.pipelines.magi2_anyflow2.readout import Magi2Readout, ReadoutSpec, basis_coefficients


@pytest.fixture(autouse=True)
def _seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1272)
        yield


def _quadrature(start, end, shift, count):
    # Integrate each piece independently with Gauss-Legendre nodes in raw time.
    def hats(u):
        return np.maximum(1 - np.abs((1 - u[..., None]) * (count - 1) - np.arange(count)), 0)

    if start == end:
        return hats(np.array(start))
    knots = np.linspace(0, 1, count)
    cuts = np.r_[end, knots[(end < knots) & (knots < start)], start]
    nodes, weights = np.polynomial.legendre.leggauss(12)
    half = np.diff(cuts)[:, None] / 2
    raw = cuts[:-1, None] + half * (1 + nodes)
    mass = weights * half * shift / (1 + (shift - 1) * raw) ** 2
    return (hats(raw) * mass[..., None]).sum(axis=(0, 1)) / mass.sum()


@pytest.mark.parametrize("shift", [1, 3, 7])
def test_shifted_hat_integrals(shift):
    knot = 34 / 127
    intervals = [
        (1, 0),
        (0.86, 0.43),
        (0.25, 0),
        (0.45, 0.45 - 1e-10),
        (knot, math.nextafter(knot, 0)),
        (0.73, 0.73),
        (1, 1),
        (0, 0),
    ]
    queries = torch.tensor(intervals, dtype=torch.float64)
    actual = basis_coefficients(queries, shift, 128)
    expected = np.stack([_quadrature(a, b, shift, 128) for a, b in intervals])
    torch.testing.assert_close(actual, torch.from_numpy(expected), atol=2e-12, rtol=0)
    assert (actual >= 0).all()
    torch.testing.assert_close(actual.sum(1), torch.ones_like(actual[:, 0]))
    torch.testing.assert_close(basis_coefficients(queries, shift, 1), torch.ones_like(actual[:, :1]))


def test_projection_and_gradients_match_repeated_matrices():
    spec = ReadoutSpec(width=6, rank=2, alpha=3, num_basis=5)
    head = Magi2Readout(spec, 48)
    weight = torch.randn(48, 6, requires_grad=True)
    hidden = torch.randn(4, 6, requires_grad=True)
    queries = torch.tensor([[0.75, 0.5], [0.61, 0.61]], dtype=torch.float64)
    base = hidden @ weight.detach().T
    torch.testing.assert_close(head(hidden, weight, queries), base.expand(2, -1, -1), atol=0, rtol=0)
    with torch.no_grad():
        head.b.normal_()
    torch.testing.assert_close(head(hidden, weight), base)
    torch.testing.assert_close(head(hidden, weight, queries, enabled=False), base.expand(2, -1, -1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = head(hidden, weight, queries)
    coeff = torch.from_numpy(np.stack([_quadrature(a, b, 7, 5) for a, b in queries.tolist()]))
    matrices = weight.detach().double() + 1.5 * head.b.double() @ head.a.double()
    repeated = torch.einsum("kch,nh->knc", matrices, hidden.double())
    expected = torch.einsum("qk,knc->qnc", coeff, repeated)
    torch.testing.assert_close(actual, expected.float(), atol=2e-6, rtol=2e-6)
    probe = torch.randn_like(actual)
    inputs = (hidden, head.a, head.b)
    grads = torch.autograd.grad((actual * probe).sum(), (*inputs, weight), allow_unused=True)
    assert grads[-1] is None
    reference = torch.autograd.grad((expected * probe).sum(), inputs)
    for grad, ref in zip(grads[:-1], reference, strict=True):
        torch.testing.assert_close(grad, ref, atol=5e-6, rtol=2e-6)


def test_score_sign_and_noise_floor():
    clean, eps = torch.randn(2, 48), torch.randn(2, 48)
    sigma = torch.tensor(0.4)
    noisy = (1 - sigma) * clean + sigma * eps
    torch.testing.assert_close(velocity_to_score(noisy, sigma, eps - clean), -eps / sigma)
    torch.testing.assert_close(velocity_to_score(noisy, torch.tensor(1e-9), clean), -(noisy + clean) / 1e-6)


@pytest.mark.parametrize("tau", [0.17, 1e-9])
def test_last_interval_matches_independent_student_objective(tau):
    rows = (torch.randn(3, 48), torch.randn(2, 64))
    valid = (torch.tensor([True, False, True]), torch.tensor([True, False]))
    noise = tuple(torch.randn_like(x) for x in rows)
    batch = DTRInterval(rows, valid, step=3, q=0.08)
    velocity = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], requires_grad=True)
    teacher_calls = []
    fake_calls = []

    def student(inputs, times, queries):
        torch.testing.assert_close(
            queries,
            torch.tensor([[0.25, 0], [0.25, 0.08], [0.08, 0.08], [0.25, 0.17], [0.17, 0.17]], dtype=torch.float64),
        )
        return tuple(velocity[:, None, None].expand(-1, *x.shape) for x in inputs)

    def teacher(inputs, times, queries):
        assert queries is None and not torch.is_grad_enabled()
        teacher_calls.append((inputs, times))
        return tuple(x * 0.25 for x in inputs)

    def fake(inputs, times, queries):
        torch.testing.assert_close(queries, torch.tensor([[0.25, 0.08]], dtype=torch.float64))
        assert not torch.is_grad_enabled()
        fake_calls.append((inputs, times))
        return tuple((x * 0.75)[None] for x in inputs)

    warmup, _ = batch.student_loss(student, teacher, fake, iteration=199)
    assert len(teacher_calls) == 2 and not fake_calls
    teacher_calls.clear()
    loss, carry = batch.student_loss(student, teacher, fake, iteration=200, tau=tau, noise=noise)
    assert len(teacher_calls) == 3 and len(fake_calls) == 1
    assert not any(x.requires_grad for x in carry)
    regression = distribution = 0
    for m, shift in enumerate((7, 3)):

        def sigma(raw, a=shift):
            return a * raw / (1 + (a - 1) * raw)

        mask = valid[m]
        x, eps = rows[m][mask], noise[m][mask]
        t = sigma(0.25)
        torch.testing.assert_close(carry[m][mask], x - t * velocity[0].detach())
        for index, raw in enumerate((0.08, 0.17)):
            inputs, times = teacher_calls[index]
            x_q = x - (t - sigma(raw)) * velocity[1 + 2 * index].detach()
            torch.testing.assert_close(inputs[m][mask], x_q)
            assert times[m].item() == pytest.approx(sigma(raw))
            regression = regression + 0.5 * (velocity[2 + 2 * index] - x_q * 0.25).square().mean()

        clean = x - t * velocity[1]
        s = sigma(tau)
        rho = max(s, 1e-4)
        y = (1 - s) * clean.detach() + rho * eps
        for inputs, times in (teacher_calls[-1], fake_calls[0]):
            torch.testing.assert_close(inputs[m][mask], y)
            assert times[m].item() == pytest.approx(s)
        real = -(y + (1 - s) * y * 0.25) / max(s, 1e-6)
        estimated = -(y + (1 - s) * y * 0.75) / max(s, 1e-6)
        g = (estimated - real) / (-eps / rho - real).abs().mean().clamp_min(1e-6)
        distribution = distribution + (clean - (clean - g).detach()).square().mean()

    torch.testing.assert_close(warmup, regression)
    expected = regression + distribution
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, velocity)[0], torch.autograd.grad(expected, velocity)[0])


def test_trainable_heads_update_only_the_active_role():
    spec = ReadoutSpec(width=4, rank=2, alpha=4, num_basis=8)
    rows = (torch.randn(3, 48, requires_grad=True), torch.randn(2, 64, requires_grad=True))
    valid = (torch.tensor([False, True, True]), torch.tensor([True, False]))
    noise = tuple(torch.randn_like(x, requires_grad=True) for x in rows)
    student, teacher, fake = (torch.nn.ModuleList([Magi2Readout(spec, c) for c in (48, 64)]) for _ in range(3))
    weights = (torch.randn(48, 4), torch.randn(64, 4))

    def predictor(heads):
        def predict(inputs, times, queries):
            return tuple(
                head(x[:, :4] * s, w, queries) for x, s, head, w in zip(inputs, times, heads, weights, strict=True)
            )

        return predict

    callbacks = tuple(map(predictor, (student, teacher, fake)))
    batch = DTRInterval(rows, valid, step=1, q=0.58)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
    loss, before = batch.student_loss(*callbacks, iteration=200, tau=0.65, noise=noise)
    loss.backward()
    assert all(p.grad is None for p in (*teacher.parameters(), *fake.parameters(), *rows, *noise))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(head.b.abs().sum() > 0 for head in student)
    _, after = batch.student_loss(*callbacks, iteration=200, tau=0.65, noise=noise)
    assert all(not torch.allclose(a, b) for a, b in zip(before, after, strict=True))

    fresh = DTRInterval(tuple(x.detach() + 1 for x in rows), valid, step=1, q=0.68)
    fake_loss, carry = fresh.fake_loss(callbacks[0], callbacks[2], tau=0.55, noise=noise)
    fake_loss.backward()
    assert all(head.b.grad.abs().sum() > 0 for head in fake)
    assert all(p.grad is None for p in (*student.parameters(), *teacher.parameters(), *rows, *noise, *carry))


def test_fake_uses_interval_velocity_and_excludes_padding():
    rows = (torch.full((2, 48), 1.0), torch.full((3, 64), 2.0))
    valid = (torch.tensor([True, False]), torch.tensor([True, True, False]))
    noise = tuple(torch.full_like(x, 0.75) for x in rows)
    factor = torch.tensor(0.15, requires_grad=True)

    def student(inputs, times, queries):
        assert not torch.is_grad_enabled()
        return tuple(torch.stack((x * 0.1, x * 0.4)) for x in inputs)

    def fake(inputs, times, queries):
        torch.testing.assert_close(queries, torch.tensor([[1, 0.85]], dtype=torch.float64))
        for actual, expected in zip(times, (28 / 29, 12 / 13), strict=True):
            assert actual.item() == pytest.approx(expected)
        return tuple(factor.expand(1, *x.shape) for x in inputs)

    def evaluate():
        batch = DTRInterval(rows, valid, step=0, q=0.85)
        return batch.fake_loss(student, fake, tau=0.8, noise=noise)[0]

    loss = evaluate()
    expected = (factor - (0.75 - 0.6)) ** 2 + (factor - (0.75 - 1.2)) ** 2
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, factor)[0], torch.autograd.grad(expected, factor)[0])
    for x, eps in zip(rows, noise, strict=True):
        x[-1], eps[-1] = -1e5, 1e6
    torch.testing.assert_close(evaluate(), expected)


def test_invalid_query_and_nonfinite_targets_fail_closed():
    for pair in ((0.1, 0.3), (1, math.nan), (math.inf, 0.25)):
        with pytest.raises(ValueError, match="descend"):
            basis_coefficients(torch.tensor([pair]), 7, 128)
    rows = (torch.ones(2, 48), torch.ones(3, 64))
    valid = tuple(torch.ones(len(x), dtype=torch.bool) for x in rows)
    with pytest.raises(ValueError, match="inside"):
        DTRInterval(rows, valid, step=0, q=1.0)
    with pytest.raises(ValueError, match="mask"):
        DTRInterval(rows, (valid[0], ~valid[1]), step=0, q=0.81)

    def student(inputs, times, queries):
        return tuple(x.expand(len(queries), -1, -1) for x in inputs)

    def teacher(inputs, times, queries):
        return inputs[0], inputs[1] * math.nan

    with pytest.raises(FloatingPointError, match="Nonfinite"):
        DTRInterval(rows, valid, step=0, q=0.81).student_loss(student, teacher, student, iteration=199)


def _export_inputs():
    spec = ReadoutSpec(width=5)
    weights = tuple(torch.randn(c, spec.width) for c in (48, 64))
    heads = tuple(Magi2Readout(spec, c) for c in (48, 64))
    with torch.no_grad():
        for head in heads:
            head.b.normal_(std=0.2)
    return spec, weights, heads


def test_four_step_readout_round_trip(tmp_path):
    spec, weights, heads = _export_inputs()
    path = tmp_path / "heads.safetensors"
    save_readouts(path, weights, heads, base_id="tiny", revision="abc")
    equivalent = ReadoutSpec(width=spec.width, alpha=64)
    projections = load_readouts(path, weights, equivalent, base_id="tiny", revision="abc")
    queries = torch.linspace(1, 0, 5).unfold(0, 2, 1)
    for head, weight, folded in zip(heads, weights, projections, strict=True):
        hidden = torch.randn(3, spec.width)
        base = hidden @ weight.T
        continuous = head(hidden, weight, queries)
        actual = hidden @ folded.transpose(1, 2)
        torch.testing.assert_close(actual - base, continuous - base, atol=4e-6, rtol=2e-5)
        assert ((actual - base).abs().amax(dim=(1, 2)) > 1e-3).all()


def test_readout_rejects_wrong_base_missing_swapped_or_doubled_projections(tmp_path):
    spec, weights, heads = _export_inputs()
    path = tmp_path / "heads.safetensors"
    save_readouts(path, weights, heads, base_id="tiny", revision="abc")
    with pytest.raises(ValueError, match="manifest"):
        load_readouts(path, weights, spec, base_id="tiny", revision="different")
    with pytest.raises(ValueError, match="one application"):
        load_readouts(path, (weights[0] + 1, weights[1]), spec, base_id="tiny", revision="abc")
    with safe_open(path, framework="pt") as file:
        tensors = {key: file.get_tensor(key) for key in file.keys()}
        metadata = file.metadata()
    key = "final_linear_video.weight"
    folded = tensors[key]
    for wrong in (folded.flip(0), 2 * folded - weights[0], weights[0].expand_as(folded).contiguous()):
        save_file({**tensors, key: wrong}, path, metadata=metadata)
        with pytest.raises(ValueError, match="one application"):
            load_readouts(path, weights, spec, base_id="tiny", revision="abc")
    del tensors["final_linear_audio.b"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="keys"):
        load_readouts(path, weights, spec, base_id="tiny", revision="abc")
