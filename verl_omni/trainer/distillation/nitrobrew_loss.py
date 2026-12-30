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

"""Nitrobrew: fused, constant-memory KL divergence from hidden states.

Port of verl PR 6194's ``fsdp/nitrobrew_loss.py`` (Tilde Research), with the
``@torch.compile`` decorators removed (NPU eager runs are easier to verify on
Ascend) and multi-teacher (MOPD) grouping added.

Computes KL(teacher || student) or KL(student || teacher) without materialising
the full [N, V] teacher logit tensor. Teacher logits are reconstructed on the
fly as ``z @ W.T`` in vocabulary chunks of size C with single-pass
online-softmax; peak extra memory is O(N * C) per chunk instead of O(N * V).
"""

import math

import torch
from verl.workers.config import DistillationConfig
from verl.workers.engine.fsdp.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

_CHUNK_V: int = 1024


def _student_logsumexp(
    student_logits: torch.Tensor, inv_T_student: float | torch.Tensor, chunk_V: int, rows: torch.Tensor | None = None
) -> torch.Tensor:
    """Stable online logsumexp of the temperature-scaled student logits."""
    s_max = student_logits.max(dim=-1, keepdim=True).values
    if rows is not None:
        s_max = s_max.index_select(0, rows)
    s_max = s_max.float() * inv_T_student
    s_sum = torch.zeros_like(s_max.squeeze(1))
    for v in range(0, student_logits.shape[1], chunk_V):
        s_chunk = _student_chunk(student_logits, v, chunk_V, rows) * inv_T_student
        s_sum += (s_chunk - s_max).exp().sum(dim=1)
    return s_max.squeeze(1) + s_sum.log()


def _student_chunk(student_logits: torch.Tensor, start: int, chunk_V: int, rows: torch.Tensor | None) -> torch.Tensor:
    chunk = student_logits[:, start : start + chunk_V]
    if rows is not None:
        chunk = chunk.index_select(0, rows)
    return chunk.float()


def _fwd_chunk_update(
    z_f: torch.Tensor,  # (N, D_t) float32
    W_chunk: torch.Tensor,  # (C, D_t) float32
    zs_chunk: torch.Tensor,  # (N, C)   float32
    mt: torch.Tensor,  # (N,) running teacher max
    st: torch.Tensor,  # (N,) sum exp(zt - mt)
    tt: torch.Tensor,  # (N,) sum exp(zt - mt) * zt
    ut: torch.Tensor,  # (N,) sum exp(zt - mt) * zs_clamped
    tc: torch.Tensor,  # (N,) sum exp(zt - mt) * 1{zs > s_min}
    s_min: torch.Tensor,  # (N, 1) floor for student logits
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-softmax update for one teacher vocab chunk."""
    zt = z_f @ W_chunk.T
    tile_mt = zt.max(dim=1).values
    new_mt = torch.maximum(mt, tile_mt)
    alpha = (mt - new_mt).exp()
    pt = (zt - new_mt.unsqueeze(1)).exp()
    st = st * alpha + pt.sum(dim=1)
    tt = tt * alpha + (pt * zt).sum(dim=1)
    zs_clamped = torch.maximum(zs_chunk, s_min)
    ut = ut * alpha + (pt * zs_clamped).sum(dim=1)
    # teacher mass on unclamped vocab, for the clamped backward below
    tc = tc * alpha + (pt * (zs_chunk > s_min)).sum(dim=1)
    return new_mt, st, tt, ut, tc


def _chunked_kl_forward(
    z: torch.Tensor,  # (N, D_t)
    W: torch.Tensor,  # (V, D_t)
    student_logits: torch.Tensor,  # (N, V)
    chunk_V: int = _CHUNK_V,
    temperature: float = 1.0,
    log_prob_min_clamp: float | None = None,
    inv_T_student: float | torch.Tensor | None = None,
    *,
    rows: torch.Tensor | None = None,
    s_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass chunked forward.

    Returns (kl, t_lse, s_lse, t_unc) all (N,) float32. ``t_unc`` is the teacher
    mass on unclamped vocabulary, kept for the clamped backward; with no clamp
    it equals 1 exactly.
    """
    N = z.shape[0]
    V = W.shape[0]
    device = z.device

    z_f = z.float()
    # native dtype on device; the fp32 cast happens per chunk slice below
    W_dev = W.to(device=device)
    inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
    if inv_T_student is None:
        inv_T_student = inv_T_teacher
    if inv_T_teacher != 1.0:
        z_f = z_f * inv_T_teacher
    scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0

    if s_lse is None:
        s_lse = _student_logsumexp(student_logits, inv_T_student, chunk_V)

    if log_prob_min_clamp is not None:
        s_min = (s_lse + log_prob_min_clamp).unsqueeze(1)
    else:
        s_min = torch.full((1, 1), float("-inf"), dtype=torch.float32, device=device)

    mt = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
    st = torch.zeros(N, dtype=torch.float32, device=device)
    tt = torch.zeros(N, dtype=torch.float32, device=device)
    ut = torch.zeros(N, dtype=torch.float32, device=device)
    tc = torch.zeros(N, dtype=torch.float32, device=device)

    for v in range(0, V, chunk_V):
        s_chunk = _student_chunk(student_logits, v, chunk_V, rows)
        if scale_student:
            s_chunk = s_chunk * inv_T_student
        mt, st, tt, ut, tc = _fwd_chunk_update(
            z_f,
            W_dev[v : v + chunk_V].float(),
            s_chunk,
            mt,
            st,
            tt,
            ut,
            tc,
            s_min,
        )

    t_lse = mt + st.log()
    kl = tt / st - t_lse - ut / st + s_lse
    t_unc = tc / st
    return kl, t_lse, s_lse, t_unc


def _bwd_chunk(
    z_f: torch.Tensor,  # (N, D_t) float32
    W_chunk: torch.Tensor,  # (C, D_t) float32
    zs_chunk: torch.Tensor,  # (N, C)   float32
    t_lse: torch.Tensor,  # (N,)
    s_lse: torch.Tensor,  # (N,)
    grad: torch.Tensor,  # (N,)
    t_unc: torch.Tensor | None = None,  # (N,) teacher mass above the floor
    s_min: torch.Tensor | None = None,  # (N, 1) floor for student logits
) -> torch.Tensor:
    """d(KL)/d(student_logits) for one vocab chunk. Returns (N, C).

    Unclamped: p_S(v) - p_T(v). With the forward's log_prob_min_clamp floor:
    p_S(v) * U - p_T(v) * 1{zs_v > s_lse + clamp}, where U is the teacher
    mass on unclamped vocab — the floor freezes the teacher term where it
    binds, while s_lse keeps coupling every logit into the student term.
    """
    zt = z_f @ W_chunk.T
    p_T = (zt - t_lse.unsqueeze(1)).exp()
    p_S = (zs_chunk - s_lse.unsqueeze(1)).exp()
    if t_unc is None:
        return (p_S - p_T) * grad.unsqueeze(1)
    return (p_S * t_unc.unsqueeze(1) - p_T * (zs_chunk > s_min)) * grad.unsqueeze(1)


class _NitrobrewKL(torch.autograd.Function):
    """KL(p_T || p_S) with chunked forward and backward over vocab axis."""

    @staticmethod
    def forward(
        ctx,
        z,
        W,
        student_logits,
        chunk_V,
        temperature=1.0,
        log_prob_min_clamp=None,
        inv_T_student: float | torch.Tensor | None = None,
    ):
        inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
        if inv_T_student is None:
            inv_T_student = inv_T_teacher
        kl, t_lse, s_lse, t_unc = _chunked_kl_forward(
            z,
            W,
            student_logits,
            chunk_V,
            temperature,
            log_prob_min_clamp,
            inv_T_student,
        )
        inv_T_student_tensor = inv_T_student if isinstance(inv_T_student, torch.Tensor) else None
        ctx.save_for_backward(z, W, student_logits, t_lse, s_lse, t_unc, inv_T_student_tensor)
        ctx.inv_T_student = inv_T_student if inv_T_student_tensor is None else None
        ctx.chunk_V = chunk_V
        ctx.inv_T_teacher = inv_T_teacher
        ctx.log_prob_min_clamp = log_prob_min_clamp
        return kl

    @staticmethod
    def backward(ctx, grad_output):
        z, W, student_logits, t_lse, s_lse, t_unc, inv_T_student_tensor = ctx.saved_tensors
        chunk_V = ctx.chunk_V
        inv_T_teacher = ctx.inv_T_teacher
        inv_T_student = ctx.inv_T_student if inv_T_student_tensor is None else inv_T_student_tensor
        clamp = ctx.log_prob_min_clamp
        grad_s = torch.empty_like(student_logits)
        _write_kl_gradient(
            z, W, student_logits, t_lse, s_lse, t_unc, grad_output, grad_s, chunk_V, inv_T_teacher, inv_T_student, clamp
        )
        return None, None, grad_s, None, None, None, None


def _rev_fwd_chunk(
    z_f: torch.Tensor,  # (N, D_t)
    W_chunk: torch.Tensor,  # (C, D_t)
    zs_chunk: torch.Tensor,  # (N, C)
    s_lse: torch.Tensor,  # (N,) pre-computed student log-partition
    mt: torch.Tensor,  # (N,) running teacher max
    st: torch.Tensor,  # (N,) running sum exp(z_t - mt)
    ut: torch.Tensor,  # (N,) running sum p_S * z_t
    et: torch.Tensor,  # (N,) running sum p_S * z_s
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Online-softmax update for one teacher vocab chunk of reverse KL."""
    zt = z_f @ W_chunk.T

    tile_mt = zt.max(dim=1).values
    new_mt = torch.maximum(mt, tile_mt)
    alpha = (mt - new_mt).exp()
    st = st * alpha + (zt - new_mt.unsqueeze(1)).exp().sum(dim=1)

    ps_chunk = (zs_chunk - s_lse.unsqueeze(1)).exp()
    ut = ut + (ps_chunk * zt).sum(dim=1)
    et = et + (ps_chunk * zs_chunk).sum(dim=1)

    return new_mt, st, ut, et


def _chunked_reverse_kl_forward(
    z: torch.Tensor,  # (N, D_t)
    W: torch.Tensor,  # (V, D_t)
    student_logits: torch.Tensor,  # (N, V)
    chunk_V: int = _CHUNK_V,
    temperature: float = 1.0,
    inv_T_student: float | torch.Tensor | None = None,
    *,
    rows: torch.Tensor | None = None,
    s_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked reverse KL forward. Returns (kl, t_lse, s_lse) all (N,) float32."""
    N = z.shape[0]
    V = W.shape[0]
    device = z.device

    z_f = z.float()
    # native dtype on device; the fp32 cast happens per chunk slice below
    W_dev = W.to(device=device)
    inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
    if inv_T_student is None:
        inv_T_student = inv_T_teacher
    if inv_T_teacher != 1.0:
        z_f = z_f * inv_T_teacher
    scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0

    if s_lse is None:
        s_lse = _student_logsumexp(student_logits, inv_T_student, chunk_V)

    mt = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
    st = torch.zeros(N, dtype=torch.float32, device=device)
    ut = torch.zeros(N, dtype=torch.float32, device=device)
    et = torch.zeros(N, dtype=torch.float32, device=device)

    for v in range(0, V, chunk_V):
        s_chunk = _student_chunk(student_logits, v, chunk_V, rows)
        if scale_student:
            s_chunk = s_chunk * inv_T_student
        mt, st, ut, et = _rev_fwd_chunk(
            z_f,
            W_dev[v : v + chunk_V].float(),
            s_chunk,
            s_lse,
            mt,
            st,
            ut,
            et,
        )

    t_lse = mt + st.log()
    kl = et - ut - s_lse + t_lse
    return kl, t_lse, s_lse


def _rev_bwd_chunk(
    z_f: torch.Tensor,  # (N, D_t)
    W_chunk: torch.Tensor,  # (C, D_t)
    zs_chunk: torch.Tensor,  # (N, C)
    t_lse: torch.Tensor,  # (N,)
    s_lse: torch.Tensor,  # (N,)
    kl: torch.Tensor,  # (N,)
    grad: torch.Tensor,  # (N,)
) -> torch.Tensor:
    """dKL(p_S||p_T)/dz_s(v) = p_S(v) * [log(p_S(v)/p_T(v)) - KL]. Returns (N, C)."""
    zt = z_f @ W_chunk.T
    log_ps = zs_chunk - s_lse.unsqueeze(1)
    log_pt = zt - t_lse.unsqueeze(1)
    ps = log_ps.exp()
    return ps * (log_ps - log_pt - kl.unsqueeze(1)) * grad.unsqueeze(1)


class _NitrobrewReverseKL(torch.autograd.Function):
    """KL(p_S || p_T) with chunked forward and backward over vocab axis."""

    @staticmethod
    def forward(ctx, z, W, student_logits, chunk_V, temperature=1.0, inv_T_student: float | torch.Tensor | None = None):
        inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
        if inv_T_student is None:
            inv_T_student = inv_T_teacher
        kl, t_lse, s_lse = _chunked_reverse_kl_forward(z, W, student_logits, chunk_V, temperature, inv_T_student)
        inv_T_student_tensor = inv_T_student if isinstance(inv_T_student, torch.Tensor) else None
        ctx.save_for_backward(z, W, student_logits, t_lse, s_lse, kl, inv_T_student_tensor)
        ctx.inv_T_student = inv_T_student if inv_T_student_tensor is None else None
        ctx.chunk_V = chunk_V
        ctx.inv_T_teacher = inv_T_teacher
        return kl

    @staticmethod
    def backward(ctx, grad_output):
        z, W, student_logits, t_lse, s_lse, kl, inv_T_student_tensor = ctx.saved_tensors
        inv_T_student = ctx.inv_T_student if inv_T_student_tensor is None else inv_T_student_tensor
        grad_s = torch.empty_like(student_logits)
        _write_kl_gradient(
            z,
            W,
            student_logits,
            t_lse,
            s_lse,
            kl,
            grad_output,
            grad_s,
            ctx.chunk_V,
            ctx.inv_T_teacher,
            inv_T_student,
            None,
            reverse=True,
        )
        return None, None, grad_s, None, None, None


def _write_kl_gradient(
    z: torch.Tensor,
    W: torch.Tensor,
    student_logits: torch.Tensor,
    t_lse: torch.Tensor,
    s_lse: torch.Tensor,
    kl_or_t_unc: torch.Tensor,
    grad_output: torch.Tensor,
    grad_s: torch.Tensor,
    chunk_V: int,
    inv_T_teacher: float,
    inv_T_student: float | torch.Tensor,
    clamp: float | None,
    *,
    reverse: bool = False,
    rows: torch.Tensor | None = None,
) -> None:
    z_f = z.float()
    W_dev = W.to(device=z.device)
    if inv_T_teacher != 1.0:
        z_f = z_f * inv_T_teacher
    scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0
    grad = grad_output.float()
    s_min = (s_lse + clamp).unsqueeze(1) if clamp is not None else None
    t_unc = kl_or_t_unc if clamp is not None else None

    for v in range(0, student_logits.shape[1], chunk_V):
        s_chunk = _student_chunk(student_logits, v, chunk_V, rows)
        if scale_student:
            s_chunk = s_chunk * inv_T_student
        W_chunk = W_dev[v : v + chunk_V].float()
        if reverse:
            g_chunk = _rev_bwd_chunk(z_f, W_chunk, s_chunk, t_lse, s_lse, kl_or_t_unc, grad)
        else:
            g_chunk = _bwd_chunk(z_f, W_chunk, s_chunk, t_lse, s_lse, grad, t_unc, s_min)

        if scale_student:
            g_chunk = g_chunk * inv_T_student
        g_chunk = g_chunk.to(student_logits.dtype)
        grad_chunk = grad_s[:, v : v + chunk_V]
        if rows is None:
            grad_chunk.copy_(g_chunk)
        else:
            grad_chunk.index_copy_(0, rows, g_chunk)


class _GroupedNitrobrewKL(torch.autograd.Function):
    """Route each vocabulary chunk by teacher and write into one student gradient."""

    @staticmethod
    def forward(ctx, z, student_logits, teacher_rows, temperature, inv_T_student, clamp, reverse, *weights):
        inv_T_student_tensor = inv_T_student if isinstance(inv_T_student, torch.Tensor) else None
        out = student_logits.new_full((student_logits.shape[0],), float("nan"), dtype=torch.float32)
        ctx.all_rows = sum(rows.numel() for rows in teacher_rows) == out.numel()
        if ctx.all_rows:
            s_lse = _student_logsumexp(student_logits, inv_T_student, _CHUNK_V)
        else:
            s_lse = torch.empty_like(out)
            if teacher_rows:
                selected = teacher_rows[0] if len(teacher_rows) == 1 else torch.cat(teacher_rows)
                selected_scale = (
                    inv_T_student if inv_T_student_tensor is None else inv_T_student_tensor.index_select(0, selected)
                )
                s_lse.index_copy_(0, selected, _student_logsumexp(student_logits, selected_scale, _CHUNK_V, selected))
        saved_groups = []
        for rows, W in zip(teacher_rows, weights, strict=True):
            z_group = z.index_select(0, rows)
            s_lse_group = s_lse.index_select(0, rows)
            inv_T_student_group = (
                inv_T_student if inv_T_student_tensor is None else inv_T_student_tensor.index_select(0, rows)
            )
            if reverse:
                kl, t_lse, _ = _chunked_reverse_kl_forward(
                    z_group, W, student_logits, _CHUNK_V, temperature, inv_T_student_group, rows=rows, s_lse=s_lse_group
                )
                kl_or_t_unc = kl
            else:
                kl, t_lse, _, kl_or_t_unc = _chunked_kl_forward(
                    z_group,
                    W,
                    student_logits,
                    _CHUNK_V,
                    temperature,
                    clamp,
                    inv_T_student_group,
                    rows=rows,
                    s_lse=s_lse_group,
                )
            out.index_copy_(0, rows, kl)
            saved_groups.extend((rows, W, t_lse, s_lse_group, kl_or_t_unc))
        ctx.save_for_backward(z, student_logits, inv_T_student_tensor, *saved_groups)
        ctx.inv_T_student = inv_T_student if inv_T_student_tensor is None else None
        ctx.inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
        ctx.clamp = None if reverse else clamp
        ctx.reverse = reverse
        return out

    @staticmethod
    def backward(ctx, grad_output):
        z, student_logits, inv_T_student_tensor, *saved_groups = ctx.saved_tensors
        grad_s = torch.empty_like(student_logits) if ctx.all_rows else torch.zeros_like(student_logits)
        for start in range(0, len(saved_groups), 5):
            rows, W, t_lse, s_lse, kl_or_t_unc = saved_groups[start : start + 5]
            inv_T_student_group = (
                ctx.inv_T_student if inv_T_student_tensor is None else inv_T_student_tensor.index_select(0, rows)
            )
            _write_kl_gradient(
                z.index_select(0, rows),
                W,
                student_logits,
                t_lse,
                s_lse,
                kl_or_t_unc,
                grad_output.index_select(0, rows),
                grad_s,
                _CHUNK_V,
                ctx.inv_T_teacher,
                inv_T_student_group,
                ctx.clamp,
                reverse=ctx.reverse,
                rows=rows,
            )
        return (None, grad_s, None, None, None, None, None) + (None,) * (len(saved_groups) // 5)


def hidden_token_count(teacher_hidden_states: torch.Tensor) -> int:
    """Total packed token count of a batch of teacher hidden states."""
    if teacher_hidden_states.is_nested:
        return teacher_hidden_states.values().shape[0]
    return teacher_hidden_states.numel() // teacher_hidden_states.shape[-1]


def _unpack_hidden_states(
    teacher_hidden_states: torch.Tensor,
    student_logits: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Convert nested teacher hidden states to flat packed tensor. Returns (z, T_sp)."""
    if teacher_hidden_states.is_nested:
        z = teacher_hidden_states.values().unsqueeze(0)
    else:
        z = teacher_hidden_states.flatten(0, 1).unsqueeze(0)

    if get_ulysses_sequence_parallel_world_size() > 1:
        z = slice_input_tensor(z, dim=1)

    assert z.shape[:2] == student_logits.shape[:2], (
        f"Shape mismatch: z {z.shape[:2]} vs student_logits {student_logits.shape[:2]}"
    )
    return z, z.shape[1]


def _student_inverse_temperature(
    student_logit_scale: float | torch.Tensor,
    key_ids: torch.Tensor,
    logits_dtype: torch.dtype,
    inv_T_teacher: float,
) -> float | torch.Tensor:
    inv_T_student: float | torch.Tensor
    if isinstance(student_logit_scale, torch.Tensor):
        assert student_logit_scale.shape == key_ids.shape, "student_logit_scale must match packed teacher_key_ids"
        scale: float | torch.Tensor = (
            student_logit_scale if student_logit_scale.is_floating_point() else student_logit_scale.float()
        )
        effective_scale: float | torch.Tensor = (
            torch.where(scale > 0, scale.clamp(min=1e-8), 0.0).to(device=key_ids.device, dtype=logits_dtype).float()
        )
        inv_T_student = (effective_scale * inv_T_teacher).unsqueeze(1)
        if not (torch.isfinite(inv_T_student) & (inv_T_student > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    else:
        if student_logit_scale == 1.0:
            inv_T_student = inv_T_teacher
        else:
            scale = float(student_logit_scale)
            if not (math.isfinite(scale) and scale > 0.0):
                raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
            effective_scale = float(torch.tensor(max(scale, 1e-8), dtype=logits_dtype).float().item())
            inv_T_student = effective_scale * inv_T_teacher
        if inv_T_student != 1.0:
            inv_T_student = float(torch.tensor(inv_T_student, dtype=torch.float32).item())
        if not (math.isfinite(inv_T_student) and inv_T_student > 0.0):
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    return inv_T_student


def _grouped_nitrobrew_kl(
    student_logits: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_key_ids: torch.Tensor,
    teacher_unembeds: dict[int, torch.Tensor],
    config: DistillationConfig,
    reverse: bool = False,
    response_rows: torch.Tensor | None = None,
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    """Nitrobrew KL with per-token teacher routing (MOPD).

    Tokens are grouped by ``teacher_key_ids`` within each vocabulary chunk.

    Args:
        student_logits: [N, V] full student logits (rmpad).
        teacher_hidden_states: nested [bsz, S, D] or flat [N, D].
        teacher_key_ids: [T] int teacher id per packed token; sharded here to
            the local Ulysses slice when sequence parallelism is active.
        teacher_unembeds: id -> unembedding [V, D].
        config: DistillationConfig (kd_temperature, log_prob_min_clamp).
        reverse: KL(p_S || p_T) instead of KL(p_T || p_S).
        response_rows: Optional packed mask of logits predicting response tokens.
        student_logit_scale: Positive rollout temperature, scalar or [T],
            compensating for the engine's prior division of student logits.

    Returns:
        {"distillation_losses": [1, N] float32 per-token KL}.
    """
    z, T_sp = _unpack_hidden_states(teacher_hidden_states, student_logits)
    z_flat = z.view(T_sp, -1)  # [T, D]
    s_flat = student_logits.view(T_sp, -1)  # [T, V]
    device = z_flat.device

    loss_config = config.distillation_loss

    key_ids = teacher_key_ids.to(device=device, dtype=torch.long)
    if response_rows is not None:
        response_rows = response_rows.to(device=device, dtype=torch.bool)
    inv_T_teacher = 1.0 / loss_config.kd_temperature if loss_config.kd_temperature != 0.0 else 1.0
    inv_T_student = _student_inverse_temperature(student_logit_scale, key_ids, s_flat.dtype, inv_T_teacher)
    sp_size = get_ulysses_sequence_parallel_world_size()
    if sp_size > 1:
        if isinstance(inv_T_student, torch.Tensor):
            pad_size = (-key_ids.numel()) % sp_size
            if pad_size:
                inv_T_student = torch.cat((inv_T_student, inv_T_student.new_full((pad_size, 1), inv_T_teacher)))
            inv_T_student = slice_input_tensor(inv_T_student.unsqueeze(0), dim=1).squeeze(0)
        # ``z`` was sharded to the local Ulysses slice in _unpack_hidden_states,
        # but the key ids were built over the full packed length — shard them
        # with the same boundaries before the row-count check.
        key_ids = slice_input_tensor(key_ids.unsqueeze(0), dim=1).squeeze(0)
        if response_rows is not None:
            response_rows = slice_input_tensor(response_rows.unsqueeze(0), dim=1).squeeze(0)
    assert key_ids.shape[0] == T_sp, f"teacher_key_ids rows ({key_ids.shape[0]}) != tokens ({T_sp})"

    if response_rows is not None:
        assert response_rows.shape == key_ids.shape
        registered = torch.zeros_like(response_rows)
    teacher_rows, weights = [], []
    for kid, W in teacher_unembeds.items():
        mask = key_ids == int(kid)
        if response_rows is not None:
            registered |= mask
            mask &= response_rows
        rows = mask.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        if rows.numel() == T_sp:
            W_dev = W.to(device=device)
            if reverse:
                out = _NitrobrewReverseKL.apply(
                    z_flat, W_dev, s_flat, _CHUNK_V, loss_config.kd_temperature, inv_T_student
                )
            else:
                out = _NitrobrewKL.apply(
                    z_flat,
                    W_dev,
                    s_flat,
                    _CHUNK_V,
                    loss_config.kd_temperature,
                    loss_config.log_prob_min_clamp,
                    inv_T_student,
                )
            break
        teacher_rows.append(rows)
        weights.append(W.to(device=device))
    else:
        out = _GroupedNitrobrewKL.apply(
            z_flat,
            s_flat,
            teacher_rows,
            loss_config.kd_temperature,
            inv_T_student,
            loss_config.log_prob_min_clamp,
            reverse,
            *weights,
        )

    if response_rows is not None:
        # Unregistered teachers must still fail the coverage check on prompt-only rows.
        out = out.masked_fill(registered & ~response_rows, 0.0)
    missing = torch.isnan(out).sum().item()
    if missing:
        raise RuntimeError(
            f"{missing}/{T_sp} tokens had no registered teacher unembedding; "
            f"teacher_key_to_id mapping and teacher_unembeds must cover all routes."
        )
    return {"distillation_losses": out.view(1, T_sp)}


def compute_nitrobrew_multi_kl(
    student_logits: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_key_ids: torch.Tensor,
    teacher_unembeds: dict[int, torch.Tensor],
    config: DistillationConfig,
    data_format: str,
    response_rows: torch.Tensor | None = None,
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    return _grouped_nitrobrew_kl(
        student_logits,
        teacher_hidden_states,
        teacher_key_ids,
        teacher_unembeds,
        config,
        reverse=False,
        response_rows=response_rows,
        student_logit_scale=student_logit_scale,
    )


def compute_nitrobrew_multi_reverse_kl(
    student_logits: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_key_ids: torch.Tensor,
    teacher_unembeds: dict[int, torch.Tensor],
    config: DistillationConfig,
    data_format: str,
    response_rows: torch.Tensor | None = None,
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    return _grouped_nitrobrew_kl(
        student_logits,
        teacher_hidden_states,
        teacher_key_ids,
        teacher_unembeds,
        config,
        reverse=True,
        response_rows=response_rows,
        student_logit_scale=student_logit_scale,
    )
