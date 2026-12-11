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
from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor
from verl.workers.config import DistillationConfig

_CHUNK_V: int = 1024


def _inverse_temperatures(
    temperature: float,
    student_logit_scale: float | torch.Tensor,
    student_logits: torch.Tensor,
) -> tuple[float, float | torch.Tensor]:
    inv_T_teacher = 1.0 / temperature if temperature != 0.0 else 1.0
    if isinstance(student_logit_scale, torch.Tensor):
        if not (torch.isfinite(student_logit_scale) & (student_logit_scale > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
        effective_scale: float | torch.Tensor = (
            student_logit_scale.to(device=student_logits.device, dtype=torch.float64)
            .clamp(min=1e-8)
            .to(student_logits.dtype)
            .float()
            .unsqueeze(-1)
        )
        if not (torch.isfinite(effective_scale) & (effective_scale > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    elif not (math.isfinite(student_logit_scale) and student_logit_scale > 0.0):
        raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    elif student_logit_scale == 1.0:
        effective_scale = 1.0
    else:
        effective_scale = float(
            torch.tensor(max(float(student_logit_scale), 1e-8), dtype=student_logits.dtype).float().item()
        )
        if not (math.isfinite(effective_scale) and effective_scale > 0.0):
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    inv_T_student = effective_scale * inv_T_teacher
    if isinstance(inv_T_student, torch.Tensor):
        if not (torch.isfinite(inv_T_student) & (inv_T_student > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    elif not (math.isfinite(inv_T_student) and inv_T_student > 0.0):
        raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    return inv_T_teacher, inv_T_student


def _student_logsumexp(student_logits: torch.Tensor, inv_T_student: float | torch.Tensor, chunk_V: int) -> torch.Tensor:
    """Stable online logsumexp of the temperature-scaled student logits."""
    N = student_logits.shape[0]
    device = student_logits.device
    s_max = student_logits.max(dim=-1, keepdim=True).values.float() * inv_T_student
    s_sum = torch.zeros(N, dtype=torch.float32, device=device)
    for v in range(0, student_logits.shape[1], chunk_V):
        s_chunk = student_logits[:, v : v + chunk_V].float() * inv_T_student
        s_sum += (s_chunk - s_max).exp().sum(dim=1)
    return s_max.squeeze(1) + s_sum.log()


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
    student_logit_scale: float | torch.Tensor = 1.0,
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
    inv_T_teacher, inv_T_student = _inverse_temperatures(temperature, student_logit_scale, student_logits)
    if inv_T_teacher != 1.0:
        z_f = z_f * inv_T_teacher
    scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0

    # no full [N, V] float32 copy of the student logits: logsumexp online, slices raw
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
        s_chunk = student_logits[:, v : v + chunk_V].float()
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
    def forward(ctx, z, W, student_logits, chunk_V, temperature=1.0, log_prob_min_clamp=None, student_logit_scale=1.0):
        kl, t_lse, s_lse, t_unc = _chunked_kl_forward(
            z,
            W,
            student_logits,
            chunk_V,
            temperature,
            log_prob_min_clamp,
            student_logit_scale,
        )
        scale_tensor = student_logit_scale if isinstance(student_logit_scale, torch.Tensor) else None
        ctx.save_for_backward(z, W, student_logits, t_lse, s_lse, t_unc, scale_tensor)
        ctx.student_logit_scale = student_logit_scale if scale_tensor is None else None
        ctx.chunk_V = chunk_V
        ctx.temperature = temperature
        ctx.log_prob_min_clamp = log_prob_min_clamp
        return kl

    @staticmethod
    def backward(ctx, grad_output):
        z, W, student_logits, t_lse, s_lse, t_unc, scale_tensor = ctx.saved_tensors
        chunk_V = ctx.chunk_V
        temperature = ctx.temperature
        student_logit_scale = ctx.student_logit_scale if scale_tensor is None else scale_tensor
        clamp = ctx.log_prob_min_clamp
        N, V = student_logits.shape
        device = z.device

        z_f = z.float()
        # native dtype on device; the fp32 cast happens per chunk slice below
        W_dev = W.to(device=device)
        inv_T_teacher, inv_T_student = _inverse_temperatures(temperature, student_logit_scale, student_logits)
        if inv_T_teacher != 1.0:
            z_f = z_f * inv_T_teacher
        scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0
        grad = grad_output.float()
        if clamp is not None:
            s_min = (s_lse + clamp).unsqueeze(1)
        else:
            t_unc, s_min = None, None

        grad_s = torch.empty(N, V, dtype=student_logits.dtype, device=device)
        for v in range(0, V, chunk_V):
            s_chunk = student_logits[:, v : v + chunk_V].float()
            if scale_student:
                s_chunk = s_chunk * inv_T_student
            g_chunk = _bwd_chunk(
                z_f,
                W_dev[v : v + chunk_V].float(),
                s_chunk,
                t_lse,
                s_lse,
                grad,
                t_unc,
                s_min,
            )

            if scale_student:
                g_chunk = g_chunk * inv_T_student
            grad_s[:, v : v + chunk_V] = g_chunk.to(student_logits.dtype)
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
    student_logit_scale: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked reverse KL forward. Returns (kl, t_lse, s_lse) all (N,) float32."""
    N = z.shape[0]
    V = W.shape[0]
    device = z.device

    z_f = z.float()
    # native dtype on device; the fp32 cast happens per chunk slice below
    W_dev = W.to(device=device)
    inv_T_teacher, inv_T_student = _inverse_temperatures(temperature, student_logit_scale, student_logits)
    if inv_T_teacher != 1.0:
        z_f = z_f * inv_T_teacher
    scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0

    # no full [N, V] float32 copy of the student logits: logsumexp online, slices raw
    s_lse = _student_logsumexp(student_logits, inv_T_student, chunk_V)

    mt = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
    st = torch.zeros(N, dtype=torch.float32, device=device)
    ut = torch.zeros(N, dtype=torch.float32, device=device)
    et = torch.zeros(N, dtype=torch.float32, device=device)

    for v in range(0, V, chunk_V):
        s_chunk = student_logits[:, v : v + chunk_V].float()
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
    def forward(ctx, z, W, student_logits, chunk_V, temperature=1.0, student_logit_scale=1.0):
        kl, t_lse, s_lse = _chunked_reverse_kl_forward(z, W, student_logits, chunk_V, temperature, student_logit_scale)
        scale_tensor = student_logit_scale if isinstance(student_logit_scale, torch.Tensor) else None
        ctx.save_for_backward(z, W, student_logits, t_lse, s_lse, kl, scale_tensor)
        ctx.student_logit_scale = student_logit_scale if scale_tensor is None else None
        ctx.chunk_V = chunk_V
        ctx.temperature = temperature
        return kl

    @staticmethod
    def backward(ctx, grad_output):
        z, W, student_logits, t_lse, s_lse, kl, scale_tensor = ctx.saved_tensors
        chunk_V = ctx.chunk_V
        temperature = ctx.temperature
        student_logit_scale = ctx.student_logit_scale if scale_tensor is None else scale_tensor
        N, V = student_logits.shape

        z_f = z.float()
        # native dtype on device; the fp32 cast happens per chunk slice below
        W_dev = W.to(device=z.device)
        inv_T_teacher, inv_T_student = _inverse_temperatures(temperature, student_logit_scale, student_logits)
        if inv_T_teacher != 1.0:
            z_f = z_f * inv_T_teacher
        scale_student = isinstance(inv_T_student, torch.Tensor) or inv_T_student != 1.0
        grad = grad_output.float()

        grad_s = torch.empty(N, V, dtype=student_logits.dtype, device=z.device)
        for v in range(0, V, chunk_V):
            s_chunk = student_logits[:, v : v + chunk_V].float()
            if scale_student:
                s_chunk = s_chunk * inv_T_student
            g_chunk = _rev_bwd_chunk(
                z_f,
                W_dev[v : v + chunk_V].float(),
                s_chunk,
                t_lse,
                s_lse,
                kl,
                grad,
            )

            if scale_student:
                g_chunk = g_chunk * inv_T_student

            grad_s[:, v : v + chunk_V] = g_chunk.to(student_logits.dtype)

        return None, None, grad_s, None, None, None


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


def _grouped_nitrobrew_kl(
    student_logits: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_key_ids: torch.Tensor,
    teacher_unembeds: dict[int, torch.Tensor],
    config: DistillationConfig,
    reverse: bool = False,
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    """Nitrobrew KL with per-token teacher routing (MOPD).

    Tokens are grouped by ``teacher_key_ids``; each group runs the
    single-teacher kernel with that teacher's unembedding.

    Args:
        student_logits: [N, V] full student logits (rmpad).
        teacher_hidden_states: nested [bsz, S, D] or flat [N, D].
        teacher_key_ids: [T] int teacher id per packed token; sharded here to
            the local Ulysses slice when sequence parallelism is active.
        teacher_unembeds: id -> unembedding [V, D].
        config: DistillationConfig (kd_temperature, log_prob_min_clamp).
        reverse: KL(p_S || p_T) instead of KL(p_T || p_S).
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
    out = torch.full((T_sp,), float("nan"), dtype=torch.float32, device=device)

    key_ids = teacher_key_ids.to(device=device, dtype=torch.long)
    if isinstance(student_logit_scale, torch.Tensor):
        assert student_logit_scale.shape == key_ids.shape, "student_logit_scale must match packed teacher_key_ids"
        if not (torch.isfinite(student_logit_scale) & (student_logit_scale > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
        student_logit_scale = (
            student_logit_scale.to(device=device, dtype=torch.float64).clamp(min=1e-8).to(dtype=torch.float32)
        )
        if not (torch.isfinite(student_logit_scale) & (student_logit_scale > 0)).all():
            raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    elif not (
        math.isfinite(student_logit_scale)
        and student_logit_scale > 0.0
        and student_logit_scale <= torch.finfo(torch.float32).max
    ):
        raise ValueError("student_logit_scale must be finite and positive for rollout temperature")
    else:
        student_logit_scale = max(float(student_logit_scale), 1e-8)
    sp_size = get_ulysses_sequence_parallel_world_size()
    if sp_size > 1:
        pad_size = (-key_ids.numel()) % sp_size
        if pad_size and not isinstance(student_logit_scale, torch.Tensor) and student_logit_scale != 1.0:
            student_logit_scale = torch.full_like(key_ids, student_logit_scale, dtype=torch.float32)
        if isinstance(student_logit_scale, torch.Tensor):
            if pad_size:
                student_logit_scale = torch.cat((student_logit_scale, student_logit_scale.new_ones(pad_size)))
            student_logit_scale = slice_input_tensor(student_logit_scale.unsqueeze(0), dim=1).squeeze(0)
        # ``z`` was sharded to the local Ulysses slice in _unpack_hidden_states,
        # but the key ids were built over the full packed length — shard them
        # with the same boundaries before the row-count check.
        key_ids = slice_input_tensor(key_ids.unsqueeze(0), dim=1).squeeze(0)
    assert key_ids.shape[0] == T_sp, f"teacher_key_ids rows ({key_ids.shape[0]}) != tokens ({T_sp})"

    fn = _NitrobrewReverseKL if reverse else _NitrobrewKL
    for kid, W in teacher_unembeds.items():
        mask = key_ids == int(kid)
        if not mask.any():
            continue
        if bool(mask.all()):
            # Single group covering every token: boolean indexing would copy
            # the full [T, V] student logits for nothing — index directly.
            z_g, s_g, out_mask = z_flat, s_flat, slice(None)
        else:
            z_g, s_g, out_mask = z_flat[mask], s_flat[mask], mask
        scale_g = (
            student_logit_scale[out_mask] if isinstance(student_logit_scale, torch.Tensor) else student_logit_scale
        )
        if reverse:
            kl = fn.apply(
                z_g,
                W.to(device=device),
                s_g,
                _CHUNK_V,
                loss_config.kd_temperature,
                scale_g,
            )
        else:
            kl = fn.apply(
                z_g,
                W.to(device=device),
                s_g,
                _CHUNK_V,
                loss_config.kd_temperature,
                loss_config.log_prob_min_clamp,
                scale_g,
            )
        out[out_mask] = kl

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
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    return _grouped_nitrobrew_kl(
        student_logits,
        teacher_hidden_states,
        teacher_key_ids,
        teacher_unembeds,
        config,
        reverse=False,
        student_logit_scale=student_logit_scale,
    )


def compute_nitrobrew_multi_reverse_kl(
    student_logits: torch.Tensor,
    teacher_hidden_states: torch.Tensor,
    teacher_key_ids: torch.Tensor,
    teacher_unembeds: dict[int, torch.Tensor],
    config: DistillationConfig,
    data_format: str,
    student_logit_scale: float | torch.Tensor = 1.0,
) -> dict[str, torch.Tensor]:
    return _grouped_nitrobrew_kl(
        student_logits,
        teacher_hidden_states,
        teacher_key_ids,
        teacher_unembeds,
        config,
        reverse=True,
        student_logit_scale=student_logit_scale,
    )
