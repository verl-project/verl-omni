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
"""FSDP2-safe chunked LM head log-probs and entropy computation.

Computes per-token log-probabilities and optional entropy directly from packed
decoder hidden states in token chunks so the full ``[num_tokens, vocab_size]``
logits tensor is never materialized during forward or backward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

__all__ = [
    "ChunkedLMHeadOutput",
    "ChunkedLMHeadRequest",
    "chunked_lm_head_forward",
    "resolve_chunked_lm_head_request",
]


@dataclass(frozen=True)
class ChunkedLMHeadRequest:
    """Parameters for chunked LM head log-prob and entropy computation.

    Attributes:
        labels: 1-D rolled target token ids of shape ``(num_tokens,)``.
        temperature: 1-D per-token temperature tensor of shape ``(num_tokens,)``.
        calculate_entropy: Whether to compute per-token entropy alongside log-probs.
        entropy_fn: Callable mapping chunk logits ``(chunk, vocab_size)`` to ``(chunk,)``.
        is_unit_temperature: True when all temperatures equal 1.0 (skips scaling).
        chunk_size: Maximum tokens projected through the LM head per chunk.
    """

    labels: torch.Tensor
    temperature: torch.Tensor
    calculate_entropy: bool
    entropy_fn: Callable[[torch.Tensor], torch.Tensor]
    is_unit_temperature: bool = False
    chunk_size: int = 4096


@dataclass
class ChunkedLMHeadOutput:
    """Dataclass output so FSDP2's ``collect_grad_tensors`` discovers grad outputs.

    Attributes:
        log_probs: 1-D float32 token log-probabilities of shape ``(num_tokens,)``.
        entropy: Optional 1-D token entropy of shape ``(num_tokens,)``.
    """

    log_probs: torch.Tensor
    entropy: torch.Tensor | None = None


def _materialize_weight(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, DTensor):
        return weight.full_tensor()
    return weight


def _chunk_logprobs_from_logits(logits: torch.Tensor, labels: torch.Tensor, *, inplace_backward: bool) -> torch.Tensor:
    from verl.utils.torch_functional import logprobs_from_logits, logprobs_from_logits_v2

    # verl's logprobs_from_logits dispatches to flash_attn's Triton kernel whenever
    # flash_attn is installed, which fails on CPU tensors during local CPU tests.
    if logits.device.type == "cpu":
        return logprobs_from_logits_v2(logits, labels)
    return logprobs_from_logits(logits, labels, inplace_backward=inplace_backward)


class _ChunkedLMHeadLogProbsEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        lm_head_module: torch.nn.Module | None,
        labels: torch.Tensor,
        temperature: torch.Tensor,
        calculate_entropy: bool,
        entropy_fn: Callable[[torch.Tensor], torch.Tensor],
        chunk_size: int,
        is_unit_temperature: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = hidden_states.shape[0]
        log_probs = torch.empty(num_tokens, device=hidden_states.device, dtype=torch.float32)
        entropy = (
            torch.empty(num_tokens, device=hidden_states.device, dtype=hidden_states.dtype)
            if calculate_entropy
            else torch.empty(0, device=hidden_states.device, dtype=hidden_states.dtype)
        )
        weight_full = _materialize_weight(lm_head_weight)
        weight_cast = weight_full.to(hidden_states.dtype)
        with torch.no_grad():
            for start in range(0, num_tokens, chunk_size):
                end = min(start + chunk_size, num_tokens)
                chunk_logits = F.linear(hidden_states[start:end], weight_cast)
                if not is_unit_temperature:
                    chunk_logits.div_(temperature[start:end].unsqueeze(-1).to(chunk_logits.dtype))
                log_probs[start:end] = _chunk_logprobs_from_logits(
                    chunk_logits, labels[start:end], inplace_backward=False
                )
                if calculate_entropy:
                    entropy[start:end] = entropy_fn(chunk_logits).to(entropy.dtype)
        ctx.save_for_backward(hidden_states, labels, temperature)
        ctx.lm_head_module = lm_head_module
        ctx.weight_ref = lm_head_weight if lm_head_module is None else None
        ctx.calculate_entropy = calculate_entropy
        ctx.entropy_fn = entropy_fn
        ctx.chunk_size = chunk_size
        ctx.is_unit_temperature = is_unit_temperature
        return log_probs, entropy

    @staticmethod
    def backward(
        ctx: Any,
        grad_log_probs: torch.Tensor,
        grad_entropy: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, None, None, None, None, None, None, None]:
        hidden_states, labels, temperature = ctx.saved_tensors
        num_tokens = hidden_states.shape[0]
        chunk_size = ctx.chunk_size
        need_weight_grad = bool(ctx.needs_input_grad[1])
        use_entropy_grad = (
            ctx.calculate_entropy and grad_entropy is not None and bool(torch.any(grad_entropy != 0).item())
        )
        # Re-read the live module parameter so FSDP2's backward unshard is honored
        # instead of holding a stale pre-reshard tensor across forward/backward.
        live_weight = ctx.lm_head_module.weight if ctx.lm_head_module is not None else ctx.weight_ref
        weight_full = _materialize_weight(live_weight)
        weight_cast_base = weight_full.detach().to(hidden_states.dtype)
        grad_hidden = torch.empty_like(hidden_states)
        grad_weight = torch.zeros_like(weight_full) if need_weight_grad else None
        inv_temperature = None if ctx.is_unit_temperature else (1.0 / temperature).unsqueeze(-1).to(hidden_states.dtype)

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            with torch.enable_grad():
                chunk_hidden = hidden_states[start:end].detach().requires_grad_(True)
                chunk_weight = weight_cast_base.detach().requires_grad_(True) if need_weight_grad else weight_cast_base
                scaled_hidden = chunk_hidden if inv_temperature is None else (chunk_hidden * inv_temperature[start:end])
                chunk_logits = F.linear(scaled_hidden, chunk_weight)
                chunk_log_probs = _chunk_logprobs_from_logits(
                    chunk_logits, labels[start:end], inplace_backward=(not use_entropy_grad)
                )
                grad_inputs = (chunk_hidden, chunk_weight) if need_weight_grad else (chunk_hidden,)
                if use_entropy_grad:
                    chunk_entropy = ctx.entropy_fn(chunk_logits)
                    grads = torch.autograd.grad(
                        (chunk_log_probs, chunk_entropy),
                        grad_inputs,
                        grad_outputs=(grad_log_probs[start:end], grad_entropy[start:end].to(chunk_entropy.dtype)),
                    )
                else:
                    grads = torch.autograd.grad(
                        chunk_log_probs,
                        grad_inputs,
                        grad_outputs=grad_log_probs[start:end],
                    )
            grad_hidden[start:end] = grads[0].to(hidden_states.dtype)
            if need_weight_grad and grad_weight is not None:
                grad_weight.add_(grads[1].to(grad_weight.dtype))

        return grad_hidden, grad_weight, None, None, None, None, None, None, None


def chunked_lm_head_forward(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    request: ChunkedLMHeadRequest,
    *,
    lm_head_module: torch.nn.Module | None = None,
) -> ChunkedLMHeadOutput:
    """Project packed hidden states through the LM head in token chunks.

    Args:
        hidden_states: 2-D hidden states of shape ``(num_tokens, hidden_size)``.
        lm_head_weight: LM head weight matrix of shape ``(vocab_size, hidden_size)``.
        request: Chunked projection parameters (labels, temperature, entropy settings).
        lm_head_module: Optional owning ``nn.Linear`` module so backward re-reads its
            live FSDP2 parameter after unsharding.

    Returns:
        ``ChunkedLMHeadOutput`` holding token ``log_probs`` and optional ``entropy``.
    """
    if request.chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {request.chunk_size}.")

    if torch.is_grad_enabled() and (hidden_states.requires_grad or lm_head_weight.requires_grad):
        log_probs, entropy = _ChunkedLMHeadLogProbsEntropyFn.apply(
            hidden_states,
            lm_head_weight,
            lm_head_module,
            request.labels,
            request.temperature,
            request.calculate_entropy,
            request.entropy_fn,
            request.chunk_size,
            request.is_unit_temperature,
        )
        return ChunkedLMHeadOutput(
            log_probs=log_probs,
            entropy=entropy if request.calculate_entropy else None,
        )

    num_tokens = hidden_states.shape[0]
    log_probs = torch.empty(num_tokens, device=hidden_states.device, dtype=torch.float32)
    entropy = (
        torch.empty(num_tokens, device=hidden_states.device, dtype=hidden_states.dtype)
        if request.calculate_entropy
        else None
    )
    weight_full = _materialize_weight(lm_head_weight)
    weight_cast = weight_full.to(hidden_states.dtype)
    with torch.no_grad():
        for start in range(0, num_tokens, request.chunk_size):
            end = min(start + request.chunk_size, num_tokens)
            chunk_logits = F.linear(hidden_states[start:end], weight_cast)
            if not request.is_unit_temperature:
                chunk_logits.div_(request.temperature[start:end].unsqueeze(-1).to(chunk_logits.dtype))
            log_probs[start:end] = _chunk_logprobs_from_logits(
                chunk_logits, request.labels[start:end], inplace_backward=False
            )
            if request.calculate_entropy and entropy is not None:
                entropy[start:end] = request.entropy_fn(chunk_logits).to(entropy.dtype)
    return ChunkedLMHeadOutput(log_probs=log_probs, entropy=entropy)


def resolve_chunked_lm_head_request(
    micro_batch: Any,
    output_args: dict[str, Any],
    *,
    use_ulysses_sp: bool,
    compute_entropy_fn: Callable[[torch.Tensor], torch.Tensor],
    chunk_size: int = 4096,
) -> ChunkedLMHeadRequest | None:
    """Build a ``ChunkedLMHeadRequest`` when the micro-batch satisfies all packed invariants.

    Returns ``None`` when any unsupported feature is active (Ulysses SP, padded
    batches, fused kernels, top-k distillation, score centering, or sum-pi^2),
    letting the caller fall through to the dense logits path.
    """
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode

    use_remove_padding = tu.get_non_tensor_data(data=micro_batch, key="use_remove_padding", default=True)
    pad_mode = tu.get_non_tensor_data(data=micro_batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
    use_fused_kernels = tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False)
    calculate_sum_pi_squared = tu.get_non_tensor_data(data=micro_batch, key="calculate_sum_pi_squared", default=False)
    distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)
    distillation_only = tu.get_non_tensor_data(data=micro_batch, key="distillation_only", default=False)
    score_centering = tu.get_non_tensor_data(data=micro_batch, key="score_centering", default=False)

    if not (
        use_remove_padding
        and not use_ulysses_sp
        and pad_mode == DatasetPadMode.NO_PADDING
        and not use_fused_kernels
        and not calculate_sum_pi_squared
        and not distillation_use_topk
        and not distillation_only
        and not score_centering
        and "input_ids_rmpad_rolled" in output_args
        and "temperature_rmpad" in output_args
    ):
        return None

    calculate_entropy = bool(tu.get_non_tensor_data(data=micro_batch, key="calculate_entropy", default=False))
    temperature_rmpad = output_args["temperature_rmpad"].clamp(min=1e-8)
    is_unit_temperature = bool(output_args.get("temperature_is_one", False))
    return ChunkedLMHeadRequest(
        labels=output_args["input_ids_rmpad_rolled"],
        temperature=temperature_rmpad,
        calculate_entropy=calculate_entropy,
        entropy_fn=compute_entropy_fn,
        is_unit_temperature=is_unit_temperature,
        chunk_size=chunk_size,
    )
