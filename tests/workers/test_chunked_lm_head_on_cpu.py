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
"""CPU unit tests for FSDP2-safe chunked LM head projection and engine wiring."""

from __future__ import annotations

import types
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.torch_functional import entropy_from_logits, logprobs_from_logits_v2

from verl_omni.workers.engine.fsdp import omni_impl
from verl_omni.workers.engine.fsdp.chunked_lm_head import (
    ChunkedLMHeadOutput,
    ChunkedLMHeadRequest,
    chunked_lm_head_forward,
    resolve_chunked_lm_head_request,
)


def _dense_reference(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: torch.Tensor,
    *,
    calculate_entropy: bool,
    is_unit_temperature: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logits = F.linear(hidden_states, lm_head_weight.to(hidden_states.dtype))
    if not is_unit_temperature:
        logits = logits / temperature.unsqueeze(-1).to(logits.dtype)
    log_probs = logprobs_from_logits_v2(logits, labels)
    entropy = entropy_from_logits(logits).to(hidden_states.dtype) if calculate_entropy else None
    return log_probs, entropy


@pytest.mark.parametrize("train_weight", [False, True])
@pytest.mark.parametrize(("calculate_entropy", "entropy_weight"), [(False, 0.0), (True, 0.0), (True, 0.25)])
@pytest.mark.parametrize("is_unit_temperature", [True, False])
def test_chunked_lm_head_matches_dense_forward_and_backward(
    train_weight: bool,
    calculate_entropy: bool,
    entropy_weight: float,
    is_unit_temperature: bool,
) -> None:
    torch.manual_seed(42)
    num_tokens, hidden_dim, vocab_size = 10, 16, 37
    hidden_ref = torch.randn(num_tokens, hidden_dim, dtype=torch.float32, requires_grad=True)
    hidden_chunked = hidden_ref.detach().clone().requires_grad_(True)

    lm_head_ref = nn.Linear(hidden_dim, vocab_size, bias=False)
    lm_head_chunked = nn.Linear(hidden_dim, vocab_size, bias=False)
    lm_head_chunked.weight.data.copy_(lm_head_ref.weight.data)
    lm_head_ref.weight.requires_grad_(train_weight)
    lm_head_chunked.weight.requires_grad_(train_weight)

    labels = torch.randint(0, vocab_size, (num_tokens,))
    temperature = torch.ones(num_tokens) if is_unit_temperature else torch.linspace(0.7, 1.5, num_tokens)

    ref_lp, ref_ent = _dense_reference(
        hidden_ref,
        lm_head_ref.weight,
        labels,
        temperature,
        calculate_entropy=calculate_entropy,
        is_unit_temperature=is_unit_temperature,
    )
    request = ChunkedLMHeadRequest(
        labels=labels,
        temperature=temperature,
        calculate_entropy=calculate_entropy,
        entropy_fn=entropy_from_logits,
        is_unit_temperature=is_unit_temperature,
        chunk_size=3,
    )
    out = chunked_lm_head_forward(
        hidden_chunked,
        lm_head_chunked.weight,
        request,
        lm_head_module=lm_head_chunked,
    )

    assert isinstance(out, ChunkedLMHeadOutput)
    torch.testing.assert_close(out.log_probs, ref_lp, atol=1e-5, rtol=1e-5)
    if calculate_entropy:
        assert out.entropy is not None
        assert ref_ent is not None
        torch.testing.assert_close(out.entropy, ref_ent, atol=1e-5, rtol=1e-5)
    else:
        assert out.entropy is None

    lp_weights = torch.randn(num_tokens)
    ref_loss = (ref_lp * lp_weights).sum()
    chunked_loss = (out.log_probs * lp_weights).sum()
    if calculate_entropy and entropy_weight != 0.0:
        assert ref_ent is not None and out.entropy is not None
        ref_loss = ref_loss + entropy_weight * ref_ent.sum()
        chunked_loss = chunked_loss + entropy_weight * out.entropy.sum()

    ref_loss.backward()
    chunked_loss.backward()

    assert hidden_ref.grad is not None and hidden_chunked.grad is not None
    torch.testing.assert_close(hidden_chunked.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    if train_weight:
        assert lm_head_ref.weight.grad is not None and lm_head_chunked.weight.grad is not None
        torch.testing.assert_close(lm_head_chunked.weight.grad, lm_head_ref.weight.grad, atol=1e-5, rtol=1e-5)
    else:
        assert lm_head_chunked.weight.grad is None


def test_chunked_lm_head_no_grad_matches_dense() -> None:
    torch.manual_seed(7)
    hidden = torch.randn(9, 12, dtype=torch.float32)
    lm_head = nn.Linear(12, 29, bias=False)
    labels = torch.randint(0, 29, (9,))
    temperature = torch.linspace(0.8, 1.3, 9)

    with torch.no_grad():
        ref_lp, ref_ent = _dense_reference(
            hidden,
            lm_head.weight,
            labels,
            temperature,
            calculate_entropy=True,
            is_unit_temperature=False,
        )
        out = chunked_lm_head_forward(
            hidden,
            lm_head.weight,
            ChunkedLMHeadRequest(
                labels=labels,
                temperature=temperature,
                calculate_entropy=True,
                entropy_fn=entropy_from_logits,
                is_unit_temperature=False,
                chunk_size=4,
            ),
            lm_head_module=lm_head,
        )

    assert not out.log_probs.requires_grad
    torch.testing.assert_close(out.log_probs, ref_lp, atol=1e-5, rtol=1e-5)
    assert out.entropy is not None and ref_ent is not None
    torch.testing.assert_close(out.entropy, ref_ent, atol=1e-5, rtol=1e-5)


def test_chunked_lm_head_backward_rereads_live_module_weight() -> None:
    """Backward must read the owning module's live weight so FSDP2 reshard/unshard stays safe."""
    torch.manual_seed(0)
    hidden = torch.randn(4, 8, requires_grad=True)
    lm_head = nn.Linear(8, 13, bias=False)
    lm_head.weight.requires_grad_(False)
    labels = torch.randint(0, 13, (4,))
    request = ChunkedLMHeadRequest(
        labels=labels,
        temperature=torch.ones(4),
        calculate_entropy=False,
        entropy_fn=entropy_from_logits,
        is_unit_temperature=True,
        chunk_size=2,
    )

    out = chunked_lm_head_forward(hidden, lm_head.weight, request, lm_head_module=lm_head)
    # Simulate FSDP2 replacing the parameter storage between forward and backward.
    new_weight = torch.randn_like(lm_head.weight)
    lm_head.weight = nn.Parameter(new_weight.clone(), requires_grad=False)
    out.log_probs.sum().backward()

    hidden_expected = hidden.detach().clone().requires_grad_(True)
    expected_lp, _ = _dense_reference(
        hidden_expected,
        new_weight,
        labels,
        torch.ones(4),
        calculate_entropy=False,
        is_unit_temperature=True,
    )
    expected_lp.sum().backward()
    assert hidden.grad is not None and hidden_expected.grad is not None
    torch.testing.assert_close(hidden.grad, hidden_expected.grad, atol=1e-5, rtol=1e-5)


def test_chunked_lm_head_rejects_non_positive_chunk_size() -> None:
    request = ChunkedLMHeadRequest(
        labels=torch.zeros(2, dtype=torch.long),
        temperature=torch.ones(2),
        calculate_entropy=False,
        entropy_fn=entropy_from_logits,
        chunk_size=0,
    )
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        chunked_lm_head_forward(torch.zeros(2, 4), torch.zeros(8, 4), request)


@pytest.mark.parametrize(
    ("flag_name", "flag_value"),
    [
        ("use_remove_padding", False),
        ("use_fused_kernels", True),
        ("calculate_sum_pi_squared", True),
        ("distillation_use_topk", True),
        ("distillation_only", True),
        ("score_centering", True),
    ],
)
def test_resolve_chunked_lm_head_request_rejects_unsupported_flags(flag_name: str, flag_value: bool) -> None:
    micro_batch = TensorDict({}, batch_size=[0])
    tu.assign_non_tensor(micro_batch, **{flag_name: flag_value})
    output_args = {
        "input_ids_rmpad_rolled": torch.zeros(4, dtype=torch.long),
        "temperature_rmpad": torch.ones(4),
        "temperature_is_one": True,
    }
    assert (
        resolve_chunked_lm_head_request(
            micro_batch,
            output_args,
            use_ulysses_sp=False,
            compute_entropy_fn=entropy_from_logits,
        )
        is None
    )


def test_resolve_chunked_lm_head_request_rejects_ulysses_sp() -> None:
    micro_batch = TensorDict({}, batch_size=[0])
    output_args = {
        "input_ids_rmpad_rolled": torch.zeros(4, dtype=torch.long),
        "temperature_rmpad": torch.ones(4),
    }
    assert (
        resolve_chunked_lm_head_request(
            micro_batch,
            output_args,
            use_ulysses_sp=True,
            compute_entropy_fn=entropy_from_logits,
        )
        is None
    )


@pytest.mark.parametrize("true_on_policy", [False, True])
def test_omni_fsdp_engine_wires_chunked_lm_head_and_respects_true_on_policy(true_on_policy: bool) -> None:
    engine = object.__new__(omni_impl.OmniFSDPEngine)
    engine.model_config = types.SimpleNamespace(true_on_policy=true_on_policy)
    engine.use_ulysses_sp = False
    engine.compute_entropy_from_logits = entropy_from_logits
    engine.model_adapter_cls = types.SimpleNamespace(
        supports_chunked_lm_head=True,
        prepare_model_inputs=lambda model_inputs, _micro_batch, _model_config: model_inputs,
    )

    nested_ids = torch.nested.nested_tensor([torch.tensor([1, 2, 3]), torch.tensor([4, 5])], layout=torch.jagged)
    micro_batch = TensorDict({"input_ids": nested_ids}, batch_size=[2])
    tu.assign_non_tensor(micro_batch, calculate_entropy=True)
    base_output_args = {
        "input_ids_rmpad_rolled": torch.tensor([2, 3, 1, 5, 4, 0]),
        "temperature_rmpad": torch.ones(6),
        "temperature_is_one": True,
        "pad_size": 1,
    }

    with patch.object(
        omni_impl.FSDPEngineWithLMHead,
        "prepare_model_inputs",
        return_value=({"input_ids": torch.ones(1, 6, dtype=torch.long)}, dict(base_output_args)),
    ):
        model_inputs, output_args = engine.prepare_model_inputs(micro_batch)

    if true_on_policy:
        assert "_chunked_lm_head_request" not in model_inputs
        assert "_used_chunked_lm_head" not in output_args
        return

    request = model_inputs["_chunked_lm_head_request"]
    assert isinstance(request, ChunkedLMHeadRequest)
    assert request.calculate_entropy is True
    assert request.is_unit_temperature is True
    assert output_args["_used_chunked_lm_head"] is True

    chunked_out = ChunkedLMHeadOutput(
        log_probs=torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0, -99.0]),
        entropy=torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 99.0]),
    )
    unpacked = engine.prepare_model_outputs(chunked_out, output_args, micro_batch, logits_processor_func=None)
    assert torch.equal(unpacked["log_probs"].values(), torch.tensor([-1.0, -2.0, -3.0, -4.0, -5.0]))
    assert torch.equal(unpacked["entropy"].values(), torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5]))

    # Non-chunked outputs fall back to the parent engine cleanly.
    dense_sentinel = types.SimpleNamespace(logits=torch.zeros(1, 6, 8))
    with patch.object(
        omni_impl.FSDPEngineWithLMHead,
        "prepare_model_outputs",
        return_value={"log_probs": "from_super"},
    ) as super_outputs:
        fallback = engine.prepare_model_outputs(dense_sentinel, output_args, micro_batch, logits_processor_func=None)
    super_outputs.assert_called_once()
    assert fallback == {"log_probs": "from_super"}
