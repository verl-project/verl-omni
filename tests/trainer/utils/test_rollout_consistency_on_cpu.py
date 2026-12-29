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
"""Numerical contracts for rollout consistency diagnostics."""

from __future__ import annotations

from math import exp
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from verl import DataProto

from verl_omni.trainer.diffusion.rollout_correction import (
    compute_rollout_corr_metrics_from_batch as diffusion_batch_metrics,
)
from verl_omni.trainer.diffusion.rollout_correction import (
    compute_rollout_corr_metrics_from_logprobs as diffusion_metrics,
)
from verl_omni.trainer.utils.rollout_consistency import (
    compute_rollout_corr_metrics_from_batch,
    compute_rollout_corr_metrics_from_logprobs,
)


@pytest.mark.parametrize("shape", [(2,), (1, 2)])
def test_dense_metrics(shape: tuple[int, ...]) -> None:
    old = torch.tensor([-1.5, -2.0], dtype=torch.float64).reshape(shape)
    rollout = torch.tensor([-1.0, -1.0], dtype=torch.float64).reshape(shape)
    metrics = compute_rollout_corr_metrics_from_logprobs(old, rollout)
    token_chi2 = (exp(-1) + exp(-2)) / 2 - 1
    separate = len(shape) == 1
    expected = {
        "kl": 0.75,
        "k3_kl": (exp(-0.5) + exp(-1)) / 2 - 0.25,
        "chi2_token": token_chi2,
        "chi2_seq": token_chi2 if separate else exp(-3) - 1,
        "training_ppl": (exp(1.5) + exp(2)) / 2 if separate else exp(1.75),
        "training_log_ppl": 1.75,
        "rollout_ppl": exp(1),
        "rollout_log_ppl": 1,
        "ppl_ratio": (exp(0.5) + exp(1)) / 2 if separate else exp(0.75),
        "log_ppl_diff": 0.75,
        "log_ppl_abs_diff": 0.75,
        "log_ppl_diff_min": 0.5 if separate else 0.75,
        "log_ppl_diff_max": 1 if separate else 0.75,
        "logprob_abs_diff_mean": 0.75,
        "logprob_abs_diff_max": 1,
    }
    assert metrics == pytest.approx({f"rollout_corr/{key}": value for key, value in expected.items()})
    assert all(isinstance(value, float) for value in metrics.values())


def test_mask_excludes_tokens_and_empty_sequences() -> None:
    old = torch.tensor([[-1.5, -99.0], [-2.0, -99.0], [-9.0, -9.0]])
    rollout = torch.tensor([[-1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
    mask = torch.tensor([[1, 0], [1, 0], [0, 0]])
    expected = compute_rollout_corr_metrics_from_logprobs(old[:2, 0], rollout[:2, 0])
    assert compute_rollout_corr_metrics_from_logprobs(old[:2], rollout[:2], mask[:2]) == expected
    assert compute_rollout_corr_metrics_from_logprobs(old, rollout, mask) == expected
    assert compute_rollout_corr_metrics_from_logprobs(old, rollout, torch.zeros_like(mask)) == {}


def test_timesteps_and_diffusion_positional_argument() -> None:
    old = torch.tensor([-1.0, -3.0, -5.0])
    rollout = torch.zeros_like(old)
    steps = torch.tensor([10, 20, 10])
    dense = diffusion_metrics(old, rollout, steps)
    assert dense["rollout_corr/logprob_abs_diff/ts_10"] == 3
    assert dense["rollout_corr/logprob_abs_diff/ts_20"] == 3
    masked = compute_rollout_corr_metrics_from_logprobs(old, rollout, torch.tensor([1, 0, 0]), timesteps=steps)
    assert masked["rollout_corr/logprob_abs_diff/ts_10"] == 1
    assert "rollout_corr/logprob_abs_diff/ts_20" not in masked
    assert diffusion_metrics(old, rollout, steps[:2]) == diffusion_metrics(old, rollout)


def test_batch_containers() -> None:
    fields = {
        "old_log_probs": torch.tensor([[-2.0, -99.0]]),
        "rollout_log_probs": torch.tensor([[-1.0, 0.0]]),
        "response_mask": torch.tensor([[1, 0]]),
        "all_timesteps": torch.tensor([[7, 8]]),
    }
    tensors = TensorDict(fields, batch_size=[1])
    expected = diffusion_metrics(torch.tensor([-2.0]), torch.tensor([-1.0]), torch.tensor([7]))
    for batch in (fields, tensors, DataProto(batch=tensors)):
        assert compute_rollout_corr_metrics_from_batch(batch, bypass_mode=False) == expected
        assert compute_rollout_corr_metrics_from_batch(batch, bypass_mode=True) == {}


@pytest.mark.parametrize("batch", [None, SimpleNamespace(batch=None), {"old_log_probs": 1}, {"rollout_log_probs": 1}])
def test_missing_inputs(batch: object) -> None:
    assert compute_rollout_corr_metrics_from_batch(batch, bypass_mode=False) == {}


def test_shape_mismatches() -> None:
    old = torch.zeros(2, 3)
    with pytest.raises(ValueError, match=r"2, 3.*2, 1"):
        compute_rollout_corr_metrics_from_logprobs(old, old[:, :1])
    with pytest.raises(ValueError, match="response_mask"):
        compute_rollout_corr_metrics_from_logprobs(old, old, torch.ones(2))


def test_bfloat16_diff_uses_float32() -> None:
    old = torch.tensor([[-2.0, -1.0]], dtype=torch.bfloat16)
    rollout = torch.tensor([[-0.001, -0.25]], dtype=torch.bfloat16)
    expected = (old.float() - rollout.float()).abs()
    metrics = compute_rollout_corr_metrics_from_logprobs(old, rollout)
    assert metrics["rollout_corr/logprob_abs_diff_mean"] == expected.mean().item()
    assert metrics["rollout_corr/logprob_abs_diff_max"] == expected.max().item()


@pytest.mark.parametrize(("dtype", "count"), [(torch.bfloat16, 257), (torch.float16, 65536)])
def test_low_precision_token_count_uses_float32(dtype: torch.dtype, count: int) -> None:
    old = torch.zeros(1, count, dtype=dtype)
    old[0, 0] = -1
    metrics = compute_rollout_corr_metrics_from_logprobs(old, torch.zeros_like(old))
    assert metrics["rollout_corr/kl"] == pytest.approx(1 / count)
    assert metrics["rollout_corr/logprob_abs_diff_mean"] == pytest.approx(1 / count)


def test_colliding_timestep_labels_average_all_tokens() -> None:
    old = torch.tensor([[-1.0, -2.0, -6.0]])
    steps = torch.tensor([[1000.0, 1000.0, 1000.01]])
    metrics = compute_rollout_corr_metrics_from_logprobs(old, torch.zeros_like(old), timesteps=steps)
    assert metrics["rollout_corr/logprob_abs_diff/ts_1000"] == 3.0


def test_diffusion_batch_ignores_unrelated_response_mask() -> None:
    old = torch.tensor([[-1.0, -3.0]])
    rollout = torch.zeros_like(old)
    batch = DataProto.from_dict(
        tensors={"old_log_probs": old, "rollout_log_probs": rollout, "response_mask": torch.zeros(1, 3)}
    )
    assert diffusion_batch_metrics(batch, bypass_mode=False) == diffusion_metrics(old, rollout)
