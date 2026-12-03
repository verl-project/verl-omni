# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Verify the detached proximal anchor against the native PPO loss."""

from functools import partial

import pytest
import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss

from verl_omni.workers.utils.losses import ppo_loss_with_proximal_anchor


def _nested(rows):
    return torch.nested.as_nested_tensor(rows, layout=torch.jagged)


@pytest.mark.parametrize("loss_mode", ["vanilla", "gspo"])
@pytest.mark.parametrize("entropy_coeff", [0.0, 0.01])
def test_single_update_matches_a_materialized_anchor(loss_mode, entropy_coeff):
    config = ActorConfig(
        strategy="megatron",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        entropy_coeff=entropy_coeff,
        policy_loss=PolicyLossConfig(loss_mode=loss_mode),
    )
    loss_function = partial(ppo_loss, config=config)
    data = TensorDict(
        {
            "prompts": _nested([torch.tensor([1, 2]), torch.tensor([3])]),
            "responses": _nested([torch.tensor([4, 5, 6]), torch.tensor([8, 9])]),
            "response_mask": _nested([torch.tensor([1, 0, 1]), torch.tensor([1, 1])]),
            "advantages": _nested([torch.tensor([1.0, 0.0, 2.0]), torch.tensor([-1.0, -0.5])]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=4, global_batch_size=2)

    values = torch.linspace(-2.0, -1.0, 8)
    baseline_params = torch.nn.Parameter(values.clone())
    reuse_params = torch.nn.Parameter(values.clone())
    baseline_data = data.clone(recurse=False)
    baseline_data["old_log_probs"] = _nested([values[1:4], values[5:7]])
    baseline_output = {"log_probs": _nested([baseline_params[:5], baseline_params[5:]])}
    if entropy_coeff:
        baseline_output["entropy"] = _nested([baseline_params[:5].exp(), baseline_params[5:].exp()])
    reuse_output = {
        "log_probs": _nested([reuse_params[:5], reuse_params[5:]]),
        "entropy": _nested([reuse_params[:5].exp(), reuse_params[5:].exp()]),
    }

    baseline_loss, baseline_metrics = loss_function(model_output=baseline_output, data=baseline_data)
    reuse_loss, reuse_metrics = ppo_loss_with_proximal_anchor(loss_function, model_output=reuse_output, data=data)
    baseline_loss.backward()
    reuse_loss.backward()

    torch.testing.assert_close(reuse_loss, baseline_loss, rtol=0, atol=0)
    torch.testing.assert_close(reuse_params.grad, baseline_params.grad, rtol=0, atol=0)
    assert reuse_params.grad.abs().sum() > 0
    assert "old_log_probs" not in data
    assert reuse_metrics.keys() == baseline_metrics.keys()
    for key, value in reuse_metrics.items():
        assert value.aggregate() == pytest.approx(baseline_metrics[key].aggregate())
    assert reuse_metrics["actor/old_logprobs_mismatch_count"].aggregate() == 0
    assert reuse_metrics["actor/ppo_kl"].aggregate() == pytest.approx(0.0)
    torch.optim.SGD([baseline_params], lr=0.01).step()
    torch.optim.SGD([reuse_params], lr=0.01).step()
    torch.testing.assert_close(reuse_params, baseline_params, rtol=0, atol=0)


@pytest.mark.parametrize("field", ["old_log_probs", "rollout_is_weights"])
def test_anchor_reuse_refuses_existing_anchor_or_weights(field):
    data = TensorDict({field: torch.ones(1, 1)}, batch_size=[1])
    with pytest.raises(ValueError, match="existing anchor or IS weights"):
        ppo_loss_with_proximal_anchor(None, model_output={}, data=data)
