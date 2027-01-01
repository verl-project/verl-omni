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

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.pipelines.sd3_tempflow_grpo import SD3TempFlow, TempFlowPipelineWithLogProb
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig, DiffusionRolloutConfig
from verl_omni.workers.config.diffusion.rollout import DiffusionPipelineConfig, DiffusionRolloutAlgoConfig
from verl_omni.workers.engine.fsdp import diffusers_impl
from verl_omni.workers.rollout.vllm.diffusion_strategy import DiffusionStrategy
from verl_omni.workers.utils.losses import diffusion_loss


def _make_settings(start, end):
    return SimpleNamespace(
        architecture="StableDiffusion3Pipeline",
        algorithm="tempflow_grpo",
        external_lib=None,
        algo=DiffusionRolloutAlgoConfig(noise_level=0.8, sde_window_size=1, sde_window_range=[start, end]),
        pipeline=DiffusionPipelineConfig(num_inference_steps=6, guidance_scale=1.0),
    )


def _make_request(initial_seed, seed, window):
    sampling = OmniDiffusionSamplingParams(
        height=32,
        width=32,
        num_inference_steps=6,
        output_type="latent",
        seed=seed,
        extra_args={
            "initial_seed": initial_seed,
            "sde_window_size": 1,
            "sde_window_range": window,
            "global_steps": 3,
            "noise_level": 0.8,
            "logprobs": True,
        },
    )
    return OmniDiffusionRequest(prompt="a blue boat", sampling_params=sampling, request_id=str(seed))


def _run_rollout(requests):
    pipeline = object.__new__(TempFlowPipelineWithLogProb)
    torch.nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.float32)
    pipeline.scheduler = FlowMatchSDEDiscreteScheduler(shift=3.0)
    pipeline.transformer = SimpleNamespace(in_channels=2)
    pipeline.vae_scale_factor = 8
    pipeline.encode_prompt = MagicMock(return_value=(torch.zeros(len(requests), 2, 3), torch.zeros(len(requests), 2)))
    history = []

    def record_prediction(cfg, scale, inputs, negative, normalize):
        history.append(inputs["hidden_states"].clone())
        return inputs["hidden_states"] * 0.2

    pipeline.predict_noise_maybe_with_cfg = record_prediction
    outputs = pipeline.forward(DiffusionRequestBatch(requests=requests))
    history.append(torch.stack([output.output["payload"]["image"][0]["image_latent"] for output in outputs]))
    return pipeline.scheduler, torch.stack(history), outputs


def test_adapter_registry():
    key = ("StableDiffusion3Pipeline", "tempflow_grpo")
    assert DiffusionModelBase.get_class_by_name(*key) is SD3TempFlow
    assert VllmOmniPipelineBase.get_class(*key) is TempFlowPipelineWithLogProb
    assert TempFlowPipelineWithLogProb.supports_request_batch


@pytest.mark.parametrize("algorithm", ["flow_grpo", "dgpo", "awm", "crd", "tdm", "tempflow_grpo"])
def test_seed_capability(algorithm):
    model = SimpleNamespace(architecture="StableDiffusion3Pipeline", algorithm=algorithm)
    for size in (None, 6):
        rollout = DiffusionRolloutConfig(n=6, seed_group_size=size)
        strategy = DiffusionStrategy(SimpleNamespace(config=rollout, model_config=model))
        if (algorithm == "tempflow_grpo") == (size is not None):
            strategy.prepare_engine_args({}, Namespace())
        else:
            with pytest.raises(ValueError, match="seed_group_size"):
                strategy.prepare_engine_args({}, Namespace())


@pytest.mark.parametrize("step", [0, 3, 5])
def test_branch_credit(step):
    window = [step, step + 1]
    seeds = [(23, 1), (42, 2), (23, 3), (42, 4)]
    scheduler, history, outputs = _run_rollout([_make_request(initial, branch, window) for initial, branch in seeds])
    assert (history[0, 0] != history[0, 1]).any()
    for left, right in [(0, 2), (1, 3)]:
        torch.testing.assert_close(history[: step + 1, left], history[: step + 1, right], rtol=0, atol=0)
        assert (history[step + 1 :, left] != history[step + 1 :, right]).flatten(1).any(dim=1).all()
    for position, delta in enumerate(scheduler.sigmas.diff()):
        if position != step:
            torch.testing.assert_close(history[position + 1], history[position] + delta * history[position] * 0.2)
    recorded = torch.cat([output.trajectory_latents for output in outputs])
    times = torch.cat([output.trajectory_timesteps for output in outputs])
    torch.testing.assert_close(recorded, history[step : step + 2].transpose(0, 1))
    torch.testing.assert_close(times, scheduler.timesteps[step].expand(4, 1))
    inputs = {"hidden_states": recorded[:, 0]}
    module = MagicMock(return_value=(recorded[:, 0] * 0.2,))
    replayed, _, std_dev_t, _ = SD3TempFlow.forward_and_sample_previous_step(
        module, scheduler, _make_settings(*window), inputs, None, {"all_latents": recorded, "all_timesteps": times}, 0
    )
    torch.testing.assert_close(replayed, torch.cat([output.trajectory_log_probs for output in outputs]).squeeze(1))
    sigma = scheduler.sigmas[step]
    expected = 0.8 * (sigma * (sigma - scheduler.sigmas[step + 1]) / (1 - scheduler.sigmas[max(step, 1)])).sqrt()
    torch.testing.assert_close(std_dev_t, expected.expand_as(std_dev_t))


def test_packed_replay():
    seeds = [(23, 5), (42, 3), (23, 4), (42, 2)]
    requests = [_make_request(initial, branch, [0, 6]) for initial, branch in seeds]
    scheduler, packed, outputs = _run_rollout(requests)
    times = torch.cat([output.trajectory_timesteps for output in outputs])
    assert times[0] != times[1]
    torch.testing.assert_close(times[:2], times[2:])
    for row, (initial, branch) in enumerate(seeds):
        step = scheduler.index_for_timestep(times[row, 0])
        if row < 2:
            torch.testing.assert_close(packed[: step + 1, row], packed[: step + 1, row + 2], rtol=0, atol=0)
            assert (packed[step + 1, row] != packed[step + 1, row + 2]).any()
        recorded = outputs[row].trajectory_latents[0]
        torch.testing.assert_close(recorded, packed[step : step + 2, row])
        replay = _make_request(initial, branch, [0, 6])
        replay.sampling_params.extra_args["sde_window_seed"] = 0
        _, single, result = _run_rollout([replay])
        torch.testing.assert_close(single[:, 0], packed[:, row], rtol=0, atol=0)
        torch.testing.assert_close(result[0].trajectory_timesteps, times[row : row + 1])


@pytest.mark.parametrize("corrected", [False, True])
def test_actor_replay(monkeypatch, corrected):
    seeds = [23, 42, 51, 30, 90, 10, 40, 100]
    scheduler, _, outputs = _run_rollout([_make_request(seed, row, [0, 6]) for row, seed in enumerate(seeds)])
    size = len(outputs)
    batch = TensorDict(
        {
            "all_latents": torch.cat([output.trajectory_latents for output in outputs]),
            "all_timesteps": torch.cat([output.trajectory_timesteps for output in outputs]),
            "old_log_probs": torch.cat([output.trajectory_log_probs for output in outputs]),
            "advantages": torch.arange(1, size + 1, dtype=torch.float32)[:, None] / size,
            "prompt_embeds": torch.zeros(size, 2, 3),
            "pooled_prompt_embeds": torch.zeros(size, 2),
        },
        batch_size=size,
    )
    if corrected:
        batch["rollout_is_weights"] = torch.linspace(0, 1.5, size)[:, None]
    tu.assign_non_tensor(batch, micro_batch_size_per_gpu=2)
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: "cpu")
    engine = object.__new__(diffusers_impl.PPODiffusersFSDPEngine)
    engine.model_config = _make_settings(0, 6)
    engine.scheduler = scheduler
    engine.use_ulysses_sp = False
    engine.ulysses_device_mesh = None
    engine.ulysses_sequence_parallel_size = 1
    slope = torch.tensor(0.2, requires_grad=True)
    engine.module = MagicMock(side_effect=lambda hidden_states, **_: (hidden_states * slope,))
    actor = DiffusionActorConfig(
        strategy="fsdp2", rollout_n=2, diffusion_loss=DiffusionLossConfig(loss_mode="tempflow_grpo")
    )
    seen = []

    def record_loss(*, model_output, data, dp_group):
        seen.append(torch.stack((data["advantages"], data["rollout_is_weights"]), dim=1))
        return diffusion_loss(actor, model_output, data, dp_group)

    batches = tu.make_iterator(batch, mini_batch_size=4, epochs=2, seed=42, dataloader_kwargs={"shuffle": True})
    orders = []
    for mini in batches:
        orders.extend(mini["advantages"].flatten().tolist())
        weights = SD3TempFlow.noise_weights(scheduler, engine.model_config, mini["all_timesteps"])
        assert weights.unique().numel() > 1
        if corrected:
            correction = mini["rollout_is_weights"].clone()
            weights = weights * correction
        expected = (-mini["advantages"] * weights).view(2, 2).mean(dim=1) / 2
        for forward_only in (False, False, True):
            seen.clear()
            result = engine.forward_backward_batch(mini, record_loss, forward_only)
            torch.testing.assert_close(torch.cat(seen), torch.cat((mini["advantages"], weights), dim=1))
            torch.testing.assert_close(torch.tensor(result["loss"]).flatten(), expected)
            if corrected:
                torch.testing.assert_close(mini["rollout_is_weights"], correction)
            else:
                assert "rollout_is_weights" not in mini
    assert len(orders) == size * 2 and orders[:size] != orders[size:]
    assert slope.grad.isfinite() and slope.grad.abs() > 0


@pytest.mark.parametrize(("start", "end"), [(0, 6), (1, 4), (5, 6)])
def test_noise_weights(start, end):
    scheduler = FlowMatchSDEDiscreteScheduler(shift=3.0)
    settings = _make_settings(start, end)
    SD3TempFlow.set_timesteps(scheduler, settings, "cpu")
    times = scheduler.timesteps[start:end, None]
    weights = SD3TempFlow.noise_weights(scheduler, settings, times)
    sigmas = scheduler.sigmas
    scales = torch.stack(
        [
            0.8 * (sigmas[step] / (1 - sigmas[max(step, 1)])) ** 0.5 * (sigmas[step] - sigmas[step + 1]) ** 0.5
            for step in range(start, end)
        ]
    )
    torch.testing.assert_close(weights[:, 0], scales / scales.mean())


@pytest.mark.parametrize("steps", [[0], [4], [1, 2], [1, 2, 3]])
def test_invalid_timesteps(steps):
    scheduler = FlowMatchSDEDiscreteScheduler(shift=3.0)
    settings = _make_settings(1, 4)
    SD3TempFlow.set_timesteps(scheduler, settings, "cpu")
    with pytest.raises(ValueError, match="sde_window_range"):
        SD3TempFlow.noise_weights(scheduler, settings, scheduler.timesteps[steps][None])


@pytest.mark.parametrize(("start", "end"), [(0.5, 5), (0, 5.5), (False, 5)])
def test_window_bounds(start, end):
    with pytest.raises(ValueError, match="sde_window_range"):
        SD3TempFlow.set_timesteps(FlowMatchSDEDiscreteScheduler(), _make_settings(start, end), "cpu")
