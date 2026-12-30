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
"""H3 PDMD replay and optimizer sequencing on a small packed video/audio trajectory."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.config.optimizer import FSDPOptimizerConfig, build_optimizer

from verl_omni.pipelines.minimax_h3_flow_grpo.common import (
    configure_flow_scheduler,
    flatten_joint_latents,
    h3_sigma_schedules,
    sample_h3_transition,
)
from verl_omni.pipelines.minimax_h3_pdmd import MiniMaxH3PDMD, MiniMaxH3PipelinePDMD
from verl_omni.pipelines.minimax_h3_pdmd import diffusers_training_adapter as adapter
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
from verl_omni.trainer.diffusion.distillation.pdmd import pdmd_loss
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig, FSDPDiffusionActorConfig
from verl_omni.workers.utils.losses import diffusion_loss


def test_pdmd_registers_both_h3_adapters():
    assert DiffusionModelBase.get_class_by_name("MiniMaxH3Pipeline", "pdmd") is MiniMaxH3PDMD
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "pdmd") is MiniMaxH3PipelinePDMD


@pytest.mark.parametrize("steps", [4, 8])
def test_cps_replay_matches_h3_euler_including_the_clean_endpoint(steps):
    generator = torch.Generator().manual_seed(42)
    for grid, width in zip(h3_sigma_schedules(steps), (96, 32), strict=True):
        scheduler = FlowMatchSDEDiscreteScheduler()
        configure_flow_scheduler(scheduler, grid, "cpu")
        assert len(grid) == steps + 1 and grid[-1] == 0
        state = torch.randn(1, 2, width, generator=generator)
        expected = state.clone()
        for i in range(steps):
            velocity = torch.randn(state.shape, generator=generator)
            state, log_prob, _, std, _ = sample_h3_transition(
                scheduler, state, velocity, i, noise_level=0.0, sde_type="cps", generator=generator
            )
            expected += (grid[i] - grid[i + 1]) * velocity
            torch.testing.assert_close(state, expected, atol=3e-6, rtol=2e-6)
            assert not std.any() and not log_prob.any()


def _batch(schedulers, samples=1):
    video, audio = schedulers
    states = torch.stack(
        [
            flatten_joint_latents(torch.full((1, 1, 96), t), torch.full((1, 1, 32), s))
            for t, s in zip(video.sigmas, audio.sigmas, strict=True)
        ],
        dim=1,
    )
    data = TensorDict(
        {
            "all_latents": states[:, :-1],
            "all_next_latents": states[:, 1:],
            "all_timesteps": 1 - video.sigmas[None, :-1],
            "h3_audio_timesteps": 1 - audio.sigmas[None, :-1],
            "h3_step_indices": torch.arange(len(video.sigmas) - 1)[None],
            "prompt_embeds": torch.ones(1, 1, 4),
            "h3_seq_len": torch.tensor([3]),
            "h3_video_rows": torch.tensor([1]),
            "h3_audio_rows": torch.tensor([1]),
            "h3_position_ids": torch.zeros(1, 3, 3),
            "h3_token_tags": torch.zeros(1, 3),
            "h3_video_indices": torch.tensor([[0]]),
            "h3_audio_indices": torch.tensor([[1]]),
            "h3_text_indices": torch.tensor([[2]]),
            "h3_video_update_mask": torch.ones(1, 1, dtype=torch.bool),
        },
        batch_size=[1],
    )
    data = data.expand(samples).clone()
    tu.assign_non_tensor(
        data,
        micro_batch_size_per_gpu=1,
        pdmd_seed=42,
        pdmd_update_index=1,
        pdmd_fake_score_lr=1e-5,
        pdmd_critic_steps=2,
    )
    return data


class _Engine:
    ulysses_sequence_parallel_size = 1
    _is_lora = True
    engine_config = SimpleNamespace(strategy="fsdp2")

    def __init__(self, steps=8):
        self.model_config = OmegaConf.create({"pipeline": {"num_inference_steps": steps}})
        self.optimizer_config = FSDPOptimizerConfig(lr=5e-5, betas=(0.0, 0.9), clip_grad=1.0)
        self.scheduler = [SimpleNamespace(sigmas=torch.tensor(s)) for s in h3_sigma_schedules(steps)]
        self.student = torch.nn.Parameter(torch.tensor(0.2))
        self.fake = torch.nn.Parameter(torch.tensor(0.3))
        self.aux_optimizers = {}
        self.active = "default"
        self.events = []
        self.sync = []

    def _active_adapter_trainable_params(self, name):
        self.active = name
        return [self.student if name == "default" else self.fake]

    def _build_lr_scheduler(self, optimizer):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def ensure_aux_optimizer(self, name, params, config):
        assert self.active == "default" and name not in self.aux_optimizers
        self.aux_optimizers[name] = build_optimizer(params, config)

    @contextmanager
    def _gradient_sync_context(self, *, is_last_micro_batch):
        self.sync.append((self.active, is_last_micro_batch))
        yield

    def get_data_parallel_group(self):
        return None

    def get_data_parallel_rank(self):
        return 0

    @contextmanager
    def use_adapter(self, name):
        self.active = name
        try:
            yield
        finally:
            self.active = "default"

    def disable_adapter(self):
        return self.use_adapter("teacher")

    def aux_optimizer_step(self, name, clip_grad):
        assert self.student.grad is None
        norm = torch.nn.utils.clip_grad_norm_([self.fake], clip_grad)
        self.aux_optimizers[name].step()
        self.aux_optimizers[name].zero_grad()
        return norm.item()

    def prepare_model_inputs(self, batch, index):
        return MiniMaxH3PDMD.prepare_model_inputs(
            None,
            self.model_config,
            batch["all_latents"],
            batch["all_timesteps"],
            batch["prompt_embeds"],
            None,
            None,
            None,
            batch,
            index,
        )

    def module(self, hidden_states, audio_hidden_states, timestep_indices, timestep, **kwargs):
        assert timestep_indices.tolist() == [0, 1, 0]
        self.events.append((self.active, torch.is_grad_enabled(), timestep))
        if self.active == "teacher":
            return torch.ones_like(hidden_states), torch.ones_like(audio_hidden_states)
        scale = self.student if self.active == "default" else self.fake
        return tuple(
            scale * torch.linspace(0, 1, x.size(-1)).expand_as(x) for x in (hidden_states, audio_hidden_states)
        )


def test_two_critic_updates_then_student_with_frozen_scores(monkeypatch):
    monkeypatch.setattr(adapter, "get_device_id", lambda: "cpu")
    engine = _Engine()
    config = FSDPDiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="pdmd")
    )
    MiniMaxH3PDMD.configure_optimizers(engine)
    assert engine.optimizer.param_groups[0]["params"] == [engine.student]
    assert engine.expected_aux_optimizers == ("fake",) and not engine.aux_optimizers
    assert engine.raise_on_non_finite_optimizer_step
    result = MiniMaxH3PDMD.forward_backward_batch(engine, _batch(engine.scheduler), partial(diffusion_loss, config))
    group = engine.aux_optimizers["fake"].param_groups[0]
    assert group["params"] == [engine.fake] and group["lr"] == 1e-5
    assert [(name, grad) for name, grad, _ in engine.events] == [
        ("fake", True),
        ("fake", True),
        ("default", True),
        ("teacher", False),
        ("fake", False),
    ]
    assert not torch.allclose(engine.events[0][2], engine.events[1][2])
    torch.testing.assert_close(engine.events[3][2], engine.events[4][2])
    assert engine.active == "default"
    assert engine.fake.grad is None and engine.fake.item() != pytest.approx(0.3)
    assert engine.student.grad.abs() > 0
    assert len(result["metrics"]["pdmd/fake_grad_norm"]) == 2
    assert len(result["loss"]) == 1


@pytest.mark.parametrize("defer_sync", [None, False, True])
def test_multiple_microbatches_respect_actor_sync_and_report_mean_loss(monkeypatch, defer_sync):
    monkeypatch.setattr(adapter, "get_device_id", lambda: "cpu")
    engine = _Engine()
    config = FSDPDiffusionActorConfig(
        strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="pdmd")
    )
    data = _batch(engine.scheduler, samples=2)
    if defer_sync is not None:
        tu.assign_non_tensor(data, use_no_sync_for_gradient_accumulation=defer_sync)
    result = MiniMaxH3PDMD.forward_backward_batch(engine, data, partial(diffusion_loss, config))
    if defer_sync:
        assert engine.sync == [("fake", False), ("fake", True)] * 2 + [("default", False), ("default", True)]
    else:
        assert engine.sync == []
    metrics = result["metrics"]
    assert len(metrics["pdmd/fake_grad_norm"]) == 2
    assert len(metrics["pdmd/fake_score_loss"]) == 4
    assert len(metrics["pdmd/student_loss"]) == 2
    assert sum(result["loss"]) == pytest.approx(sum(metrics["pdmd/student_loss"]) / 2)


@pytest.mark.parametrize(
    "key,match",
    [
        ("h3_step_indices", "contiguous"),
        ("h3_video_update_mask", "T2VA"),
        ("h3_audio_timesteps", "sigma schedules"),
        ("all_timesteps", "sigma schedules"),
    ],
)
def test_replay_rejects_invalid_trajectories(key, match):
    engine = _Engine()
    data = _batch(engine.scheduler)
    data[key].zero_()
    with pytest.raises(ValueError, match=match):
        adapter._prepare(engine, data, torch.Generator().manual_seed(1))


def test_forward_only_requires_rollout():
    engine = _Engine()
    with pytest.raises(NotImplementedError, match="validation runs via rollout"):
        MiniMaxH3PDMD.forward_backward_batch(engine, _batch(engine.scheduler), diffusion_loss, forward_only=True)


def test_lora_targets_are_diffusers_only():
    config = SimpleNamespace(lora_rank=32, target_modules=["to_q", "to_out.0"])
    MiniMaxH3PDMD.validate_lora_config(config)
    for targets in (["qkv_proj"], ["fc1"], ["to_q", "fc1"]):
        config.target_modules = targets
        with pytest.raises(ValueError, match="MiniMax H3 LoRA"):
            MiniMaxH3PDMD.validate_lora_config(config)


def test_rollout_requires_deterministic_cps():
    pipeline = object.__new__(MiniMaxH3PipelinePDMD)
    params = SimpleNamespace(num_outputs_per_prompt=1, max_sequence_length=1024, extra_args={})
    request = SimpleNamespace(sampling_params=params)
    for mode, noise in (("sde", 0.0), ("cps", 0.1)):
        params.extra_args = {"sde_type": mode, "noise_level": noise}
        with pytest.raises(ValueError, match="sde_type=cps"):
            pipeline._configure_flow_grpo(request)
    params.extra_args = {"sde_type": "cps", "noise_level": 0.0}
    pipeline._configure_flow_grpo(request)


@pytest.mark.parametrize("steps", [4, 8])
def test_linear_flow_recovers_clean_video_and_audio(steps):
    engine = _Engine(steps)
    batch = _batch(engine.scheduler)
    clean = (torch.full((1, 1, 96), 0.25), torch.full((1, 1, 32), -0.5))
    velocity = (torch.full_like(clean[0], -1.5), torch.full_like(clean[1], 2.0))
    for key in ("all_latents", "all_next_latents"):
        batch[key] = flatten_joint_latents(*clean)[:, None] + batch[key] * flatten_joint_latents(*velocity)[:, None]
    grid = torch.stack([s.sigmas for s in engine.scheduler], dim=-1)
    rng = torch.Generator().manual_seed(51)
    expected = rng.clone_state()
    start_index = torch.randint(steps, (), generator=expected)
    replay = adapter._prepare(engine, batch, rng)
    calls = []

    def oracle(hidden_states, audio_hidden_states, timestep, **kwargs):
        sigma = 1 - timestep
        state = (hidden_states, audio_hidden_states)
        calls.append((sigma, state))
        return tuple((x0 - x) / s for x0, x, s in zip(clean, state, sigma, strict=True))

    engine.module = oracle
    for update in range(2):
        i = torch.randint(steps, (), generator=expected)
        fraction = torch.rand((), generator=expected)
        sigma = (1 - fraction) * grid[i] + fraction * grid[i + 1]
        critic = adapter._critic(engine, replay)
        observed, inputs = calls.pop()
        torch.testing.assert_close(observed, sigma)
        if steps == 4 and update == 0:
            assert observed[0] > 0.95 and observed[1] < 0.85
        for m, x0 in enumerate(clean):
            noise = torch.randn(x0.shape, generator=expected)
            torch.testing.assert_close(inputs[m], x0 + sigma[m] * (noise - x0))
            loss, _ = pdmd_loss(
                critic["prediction"][m], critic["target"][m], critic=None, eps=1e-8, normalizer_floor=1e-3, loss_clamp=5
            )
            assert loss.item() < 1e-10

    student = adapter._student(engine, replay)
    (start, _), (tau, teacher_state), (fake_tau, fake_state) = calls
    fraction = torch.rand((), generator=expected)
    torch.testing.assert_close(start, grid[start_index])
    torch.testing.assert_close(tau, (1 - fraction) * start + fraction * grid[start_index + 1])
    torch.testing.assert_close(tau, fake_tau)
    torch.testing.assert_close(teacher_state, fake_state)
    for m, x0 in enumerate(clean):
        torch.testing.assert_close(teacher_state[m], x0 + tau[m] * velocity[m])
        for key in ("prediction", "target", "critic"):
            torch.testing.assert_close(student[key][m], x0)
        prediction = student["prediction"][m].requires_grad_()
        loss, _ = pdmd_loss(
            prediction, student["target"][m], critic=student["critic"][m], eps=1e-8, normalizer_floor=1e-3, loss_clamp=5
        )
        loss.backward()
        assert loss.item() == 0 and not prediction.grad.any()
