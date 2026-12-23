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
"""TDM actor-update orchestration for the shared diffusion engine."""

from collections import defaultdict
from dataclasses import replace
from typing import Callable

import torch
from tensordict import TensorDict
from verl.utils.distributed.device import get_device_id
from verl.utils.logger.metric import Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.utils import forward as diffusion_forward
from verl_omni.trainer.diffusion.distillation.tdm import (
    fake_score_weight,
    flow_bridge_state,
    flow_next_boundary,
    sample_interval,
    tdm_microbatch_seed,
    velocity_to_x0,
)
from verl_omni.trainer.diffusion.distillation.utils import standard_cfg


def _required_tdm(data, key: str):
    value = tu.get_non_tensor_data(data, key, default=None)
    if value is None:
        raise KeyError(f"TDM training batch is missing required metadata {key!r}.")
    return value


def _ensure_finite_loss(loss: torch.Tensor, engine, message: str) -> None:
    finite = torch.isfinite(loss.detach())
    if hasattr(finite, "full_tensor"):
        finite = finite.full_tensor()
    finite = finite.to(dtype=torch.int32)
    group = engine.get_data_parallel_group()
    if group is not None:
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(finite.item()):
        raise FloatingPointError(message)


def configure_optimizers(engine) -> None:
    if not engine._is_lora:
        raise ValueError("TDM requires model.lora_rank > 0 (student, fake and ema adapters).")
    if engine.engine_config.strategy != "fsdp2":
        raise ValueError("TDM requires strategy=fsdp2 for distributed auxiliary-optimizer clipping and checkpoints.")
    from verl.workers.config.optimizer import build_optimizer

    student_params = engine._active_adapter_trainable_params("default")
    if not student_params:
        raise ValueError("TDM found no trainable 'default' adapter parameters.")
    engine.optimizer = build_optimizer(student_params, engine.optimizer_config)
    engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
    engine.expected_aux_optimizers = ("fake",)
    engine.raise_on_non_finite_optimizer_step = True
    if "ema" in tuple(engine.model_config.get("policy_state_adapters", ())):
        engine.copy_adapter(source="default", target="ema")


def ensure_fake_optimizer(engine, data: TensorDict) -> None:
    if "fake" in engine.aux_optimizers:
        return
    lr = _required_tdm(data, "tdm_fake_score_lr")
    betas = tuple(_required_tdm(data, "tdm_fake_score_betas"))
    config = replace(engine.optimizer_config, lr=float(lr), betas=betas)
    params = engine._active_adapter_trainable_params("fake")
    if not params:
        raise ValueError("TDM found no trainable 'fake' adapter parameters.")
    engine.ensure_aux_optimizer("fake", params, config)
    engine._active_adapter_trainable_params("default")


def _model_inputs(engine, micro_batch: TensorDict, latents: torch.Tensor, timesteps: torch.Tensor):
    step_batch = micro_batch.copy()
    step_batch["all_latents"] = latents.unsqueeze(1)
    step_batch["all_timesteps"] = timesteps.unsqueeze(1)
    return engine.prepare_model_inputs(step_batch, 0)


def _step_inputs(engine, micro_batch: TensorDict, seed: int) -> dict:
    latent_states = micro_batch["all_latents"]
    timesteps = micro_batch["all_timesteps"]
    if timesteps.shape[1] == latent_states.shape[1] - 1:
        timesteps = torch.cat([timesteps, torch.zeros_like(timesteps[:, :1])], dim=1)
    batch_size = latent_states.shape[0]
    generator = torch.Generator(device=latent_states.device)
    generator.manual_seed(seed)
    index, tau, low, high = sample_interval(timesteps[0], batch_size, generator)
    rows = torch.arange(batch_size, device=latent_states.device)
    grid_sigmas = engine.scheduler.sigmas.to(device=latent_states.device, dtype=torch.float32)
    idx = index.clamp(0, grid_sigmas.numel() - 2)
    sigma_boundary = grid_sigmas[idx]
    sigma_next = grid_sigmas[idx + 1]
    span = (high - low).float().clamp_min(1)
    sigma_tau = sigma_boundary + (sigma_next - sigma_boundary) * ((high - tau).float() / span)
    sigma_floor = 1e-3
    sigma_tau = sigma_tau.clamp_min(sigma_floor)
    x_boundary = latent_states[rows, index]
    noise = torch.randn(x_boundary.shape, generator=generator, device=x_boundary.device, dtype=x_boundary.dtype)
    return {
        "x_boundary": x_boundary,
        "noise": noise,
        "tau": tau,
        "boundary_t": timesteps[rows, index],
        "sigma_boundary": sigma_boundary,
        "sigma_next": sigma_next,
        "sigma_tau": sigma_tau,
        "sigma_floor": sigma_floor,
    }


def _prepare_microbatch(engine, micro_batch: TensorDict, seed: int) -> dict:
    inputs = _step_inputs(engine, micro_batch, seed)
    x_boundary = inputs["x_boundary"]
    pos_boundary, _ = _model_inputs(engine, micro_batch, x_boundary, inputs["boundary_t"])
    with torch.no_grad(), engine.use_adapter("default"):
        velocity = diffusion_forward(engine.module, engine.model_config, pos_boundary, None)
    x0_hat, eps_hat, x_next = flow_next_boundary(
        x_boundary.to(velocity.device),
        velocity,
        inputs["sigma_boundary"].to(velocity.device),
        inputs["sigma_next"].to(velocity.device),
    )
    sigma_tau = inputs["sigma_tau"].to(x0_hat.device)
    noise = inputs["noise"].to(x0_hat.device)
    x_tau, mixed_noise = flow_bridge_state(x_next, eps_hat, inputs["sigma_next"].to(x0_hat.device), sigma_tau, noise)
    pos_tau, negative_tau = _model_inputs(engine, micro_batch, x_tau, inputs["tau"])
    return {
        "x_boundary": x_boundary,
        "boundary_t": inputs["boundary_t"],
        "x_tau": x_tau,
        "tau": inputs["tau"],
        "x0_hat": x0_hat,
        "mixed_noise": mixed_noise,
        "noise": noise,
        "sigma_boundary": inputs["sigma_boundary"],
        "sigma_tau": sigma_tau,
        "sigma_floor": inputs["sigma_floor"],
        "pos_boundary": pos_boundary,
        "pos_tau": pos_tau,
        "negative_tau": negative_tau,
    }


def fake_phase(engine, micro_batch: TensorDict, prepared: dict, loss_function: Callable, metrics: dict) -> None:
    x_tau = prepared["x_tau"]
    sigma_tau = prepared["sigma_tau"]
    variant = _required_tdm(micro_batch, "tdm_objective_variant")
    if variant == "demo":
        weight = fake_score_weight(prepared["mixed_noise"], prepared["noise"], sigma_tau)
        normalize_weight = False
    else:
        weight = None
        normalize_weight = True
    with engine.use_adapter("fake"):
        velocity_fake = diffusion_forward(engine.module, engine.model_config, prepared["pos_tau"], None)
        fake_x0 = velocity_to_x0(x_tau, velocity_fake, sigma_tau.to(velocity_fake.device))
        data = tu.get_tensordict({})
        tu.assign_non_tensor(
            data,
            tdm_stage="fake_score",
            tdm_weight=weight,
            tdm_normalize_weight=normalize_weight,
            gradient_accumulation_steps=tu.get_non_tensor_data(
                micro_batch, "gradient_accumulation_steps", default=None
            ),
            sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=engine.ulysses_sequence_parallel_size),
        )
        loss_fake, fake_metrics = loss_function(
            model_output={"fake_x0": fake_x0, "target_x0": prepared["x0_hat"].detach()},
            data=data,
            dp_group=engine.get_data_parallel_group(),
        )
        _ensure_finite_loss(loss_fake, engine, "TDM fake-score loss is non-finite.")
        # Backward must run under the fake adapter: gradient checkpointing
        # recomputes the forward with whichever adapter is active.
        loss_fake.backward()
    for key, value in fake_metrics.items():
        metrics[key].append(value.aggregate() if isinstance(value, Metric) else float(value))


def student_phase(engine, micro_batch: TensorDict, prepared: dict, loss_function: Callable, metrics: dict) -> None:
    x_tau = prepared["x_tau"]
    x_boundary = prepared["x_boundary"]
    sigma_tau = prepared["sigma_tau"]
    sigma_boundary = prepared["sigma_boundary"].to(x_boundary.device)
    sigma_floor = prepared["sigma_floor"]
    guidance = float(_required_tdm(micro_batch, "tdm_teacher_guidance_scale"))
    if guidance > 1.0 and prepared["negative_tau"] is None:
        raise ValueError("TDM teacher guidance > 1 requires negative prompt embeds in the rollout batch.")
    adapter_class = DiffusionModelBase.get_class(engine.model_config)
    with torch.no_grad(), engine.disable_adapter():
        velocity_cond = adapter_class.forward_reference(
            module=engine.module,
            model_config=engine.model_config,
            model_inputs=prepared["pos_tau"],
            negative_model_inputs=None,
        )
        if guidance > 1.0:
            velocity_uncond = adapter_class.forward_reference(
                module=engine.module,
                model_config=engine.model_config,
                model_inputs=prepared["negative_tau"],
                negative_model_inputs=None,
            )
            velocity_teacher = standard_cfg(velocity_cond, velocity_uncond, guidance)
        else:
            velocity_teacher = velocity_cond
    teacher_x0 = velocity_to_x0(x_tau, velocity_teacher, sigma_tau.to(velocity_teacher.device))
    with torch.no_grad(), engine.use_adapter("fake"):
        velocity_fake_score = diffusion_forward(engine.module, engine.model_config, prepared["pos_tau"], None)
        fake_x0_score = velocity_to_x0(x_tau, velocity_fake_score, sigma_tau.to(velocity_fake_score.device))

    with engine.use_adapter("default"):
        velocity_student = diffusion_forward(engine.module, engine.model_config, prepared["pos_boundary"], None)
        student_x0 = velocity_to_x0(
            x_boundary.to(velocity_student.device), velocity_student, sigma_boundary.to(velocity_student.device)
        )
    variant = _required_tdm(micro_batch, "tdm_objective_variant")
    score_weight = _required_tdm(micro_batch, "tdm_score_weight")
    if variant != "demo":
        lambda_tau = sigma_tau.square() / (1 - sigma_tau).clamp_min(sigma_floor)
        score_weight = lambda_tau * score_weight
    data = tu.get_tensordict({})
    tu.assign_non_tensor(
        data,
        tdm_stage="student",
        tdm_sigma=sigma_tau.to(student_x0.device),
        tdm_huber_c=tu.get_non_tensor_data(micro_batch, "tdm_huber_c", default=None),
        tdm_score_weight=score_weight,
        tdm_normalization_epsilon=float(_required_tdm(micro_batch, "tdm_normalization_epsilon")),
        tdm_objective_variant=variant,
        gradient_accumulation_steps=tu.get_non_tensor_data(micro_batch, "gradient_accumulation_steps", default=None),
        sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=engine.ulysses_sequence_parallel_size),
    )
    loss_student, student_metrics = loss_function(
        model_output={
            "student_x0": student_x0,
            "teacher_x0": teacher_x0,
            "fake_x0": fake_x0_score,
        },
        data=data,
        dp_group=engine.get_data_parallel_group(),
    )
    _ensure_finite_loss(loss_student, engine, "TDM student loss is non-finite.")
    loss_student.backward()
    for key, value in student_metrics.items():
        metrics[key].append(value.aggregate() if isinstance(value, Metric) else float(value))


def after_optimizer_step(engine, data: TensorDict) -> None:
    decay = tu.get_non_tensor_data(data, "tdm_ema_decay", default=None)
    if decay is None:
        return
    if "ema" not in tuple(engine.model_config.get("policy_state_adapters", ())):
        raise ValueError("tdm.ema_decay requires the 'ema' policy-state adapter.")
    engine.ema_update_adapter("default", "ema", float(decay))


def run_actor_update(engine, data: TensorDict, loss_function: Callable, forward_only: bool = False) -> dict:
    if forward_only:
        raise NotImplementedError("TDM validation uses the rollout path, not forward-only training.")
    tu.assign_non_tensor(data, sp_size=engine.ulysses_sequence_parallel_size)
    tu.assign_non_tensor(data, use_dynamic_bsz=False)
    micro_batches, _ = prepare_micro_batches(
        data=data, dp_group=engine.get_data_parallel_group(), same_micro_num_in_dp=True
    )
    if not micro_batches:
        return {"loss": [0.0], "metrics": {}, "model_output": None}
    micro_batches = [micro_batch.to(get_device_id()) for micro_batch in micro_batches]
    for micro_batch in micro_batches:
        tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=len(micro_batches))
    ensure_fake_optimizer(engine, micro_batches[0])
    clip_grad = float(_required_tdm(data, "tdm_max_grad_norm"))
    seed_base = int(_required_tdm(data, "tdm_seed"))
    update_index = int(_required_tdm(data, "tdm_update_index"))
    rank = engine.get_data_parallel_rank()
    metrics: dict[str, list[float]] = defaultdict(list)
    prepared = [
        _prepare_microbatch(engine, micro_batch, tdm_microbatch_seed(seed_base, rank, update_index, index))
        for index, micro_batch in enumerate(micro_batches)
    ]
    for micro_batch, state in zip(micro_batches, prepared, strict=True):
        fake_phase(engine, micro_batch, state, loss_function, metrics)
    metrics["tdm/fake_grad_norm"].append(engine.aux_optimizer_step("fake", clip_grad))
    for micro_batch, state in zip(micro_batches, prepared, strict=True):
        student_phase(engine, micro_batch, state, loss_function, metrics)

    metrics_out = {name: list(values) for name, values in metrics.items() if values}
    losses = [float(value) for value in metrics_out.get("tdm/loss", [0.0])]
    return {"loss": losses, "metrics": metrics_out, "model_output": None}
