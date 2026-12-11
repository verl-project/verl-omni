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
"""FSDP engine for TDM (Trajectory Distribution Matching) diffusion distillation.

The engine owns the three-role update: a frozen teacher (all LoRA adapters
disabled), a trainable student adapter, and a trainable fake-score adapter.
Each update accumulates a fake-score phase over all micro-batches, steps the
fake optimizer, then accumulates a student phase against the updated fake score
and steps the student optimizer. Only the student boundary forward is
differentiable; teacher and fake-score targets are detached.
"""

import math
import os
from collections import defaultdict
from dataclasses import replace
from typing import Callable

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name
from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.utils import forward as diffusion_forward
from verl_omni.trainer.diffusion.distillation.tdm import (
    effective_huber_c,
    fake_score_weight,
    flow_bridge_state,
    flow_next_boundary,
    sample_interval,
    tdm_microbatch_seed,
    velocity_to_x0,
)
from verl_omni.trainer.diffusion.distillation.utils import standard_cfg

from .diffusers_impl import PPODiffusersFSDPEngine


@EngineRegistry.register(model_type="tdm_model", backend=["fsdp", "fsdp2"])
class TMDiffusersFSDPEngine(PPODiffusersFSDPEngine):
    """Diffusers FSDP engine with independent student and fake-score updates."""

    def _build_model_optimizer(self):
        super()._build_model_optimizer()
        if not self._is_lora:
            raise ValueError("TDM requires model.lora_rank > 0 (student, fake and ema adapters).")
        if self.engine_config.strategy != "fsdp2" and not self.engine_config.get("use_orig_params", False):
            raise ValueError(
                "TDM needs disjoint adapter parameters for two optimizers; use strategy=fsdp2 "
                "or engine.use_orig_params=true."
            )
        # The base optimizer covers every parameter; replace it with a student-only
        # optimizer before initialize() builds the checkpoint manager.
        student_params = self._active_adapter_trainable_params("default")
        if not student_params:
            raise ValueError("TDM found no trainable 'default' adapter parameters.")
        self.optimizer = build_optimizer(student_params, self.optimizer_config)
        self.lr_scheduler = self._build_lr_scheduler(self.optimizer)
        self.fake_optimizer = None
        self.fake_lr_scheduler = None
        self._pending_fake_optimizer_state: dict | None = None
        self._tdm_update_counter = 0
        if "ema" in tuple(self.model_config.get("policy_state_adapters", ())):
            # Without an initial copy the EMA adapter lerps from its own random
            # initialization instead of tracking the student.
            self.copy_adapter(source="default", target="ema")

    def train_batch(self, data: TensorDict, loss_function: Callable) -> dict:
        """Run one TDM update; the two optimizer steps happen inside the batch."""
        return self.forward_backward_batch(data, loss_function, forward_only=False)

    def _ensure_fake_optimizer(self, data: TensorDict) -> None:
        if self.fake_optimizer is not None:
            return
        lr = tu.get_non_tensor_data(data, "tdm_fake_score_lr", default=None)
        if lr is None:
            raise KeyError("TDM requires tdm_fake_score_lr in the training batch.")
        betas = tuple(tu.get_non_tensor_data(data, "tdm_fake_score_betas", default=(0.0, 0.999)))
        config = replace(self.optimizer_config, lr=float(lr), betas=betas)
        params = self._active_adapter_trainable_params("fake")
        if not params:
            raise ValueError("TDM found no trainable 'fake' adapter parameters.")
        self.fake_optimizer = build_optimizer(params, config)
        self.fake_lr_scheduler = self._build_lr_scheduler(self.fake_optimizer)
        self._active_adapter_trainable_params("default")
        if self._pending_fake_optimizer_state is not None:
            state = self._pending_fake_optimizer_state
            if state.get("optimizer") is not None:
                self.fake_optimizer.load_state_dict(state["optimizer"])
            if state.get("lr_scheduler") is not None:
                self.fake_lr_scheduler.load_state_dict(state["lr_scheduler"])
            self._pending_fake_optimizer_state = None

    def _optimizer_step(self, optimizer, clip_grad: float) -> float:
        saved_optimizer, saved_config = self.optimizer, self.optimizer_config
        self.optimizer = optimizer
        self.optimizer_config = replace(saved_config, clip_grad=clip_grad)
        try:
            grad_norm = self.optimizer_step()
        finally:
            self.optimizer, self.optimizer_config = saved_optimizer, saved_config
        # Gradients accumulate across micro-batches, so step once per phase and
        # never let a stale or non-finite gradient reach the next update.
        optimizer.zero_grad()
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"TDM optimizer produced a non-finite gradient norm: {grad_norm}.")
        return grad_norm

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """Move the module and both TDM optimizers together."""
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)
        if self.fake_optimizer is None or not optimizer:
            return
        if device == get_device_name():
            load_fsdp_optimizer(self.fake_optimizer, device)
        elif device == "cpu":
            offload_fsdp_optimizer(self.fake_optimizer)

    def lr_scheduler_step(self):
        """Advance both TDM schedules once per actor update, as the worker contract expects."""
        lr = super().lr_scheduler_step()
        if self.fake_lr_scheduler is not None:
            self.fake_lr_scheduler.step()
        return lr

    def _fake_optimizer_state_path(self, local_path: str) -> str:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        return os.path.join(local_path, f"fake_optim_world_size_{world_size}_rank_{rank}.pt")

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs) -> None:
        """Save the student checkpoint and the lazily built fake-score optimizer state."""
        super().save_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
            **kwargs,
        )
        if self.fake_optimizer is None:
            return
        torch.save(
            {"optimizer": self.fake_optimizer.state_dict(), "lr_scheduler": self.fake_lr_scheduler.state_dict()},
            self._fake_optimizer_state_path(local_path),
        )

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True, **kwargs) -> None:
        """Restore the fake-score optimizer state when it is applied to the first update."""
        state_path = self._fake_optimizer_state_path(local_path)
        state = torch.load(state_path, map_location="cpu", weights_only=True) if os.path.exists(state_path) else None
        super().load_checkpoint(
            local_path=local_path,
            hdfs_path=hdfs_path,
            del_local_after_load=del_local_after_load,
            **kwargs,
        )
        if state is None:
            self._pending_fake_optimizer_state = None
            return
        # Mirror the checkpoint contents selection: optimizer state only follows
        # an optimizer load, and the fake schedule follows the extra state load.
        self._pending_fake_optimizer_state = {
            "optimizer": state.get("optimizer") if self.checkpoint_manager.should_load_optimizer else None,
            "lr_scheduler": state.get("lr_scheduler") if self.checkpoint_manager.should_load_extra else None,
        }

    def _model_inputs(self, micro_batch: TensorDict, latents: torch.Tensor, timesteps: torch.Tensor):
        step_batch = micro_batch.copy()
        step_batch["all_latents"] = latents.unsqueeze(1)
        step_batch["all_timesteps"] = timesteps.unsqueeze(1)
        return self.prepare_model_inputs(step_batch, 0)

    def _step_inputs(self, micro_batch: TensorDict, seed: int) -> dict:
        latent_states = micro_batch["all_latents"]
        timesteps = micro_batch["all_timesteps"]
        if timesteps.shape[1] == latent_states.shape[1] - 1:
            timesteps = torch.cat([timesteps, torch.zeros_like(timesteps[:, :1])], dim=1)
        batch_size = latent_states.shape[0]
        generator = torch.Generator(device=latent_states.device)
        generator.manual_seed(seed)
        index, tau, low, high = sample_interval(timesteps[0], batch_size, generator)
        rows = torch.arange(batch_size, device=latent_states.device)
        grid_sigmas = self.scheduler.sigmas.to(device=latent_states.device, dtype=torch.float32)
        idx = index.clamp(0, grid_sigmas.numel() - 2)
        sigma_boundary = grid_sigmas[idx]
        sigma_next = grid_sigmas[idx + 1]
        span = (high - low).float().clamp_min(1)
        sigma_tau = sigma_boundary + (sigma_next - sigma_boundary) * ((high - tau).float() / span)
        sigma_floor = float(tu.get_non_tensor_data(micro_batch, "tdm_sigma_min", default=1e-3))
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

    def _prepare_microbatch(self, micro_batch: TensorDict, seed: int) -> dict:
        inputs = self._step_inputs(micro_batch, seed)
        x_boundary = inputs["x_boundary"]
        pos_boundary, _ = self._model_inputs(micro_batch, x_boundary, inputs["boundary_t"])
        with torch.no_grad(), self.use_adapter("default"):
            velocity = diffusion_forward(self.module, self.model_config, pos_boundary, None)
        x0_hat, eps_hat, x_next = flow_next_boundary(
            x_boundary.to(velocity.device),
            velocity,
            inputs["sigma_boundary"].to(velocity.device),
            inputs["sigma_next"].to(velocity.device),
        )
        sigma_tau = inputs["sigma_tau"].to(x0_hat.device)
        noise = inputs["noise"].to(x0_hat.device)
        x_tau, mixed_noise = flow_bridge_state(
            x_next, eps_hat, inputs["sigma_next"].to(x0_hat.device), sigma_tau, noise
        )
        pos_tau, negative_tau = self._model_inputs(micro_batch, x_tau, inputs["tau"])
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

    def _fake_phase(self, micro_batch: TensorDict, prepared: dict, scale: float, metrics: dict) -> None:
        from verl_omni.trainer.diffusion.diffusion_algos import TDMLoss

        x_tau = prepared["x_tau"]
        sigma_tau = prepared["sigma_tau"]
        variant = tu.get_non_tensor_data(micro_batch, "tdm_objective_variant", default="paper")
        if variant == "demo":
            weight = fake_score_weight(prepared["mixed_noise"], prepared["noise"], sigma_tau)
            normalize_weight = False
        else:
            weight = None
            normalize_weight = True
        with self.use_adapter("fake"):
            velocity_fake = diffusion_forward(self.module, self.model_config, prepared["pos_tau"], None)
            fake_x0 = velocity_to_x0(x_tau, velocity_fake, sigma_tau.to(velocity_fake.device))
            loss_fake, fake_metrics = TDMLoss.compute_loss(
                stage="fake_score",
                fake_x0=fake_x0,
                target_x0=prepared["x0_hat"].detach(),
                weight=weight,
                normalize_weight=normalize_weight,
            )
            if not torch.isfinite(loss_fake):
                raise FloatingPointError("TDM fake-score loss is non-finite.")
            # Backward must run under the fake adapter: gradient checkpointing
            # recomputes the forward with whichever adapter is active.
            (loss_fake * scale).backward()
        for key, value in fake_metrics.items():
            metrics[key].append(float(value))

    def _student_phase(self, micro_batch: TensorDict, prepared: dict, scale: float, metrics: dict) -> None:
        from verl_omni.trainer.diffusion.diffusion_algos import TDMLoss

        x_tau = prepared["x_tau"]
        x_boundary = prepared["x_boundary"]
        sigma_tau = prepared["sigma_tau"]
        sigma_boundary = prepared["sigma_boundary"].to(x_boundary.device)
        sigma_floor = prepared["sigma_floor"]
        guidance = float(tu.get_non_tensor_data(micro_batch, "tdm_teacher_guidance_scale", default=1.0))
        if guidance > 1.0 and prepared["negative_tau"] is None:
            raise ValueError("TDM teacher guidance > 1 requires negative prompt embeds in the rollout batch.")
        with torch.no_grad(), self.use_adapter("reference"):
            velocity_cond = diffusion_forward(self.module, self.model_config, prepared["pos_tau"], None)
            if guidance > 1.0:
                velocity_uncond = diffusion_forward(self.module, self.model_config, prepared["negative_tau"], None)
                velocity_teacher = standard_cfg(velocity_cond, velocity_uncond, guidance)
            else:
                velocity_teacher = velocity_cond
        teacher_x0 = velocity_to_x0(x_tau, velocity_teacher, sigma_tau.to(velocity_teacher.device))
        with torch.no_grad(), self.use_adapter("fake"):
            velocity_fake_score = diffusion_forward(self.module, self.model_config, prepared["pos_tau"], None)
            fake_x0_score = velocity_to_x0(x_tau, velocity_fake_score, sigma_tau.to(velocity_fake_score.device))

        with self.use_adapter("default"):
            velocity_student = diffusion_forward(self.module, self.model_config, prepared["pos_boundary"], None)
            student_x0 = velocity_to_x0(
                x_boundary.to(velocity_student.device), velocity_student, sigma_boundary.to(velocity_student.device)
            )
        variant = tu.get_non_tensor_data(micro_batch, "tdm_objective_variant", default="paper")
        if variant == "demo":
            score_weight = float(tu.get_non_tensor_data(micro_batch, "tdm_score_weight", default=1.0))
            target = ((teacher_x0 - fake_x0_score) * score_weight).detach()
            gap = (student_x0.detach() - teacher_x0).abs().flatten(1).mean(dim=1).clamp_min(1e-6)
            delta = student_x0 - (student_x0.detach() + target)
            demo_c = float(tu.get_non_tensor_data(micro_batch, "tdm_huber_c", default=1e-3))
            elementwise = torch.sqrt(delta.square() + demo_c**2) - demo_c
            loss_student = (elementwise.flatten(1).mean(dim=1) / gap).mean()
            student_metrics = {
                "tdm/loss": loss_student.detach(),
                "tdm/displacement": delta.norm(),
                "tdm/gap": gap.mean(),
            }
        else:
            huber_c = tu.get_non_tensor_data(micro_batch, "tdm_huber_c", default=None)
            if huber_c is None:
                huber_c = float(effective_huber_c(student_x0[0].numel()))
            lambda_tau = sigma_tau.square() / (1 - sigma_tau).clamp_min(sigma_floor)
            loss_student, student_metrics = TDMLoss.compute_loss(
                stage="student",
                student_x0=student_x0,
                teacher_x0=teacher_x0,
                fake_x0=fake_x0_score,
                sigma=sigma_tau.to(student_x0.device),
                huber_c=float(huber_c),
                # lambda_tau from the paper: convert the score difference back to the x0 scale
                # (student + (teacher - fake)), matching the official demo target.
                score_weight=lambda_tau * float(tu.get_non_tensor_data(micro_batch, "tdm_score_weight", default=1.0)),
                normalization_epsilon=float(
                    tu.get_non_tensor_data(micro_batch, "tdm_normalization_epsilon", default=1e-6)
                ),
            )
        if not torch.isfinite(loss_student):
            raise FloatingPointError("TDM student loss is non-finite.")
        (loss_student * scale).backward()
        for key, value in student_metrics.items():
            metrics[key].append(float(value))

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False) -> dict:
        if forward_only:
            raise NotImplementedError("TDM validation uses the rollout path, not forward-only training.")
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)
        micro_batches, _ = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )
        if not micro_batches:
            return {"loss": [0.0], "metrics": {}, "model_output": None}
        self._ensure_fake_optimizer(micro_batches[0])
        clip_grad = float(tu.get_non_tensor_data(data, "tdm_max_grad_norm", default=1.0))
        seed_base = int(tu.get_non_tensor_data(data, "tdm_seed", default=0))
        rank = self.get_data_parallel_rank()
        scale = 1.0 / len(micro_batches)
        metrics: dict[str, list[float]] = defaultdict(list)
        # Accumulate both phases over the whole actor update so the number of
        # optimizer steps does not depend on the micro-batch partition.
        self.optimizer.zero_grad()
        self.fake_optimizer.zero_grad()
        update_index = self._tdm_update_counter
        self._tdm_update_counter += 1
        prepared = [
            self._prepare_microbatch(micro_batch, tdm_microbatch_seed(seed_base, rank, update_index, index))
            for index, micro_batch in enumerate(micro_batches)
        ]
        for micro_batch, state in zip(micro_batches, prepared, strict=True):
            self._fake_phase(micro_batch, state, scale, metrics)
        metrics["tdm/fake_grad_norm"].append(self._optimizer_step(self.fake_optimizer, clip_grad))
        for micro_batch, state in zip(micro_batches, prepared, strict=True):
            self._student_phase(micro_batch, state, scale, metrics)
        metrics["tdm/student_grad_norm"].append(self._optimizer_step(self.optimizer, clip_grad))

        decay = tu.get_non_tensor_data(data, "tdm_ema_decay", default=None)
        if decay is not None:
            if "ema" not in tuple(self.model_config.get("policy_state_adapters", ())):
                raise ValueError("tdm.ema_decay requires the 'ema' policy-state adapter.")
            self.ema_update_adapter("default", "ema", float(decay))

        metrics_out = {name: list(values) for name, values in metrics.items() if values}
        losses = [float(value) for value in metrics_out.get("tdm/loss", [0.0])]
        return {"loss": losses, "metrics": metrics_out, "model_output": None}
