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
One micro-batch performs a student anchor forward, a fake-score update, the
CFG teacher and fake-score scoring, and one student surrogate update. Only the
student forward is differentiable for the surrogate; teacher and fake-score
targets are detached.
"""

import os
from collections import defaultdict
from dataclasses import replace
from typing import Callable

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.utils import forward as diffusion_forward
from verl_omni.trainer.diffusion.distillation.tdm import (
    effective_huber_c,
    flow_renoise,
    sample_interval,
    velocity_to_x0,
)
from verl_omni.trainer.diffusion.distillation.utils import standard_cfg

from .diffusers_impl import DIFFUSION_ENGINE_DEVICES, PPODiffusersFSDPEngine


@EngineRegistry.register(model_type="tdm_model", backend=["fsdp", "fsdp2"], device=list(DIFFUSION_ENGINE_DEVICES))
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
        # Each micro-batch performs its own update, so the two adapters must not
        # see gradients from earlier micro-batches or training steps.
        optimizer.zero_grad()
        return grad_norm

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

    def _tdm_microbatch(self, micro_batch: TensorDict, metrics: dict[str, list[float]]) -> None:
        from verl_omni.trainer.diffusion.diffusion_algos import TDMLoss

        latents = micro_batch["all_latents"]
        timesteps = micro_batch["all_timesteps"]
        if timesteps.shape[1] == latents.shape[1] - 1:
            timesteps = torch.cat([timesteps, torch.zeros_like(timesteps[:, :1])], dim=1)
        batch_size = latents.shape[0]
        generator = torch.Generator(device=latents.device)
        generator.manual_seed(int(tu.get_non_tensor_data(micro_batch, "tdm_seed", default=0)))
        index, tau, low, high = sample_interval(timesteps[0], batch_size, generator)
        rows = torch.arange(batch_size, device=latents.device)
        boundary_t = timesteps[rows, index]
        x_boundary = latents[rows, index]
        # The scheduler holds the K+1 step grid, not per-timestep sigmas; interpolate
        # within the sampled interval instead of indexing by the raw timestep.
        grid_sigmas = self.scheduler.sigmas.to(device=latents.device, dtype=torch.float32)
        idx = index.clamp(0, grid_sigmas.numel() - 2)
        sigma_boundary = grid_sigmas[idx]
        sigma_next = grid_sigmas[idx + 1]
        span = (high - low).float().clamp_min(1)
        # Timesteps descend, so ``high`` holds sigma_boundary and ``low`` sigma_next.
        sigma_tau = sigma_boundary + (sigma_next - sigma_boundary) * ((high - tau).float() / span)
        sigma_floor = float(tu.get_non_tensor_data(micro_batch, "tdm_sigma_min", default=1e-3))
        sigma_tau = sigma_tau.clamp_min(sigma_floor)
        noise = torch.randn(x_boundary.shape, generator=generator, device=x_boundary.device, dtype=x_boundary.dtype)

        pos_boundary, _ = self._model_inputs(micro_batch, x_boundary, boundary_t)

        with torch.no_grad(), self.use_adapter("default"):
            velocity = diffusion_forward(self.module, self.model_config, pos_boundary, None)
            anchor = velocity_to_x0(x_boundary.to(velocity.device), velocity, sigma_boundary.to(velocity.device))

        sigma_tau = sigma_tau.to(anchor.device)
        noise = noise.to(anchor.device)
        lambda_tau = sigma_tau.square() / (1 - sigma_tau).clamp_min(sigma_floor)
        x_tau = flow_renoise(anchor, sigma_tau, noise)
        pos_tau, negative_tau = self._model_inputs(micro_batch, x_tau, tau)

        self._ensure_fake_optimizer(micro_batch)
        clip_grad = float(tu.get_non_tensor_data(micro_batch, "tdm_max_grad_norm", default=1.0))

        with self.use_adapter("fake"):
            velocity_fake = diffusion_forward(self.module, self.model_config, pos_tau, None)
            fake_x0 = velocity_to_x0(x_tau, velocity_fake, sigma_tau.to(velocity_fake.device))
            loss_fake, fake_metrics = TDMLoss.compute_loss(stage="fake_score", fake_x0=fake_x0, target_x0=anchor)
            # Backward must run under the fake adapter: gradient checkpointing
            # recomputes the forward with whichever adapter is active.
            loss_fake.backward()
        fake_grad_norm = self._optimizer_step(self.fake_optimizer, clip_grad)
        metrics["tdm/fake_grad_norm"].append(fake_grad_norm)

        guidance = float(tu.get_non_tensor_data(micro_batch, "tdm_teacher_guidance_scale", default=1.0))
        if guidance > 1.0 and negative_tau is None:
            raise ValueError("TDM teacher guidance > 1 requires negative prompt embeds in the rollout batch.")
        with torch.no_grad(), self.use_adapter("reference"):
            velocity_cond = diffusion_forward(self.module, self.model_config, pos_tau, None)
            if guidance > 1.0:
                velocity_uncond = diffusion_forward(self.module, self.model_config, negative_tau, None)
                velocity_teacher = standard_cfg(velocity_cond, velocity_uncond, guidance)
            else:
                velocity_teacher = velocity_cond
        teacher_x0 = velocity_to_x0(x_tau, velocity_teacher, sigma_tau.to(velocity_teacher.device))
        with torch.no_grad(), self.use_adapter("fake"):
            velocity_fake_score = diffusion_forward(self.module, self.model_config, pos_tau, None)
            fake_x0_score = velocity_to_x0(x_tau, velocity_fake_score, sigma_tau.to(velocity_fake_score.device))

        with self.use_adapter("default"):
            velocity_student = diffusion_forward(self.module, self.model_config, pos_boundary, None)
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
        loss_student.backward()
        student_grad_norm = self._optimizer_step(self.optimizer, clip_grad)
        metrics["tdm/student_grad_norm"].append(student_grad_norm)

        decay = tu.get_non_tensor_data(micro_batch, "tdm_ema_decay", default=None)
        if decay is not None:
            if "ema" not in tuple(self.model_config.get("policy_state_adapters", ())):
                raise ValueError("tdm.ema_decay requires the 'ema' policy-state adapter.")
            self.ema_update_adapter("default", "ema", float(decay))

        for key, value in {**fake_metrics, **student_metrics}.items():
            metrics[key].append(float(value))

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False) -> dict:
        if forward_only:
            raise NotImplementedError("TDM validation uses the rollout path, not forward-only training.")
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)
        micro_batches, _ = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )
        metrics: dict[str, list[float]] = defaultdict(list)
        for micro_batch in micro_batches:
            self._tdm_microbatch(micro_batch, metrics)
        metrics_out = {name: list(values) for name, values in metrics.items() if values}
        losses = [float(value) for value in metrics_out.get("tdm/loss", [0.0])]
        return {"loss": losses, "metrics": metrics_out, "model_output": None}
