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
"""Shared optimizer lifecycle for LoRA distillation adapters."""

from dataclasses import replace

import torch


def ensure_finite_loss(loss: torch.Tensor, engine, message: str) -> None:
    """Abort all replicas together before a non-finite backward."""
    finite = torch.isfinite(loss.detach())
    if hasattr(finite, "full_tensor"):
        finite = finite.full_tensor()
    finite = finite.to(dtype=torch.int32)
    if torch.distributed.is_initialized():
        # A DP group excludes the Ulysses peers that must enter backward together.
        group = (
            torch.distributed.group.WORLD
            if engine.ulysses_sequence_parallel_size > 1
            else engine.get_data_parallel_group()
        )
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(finite.item()):
        raise FloatingPointError(message)


def configure_optimizers(engine) -> None:
    """Restrict the main optimizer to the student and track the auxiliary checkpoint."""
    if not engine._is_lora:
        raise ValueError("Distillation requires model.lora_rank > 0 (student and fake adapters).")
    if engine.engine_config.strategy != "fsdp2":
        raise ValueError(
            "Distillation requires strategy=fsdp2 for distributed auxiliary-optimizer clipping and checkpoints."
        )
    from verl.workers.config.optimizer import build_optimizer

    student_params = engine._active_adapter_trainable_params("default")
    if not student_params:
        raise ValueError("Distillation found no trainable 'default' adapter parameters.")
    engine.optimizer = build_optimizer(student_params, engine.optimizer_config)
    engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
    engine.expected_aux_optimizers = ("fake",)
    engine.raise_on_non_finite_optimizer_step = True
    if "ema" in tuple(engine.model_config.get("policy_state_adapters", ())):
        engine.copy_adapter(source="default", target="ema")


def ensure_fake_optimizer(engine, lr: float, betas: tuple[float, float]) -> None:
    """Build the fake-score optimizer only once and leave the student active."""
    if "fake" in engine.aux_optimizers:
        return
    config = replace(engine.optimizer_config, lr=float(lr), betas=betas)
    try:
        params = engine._active_adapter_trainable_params("fake")
    finally:
        engine._active_adapter_trainable_params("default")
    if not params:
        raise ValueError("Distillation found no trainable 'fake' adapter parameters.")
    engine.ensure_aux_optimizer("fake", params, config)
