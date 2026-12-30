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
"""MAGI-2 training adapter for offline unprojected DMD2 distillation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Optional

import torch
from diffusers import ModelMixin, SchedulerMixin
from tensordict import TensorDict
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan, load_indexed_safetensors
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig

from .sampler import Magi2Scheduler

__all__ = [
    "MAGI2_DEFAULT_LORA_TARGET_MODULES",
    "Magi2DMD2",
    "resolve_magi2_architecture",
    "resolve_magi2_index_path",
]

# Matches the exact 88 native attention + dense MLP targets of magi2_lora_targets() on 482B
# and generalizes to smaller Magi2Architecture test fixtures.
MAGI2_DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "attention.linear_qkv",
    "attention.linear_proj",
    "mlp.gate_up_proj",
    "mlp.down_proj",
)
_DISALLOWED_MOE_LORA_TOKENS: tuple[str, ...] = ("split_linear", "merge_linear", "router", "routed")
_INDEX_CANDIDATES: tuple[str, ...] = (
    "model.safetensors.index.json",
    "base/model.safetensors.index.json",
    "transformer/model.safetensors.index.json",
)


def resolve_magi2_index_path(model_dir: str | Path) -> Path:
    """Locate the indexed safetensors manifest inside a MAGI-2 checkpoint directory."""
    root = Path(model_dir).expanduser().resolve()
    if root.is_file() and root.name.endswith(".index.json"):
        return root
    for rel in _INDEX_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find a MAGI-2 safetensors index under {root}; checked {list(_INDEX_CANDIDATES)}."
    )


def _arch_from_mapping(raw: dict[str, Any]) -> Magi2Architecture:
    kwargs = dict(raw)
    if isinstance(kwargs.get("experts"), dict):
        kwargs["experts"] = Magi2Experts(**kwargs["experts"])
    for tuple_key in ("modality_layers", "expert_layers"):
        if tuple_key in kwargs and not isinstance(kwargs[tuple_key], tuple):
            kwargs[tuple_key] = tuple(int(v) for v in kwargs[tuple_key])
    return Magi2Architecture(**kwargs)


def resolve_magi2_architecture(model_config: DiffusionModelConfig) -> Magi2Architecture:
    """Resolve ``Magi2Architecture`` from override_config, checkpoint config.json, or 482B defaults."""
    override_cfg = getattr(model_config, "override_config", None) or {}
    if isinstance(override_cfg, dict) and isinstance(override_cfg.get("arch_config"), dict):
        return _arch_from_mapping(override_cfg["arch_config"])

    local_path = getattr(model_config, "local_path", None) or getattr(model_config, "path", None)
    if local_path:
        root = Path(local_path).expanduser()
        for rel in ("config.json", "base/config.json", "transformer/config.json"):
            candidate = root / rel
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("arch_config"), dict):
                    return _arch_from_mapping(data["arch_config"])
    return Magi2Architecture()


def _checkpoint_destinations(module: nn.Module) -> dict[str, torch.Tensor]:
    destinations: dict[str, torch.Tensor] = {}
    for key, tensor in module.state_dict().items():
        if ".lora_" in key or key.startswith("lora_"):
            continue
        clean = key.replace("_fsdp_wrapped_module.", "").replace(".base_layer.", ".")
        destinations[clean] = tensor
    return destinations


def _init_sharded_lora_weights(module: nn.Module, mesh: DeviceMesh, seed: int) -> None:
    """Deterministically initialize sharded ``lora_A`` (Kaiming) and ``lora_B`` (zeros) after ``to_empty``."""
    with torch.no_grad():
        for name, param in module.named_parameters():
            if ".lora_B." in name:
                local = param.to_local() if isinstance(param, DTensor) else param
                local.zero_()
                continue
            if ".lora_A." not in name:
                continue
            clean_name = name.replace("_fsdp_wrapped_module.", "")
            digest = hashlib.sha256(f"{seed}:lora_A:{clean_name}".encode()).digest()
            gen = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
            full = torch.empty(tuple(param.shape), dtype=torch.float32, device="cpu")
            nn.init.kaiming_uniform_(full, a=math.sqrt(5), generator=gen)
            if isinstance(param, DTensor):
                local = param.to_local()
                local_shape, offset = compute_local_shape_and_global_offset(param.shape, mesh, param.placements)
                if local.numel():
                    row_start = offset[0] if offset else 0
                    local.copy_(full[row_start : row_start + local_shape[0]].to(dtype=local.dtype, device=local.device))
            else:
                param.copy_(full.to(dtype=param.dtype, device=param.device))


@DiffusionModelBase.register("Magi2ForTraining", algorithm="dmd2")
class Magi2DMD2(DiffusionModelBase):
    """Training adapter pairing ``Magi2ForTraining`` with FSDP2 sharded loading and unprojected DMD2."""

    @classmethod
    def fsdp2_load_plan(cls, model_config: DiffusionModelConfig) -> FSDP2LoadPlan:
        local_path = getattr(model_config, "local_path", None) or model_config.path
        index_path = resolve_magi2_index_path(local_path)
        architecture = resolve_magi2_architecture(model_config)

        def _build_module(_torch_dtype: torch.dtype) -> nn.Module:
            return Magi2ForTraining(architecture)

        def _load_local_state(module: nn.Module, mesh: DeviceMesh, seed: int) -> None:
            destinations = _checkpoint_destinations(module)
            load_indexed_safetensors(index_path, destinations, mesh)
            base_module = getattr(module, "_fsdp_wrapped_module", module)
            if hasattr(base_module, "reset_buffers"):
                base_module.reset_buffers()
            _init_sharded_lora_weights(module, mesh, seed)

        return FSDP2LoadPlan(build_module=_build_module, load_local_state=_load_local_state)

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        if getattr(model_config, "lora_rank", 0) <= 0:
            raise ValueError("Magi2DMD2 requires model.lora_rank > 0.")
        lora_cfg = getattr(model_config, "lora", None) or {}
        if float(lora_cfg.get("lora_dropout", 0.0) or 0.0) > 0.0:
            raise ValueError("Magi2DMD2 requires lora_dropout=0 for deterministic backward simulation.")
        targets = getattr(model_config, "target_modules", None)
        if targets is None:
            return
        target_list = [targets] if isinstance(targets, str) else list(targets)
        if not target_list:
            raise ValueError("Magi2DMD2 target_modules cannot be empty.")
        bad = [target for target in target_list if any(token in target for token in _DISALLOWED_MOE_LORA_TOKENS)]
        if bad:
            raise ValueError(
                f"Magi2DMD2 does not support LoRA on routed MoE projections ({bad}); "
                f"use {list(MAGI2_DEFAULT_LORA_TARGET_MODULES)}."
            )

    @classmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig) -> SchedulerMixin:
        pipeline = getattr(model_config, "pipeline", None)
        num_steps = int(getattr(pipeline, "num_inference_steps", 4) or 4)
        return Magi2Scheduler(num_inference_steps=num_steps)

    @classmethod
    def set_timesteps(cls, scheduler: SchedulerMixin, model_config: DiffusionModelConfig, device: str):
        pipeline = getattr(model_config, "pipeline", None)
        num_steps = int(getattr(pipeline, "num_inference_steps", 4) or 4)
        if hasattr(scheduler, "create_schedule"):
            scheduler.schedule = scheduler.create_schedule(steps=num_steps, device=device)

    @classmethod
    def configure_optimizers(cls, engine) -> None:
        from .actor_update import configure_optimizers

        configure_optimizers(engine)

    @classmethod
    def forward_backward_batch(cls, engine, data, loss_function, forward_only=False):
        from .actor_update import run_actor_update

        return run_actor_update(engine, data, loss_function, forward_only)

    @classmethod
    def after_optimizer_step(cls, engine, data) -> None:
        from .actor_update import after_optimizer_step

        after_optimizer_step(engine, data)

    @classmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_prompt_embeds_mask: torch.Tensor,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, Optional[dict]]:
        raise NotImplementedError("MAGI-2 DMD2 runs through Magi2DMD2.forward_backward_batch.")

    @classmethod
    def forward_and_sample_previous_step(
        cls,
        module: ModelMixin,
        scheduler: SchedulerMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]],
        scheduler_inputs: Optional[TensorDict | dict[str, torch.Tensor]],
        step: int,
    ):
        raise NotImplementedError("MAGI-2 DMD2 runs through Magi2DMD2.forward_backward_batch.")
