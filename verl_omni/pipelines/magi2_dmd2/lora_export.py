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
"""CPU-only vLLM-Omni LoRA export for MAGI-2 FSDP2 distillation checkpoints."""

from __future__ import annotations

import json
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import peft
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from verl_omni.utils.fsdp_utils import export_fsdp_lora_adapter

MAGI2_VLLM_LORA_PREFIX = "base_model.model.transformer."

__all__ = [
    "MAGI2_VLLM_LORA_PREFIX",
    "convert_magi2_lora_state_dict_for_vllm",
    "export_magi2_fsdp_lora_for_vllm",
    "export_magi2_lora_for_vllm",
]


def _normalize_magi2_lora_key(key: str, adapter_name: str) -> str | None:
    """Map an internal PEFT/FSDP key for ``adapter_name`` to vLLM-Omni's prefix."""
    clean = key.replace("_fsdp_wrapped_module.", "")
    for prefix in (MAGI2_VLLM_LORA_PREFIX, "base_model.model.", "transformer."):
        if clean.startswith(prefix):
            clean = clean.removeprefix(prefix)

    for factor in ("lora_A", "lora_B"):
        named_token = f".{factor}.{adapter_name}.weight"
        plain_token = f".{factor}.weight"
        if clean.endswith(named_token):
            module_path = clean[: -len(named_token)]
            return f"{MAGI2_VLLM_LORA_PREFIX}{module_path}.{factor}.weight"
        if clean.endswith(plain_token) and adapter_name == "default":
            module_path = clean[: -len(plain_token)]
            return f"{MAGI2_VLLM_LORA_PREFIX}{module_path}.{factor}.weight"
    return None


def _to_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if hasattr(tensor, "full_tensor"):
        tensor = tensor.full_tensor()
    return tensor.detach().cpu().contiguous()


def _build_vllm_adapter_config(
    *,
    rank: int,
    lora_alpha: int,
    target_modules: list[str] | tuple[str, ...],
    base_model_name_or_path: str | None = None,
) -> dict[str, Any]:
    cfg = peft.LoraConfig(
        r=int(rank),
        lora_alpha=int(lora_alpha),
        target_modules=sorted(set(target_modules)),
        bias="none",
    ).to_dict()
    for field in ("peft_type", "task_type"):
        if field in cfg and hasattr(cfg[field], "value"):
            cfg[field] = cfg[field].value
    if cfg.get("target_modules") is not None:
        cfg["target_modules"] = sorted(cfg["target_modules"])
    if base_model_name_or_path is not None:
        cfg["base_model_name_or_path"] = base_model_name_or_path
    return cfg


def convert_magi2_lora_state_dict_for_vllm(
    state_dict: Mapping[str, torch.Tensor],
    *,
    adapter_name: str = "ema",
    dtype: torch.dtype | None = None,
) -> OrderedDict[str, torch.Tensor]:
    """Extract and rename ``adapter_name`` LoRA tensors to vLLM-Omni's MAGI-2 contract."""
    exported: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key in sorted(state_dict.keys()):
        vllm_key = _normalize_magi2_lora_key(key, adapter_name)
        if vllm_key is None:
            continue
        if vllm_key in exported:
            raise ValueError(f"Duplicate vLLM-Omni MAGI-2 LoRA key after normalization: {vllm_key!r}")
        tensor = _to_cpu_tensor(state_dict[key])
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        exported[vllm_key] = tensor
    if not exported:
        raise ValueError(f"No LoRA tensors found for adapter {adapter_name!r} in state dict.")
    return exported


def export_magi2_lora_for_vllm(
    module: nn.Module,
    output_dir: str | Path,
    *,
    adapter_name: str = "ema",
    base_model_name_or_path: str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Export one named adapter from a live ``Magi2ForTraining`` module for vLLM-Omni."""
    peft_configs = getattr(module, "peft_config", None) or {}
    if adapter_name not in peft_configs:
        raise ValueError(
            f"Adapter {adapter_name!r} not found in model peft_config (available: {sorted(peft_configs)})."
        )
    adapter_cfg = peft_configs[adapter_name]
    tensors = convert_magi2_lora_state_dict_for_vllm(
        dict(module.named_parameters()), adapter_name=adapter_name, dtype=dtype
    )

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    target_modules = sorted({key.rsplit(".lora_", maxsplit=1)[0].rsplit(".", maxsplit=1)[-1] for key in tensors})
    config_dict = _build_vllm_adapter_config(
        rank=int(adapter_cfg.r),
        lora_alpha=int(adapter_cfg.lora_alpha),
        target_modules=target_modules,
        base_model_name_or_path=base_model_name_or_path,
    )
    with (out_path / "adapter_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, indent=2, sort_keys=True)
    save_file(tensors, out_path / "adapter_model.safetensors")

    size_mib = (out_path / "adapter_model.safetensors").stat().st_size / (1024**2)
    return {
        "output_dir": str(out_path),
        "adapter_name": adapter_name,
        "adapter_tensors": len(tensors),
        "adapter_size_mib": size_mib,
        "target_modules": target_modules,
    }


def export_magi2_fsdp_lora_for_vllm(
    input_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    adapter_name: str = "ema",
    base_model_name_or_path: str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Merge an FSDP2 LoRA-only checkpoint directory on CPU and export for vLLM-Omni."""
    in_path = Path(input_dir).expanduser().resolve()
    out_path = (
        Path(output_dir).expanduser().resolve() if output_dir is not None else in_path / f"vllm_lora_{adapter_name}"
    )

    with tempfile.TemporaryDirectory(prefix="magi2_vllm_lora_") as tmp_dir:
        base_summary = export_fsdp_lora_adapter(
            in_path,
            output_dir=tmp_dir,
            base_model_name_or_path=base_model_name_or_path,
            adapter_name=adapter_name,
        )
        tmp_path = Path(tmp_dir)
        config_dict = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
        vllm_tensors: OrderedDict[str, torch.Tensor] = OrderedDict()
        with safe_open(tmp_path / "adapter_model.safetensors", framework="pt", device="cpu") as archive:
            for peft_key in sorted(archive.keys()):
                suffix = peft_key.removeprefix("base_model.model.").removeprefix("transformer.")
                vllm_key = f"{MAGI2_VLLM_LORA_PREFIX}{suffix}"
                tensor = archive.get_tensor(peft_key)
                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                vllm_tensors[vllm_key] = tensor.contiguous()

    out_path.mkdir(parents=True, exist_ok=True)
    with (out_path / "adapter_config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, indent=2, sort_keys=True)
    save_file(vllm_tensors, out_path / "adapter_model.safetensors")

    size_mib = (out_path / "adapter_model.safetensors").stat().st_size / (1024**2)
    return {
        "output_dir": str(out_path),
        "adapter_name": adapter_name,
        "adapter_tensors": len(vllm_tensors),
        "adapter_size_mib": size_mib,
        "target_modules": config_dict.get("target_modules"),
        "world_size": int(base_summary["world_size"]),
    }
