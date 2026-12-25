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
"""FA2/FA3 availability checks and validation for matched actor/rollout attention."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

ACTOR_FA2_BACKEND = "flash_varlen_hub"
ACTOR_FA3_BACKEND = "_flash_3_varlen_hub"
ACTOR_NATIVE_BACKEND = "native"
ACTOR_CUDNN_BACKEND = "_native_cudnn"
ROLLOUT_SDPA_BACKEND = "TORCH_SDPA"
ROLLOUT_CUDNN_BACKEND = "CUDNN_ATTN"

# Keep in sync with vllm-omni diffusion attention backends for FA train/rollout pairs.
FA_ROLLOUT_BACKENDS = ("FLASH_ATTN", "FLASH_ATTN_HUB", "FLASH_ATTN_3_HUB")
ACTOR_BACKENDS = (ACTOR_FA2_BACKEND, ACTOR_FA3_BACKEND, ACTOR_NATIVE_BACKEND, ACTOR_CUDNN_BACKEND, "_native_npu")
ROLLOUT_BACKENDS = FA_ROLLOUT_BACKENDS + (ROLLOUT_SDPA_BACKEND, ROLLOUT_CUDNN_BACKEND)
VEOMNI_ATTENTION_BACKENDS = {
    "eager": ACTOR_NATIVE_BACKEND,
    "veomni_eager": ACTOR_NATIVE_BACKEND,
    "flash_attention_2": ACTOR_FA2_BACKEND,
    "flash_attention_2_hub": ACTOR_FA2_BACKEND,
    "flash_attention_3": ACTOR_FA3_BACKEND,
    "flash_attention_3_hub": ACTOR_FA3_BACKEND,
}


def _get(node: Any, key: str, default: Any = None) -> Any:
    if node is not None:
        value = node.get(key, default) if hasattr(node, "get") else getattr(node, key, default)
        if value is not None:
            return value
    return default


def _require_kernels(attn_backend: str) -> None:
    try:
        importlib.import_module("kernels")
    except ImportError as e:
        raise ImportError(f"attn_backend '{attn_backend}' requires `kernels` package.") from e


def actor_fa_available() -> bool:
    return importlib.util.find_spec("kernels") is not None


def _cuda_supports_rollout_fa() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability()
        compute_capability = major + minor / 10.0
        return 8.0 <= compute_capability < 10.0
    except Exception:
        return False


def rollout_fa_available() -> bool:
    """True when local FA packages can back ``FLASH_ATTN`` rollout."""
    if not _cuda_supports_rollout_fa():
        return False
    for module_name in ("fa3_fwd_interface", "flash_attn"):
        if importlib.util.find_spec(module_name) is not None:
            return True
    return False


def fa_available() -> bool:
    return actor_fa_available() and rollout_fa_available()


def _actor_attention_backend(config: Any) -> str:
    """Resolve the actor attention family; VeOmni ignores ``model.attn_backend``."""
    actor_cfg = config.actor_rollout_ref.actor
    strategy = _get(actor_cfg, "strategy")
    if strategy == "veomni":
        engine_cfg = _get(actor_cfg, "veomni_config")
        key = "attn_implementation"
        if engine_cfg is None:
            implementation = "eager"
        else:
            has_key = (key in engine_cfg) if hasattr(engine_cfg, "__contains__") else hasattr(engine_cfg, key)
            raw_value = engine_cfg.get(key) if hasattr(engine_cfg, "get") else getattr(engine_cfg, key, None)
            if has_key and raw_value is None:
                raise ValueError(
                    "veomni_config.attn_implementation must not be null; set eager, veomni_eager, "
                    "or a supported flash attention backend."
                )
            implementation = raw_value if has_key else "eager"
        if implementation not in VEOMNI_ATTENTION_BACKENDS:
            raise ValueError(
                f"Unknown veomni_config.attn_implementation={implementation!r}. "
                f"Available options: {list(VEOMNI_ATTENTION_BACKENDS)}."
            )
        if implementation in ("flash_attention_2_hub", "flash_attention_3_hub"):
            _require_kernels(implementation)
        return VEOMNI_ATTENTION_BACKENDS[implementation]

    attn_backend = _get(config.actor_rollout_ref.model, "attn_backend", ACTOR_FA3_BACKEND)
    if attn_backend in (ACTOR_FA2_BACKEND, ACTOR_FA3_BACKEND):
        _require_kernels(attn_backend)
    return attn_backend


def validate_attention_consistency(config: Any) -> None:
    """Validate that rollout and training attention backends match.

    Rules:
        - VeOmni actors map ``veomni_config.attn_implementation`` to the
          matching FSDP attention family; eager and local flash do not require
          ``kernels``, while VeOmni ``_hub`` variants do.
        - ``attn_backend`` in ``flash_varlen_hub`` or ``_flash_3_varlen_hub``
          requires ``kernels``; rollout must be one of ``FA_ROLLOUT_BACKENDS``.
        - ``attn_backend`` in ``native`` or ``_native_npu`` requires
          ``TORCH_SDPA``.
        - If ``attn_backend`` is ``_native_cudnn``, rollout must be ``CUDNN_ATTN``.

    Raises:
        ValueError: If the rollout attention backend does not match the training
            attention backend.
    """
    attn_backend = _actor_attention_backend(config)
    rollout_backend = _get(config.actor_rollout_ref.rollout, "rollout_attn_backend")

    if attn_backend not in ACTOR_BACKENDS:
        raise ValueError(f"Unknown attn_backend={attn_backend!r}. Available options: {list(ACTOR_BACKENDS)}.")
    if rollout_backend not in ROLLOUT_BACKENDS:
        raise ValueError(
            f"Unknown rollout_attn_backend={rollout_backend!r}. Available options: {list(ROLLOUT_BACKENDS)}."
        )

    if attn_backend in (ACTOR_FA2_BACKEND, ACTOR_FA3_BACKEND):
        if rollout_backend in FA_ROLLOUT_BACKENDS:
            return
        expected = ", ".join(FA_ROLLOUT_BACKENDS)
    elif attn_backend in (ACTOR_NATIVE_BACKEND, "_native_npu"):
        expected = ROLLOUT_SDPA_BACKEND
    elif attn_backend == ACTOR_CUDNN_BACKEND:
        expected = ROLLOUT_CUDNN_BACKEND
    if rollout_backend != expected:
        raise ValueError(
            f"Attention backend mismatch: attn_backend={attn_backend!r} requires "
            f"rollout_attn_backend={expected!r}, but got {rollout_backend!r}. "
            "Both must use the same attention implementation. "
            "Set rollout_attn_backend via --diffusion-attention-backend flag "
            "or in the rollout config."
        )
