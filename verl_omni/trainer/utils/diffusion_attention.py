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


def validate_attention_consistency(config: Any) -> None:
    """Validate that rollout attention matches actor and separate-reference attention."""
    actor_rollout_ref = config.actor_rollout_ref
    actor = actor_rollout_ref.actor
    rollout = actor_rollout_ref.rollout
    model = actor_rollout_ref.model
    rollout_backend = getattr(rollout, "rollout_attn_backend", None)

    def role_backend(role: Any, label: str) -> Any:
        if getattr(role, "strategy", None) == "veomni" or getattr(role, "veomni_config", None) is not None:
            engine_cfg = getattr(role, "veomni_config", None)
            implementation = getattr(engine_cfg, "attn_implementation", "eager") if engine_cfg is not None else "eager"
            if implementation is None:
                raise ValueError(
                    f"{label}veomni_config.attn_implementation must not be null; set eager, veomni_eager, "
                    "or a supported flash attention backend."
                )
            if implementation not in VEOMNI_ATTENTION_BACKENDS:
                raise ValueError(
                    f"Unknown {label}veomni_config.attn_implementation={implementation!r}. "
                    f"Available options: {list(VEOMNI_ATTENTION_BACKENDS)}."
                )
            return VEOMNI_ATTENTION_BACKENDS[implementation]
        return getattr(model, "attn_backend", ACTOR_FA3_BACKEND)

    def validate_pair(attn_backend: Any) -> None:
        if attn_backend not in ACTOR_BACKENDS:
            raise ValueError(f"Unknown attn_backend={attn_backend!r}. Available options: {list(ACTOR_BACKENDS)}.")
        if attn_backend in (ACTOR_FA2_BACKEND, ACTOR_FA3_BACKEND):
            if rollout_backend in FA_ROLLOUT_BACKENDS:
                return
            expected = ", ".join(FA_ROLLOUT_BACKENDS)
        elif attn_backend in (ACTOR_NATIVE_BACKEND, "_native_npu"):
            expected = ROLLOUT_SDPA_BACKEND
        elif attn_backend == ACTOR_CUDNN_BACKEND:
            expected = ROLLOUT_CUDNN_BACKEND
        else:
            expected = None
        if expected is not None and rollout_backend != expected:
            raise ValueError(
                f"Attention backend mismatch: attn_backend={attn_backend!r} requires "
                f"rollout_attn_backend={expected!r}, but got {rollout_backend!r}. "
                "Both must use the same attention implementation. "
                "Set rollout_attn_backend via --diffusion-attention-backend flag "
                "or in the rollout config."
            )

    if rollout_backend not in ROLLOUT_BACKENDS:
        raise ValueError(
            f"Unknown rollout_attn_backend={rollout_backend!r}. Available options: {list(ROLLOUT_BACKENDS)}."
        )
    validate_pair(role_backend(actor, ""))

    lora_rank = getattr(model, "lora_rank", 0) or getattr(actor, "lora_rank", 0)
    if getattr(actor, "use_kl_loss", False) and not lora_rank:
        ref = getattr(actor_rollout_ref, "ref", None)
        if ref is not None:
            validate_pair(role_backend(ref, "ref "))
