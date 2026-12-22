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
"""Model-agnostic hook registry for composite multi-lane training modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class CompositeModeHooks:
    """Narrow extension points implemented by a pipeline's composite mode."""

    configure_trainability: Callable[[Any, Any], None] | None = None
    skip_optimizer_step: Callable[[Any], bool] | None = None
    forward_backward_batch: Callable[[Any, Any, Any, bool], dict[str, Any]] | None = None
    prepare_step_loss_inputs: Callable[[Any, Any, int], Any] | None = None
    loss_fn: Callable[..., Any] | None = None
    publish_weights: Callable[..., Any] | None = None


class _CompositeModeRegistry:
    def __init__(self) -> None:
        self.hooks: dict[str, CompositeModeHooks] = {}


_registry = _CompositeModeRegistry()


def register_composite_mode_hooks(name: str, hooks: CompositeModeHooks) -> None:
    """Register hooks for a named ``composite_mode``."""
    _registry.hooks[name] = hooks


def get_composite_mode_hooks(model_config: Any) -> CompositeModeHooks | None:
    """Look up registered hooks for ``model_config.composite_mode``, if any."""
    if model_config is None:
        return None
    mode = (
        model_config.get("composite_mode")
        if hasattr(model_config, "get")
        else getattr(model_config, "composite_mode", None)
    )
    if not mode:
        return None
    if mode not in _registry.hooks:
        raise ValueError(f"Unregistered composite_mode {mode!r}. Import its pipeline before configuring the worker.")
    return _registry.hooks[mode]
