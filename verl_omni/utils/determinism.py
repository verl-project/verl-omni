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

"""Unified determinism configuration and seed policy for trainer entrypoints."""

from __future__ import annotations

import os
from typing import Any

from omegaconf import OmegaConf, open_dict

_MISSING = object()
_MAX_SEED = 2**32


def _read(config: Any, path: tuple[str, ...], default: Any = None) -> Any:
    if OmegaConf.is_config(config):
        node = config
        for part in path:
            if not OmegaConf.is_config(node) or part not in node:
                return default
            node = node[part]
        return node
    value = config
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _write(config: Any, path: tuple[str, ...], value: Any) -> None:
    if OmegaConf.is_config(config):
        node = config
        for part in path[:-1]:
            if part not in node or node[part] is None:
                with open_dict(node):
                    node[part] = {}
            node = node[part]
        with open_dict(node):
            node[path[-1]] = value
        return
    node = config
    for part in path[:-1]:
        if node.get(part) is None:
            node[part] = {}
        node = node[part]
    node[path[-1]] = value


def _policy_seed(config: Any) -> int | None:
    policy = _read(config, ("trainer", "determinism"), _MISSING)
    if policy is _MISSING or not _read(policy, ("enable",), False):
        return None
    seed = _read(policy, ("seed",), None)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < _MAX_SEED:
        raise ValueError(
            "trainer.determinism.seed must be an integer in "
            f"[0, {_MAX_SEED}) when trainer.determinism.enable=true, got {seed!r}."
        )
    return seed


def _check_seed(config: Any, path: tuple[str, ...], default: int | None, seed: int) -> None:
    current = _read(config, path, _MISSING)
    if current is _MISSING or current is None or current == default or current == seed:
        return
    raise ValueError(
        f"{'.'.join(path)}={current!r} conflicts with trainer.determinism.seed={seed}. "
        "Use the same seed or restore the component default so the unified policy can derive it."
    )


def _engine_paths(config: Any) -> list[tuple[str, ...]]:
    for role in ("actor", "ref"):
        if _read(config, ("actor_rollout_ref", role, "megatron"), _MISSING) is not _MISSING:
            raise ValueError(
                "trainer.determinism.enable=true does not support the Megatron engine; "
                "use an FSDP or VeOmni engine configuration."
            )
    paths = []
    for role in ("actor", "ref"):
        for engine in ("fsdp_config", "veomni_config"):
            path = ("actor_rollout_ref", role, engine)
            if _read(config, path, _MISSING) is not _MISSING:
                paths.append(path)
    if not paths:
        raise ValueError("trainer.determinism.enable=true requires an actor or ref engine config with a seed.")
    return paths


def _reward_rollout_paths(config: Any) -> list[tuple[str, ...]]:
    paths = []
    legacy = ("reward", "reward_model", "rollout")
    if _read(config, legacy, _MISSING) is not _MISSING:
        paths.append(legacy)
    models = _read(config, ("reward", "models"), {}) or {}
    for name, model in models.items():
        if model.get("backend") == "engine" or "rollout" in model:
            paths.append(("reward", "models", name, "rollout"))
    return paths


def _validation_seed_path(config: Any) -> tuple[str, ...] | None:
    val_kwargs = _read(config, ("actor_rollout_ref", "rollout", "val_kwargs"), _MISSING)
    if val_kwargs is _MISSING:
        return None
    target = _read(val_kwargs, ("_target_",), None)
    if (
        target != "verl_omni.workers.config.diffusion.DiffusionSamplingConfig"
        and _read(val_kwargs, ("seed",), _MISSING) is _MISSING
    ):
        return None
    return ("actor_rollout_ref", "rollout", "val_kwargs", "seed")


def _environ_values(seed: int) -> dict[str, str]:
    from verl.trainer.constants_ppo import BATCH_INVARIANT_ENV

    return {
        **BATCH_INVARIANT_ENV,
        "VERL_FULL_DETERMINISM": "1",
        "PYTHONHASHSEED": str(seed),
        "VERL_SEED": str(seed),
    }


def prepare_determinism(config: Any) -> bool:
    """Apply the configured determinism policy and export worker switches."""
    seed = _policy_seed(config)
    if seed is None:
        return False

    engine_paths = _engine_paths(config)
    reward_paths = _reward_rollout_paths(config)
    validation_seed_path = _validation_seed_path(config)
    seed_paths = [
        (("actor_rollout_ref", "rollout", "seed"), 42),
        (("actor_rollout_ref", "rollout", "algo", "sde_window_seed"), None),
        (("actor_rollout_ref", "actor", "data_loader_seed"), 42),
        (("data", "seed"), None),
        *[((*path, "seed"), 42) for path in engine_paths],
        *[((*path, "seed"), 42) for path in reward_paths],
    ]
    if validation_seed_path is not None:
        seed_paths.append((validation_seed_path, None))
    for path, default in seed_paths:
        _check_seed(config, path, default, seed)

    _write(config, ("actor_rollout_ref", "rollout", "full_determinism"), True)
    _write(config, ("actor_rollout_ref", "rollout", "seed"), seed)
    window_seed_path = ("actor_rollout_ref", "rollout", "algo", "sde_window_seed")
    if _read(config, window_seed_path[:-1], _MISSING) is not _MISSING:
        _write(config, window_seed_path, seed)
    if validation_seed_path is not None:
        _write(config, validation_seed_path, seed)
    for path in engine_paths:
        _write(config, (*path, "full_determinism"), True)
        _write(config, (*path, "seed"), seed)
        if path[-1] == "fsdp_config":
            _write(config, (*path, "batch_invariant"), True)
    for path in reward_paths:
        _write(config, (*path, "full_determinism"), True)
        _write(config, (*path, "seed"), seed)
    _write(config, ("actor_rollout_ref", "actor", "data_loader_seed"), seed)
    _write(config, ("data", "seed"), seed)

    os.environ.update(_environ_values(seed))
    return True


def require_fresh_ray_for_determinism(config: Any) -> None:
    """Fail before remote work when an existing Ray cluster cannot receive the policy env."""
    if _policy_seed(config) is None:
        return
    import ray

    if ray.is_initialized():
        raise ValueError(
            "trainer.determinism.enable=true requires the trainer entrypoint to initialize Ray; "
            "an already initialized Ray cluster cannot receive the determinism runtime_env. "
            "Shut down Ray or disable trainer.determinism."
        )


def enforce_determinism_runtime_env(config: Any, runtime_env: Any) -> None:
    """Reject conflicting policy-owned Ray env vars and enforce the expected values."""
    seed = _policy_seed(config)
    if seed is None:
        return
    expected = _environ_values(seed)
    current = runtime_env.get("env_vars", {}) or {}
    for key, value in expected.items():
        if key in current and str(current[key]) != value:
            raise ValueError(
                f"ray_init.runtime_env.env_vars.{key}={current[key]!r} conflicts with "
                f"trainer.determinism.enable=true (expected {value!r}). Remove the override."
            )
    if OmegaConf.is_config(runtime_env):
        with open_dict(runtime_env):
            env_vars = runtime_env.get("env_vars")
            if env_vars is None:
                runtime_env["env_vars"] = {}
                env_vars = runtime_env["env_vars"]
            with open_dict(env_vars):
                env_vars.update(expected)
        return
    runtime_env.setdefault("env_vars", {}).update(expected)


def determinism_generator(config: Any):
    """Return a seeded loader generator when deterministic training is enabled."""
    seed = _policy_seed(config)
    if seed is None:
        return None

    import torch

    return torch.Generator().manual_seed(seed)
