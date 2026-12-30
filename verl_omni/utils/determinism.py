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

from hydra.errors import InstantiationException
from omegaconf import OmegaConf, open_dict
from verl.trainer.constants_ppo import BATCH_INVARIANT_ENV
from verl.utils.misc.config import omega_conf_to_dataclass

_MISSING = object()
_POLICY_ENV_KEYS = (
    "VERL_FULL_DETERMINISM",
    "PYTHONHASHSEED",
    "FLASH_ATTENTION_DETERMINISTIC",
    "VEOMNI_DETERMINISM_STRICT",
    *BATCH_INVARIANT_ENV,
)
_UNIFIED_DETERMINISM_ENV = {
    "VERL_FULL_DETERMINISM": "1",
    "FLASH_ATTENTION_DETERMINISTIC": "1",
    "VEOMNI_DETERMINISM_STRICT": "1",
}


def _policy(config: Any):
    node = OmegaConf.select(config, "trainer.determinism", default=None)
    if node is None or not node.get("enable", False):
        return None
    try:
        return omega_conf_to_dataclass(node)
    except InstantiationException as exc:
        if isinstance(exc.__cause__, ValueError):
            raise exc.__cause__ from exc
        raise


def _check_seed(node: Any, field: str, default: int | None, seed: int, path: str) -> None:
    current = OmegaConf.select(node, field, default=_MISSING)
    if current is _MISSING or current is None or current == default or current == seed:
        return
    raise ValueError(
        f"{path}={current!r} conflicts with trainer.determinism.seed={seed}. "
        "Use the same seed or restore the component default so the unified policy can derive it."
    )


def _engine_nodes(config: Any) -> list[tuple[str, str, Any, bool]]:
    diffusion = str(OmegaConf.select(config, "actor_rollout_ref.actor._target_", default="")).startswith(
        "verl_omni.workers.config.diffusion."
    )
    engines = []
    for role in ("actor", "ref"):
        if OmegaConf.select(config, f"actor_rollout_ref.{role}.megatron", default=_MISSING) is not _MISSING:
            raise ValueError(
                "trainer.determinism.enable=true does not support the Megatron engine; "
                "use an FSDP or VeOmni engine configuration."
            )
        for engine in ("fsdp_config", "veomni_config", "veomni"):
            node = OmegaConf.select(config, f"actor_rollout_ref.{role}.{engine}", default=None)
            if node is not None:
                engines.append((role, engine, node, diffusion))
    if not engines:
        raise ValueError("trainer.determinism.enable=true requires an actor or ref engine config with a seed.")
    return engines


def _rollout_node(parent: Any) -> Any:
    rollout = parent.get("rollout")
    if rollout is None:
        with open_dict(parent):
            parent["rollout"] = {}
        rollout = parent["rollout"]
    return rollout


def _reward_rollout_nodes(config: Any) -> list[tuple[str, Any]]:
    nodes = []
    reward_model = OmegaConf.select(config, "reward.reward_model", default=_MISSING)
    if reward_model is not _MISSING and reward_model is not None and "rollout" in reward_model:
        nodes.append(("reward.reward_model.rollout", _rollout_node(reward_model)))
    models = OmegaConf.select(config, "reward.models", default={}) or {}
    for name, model in models.items():
        if model.get("backend") == "engine" or "rollout" in model:
            nodes.append((f"reward.models.{name}.rollout", _rollout_node(model)))
    return nodes


def _validation_node(config: Any) -> Any:
    val_kwargs = OmegaConf.select(config, "actor_rollout_ref.rollout.val_kwargs", default=_MISSING)
    if val_kwargs is _MISSING or val_kwargs is None:
        return None
    target = OmegaConf.select(val_kwargs, "_target_", default=None)
    if (
        target != "verl_omni.workers.config.diffusion.DiffusionSamplingConfig"
        and OmegaConf.select(val_kwargs, "seed", default=_MISSING) is _MISSING
    ):
        return None
    return val_kwargs


def _policy_nodes(config: Any) -> dict[str, Any]:
    rollout = OmegaConf.select(config, "actor_rollout_ref.rollout", default=None)
    if rollout is None:
        raise ValueError("trainer.determinism.enable=true requires actor_rollout_ref.rollout.")
    actor = OmegaConf.select(config, "actor_rollout_ref.actor", default=None)
    if actor is None:
        raise ValueError("trainer.determinism.enable=true requires actor_rollout_ref.actor.")
    return {
        "rollout": rollout,
        "algo": OmegaConf.select(rollout, "algo", default=_MISSING),
        "actor": actor,
        "data": OmegaConf.select(config, "data", default=None),
        "engines": _engine_nodes(config),
        "reward_rollouts": _reward_rollout_nodes(config),
        "validation": _validation_node(config),
    }


def _check_seed_conflicts(nodes: dict[str, Any], seed: int) -> None:
    rollout = nodes["rollout"]
    _check_seed(rollout, "seed", 42, seed, "actor_rollout_ref.rollout.seed")
    algo = nodes["algo"]
    if algo is not _MISSING and algo is not None:
        _check_seed(algo, "sde_window_seed", None, seed, "actor_rollout_ref.rollout.algo.sde_window_seed")
    _check_seed(nodes["actor"], "data_loader_seed", 42, seed, "actor_rollout_ref.actor.data_loader_seed")
    data = nodes["data"]
    if data is not None:
        _check_seed(data, "seed", None, seed, "data.seed")
    for role, engine, node, _ in nodes["engines"]:
        _check_seed(node, "seed", 42, seed, f"actor_rollout_ref.{role}.{engine}.seed")
    for path, node in nodes["reward_rollouts"]:
        _check_seed(node, "seed", 42, seed, f"{path}.seed")
    validation = nodes["validation"]
    if validation is not None:
        _check_seed(validation, "seed", 42, seed, "actor_rollout_ref.rollout.val_kwargs.seed")


def _apply_seed_policy(nodes: dict[str, Any], seed: int) -> None:
    with open_dict(nodes["rollout"]):
        nodes["rollout"]["full_determinism"] = True
        nodes["rollout"]["seed"] = seed
    algo = nodes["algo"]
    if algo is not _MISSING and algo is not None:
        with open_dict(algo):
            algo["sde_window_seed"] = seed
    validation = nodes["validation"]
    if validation is not None:
        with open_dict(validation):
            validation["seed"] = seed
    for _, engine, node, diffusion in nodes["engines"]:
        with open_dict(node):
            node["full_determinism"] = True
            node["seed"] = seed
            if engine == "fsdp_config" and not diffusion:
                node["batch_invariant"] = True
    for _, node in nodes["reward_rollouts"]:
        with open_dict(node):
            node["full_determinism"] = True
            node["seed"] = seed
    with open_dict(nodes["actor"]):
        nodes["actor"]["data_loader_seed"] = seed
    if nodes["data"] is not None:
        with open_dict(nodes["data"]):
            nodes["data"]["seed"] = seed


def prepare_determinism(config: Any) -> bool:
    """Apply the configured determinism policy and require a fresh Ray cluster."""
    policy = _policy(config)
    if policy is None:
        return False

    import ray

    if ray.is_initialized():
        raise ValueError(
            "trainer.determinism.enable=true requires the trainer entrypoint to initialize Ray; "
            "an already initialized Ray cluster cannot receive the determinism runtime_env. "
            "Shut down Ray or disable trainer.determinism."
        )

    nodes = _policy_nodes(config)
    _check_seed_conflicts(nodes, policy.seed)
    _apply_seed_policy(nodes, policy.seed)
    return True


def determinism_env_vars(config: Any, seed: int) -> dict[str, str]:
    """Return env vars to export before Ray init; unified policy adds strict/VeOmni keys."""
    env_vars = {"VERL_FULL_DETERMINISM": "1", "PYTHONHASHSEED": str(seed)}
    if _policy(config) is not None:
        env_vars.update(_UNIFIED_DETERMINISM_ENV)
    return env_vars


def merge_determinism_runtime_env(config: Any, runtime_env: Any) -> Any:
    """Merge unified-policy env vars that Ray's runtime_env omits, preserving user keys."""
    if _policy(config) is None or not hasattr(runtime_env, "get"):
        return runtime_env
    missing_key = object()
    env_vars = runtime_env.get("env_vars", missing_key)
    if env_vars is None:
        return runtime_env
    existing = env_vars if env_vars is not missing_key else {}
    updates = {key: _UNIFIED_DETERMINISM_ENV[key] for key in _UNIFIED_DETERMINISM_ENV if key not in existing}
    seed = os.environ.get("PYTHONHASHSEED")
    if seed is not None and "PYTHONHASHSEED" not in existing:
        updates["PYTHONHASHSEED"] = seed
    if not updates:
        return runtime_env
    if env_vars is missing_key and OmegaConf.is_config(runtime_env):
        with open_dict(runtime_env):
            runtime_env["env_vars"] = updates
        return runtime_env
    return OmegaConf.merge(runtime_env, {"env_vars": updates})


def validate_determinism_runtime_env(config: Any, runtime_env: Any) -> None:
    """Reject runtime_env values that drop or override the exported determinism env."""
    if _policy(config) is None:
        return
    current = runtime_env.get("env_vars", {}) or {}
    for key in _POLICY_ENV_KEYS:
        expected = os.environ.get(key)
        if expected is None:
            continue
        if key not in current:
            raise ValueError(
                f"ray_init.runtime_env.env_vars.{key} is missing, but "
                f"trainer.determinism.enable=true exported {expected!r}. Remove the override."
            )
        if str(current[key]) != expected:
            raise ValueError(
                f"ray_init.runtime_env.env_vars.{key}={current[key]!r} conflicts with "
                f"trainer.determinism.enable=true (expected {expected!r}). Remove the override."
            )


def determinism_generator(config: Any):
    """Return a seeded loader generator when deterministic training is enabled."""
    policy = _policy(config)
    if policy is None:
        return None

    import torch

    return torch.Generator().manual_seed(policy.seed)
