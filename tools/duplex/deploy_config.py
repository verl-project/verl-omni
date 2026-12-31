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
"""Shared plumbing for the standalone duplex gate scripts.

The calibration audit and the parity check drive standalone ``DuplexOmni``
engines: unlike the training rollout — whose AR strategy writes the deploy
config from the adapter's stage topology — the gates must hand the engine
client a single-stage duplex deploy config themselves, or the engine boots
the pipeline in turn mode and every session open fails. Everything here
resolves the rollout adapter through the registry by its ``pipeline_name``
(the ``engine_kwargs.vllm_omni.pipeline_name`` a recipe would set), so no
gate names a model.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
    from verl_omni.workers.rollout.vllm.duplex_strategy import DuplexStrategy

#: A cold duplex stage needs far more than the engine's 300 s init default.
STAGE_INIT_TIMEOUT_DEFAULT = 1800
#: Environment variable that overrides ``STAGE_INIT_TIMEOUT_DEFAULT`` in the scripts.
STAGE_INIT_TIMEOUT_ENV = "VERL_OMNI_DUPLEX_STAGE_INIT_TIMEOUT"

__all__ = [
    "STAGE_INIT_TIMEOUT_DEFAULT",
    "STAGE_INIT_TIMEOUT_ENV",
    "add_sampling_arguments",
    "build_duplex_gate_engine",
    "duplex_engine_kwargs",
    "resolve_duplex_adapter",
    "sampling_params",
    "stage_init_timeout_from_env",
    "standalone_duplex_driver",
    "write_deploy_config_for",
    "write_duplex_deploy_config",
]


def duplex_engine_kwargs(
    *,
    model: str,
    deploy_config: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    stage_init_timeout: int,
) -> dict[str, Any]:
    """Engine-client kwargs for a standalone duplex gate.

    The duplex KV window refuses a prefix-cached cache config. The training
    recipe sets ``enable_prefix_caching=false``; the gates must too.

    Args:
        model: Checkpoint directory.
        deploy_config: Path written by :func:`write_duplex_deploy_config`.
        tensor_parallel_size: Per-stage tensor parallel size.
        gpu_memory_utilization: Fraction of GPU memory the engine may use.
        stage_init_timeout: Seconds to wait for a cold duplex stage.

    Returns:
        Keyword arguments for ``DuplexOmni``.
    """
    return {
        "model": model,
        "trust_remote_code": True,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        # The training recipe's duplex KV window. A 4096 token budget cannot carry it.
        "max_model_len": 8192,
        "max_num_batched_tokens": 8192,
        "deploy_config": deploy_config,
        "stage_init_timeout": stage_init_timeout,
        # The engine's orchestrator start-up has its own 600 s timeout; keep it at least the stage budget.
        "init_timeout": max(int(stage_init_timeout), 600),
    }


def build_duplex_gate_engine(
    *,
    model: str,
    deploy_config: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    stage_init_timeout: int,
):
    """Construct the standalone gate ``DuplexOmni`` from :func:`duplex_engine_kwargs`.

    Raises:
        ImportError: When the pinned vLLM-Omni does not expose ``DuplexOmni``.
    """
    from vllm_omni.entrypoints.duplex_omni import DuplexOmni

    return DuplexOmni(
        **duplex_engine_kwargs(
            model=model,
            deploy_config=deploy_config,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            stage_init_timeout=stage_init_timeout,
        )
    )


def stage_init_timeout_from_env() -> int:
    """The scripts' default per-stage init timeout; ``STAGE_INIT_TIMEOUT_ENV`` overrides it."""
    return int(os.environ.get(STAGE_INIT_TIMEOUT_ENV, STAGE_INIT_TIMEOUT_DEFAULT))


def add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the policy sampling arguments every gate rolls its episodes under.

    Set them to the training recipe's regime: the audit must measure the
    base policy as the trainer will sample it. ``--top-p`` / ``--top-k`` left
    unset keep the engine plugin's defaults.

    Args:
        parser: The gate's argument parser.
    """
    parser.add_argument("--temperature", type=float, default=0.7, help="session sampling temperature (default 0.7)")
    parser.add_argument("--top-p", type=float, default=None, help="session top-p; unset keeps the plugin default")
    parser.add_argument("--top-k", type=int, default=None, help="session top-k; unset keeps the plugin default")


def sampling_params(args: argparse.Namespace) -> dict[str, Any]:
    """The ``duplex_run_spec`` sampling parameters read off a gate's arguments.

    Args:
        args: Arguments carrying ``temperature``, ``top_p`` and ``top_k``.

    Returns:
        The sampling-parameter mapping ``duplex_run_spec`` consumes.
    """
    return {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}


def resolve_duplex_adapter(pipeline_name: str) -> type[OmniRolloutPipelineBase]:
    """The registered duplex rollout adapter behind ``pipeline_name``.

    Importing ``verl_omni.pipelines`` registers every model's adapter; a
    script that resolves by name never imports a model package itself.

    Args:
        pipeline_name: The adapter's registry key, the ``pipeline_name`` a
            recipe sets under ``engine_kwargs.vllm_omni``.

    Returns:
        The adapter class.

    Raises:
        ValueError: When no adapter is registered under ``pipeline_name``, or
            the registered one does not declare ``duplex_rollout_supported``.
    """
    from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

    adapter = OmniRolloutPipelineBase.get_class(pipeline_name)
    if adapter is None:
        raise ValueError(
            f"no rollout adapter is registered for pipeline_name={pipeline_name!r}; "
            "import the model's pipeline package (or verl_omni.pipelines) before resolving it"
        )
    if adapter.duplex_rollout_supported is not True:
        raise ValueError(f"rollout adapter {pipeline_name!r} does not declare duplex_rollout_supported=True")
    return adapter


def standalone_duplex_driver(engine: Any) -> DuplexStrategy:
    """A ``DuplexStrategy`` that drives ``engine`` outside a rollout server.

    The gates roll one episode at a time against their own engine, so the
    driver gets a stand-in server carrying only what ``run_duplex_episode``
    reads: the engine client and an empty ``engine_kwargs`` (no per-worker
    open-session bound).

    Args:
        engine: The standalone ``DuplexOmni`` from :func:`build_duplex_gate_engine`.

    Returns:
        The driver. ``run_duplex_episode`` is async: a script awaits every
        episode on one event loop — the engine's output router binds to the
        first session's loop and is not restarted across loops.
    """
    from types import SimpleNamespace

    from verl_omni.workers.rollout.vllm.duplex_strategy import DuplexStrategy

    return DuplexStrategy(SimpleNamespace(engine=engine, config=SimpleNamespace(engine_kwargs={})))


def write_deploy_config_for(
    *,
    output_path: str | Path,
    deploy_config: str | Path | None,
    pipeline_name: str,
    model_config: Any,
    tensor_parallel_size: int = 1,
) -> str:
    """Write the deploy config at ``deploy_config``, or next to ``output_path`` when unset.

    Args:
        output_path: The script's ``--output`` report; the default config lands
            beside it as ``<stem>.deploy.yaml``.
        deploy_config: An explicit ``--deploy-config`` path, or ``None``.
        pipeline_name: The rollout adapter's registry key (``pipeline_name``).
        model_config: The model config the adapter's stage extras read, as the
            AR strategy passes its server's; the gates have no engine config
            in scope and pass ``None``.
        tensor_parallel_size: Per-stage TP for the single duplex stage.

    Returns:
        The written path as a string.
    """
    target = Path(deploy_config) if deploy_config else Path(output_path).with_suffix(".deploy.yaml")
    return write_duplex_deploy_config(
        target,
        pipeline_name=pipeline_name,
        model_config=model_config,
        tensor_parallel_size=tensor_parallel_size,
    )


def write_duplex_deploy_config(
    path: str | Path,
    *,
    pipeline_name: str,
    model_config: Any,
    tensor_parallel_size: int = 1,
) -> str:
    """Write the single-stage duplex deploy config YAML and return its path.

    Args:
        path: Where to write the YAML (parent directories are created).
        pipeline_name: The rollout adapter's registry key — the same value a
            recipe sets as ``engine_kwargs.vllm_omni.pipeline_name``. The
            adapter's ``duplex`` pipeline mode supplies the stage topology and
            the top-level overrides.
        model_config: The model config passed to the adapter's
            ``get_stage_engine_extras``, as the AR strategy passes it.
        tensor_parallel_size: Per-stage TP for the single duplex stage. TP=1
            is the only validated standalone layout; a bare top-level TP>1 is
            rejected by the multi-stage engine.

    Returns:
        The written path as a string.

    Raises:
        ValueError: When no duplex rollout adapter is registered under ``pipeline_name``.
    """
    import yaml

    adapter = resolve_duplex_adapter(pipeline_name)
    adapter.ensure_pipeline_registered(pipeline_mode="duplex")
    stages = adapter.build_stage_configs(pipeline_mode="duplex")
    deploy: dict[str, Any] = {
        "pipeline": adapter.get_pipeline_id(pipeline_mode="duplex"),
        # Single-stage duplex has no next stage to stream into.
        "async_chunk": False,
        **adapter.deploy_config_overrides(pipeline_mode="duplex"),
        "stages": [
            {
                "stage_id": stage.stage_id,
                "tensor_parallel_size": int(tensor_parallel_size),
                "engine_extras": dict(
                    adapter.get_stage_engine_extras(stage.stage_id, pipeline_mode="duplex", model_config=model_config)
                ),
            }
            for stage in stages
        ],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(deploy, sort_keys=False), encoding="utf-8")
    return str(target)
