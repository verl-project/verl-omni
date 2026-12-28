#!/usr/bin/env python3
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
"""Select GPU smoke groups from changed files and assign CUDA devices.

A changed file outside the push filter of ``gpu_smoke.yml`` selects nothing; a diff made only of
such files yields an empty plan with runner size ``none``. A ``verl_omni/**`` file matching no
explicit rule is classified by the first matching bucket in ``BUCKET_RULES``.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Iterable

MAX_GPUS = 8
GROUP_ORDER = ("ci-core", "ci-e2e-omni", "ci-e2e-diffusion")
RAY_MASTER_PORT_BASE = 20000
RAY_MASTER_PORT_STRIDE = 1000


@dataclass(frozen=True)
class SmokeGroup:
    name: str
    num_gpus: int
    script: str


GROUPS = {
    "ci-core": SmokeGroup(
        name="ci-core",
        num_gpus=2,
        script="tests/gpu_smoke/run_gpu_smoke_core.sh",
    ),
    "ci-e2e-omni": SmokeGroup(
        name="ci-e2e-omni",
        num_gpus=2,
        script="tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh",
    ),
    "ci-e2e-diffusion": SmokeGroup(
        name="ci-e2e-diffusion",
        num_gpus=4,
        script="tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh",
    ),
}

GROUP_PATTERNS = {
    "ci-core": (
        "tests/agent_loop/**",
        "tests/reward_loop/**",
        "tests/workers/**",
        "tests/gpu_smoke/run_gpu_smoke_core.sh",
        "tests/models/test_qwen3_omni_vllm_fused_moe_experts_gpu.py",
        # Boogu-Image is a GPU-image stack: these adapter tests run only in this lane.
        "tests/model_merger/test_boogu_image_merger.py",
        "tests/model_merger/test_boogu_image_lora_fusion.py",
        "tests/utils/test_boogu_image_flops_counter.py",
        "tests/workers/test_fsdp_lora_collection_gpu.py",
        "verl_omni/models/transformers/qwen3_omni.py",
        "verl_omni/agent_loop/**",
        "verl_omni/reward_loop/**",
        "verl_omni/workers/**",
    ),
    "ci-e2e-omni": (
        ".github/qwen_tts_pin.txt",
        "tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh",
        "tests/pipelines/test_qwen3_tts*",
        "tests/special_e2e/*omni*",
        "tests/special_e2e/*qwen3_tts*",
        "tests/special_e2e/*minicpm*",
        "verl_omni/pipelines/qwen3_tts/**",
        "verl_omni/workers/config/omni/**",
        "verl_omni/workers/engine/fsdp/omni_impl.py",
        "verl_omni/workers/engine/lora_adapter_mixin.py",
        "verl_omni/workers/engine/veomni/omni_impl.py",
        "verl_omni/workers/omni_engine_workers.py",
        "verl_omni/pipelines/qwen3_omni/**",
        "verl_omni/models/transformers/qwen3_omni.py",
        "verl_omni/models/vllm_omni/**",
        "verl_omni/pipelines/minicpm/**",
        "verl_omni/pipelines/model_base.py",
        "tests/pipelines/test_qwen3_omni_veomni*",
        "verl_omni/trainer/config/omni/**",
        "verl_omni/trainer/omni/**",
        "examples/grpo_trainer/minicpm_o/**",
        "verl_omni/models/transformers/minicpm_o.py",
        "verl_omni/utils/duplex/**",
        "verl_omni/utils/reward_score/duplex_turn_taking.py",
        "tests/pipelines/test_minicpm_duplex*",
        "tests/pipelines/test_minicpmo_duplex_grpo_recipe_on_cpu.py",
        "tests/pipelines/test_minicpm_thinker_duplex_media_on_cpu.py",
        "tests/special_e2e/test_create_dummy_minicpmo_duplex_episodes_on_cpu.py",
    ),
    "ci-e2e-diffusion": (
        "tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh",
        "tests/special_e2e/*diffusion*",
        "tests/special_e2e/*dpo*",
        "tests/special_e2e/*flowgrpo*",
        "tests/special_e2e/*image_edit*",
        "tests/special_e2e/*boogu*",
        "tests/special_e2e/*h3*",
        "tests/special_e2e/tiny_imagebind/**",
        "tests/special_e2e/*qwen_image*",
        "tests/special_e2e/*bagel*",
        "tests/special_e2e/*pickscore*",
        "tests/pipelines/test_minimax_h3*",
        "tests/trainer/diffusion/**",
        "verl_omni/pipelines/**",
        "verl_omni/trainer/config/diffusion/**",
        "verl_omni/trainer/diffusion/**",
        "verl_omni/utils/reward_score/pickscore_reward.py",
        "verl_omni/utils/reward_score/imagebind.py",
        "verl_omni/workers/config/diffusion/**",
        "verl_omni/workers/detach_actor_worker.py",
        "verl_omni/workers/engine/fsdp/diffusers_impl.py",
        "verl_omni/workers/engine/lora_adapter_mixin.py",
        "verl_omni/workers/engine/veomni/diffusion_impl.py",
        "verl_omni/workers/engine/veomni/lora_utils.py",
    ),
}

BUCKET_RULES: tuple[tuple[str, str | tuple[str, ...]], ...] = (
    ("verl_omni/model_merger/**", "ci-core"),
    ("verl_omni/tools/agent_helper/**", "ci-core"),
    ("verl_omni/tools/trajectory/**", "ci-core"),
    ("verl_omni/tools/image_gen.py", "ci-core"),
    ("verl_omni/tools/tq_rollout_probe.py", "ci-e2e-diffusion"),
    ("verl_omni/tools/consistency_capture.py", "ci-e2e-diffusion"),
    ("verl_omni/utils/agentic/**", ("ci-core", "ci-e2e-omni")),
    ("verl_omni/models/transformers/minicpm_o.py", "ci-e2e-omni"),
    ("verl_omni/models/transformers/qwen3_tts.py", "ci-e2e-omni"),
    ("verl_omni/utils/duplex/**", "ci-e2e-omni"),
    ("verl_omni/__init__.py", GROUP_ORDER),
    ("verl_omni/checkpoint_engine/__init__.py", GROUP_ORDER),
    ("verl_omni/experimental/**", GROUP_ORDER),
    ("verl_omni/models/__init__.py", GROUP_ORDER),
    ("verl_omni/protocol/**", GROUP_ORDER),
    ("verl_omni/trainer/config/**", GROUP_ORDER),
    ("verl_omni/trainer/distillation/**", GROUP_ORDER),
    ("verl_omni/trainer/utils/**", GROUP_ORDER),
    ("verl_omni/trainer/*", GROUP_ORDER),
    ("verl_omni/tools/__init__.py", GROUP_ORDER),
    ("verl_omni/tools/numa.py", GROUP_ORDER),
    ("verl_omni/utils/__init__.py", GROUP_ORDER),
    ("verl_omni/utils/dataset/**", GROUP_ORDER),
    ("verl_omni/utils/distributed/**", GROUP_ORDER),
    ("verl_omni/utils/logger/**", GROUP_ORDER),
    ("verl_omni/utils/mfu/**", GROUP_ORDER),
    ("verl_omni/utils/misc/**", GROUP_ORDER),
    ("verl_omni/utils/reward_score/**", GROUP_ORDER),
    ("verl_omni/version/**", "none"),
)

FULL_SUITE_PATTERNS = (
    ".github/actions/gpu-smoke-prepare/**",
    ".github/actions/gpu-smoke-upload-logs/**",
    ".github/workflows/gpu_smoke.yml",
    "pyproject.toml",
    "tests/gpu_smoke/lib_gpu_smoke.sh",
    "tests/gpu_smoke/run_gpu_smoke_tests.sh",
    "tests/gpu_smoke/select_gpu_smoke_groups.py",
    "verl_omni/trainer/config/data/**",
    "verl_omni/trainer/config/optim/**",
    "verl_omni/trainer/config/profiler/**",
    "verl_omni/trainer/main_*.py",
    # Worker surfaces every trainer family exercises end to end.
    "verl_omni/checkpoint_engine/omni.py",
    "verl_omni/workers/engine/fsdp/utils/fsdp_utils.py",
    "verl_omni/workers/engine_workers.py",
    "verl_omni/workers/rollout/**",
    "verl_omni/workers/utils/**",
)


def normalize_path(path: str) -> str:
    return str(PurePosixPath(path.strip().replace("\\", "/")))


def matches_any(path: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


@functools.cache
def _bucket_regex(pattern: str) -> re.Pattern[str]:
    return _load_plan_module()._compile_glob(pattern)


def matches_bucket(path: str, pattern: str) -> bool:
    return bool(_bucket_regex(pattern).match(path))


def _bucket_groups(path: str) -> tuple[str, ...] | None:
    for pattern, groups in BUCKET_RULES:
        if matches_bucket(path, pattern):
            if groups == "none":
                return ()
            return (groups,) if isinstance(groups, str) else groups
    return None


def classify(path: str) -> str | None:
    """Return the rule that classifies ``path``, or None for the all-groups fallback."""
    path = normalize_path(path)
    if matches_any(path, FULL_SUITE_PATTERNS):
        return "full_suite"
    explicit = [group_name for group_name, patterns in GROUP_PATTERNS.items() if matches_any(path, patterns)]
    if explicit:
        return "explicit:" + ",".join(explicit)
    for pattern, _ in BUCKET_RULES:
        if matches_bucket(path, pattern):
            return "bucket:" + pattern
    return None


def all_group_names() -> list[str]:
    return list(GROUP_ORDER)


@functools.cache
def _load_plan_module() -> ModuleType:
    """Path-load the PR CI plan module, which owns the push-filter loader and the ordered-negation glob compiler."""
    path = Path(__file__).resolve().parents[1] / "special_sanity" / "select_pr_ci_plan.py"
    spec = importlib.util.spec_from_file_location("select_pr_ci_plan_for_gpu_smoke", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _gpu_push_paths() -> tuple[str, ...]:
    """Return the ``on.push.paths`` table of the GPU smoke workflow: the paths that select GPU smoke groups."""
    workflow = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "gpu_smoke.yml"
    return _load_plan_module().load_workflow_push_filters(workflow)[1]


def select_group_names(changed_files: Iterable[str]) -> list[str]:
    selected: set[str] = set()
    normalized_files = [normalize_path(path) for path in changed_files if path.strip()]

    if not normalized_files:
        return all_group_names()

    plan = _load_plan_module()
    gpu_paths = _gpu_push_paths()
    gpu_files = [path for path in normalized_files if plan.matches_paths([path], gpu_paths)]
    if not gpu_files:
        return []

    for path in gpu_files:
        if matches_any(path, FULL_SUITE_PATTERNS):
            return all_group_names()

        matched = False
        for group_name, patterns in GROUP_PATTERNS.items():
            if matches_any(path, patterns):
                selected.add(group_name)
                matched = True

        if not matched:
            if path.startswith("verl_omni/"):
                bucket_groups = _bucket_groups(path)
                if bucket_groups is not None:
                    selected.update(bucket_groups)
                    continue
            return all_group_names()

    return [group_name for group_name in GROUP_ORDER if group_name in selected]


def runner_size_for(total_gpus: int) -> str:
    if total_gpus <= 0:
        return "none"
    if total_gpus <= 2:
        return "L20x2"
    if total_gpus <= 4:
        return "L20x4"
    return "L20x8"


def build_plan(group_names: Iterable[str]) -> dict[str, object]:
    offset = 0
    groups: list[dict[str, object]] = []

    for group_index, group_name in enumerate(group_names):
        group = GROUPS[group_name]
        devices = ",".join(str(device_id) for device_id in range(offset, offset + group.num_gpus))
        port_start = RAY_MASTER_PORT_BASE + group_index * RAY_MASTER_PORT_STRIDE
        port_end = port_start + RAY_MASTER_PORT_STRIDE
        groups.append(
            {
                "name": group.name,
                "num_gpus": group.num_gpus,
                "devices": devices,
                "script": group.script,
                "ray_master_port_range": [port_start, port_end],
            }
        )
        offset += group.num_gpus

    if offset > MAX_GPUS:
        names = ", ".join(group["name"] for group in groups)
        raise ValueError(f"selected GPU smoke groups require {offset} GPUs, exceeding {MAX_GPUS}: {names}")

    return {
        "groups": groups,
        "group_count": len(groups),
        "total_gpus": offset,
        "runner_size": runner_size_for(offset),
    }


def read_changed_files(path: str) -> list[str]:
    with open(path, encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--all", action="store_true", help="select all GPU smoke groups")
    source.add_argument("--groups", nargs="+", choices=GROUP_ORDER, help="select explicit GPU smoke groups")
    source.add_argument("--changed-files-file", help="newline-delimited changed file list")
    parser.add_argument("changed_files", nargs="*", help="changed files to classify")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.all:
        group_names = all_group_names()
    elif args.groups:
        group_names = [group_name for group_name in GROUP_ORDER if group_name in set(args.groups)]
    else:
        changed_files = read_changed_files(args.changed_files_file) if args.changed_files_file else args.changed_files
        group_names = select_group_names(changed_files)

    try:
        print(json.dumps(build_plan(group_names), separators=(",", ":")))
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
