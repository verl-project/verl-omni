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
"""Consolidated fresh-process import and auto-registration contracts.

Verifying ``VERL_USE_EXTERNAL_MODULES`` delivery, import-side-effect
registration, and optional-dependency isolation requires a clean Python
interpreter before ``verl`` or ``verl_omni`` has been imported. Running all
compatible probes inside one module-scoped subprocess avoids paying the full
``verl_omni`` cold-import cost five separate times across the CPU unit suite
(a single cold start still takes > 3 s due to package-root imports).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_MARKER = "FRESH_IMPORT_CONTRACTS_JSON="
_PROBE_SCRIPT = f"""
import json
import sys

# Poison optional dependencies before any verl, vllm, or verl_omni import so an
# eager import anywhere in the import chain fails this probe.
sys.modules["torchaudio"] = None
sys.modules["nvtx"] = None

# Force a GPU-free vllm-omni platform so external-module registration is verified
# on the CPU path even when pytest runs on a GPU host.
import vllm.utils.import_utils as import_utils

NoGPU = type(
    "NoGPU",
    (),
    {{
        "nvmlInit": staticmethod(lambda: None),
        "nvmlDeviceGetCount": staticmethod(lambda: 0),
        "nvmlShutdown": staticmethod(lambda: None),
        "NVML_GPU_FABRIC_UUID_LEN": 16,
    }},
)
import_utils.import_pynvml = lambda: NoGPU

import vllm_omni.platforms as platforms
from vllm_omni.platforms.interface import UnspecifiedOmniPlatform

platforms._current_omni_platform = UnspecifiedOmniPlatform()

assert "verl" not in sys.modules and "verl_omni" not in sys.modules

import verl  # noqa: F401  # VERL_USE_EXTERNAL_MODULES=verl_omni triggers verl_omni import

from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
from verl.experimental.reward_loop.reward_manager import get_reward_manager_cls
from verl_omni.utils.reward_score.scorers import get_scorer_cls
import verl_omni.trainer.diffusion.v1.trainer_base  # noqa: F401
import verl_omni.utils.reward_score.scorers.squim  # noqa: F401

payload = {{
    "minicpm_reward_manager": get_reward_manager_cls("minicpm_naive").__name__,
    "omni_agent_loop_target": _agent_loop_registry["omni_single_turn_agent"]["_target_"],
    "hpsv3_scorer": get_scorer_cls("hpsv3").__name__,
    "squim_imported": "verl_omni.utils.reward_score.scorers.squim" in sys.modules,
    "trainer_base_imported": "verl_omni.trainer.diffusion.v1.trainer_base" in sys.modules,
    "torchaudio_poisoned": sys.modules.get("torchaudio") is None,
    "nvtx_poisoned": sys.modules.get("nvtx") is None,
}}
print({_MARKER!r} + json.dumps(payload))
"""


@pytest.fixture(scope="module")
def fresh_process_import_contracts() -> dict[str, Any]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "VERL_USE_EXTERNAL_MODULES": "verl_omni"}
    result = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, f"Fresh-process import probe failed:\n{result.stderr}"
    marker_lines = [line for line in result.stdout.splitlines() if line.startswith(_MARKER)]
    assert marker_lines, f"Probe output missing {_MARKER!r}:\nstdout={result.stdout}\nstderr={result.stderr}"
    return json.loads(marker_lines[-1].removeprefix(_MARKER))


def test_importing_verl_registers_minicpm_reward_manager(fresh_process_import_contracts: dict[str, Any]) -> None:
    assert fresh_process_import_contracts["minicpm_reward_manager"] == "MiniCPMNaiveRewardManager"


def test_fresh_process_registers_hpsv3_scorer(fresh_process_import_contracts: dict[str, Any]) -> None:
    assert fresh_process_import_contracts["hpsv3_scorer"] == "HPSv3Scorer"


def test_external_module_import_registers_omni_agent_loop(fresh_process_import_contracts: dict[str, Any]) -> None:
    assert (
        fresh_process_import_contracts["omni_agent_loop_target"]
        == "verl_omni.agent_loop.single_turn_agent_loop.OmniSingleTurnAgentLoop"
    )


def test_importing_squim_scorer_does_not_require_torchaudio(fresh_process_import_contracts: dict[str, Any]) -> None:
    assert fresh_process_import_contracts["squim_imported"] is True
    assert fresh_process_import_contracts["torchaudio_poisoned"] is True


def test_importing_trainer_base_does_not_require_nvtx(fresh_process_import_contracts: dict[str, Any]) -> None:
    assert fresh_process_import_contracts["trainer_base_imported"] is True
    assert fresh_process_import_contracts["nvtx_poisoned"] is True
