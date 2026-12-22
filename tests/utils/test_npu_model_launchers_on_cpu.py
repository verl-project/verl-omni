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
"""Check the Ascend TTS launcher without model execution."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "tests/special_e2e/run_qwen3_tts_grpo_npu.sh"


@pytest.fixture
def run_launcher(tmp_path):
    """Exercise the shared NPU preflight and capture the TTS trainer boundary."""
    scripts = tmp_path / "repo with spaces/tests/special_e2e"
    scripts.mkdir(parents=True)
    for path in (LAUNCHER, LAUNCHER.with_name("lib_npu_e2e.sh"), LAUNCHER.with_name("npu_runtime.py")):
        shutil.copy2(path, scripts)
    (scripts / "run_qwen3_tts_grpo_smoke.sh").write_text(
        f'exec "{sys.executable}" - "$@" <<\'PY\'\n'
        "import json, os, pathlib, sys\n"
        "keys = ('NUM_GPUS', 'MODEL_PATH', 'WORK_DIR', 'RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES')\n"
        "data = dict(argv=sys.argv[1:], env={k: os.environ.get(k) for k in keys})\n"
        "pathlib.Path(os.environ['CAPTURE']).write_text(json.dumps(data))\n"
        "raise SystemExit(int(os.environ['RAW_EXIT']))\nPY\n"
    )
    (tmp_path / "torch.py").write_text(
        "import os, types\n"
        "__version__ = 'stub'\n"
        "npu = types.SimpleNamespace(is_available=lambda:True, device_count=lambda:int(os.environ['NUM_NPUS']))\n"
    )
    (tmp_path / "torch_npu.py").write_text("__version__ = 'stub'\n")
    command = 'source() { case "$1" in */set_env.sh) return 0;; *) builtin source "$@";; esac; }; '
    command += 'export -f source; exec bash "$@"'

    def run(**settings):
        capture = tmp_path / "capture.json"
        env = {
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path),
            "CAPTURE": str(capture),
            "WORK_DIR": str(tmp_path / "tts work"),
            "MODEL_PATH": "unrelated model",
            "RAW_EXIT": "0",
            "NUM_NPUS": "4",
            **settings,
        }
        result = subprocess.run(
            ["bash", "-c", command, "fixture", str(scripts / LAUNCHER.name), "trainer.logger=console"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result, json.loads(capture.read_text()) if capture.exists() else None

    return run


@pytest.mark.parametrize("raw_exit", [0, 7, 134])
def test_tts_wrapper_preserves_overrides_and_raw_exit(run_launcher, raw_exit, tmp_path):
    result, captured = run_launcher(
        NUM_NPUS="8",
        RAW_EXIT=str(raw_exit),
        RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="",
        RAY_MASTER_PORT_RANGE="30000,30100",
    )
    assert result.returncode == raw_exit, result.stdout + result.stderr
    assert captured["argv"][-1] == "trainer.logger=console"
    assert "trainer.device=npu" in captured["argv"]
    assert "trainer.ray_master_port_range=[30000,30100]" in captured["argv"]
    assert "data.train_batch_size=8" in captured["argv"]
    assert captured["env"] == {
        "NUM_GPUS": "8",
        "MODEL_PATH": None,
        "WORK_DIR": str(tmp_path / "tts work"),
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "",
    }


@pytest.mark.parametrize("count", ["0", "3", "invalid"])
def test_invalid_topology_fails_before_delegation(run_launcher, count):
    result, captured = run_launcher(NUM_NPUS=count)
    assert result.returncode == 2
    assert captured is None


@pytest.mark.parametrize(
    "runtime,pool,error",
    [
        ("0,1", "0,1,2,3", "ASCEND_RT_VISIBLE_DEVICES must list"),
        ("0,1,2,02", "0,1,2,3", "ASCEND_RT_VISIBLE_DEVICES must list"),
        ("0,1,2,3", "0,1,2,x", "ASCEND_VISIBLE_DEVICES must list"),
        ("4,5,6,7", "0,1,2,3", "does not cover runtime NPU IDs"),
        ("4,5,6,7", "0,1,2,3,4,5,6", "does not cover runtime NPU IDs"),
    ],
)
def test_invalid_device_masks_fail_before_delegation(run_launcher, runtime, pool, error):
    result, captured = run_launcher(ASCEND_RT_VISIBLE_DEVICES=runtime, ASCEND_VISIBLE_DEVICES=pool)
    assert result.returncode != 0
    assert error in result.stderr
    assert captured is None


@pytest.mark.parametrize("pool", ["4,5,6,7", "0,1,2,3,4,5,6,7"])
def test_tts_shard_preserves_physical_pool(run_launcher, pool):
    result, captured = run_launcher(
        ASCEND_RT_VISIBLE_DEVICES="4,5,6,7", ASCEND_VISIBLE_DEVICES=pool, NPU_SMOKE_SKIP_GLOBAL_CLEANUP="1"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert captured["env"]["NUM_GPUS"] == "4"
    assert "data.train_batch_size=4" in captured["argv"]
    assert "+ray_kwargs.ray_init.address=local" in captured["argv"]
    assert f'++ray_kwargs.ray_init.runtime_env.env_vars.ASCEND_VISIBLE_DEVICES="{pool}"' in captured["argv"]
