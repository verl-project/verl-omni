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

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKER = _REPO_ROOT / "tests" / "gpu_smoke" / "check_gpu_smoke_log.py"
_LIB = _REPO_ROOT / "tests" / "gpu_smoke" / "lib_gpu_smoke.sh"
_NPU_LIB = _REPO_ROOT / "tests" / "npu_smoke" / "lib_npu_smoke.sh"


def _load_checker():
    spec = importlib.util.spec_from_file_location("gpu_smoke_log_checker_under_test", _CHECKER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run_stub_through_gpu_run_test(
    tmp_path: Path, stub_body: str, *, extra_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    stub = tmp_path / "stub.sh"
    stub.write_text(stub_body + "\n", encoding="utf-8")
    harness = tmp_path / "harness.sh"
    harness.write_text(
        f'source "{_LIB}"\n'
        f'export LOG_DIR="{tmp_path / "logs"}"\n'
        'gpu_smoke_init "ci-core" 2\n'
        f'run_test 0 "stub" bash "{stub}"\n'
        "gpu_smoke_summary\n",
        encoding="utf-8",
    )
    env = {**os.environ, "GPU_SMOKE_SKIP_RAY_STOP": "1"}
    if extra_path is not None:
        env["PATH"] = f"{extra_path}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["bash", str(harness)],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _run_stub_through_npu_run_test(tmp_path: Path, stub_body: str) -> subprocess.CompletedProcess[str]:
    stub = tmp_path / "stub.sh"
    stub.write_text(stub_body + "\n", encoding="utf-8")
    harness = tmp_path / "npu_harness.sh"
    harness.write_text(
        f'source "{_NPU_LIB}"\nrun_test 0 "stub" bash "{stub}"\nprint_summary\n',
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k not in {"NPU_SMOKE_SHARD_INDEX", "NUM_NPUS"}}
    env.update(
        {
            "NPU_SMOKE_GROUP": "core",
            "LOG_DIR": str(tmp_path / "logs"),
            # A jemalloc in LD_PRELOAD skips the library lookup, and the global cleanup
            # would call ray and pkill on a CPU host.
            "LD_PRELOAD": "/fixture/libjemalloc.so",
            "NPU_SMOKE_SKIP_GLOBAL_CLEANUP": "1",
        }
    )
    return subprocess.run(
        ["bash", str(harness)],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


_RUNNER = {"gpu": _run_stub_through_gpu_run_test, "npu": _run_stub_through_npu_run_test}


@pytest.mark.parametrize(
    "line",
    [
        "ERROR:2026-12-17 10:00:00,1:Session failed for uid=7f3a-0",
        "ERROR:2026-12-17 10:00:00,1:Error in _run_prompt for uid=7f3a-0: boom",
        "ERROR:2026-12-17 10:00:00,1:Error in _run_prompt for uid=7f3a-0",
        "ERROR:2026-12-17 10:00:00,1:Error in _run_prompt: boom",
    ],
    ids=["diffusion-tq-session", "diffusion-tq-outer", "verl-tq-session", "verl-tq-outer"],
)
def test_checker_fails_on_each_swallowed_error_log_format(tmp_path, line):
    checker = _load_checker()
    log = tmp_path / "test_0.log"
    log.write_text(f"step:1 actor/loss: 0.5\n{line}\nTraceback (most recent call last):\n", encoding="utf-8")

    assert checker.main(["--log", str(log)]) == 1


def test_checker_reports_an_unreadable_log_with_its_own_exit_code(tmp_path):
    checker = _load_checker()

    assert checker.main(["--log", str(tmp_path / "missing.log")]) == 2


def test_checker_passes_logs_that_only_retried_aborted_requests(tmp_path):
    checker = _load_checker()
    log = tmp_path / "test_0.log"
    # The whole-sample retry client and the hybrid routing wait log these instead of raising.
    log.write_text(
        "DEBUG:2026-12-17 10:00:00,1:diffusion rollout aborted (attempt 1/50) for request_id=7f3a-0_0; "
        "retrying whole sample\n"
        "INFO:2026-12-17 10:00:00,1:rollout_routing_wait request_id=7f3a-0_0 wait_s=1.000000\n"
        "step:2 actor/loss: 0.25\n",
        encoding="utf-8",
    )

    assert checker.main(["--log", str(log)]) == 0


@pytest.mark.parametrize(
    ("lib", "stub_body", "expected_result_line", "expected_returncode"),
    [
        ("gpu", "echo 'step:1 actor/loss: 0.5'", r"\[PASS\] \[0\] stub\s+\(\d+s\)", 0),
        ("gpu", "echo 'gate skipped: needs Hopper'; exit 5", r"\[SKIP\] \[0\] stub\s+\(\d+s\) \(skipped\)", 0),
        (
            "gpu",
            "echo 'Error in _run_prompt for uid=7f3a-0'; exit 0",
            r"\[FAIL\] \[0\] stub\s+\(\d+s\)\s+exit=0 log_guard=1",
            1,
        ),
        pytest.param(
            "npu",
            "echo 'step:1 actor/loss: 0.5'",
            r"\[PASS\] \[0\] stub\s+\(\d+s\)",
            0,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="lib_npu_smoke.sh requires Linux Bash 4+"),
        ),
        pytest.param(
            "npu",
            "echo 'Error in _run_prompt for uid=7f3a-0'; exit 0",
            r"\[FAIL\] \[0\] stub\s+\(\d+s\)\s+exit=0 log_guard=1",
            1,
            marks=pytest.mark.skipif(sys.platform != "linux", reason="lib_npu_smoke.sh requires Linux Bash 4+"),
        ),
    ],
    ids=[
        "gpu-clean-exit-0",
        "gpu-self-skip-exit-5",
        "gpu-swallowed-error-exit-0",
        "npu-clean-exit-0",
        "npu-swallowed-error-exit-0",
    ],
)
def test_run_test_judges_the_log_not_only_the_exit_status(
    tmp_path, lib, stub_body, expected_result_line, expected_returncode
):
    result = _RUNNER[lib](tmp_path, stub_body)

    assert re.search(expected_result_line, result.stdout), result.stdout + result.stderr
    assert result.returncode == expected_returncode


@pytest.mark.parametrize(
    ("stub_body", "tee_rc", "expected_pattern"),
    [
        ("echo 'gate skipped'; exit 5", 1, r"\[FAIL\] \[0\] stub\s+\(\d+s\)\s+exit=5 tee_exit=1"),
        ("echo 'step:1 actor/loss: 0.5'", 5, r"\[FAIL\] \[0\] stub\s+\(\d+s\)\s+exit=0 tee_exit=5"),
    ],
    ids=["self-skip-with-broken-tee", "clean-exit-with-tee-exit-5"],
)
def test_gpu_run_test_fails_when_tee_fails_even_on_skip_code(tmp_path, stub_body, tee_rc, expected_pattern):
    real_tee = shutil.which("tee")
    assert real_tee is not None
    bins = tmp_path / "bin"
    bins.mkdir()
    tee = bins / "tee"
    tee.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  */test_0.log) touch "$1"; cat >/dev/null; exit ' + str(tee_rc) + " ;;\n"
        f'  *) exec "{real_tee}" "$@" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    tee.chmod(0o755)

    result = _run_stub_through_gpu_run_test(tmp_path, stub_body, extra_path=bins)

    assert re.search(expected_pattern, result.stdout), result.stdout + result.stderr
    assert "Failed: 1  |  Skipped: 0" in result.stdout, result.stdout + result.stderr
    assert result.returncode == 1
