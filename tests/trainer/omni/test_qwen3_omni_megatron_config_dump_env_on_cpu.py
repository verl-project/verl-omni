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
"""Ensure Qwen3-Omni Megatron launchers suppress VeOmni stdout logs only during config dumps."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[3]
LAUNCHERS = (
    ("examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_audiomcq_separate_async.sh", "AUDIO_MCQ_CONFIG_ONLY"),
    ("examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_avqa_separate_async.sh", "AVQA_CONFIG_ONLY"),
    (
        "examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_avqa_video_separate_async.sh",
        "AVQA_VIDEO_CONFIG_ONLY",
    ),
    ("examples/gspo_trainer/qwen3_omni/run_qwen3_omni_megatron_geo3k_separate_async.sh", "GEO3K_CONFIG_ONLY"),
)
OVERRIDDEN_ENV_KEYS = (
    "NUM_GPUS",
    "ROLLOUT_GPUS",
    "ROLLOUT_TP",
    "MAX_PROMPT_LENGTH",
    "MAX_RESPONSE_LENGTH",
    "TOTAL_TRAINING_STEPS",
    "TEST_FREQ",
)


def _run_launcher(
    tmp_path: Path,
    launcher_relpath: str,
    config_only_var: str,
    config_only: str,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, object]], Path]:
    log_path = tmp_path / "invocations.jsonl"
    stub_python = tmp_path / "python_stub.py"
    stub_python.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "import os\n"
        "import sys\n"
        "record = {\n"
        '    "argv": sys.argv[1:],\n'
        '    "vllm_stream": os.environ.get("VLLM_LOGGING_STREAM"),\n'
        '    "veomni_verbosity": os.environ.get("VEOMNI_VERBOSITY"),\n'
        "}\n"
        'with open(os.environ["INVOCATION_LOG"], "a", encoding="utf-8") as handle:\n'
        '    handle.write(json.dumps(record) + "\\n")\n'
        'if "--cfg" in sys.argv:\n'
        '    sys.stdout.write("ok: true\\n")\n',
        encoding="utf-8",
    )
    stub_python.chmod(0o755)

    train_file = tmp_path / "train.parquet"
    val_file = tmp_path / "validation.parquet"
    train_file.write_bytes(b"")
    val_file.write_bytes(b"")
    output_dir = tmp_path / "artifacts"

    env = os.environ.copy()
    for key in OVERRIDDEN_ENV_KEYS:
        env.pop(key, None)
    env.update(
        {
            config_only_var: config_only,
            "INVOCATION_LOG": str(log_path),
            "MODEL_PATH": "/tmp/model",
            "OUTPUT_DIR": str(output_dir),
            "PYTHON": str(stub_python),
            "TRAIN_FILE": str(train_file),
            "VAL_FILE": str(val_file),
            "VEOMNI_VERBOSITY": "INFO",
        }
    )

    result = subprocess.run(
        ["bash", str(REPO_ROOT / launcher_relpath)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    invocations = (
        [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]
        if log_path.exists()
        else []
    )
    return result, invocations, output_dir


@pytest.mark.parametrize(("launcher_relpath", "config_only_var"), LAUNCHERS)
def test_megatron_launchers_suppress_veomni_banner_during_config_dump(
    tmp_path: Path,
    launcher_relpath: str,
    config_only_var: str,
) -> None:
    result, invocations, output_dir = _run_launcher(tmp_path, launcher_relpath, config_only_var, "1")
    assert result.returncode == 0, result.stderr
    assert len(invocations) == 1
    config_call = invocations[0]
    argv = config_call["argv"]
    assert isinstance(argv, list)
    assert argv[:2] == ["-m", "verl_omni.trainer.main_omni"]
    assert "--cfg" in argv and "job" in argv
    assert config_call["vllm_stream"] == "ext://sys.stderr"
    assert config_call["veomni_verbosity"] == "ERROR"
    [config_path] = list(output_dir.glob("run.*/config.yaml"))
    assert config_path.read_text(encoding="utf-8") == "ok: true\n"


@pytest.mark.parametrize(("launcher_relpath", "config_only_var"), LAUNCHERS)
def test_megatron_launchers_keep_training_veomni_verbosity_unmodified(
    tmp_path: Path,
    launcher_relpath: str,
    config_only_var: str,
) -> None:
    result, invocations, _ = _run_launcher(tmp_path, launcher_relpath, config_only_var, "0")
    assert result.returncode == 0, result.stderr
    assert len(invocations) == 2
    config_call, train_call = invocations
    assert config_call["vllm_stream"] == "ext://sys.stderr"
    assert config_call["veomni_verbosity"] == "ERROR"
    train_argv = train_call["argv"]
    assert isinstance(train_argv, list)
    assert "--cfg" not in train_argv
    assert train_call["veomni_verbosity"] == "INFO"
