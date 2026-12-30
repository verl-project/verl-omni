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
"""Capture Megatron launcher invocations with a stub Python and compose Hydra configs in-process."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAINER_CONFIG_DIR = REPO_ROOT / "verl_omni/trainer/config"
_STUB_SCRIPT = (
    "import json, os, sys\n"
    'payload = {"argv": sys.argv[1:], "env": dict(os.environ)}\n'
    'with open(os.environ["MEGATRON_LAUNCHER_CAPTURE"], "a", encoding="utf-8") as handle:\n'
    '    handle.write(json.dumps(payload) + "\\n")\n'
)


def _parse_hydra_cli(argv: list[str]) -> tuple[str, list[str]]:
    if argv[:2] != ["-m", "verl_omni.trainer.main_omni"]:
        raise AssertionError(f"Unexpected launcher entrypoint argv: {argv[:2]!r}")
    config_name = "omni_trainer"
    overrides: list[str] = []
    cfg_mode: str | None = None
    has_resolve = False
    tokens = iter(argv[2:])
    for token in tokens:
        if token in {"--config-name", "-cn"}:
            config_name = next(tokens)
        elif token.startswith("--config-name="):
            config_name = token.split("=", 1)[1]
        elif token == "--cfg":
            cfg_mode = next(tokens)
        elif token.startswith("--cfg="):
            cfg_mode = token.split("=", 1)[1]
        elif token == "--resolve":
            has_resolve = True
        else:
            overrides.append(token)
    if cfg_mode != "job" or not has_resolve:
        raise AssertionError(f"Expected '--cfg job --resolve' in launcher config dump argv, got {argv!r}")
    return config_name, overrides


def _compose_in_process(config_name: str, overrides: list[str], captured_env: Mapping[str, str]) -> str:
    saved_env = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(captured_env)
        with initialize_config_dir(config_dir=str(TRAINER_CONFIG_DIR), version_base=None):
            config = compose(config_name=config_name, overrides=overrides)
            OmegaConf.resolve(config)
            return OmegaConf.to_yaml(config, resolve=True)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def compose_megatron_launcher_config(
    launcher: Path,
    output_dir: Path,
    stub_dir: Path,
    *,
    env_overrides: Mapping[str, str],
    unset_env: Sequence[str] = (),
    arguments: Sequence[str] = (),
    timeout: float = 30.0,
) -> tuple[int, str, Path | None]:
    """Run ``launcher`` with a lightweight Python stub and resolve its Hydra config in-process.

    Executes the real bash launcher (topology checks, ``command.txt``/``commit.txt`` creation,
    and exported environment variables) while intercepting the ``--cfg job --resolve`` Python
    invocation to avoid cold-starting ``verl_omni.trainer.main_omni``. On success, writes the
    resolved YAML into the launcher's ``run.*/config.yaml`` and returns its path.
    """
    stub_dir.mkdir(parents=True, exist_ok=True)
    capture_path = stub_dir / "invocations.jsonl"
    stub_py = stub_dir / "record_invocation.py"
    stub_wrapper = stub_dir / "python_stub.sh"
    stub_py.write_text(_STUB_SCRIPT, encoding="utf-8")
    stub_wrapper.write_text(
        '#!/usr/bin/env bash\nexec "$MEGATRON_STUB_PYTHON" -S "$MEGATRON_STUB_SCRIPT" "$@"\n',
        encoding="utf-8",
    )
    stub_wrapper.chmod(0o755)

    env = os.environ.copy()
    for key in unset_env:
        env.pop(key, None)
    env.update(env_overrides)
    env.update(
        {
            "OUTPUT_DIR": str(output_dir),
            "PYTHON": str(stub_wrapper),
            "MEGATRON_STUB_PYTHON": sys.executable,
            "MEGATRON_STUB_SCRIPT": str(stub_py),
            "MEGATRON_LAUNCHER_CAPTURE": str(capture_path),
        }
    )

    process = subprocess.Popen(
        ["bash", str(launcher), *arguments],
        cwd=REPO_ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise AssertionError(f"Launcher timed out: {launcher}") from None

    if process.returncode != 0:
        return process.returncode, stderr, None

    assert capture_path.is_file(), f"Launcher {launcher.name} exited 0 without invoking PYTHON"
    invocations = [json.loads(line) for line in capture_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(invocations) == 1, f"Expected one config-only invocation from {launcher.name}, got {len(invocations)}"
    config_name, overrides = _parse_hydra_cli(invocations[0]["argv"])
    yaml_text = _compose_in_process(config_name, overrides, invocations[0]["env"])

    [config_path] = list(output_dir.glob("run.*/config.yaml"))
    config_path.write_text(yaml_text, encoding="utf-8")
    return 0, stderr, config_path
