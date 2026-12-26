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
"""Check the TTS smoke reward and the launcher's numerical health checks."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.special_e2e.qwen3_tts_dummy_reward import compute_score

SMOKE = Path(__file__).resolve().parents[2] / "special_e2e/run_qwen3_tts_grpo_smoke.sh"


def test_equal_length_clips_keep_reward_variance():
    quiet = compute_score(([4e-8, -4e-8], 2))
    loud = compute_score(([5e-8, -5e-8], 2))
    assert quiet["duration_s"] == loud["duration_s"] == 1.0
    assert np.float32(quiet["score"]) < np.float32(loud["score"])


def _step(n, *, include_loss=True, grad_norm=0.5, reward=1.5):
    loss = " - actor/loss:0.1" if include_loss else ""
    return f"step:{n}{loss} - actor/grad_norm:{grad_norm} - training/global_step:{n} - critic/rewards/mean:{reward}"


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        ([_step(1), _step(2)], None),
        ([_step(1, include_loss=False), _step(2)], "actor/loss"),
        ([_step(1), _step(2, grad_norm=0)], "actor/grad_norm"),
        ([_step(1), _step(2, reward="nan")], "critic/rewards/mean"),
        ([_step(1), _step(2), _step(3)], "exactly 2"),
    ],
)
def test_tts_smoke_numerical_health(tmp_path, steps, error):
    (tmp_path / "data").mkdir()
    for name in ("config.json", "data/train.parquet", "data/validation.parquet", "data/speaker.json"):
        (tmp_path / name).touch()
    python = tmp_path / "python"
    python.write_text(
        '#!/bin/sh\ncase "$1" in\n'
        "  -c|*/create_dummy_qwen3_tts_grpo_data.py) exit 0 ;;\n"
        '  -m) echo "$TRAIN_LOG" ;;\n'
        '  *) exec "$REAL_PYTHON" "$@" ;;\nesac\n'
    )
    python.chmod(0o755)
    env = dict(
        PATH=os.environ["PATH"],
        MODEL_PATH=str(tmp_path),
        WORK_DIR=str(tmp_path),
        PYTHON_BIN=str(python),
        REAL_PYTHON=sys.executable,
        TRAIN_LOG="\n".join(steps),
    )
    result = subprocess.run(["bash", str(SMOKE)], env=env, capture_output=True, text=True)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert error in result.stderr.strip().splitlines()[-1]
