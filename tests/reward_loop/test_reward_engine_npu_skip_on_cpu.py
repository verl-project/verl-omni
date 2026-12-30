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
"""CPU coverage for the CANN-floor helpers that gate vllm-ascend batch invariance.

``set_deterministic_level(3)`` needs CANN >= 9.2.0.
"""

import platform

import pytest

from tests.reward_loop.test_reward_engine_npu import _below_cann_floor, _cann_version


@pytest.mark.parametrize(
    "version_info, below_floor",
    [
        ("version=9.1.0\n", True),
        ("version=9.2.0\n", False),
        ("version=9.3.0\n", False),
        ("version=10.0.0\n", False),
        ("version=9.1.0RC1\n", True),
        ("version=9.2\n", False),
        ("version=9.1\n", True),
        ("version=\n", False),
        (None, False),
    ],
)
def test_batch_invariance_skip_tracks_the_cann_floor(monkeypatch, tmp_path, version_info, below_floor):
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    if version_info is not None:
        (tmp_path / "version.info").write_text(version_info)
    assert _below_cann_floor(_cann_version()) is below_floor


@pytest.mark.parametrize(
    "env, files, expected",
    [
        ({"ASCEND_HOME_PATH": "cann-9.1.0"}, {}, (9, 1, 0)),
        ({"ASCEND_HOME_PATH": "cann-9.2"}, {}, (9, 2, 0)),
        (
            {"ASCEND_OPP_PATH": "toolkit/9.3.0/opp"},
            {"toolkit/9.3.0/ascend_toolkit_install.info": "version=9.3.0\n"},
            (9, 3, 0),
        ),
        ({"ASCEND_HOME_PATH": "toolkit"}, {"toolkit/latest/version.info": "version=9.1.0\n"}, (9, 1, 0)),
        ({"ASCEND_HOME_PATH": "toolkit"}, {"toolkit/version.info": "unknown=1\n"}, None),
        (
            {"ASCEND_HOME_PATH": "toolkit"},
            {f"toolkit/{platform.machine()}-linux/ascend_toolkit_install.info": "version=9.1.0\n"},
            (9, 1, 0),
        ),
    ],
)
def test_cann_version_falls_back_through_the_install_layout(monkeypatch, tmp_path, env, files, expected):
    monkeypatch.delenv("ASCEND_HOME_PATH", raising=False)
    monkeypatch.delenv("ASCEND_OPP_PATH", raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, str(tmp_path / value))
    for rel, content in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content)
    assert _cann_version() == expected
