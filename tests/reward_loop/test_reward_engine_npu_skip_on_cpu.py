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
"""CPU coverage for the CANN-floor skip that guards the NPU reward determinism cases."""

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
        ("version=\n", False),
        (None, False),
    ],
)
def test_batch_invariance_skip_tracks_the_cann_floor(monkeypatch, tmp_path, version_info, below_floor):
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    if version_info is not None:
        (tmp_path / "version.info").write_text(version_info)
    assert _below_cann_floor(_cann_version()) is below_floor
