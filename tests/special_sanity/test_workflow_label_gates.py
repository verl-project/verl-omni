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
"""The label gates that mean "any label containing ci" must keep their join form."""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
EXACT_MATCH_ON_CI = re.compile(r"contains\(\s*github\.event\.pull_request\.labels\.\*\.name\s*,\s*'ci'\s*\)")


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda path: path.name)
def test_substring_label_gate_is_not_written_as_an_exact_match(path: Path) -> None:
    """Without join(), contains() compares whole label names, and no label is named exactly `ci`."""
    assert not EXACT_MATCH_ON_CI.search(path.read_text()), path.name
