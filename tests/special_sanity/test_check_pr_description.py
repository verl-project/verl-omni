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

"""Exercise the PR description checker against the repository's template."""

from pathlib import Path

import pytest
from check_pr_description import (
    NUM_LINES,
    OVERVIEW_HEADING,
    PRDescriptionError,
    check_pr_description,
    load_template,
    overview_content,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md"


def _template_lines() -> list[str]:
    return load_template(TEMPLATE)


def test_empty_body_fails() -> None:
    with pytest.raises(PRDescriptionError, match="empty"):
        check_pr_description("", _template_lines())


def test_placeholder_only_overview_fails() -> None:
    template_lines = _template_lines()
    body = "\n" + "\n".join(template_lines) + "\n\n### Test\n\nRan `pytest tests/special_sanity -q`.\n"
    assert [line.strip() for line in body.splitlines()[:NUM_LINES]] != template_lines
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(body, template_lines)


def test_subsection_inside_the_overview_passes() -> None:
    body = f"{OVERVIEW_HEADING}\n\n#### Summary\n\nFixes rollout recovery.\n\n### Checklist Before Starting\n"
    template_lines = _template_lines()
    check_pr_description(body, template_lines)
    assert overview_content(body, template_lines) == ["#### Summary", "Fixes rollout recovery."]


def test_real_description_passes() -> None:
    check_pr_description(
        f"{OVERVIEW_HEADING}\n\nCloses the reward loop under a stopped rollout server.\n", _template_lines()
    )
