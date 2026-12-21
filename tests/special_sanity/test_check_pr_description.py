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
    OVERVIEW_HEADING,
    PRDescriptionError,
    Template,
    check_pr_description,
    load_template,
    overview_content,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md"


def _template() -> Template:
    return load_template(TEMPLATE)


def _body(template: Template, overview: str = "Closes the reward loop.", drop: tuple[str, ...] = ()) -> str:
    """A body with every template section titled as the template titles it; the other sections hold ``N/A``."""
    sections = []
    for index, title in enumerate(template.section_titles):
        if title not in drop:
            sections.append(f"### {title}\n\n{overview if index == 0 else 'N/A'}")
    return "\n\n".join(sections) + "\n"


def test_template_loads_its_parts() -> None:
    template = _template()
    assert template.section_titles[0] == OVERVIEW_HEADING.removeprefix("### ")
    assert "Test" in template.section_titles
    assert any(line.startswith("> Add **concise** overview") for line in template.text)


def test_empty_body_fails() -> None:
    with pytest.raises(PRDescriptionError, match="empty"):
        check_pr_description("", _template())


@pytest.mark.parametrize(
    "section", ["Checklist Before Starting", "Test", "API and Usage Example", "Checklist Before Submitting"]
)
def test_a_dropped_template_section_fails_by_name(section: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match=f"drops template sections: {section}"):
        check_pr_description(_body(template, drop=(section,)), template)


def test_a_body_without_the_overview_heading_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="drops template sections: What does this PR do"):
        check_pr_description(_body(template, drop=("What does this PR do?",)), template)


def test_a_renamed_section_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="drops template sections: Test"):
        check_pr_description(_body(template).replace("### Test", "### Results"), template)


def test_closing_hashes_on_every_heading_pass() -> None:
    template = _template()
    body = "\n".join(f"{line} ###" if line.startswith("### ") else line for line in _body(template).splitlines())
    check_pr_description(body, template)
    assert overview_content(body, template) == ["Closes the reward loop."]


def test_a_body_with_every_section_passes_on_headings_alone() -> None:
    """Only the overview owes text; every other section passes on its heading."""
    template = _template()
    check_pr_description(_body(template), template)


def test_placeholder_only_overview_fails() -> None:
    template = _template()
    placeholder = next(line for line in template.text if line.startswith("> Add **concise** overview"))
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(_body(template, overview=placeholder), template)


def test_the_untouched_template_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(TEMPLATE.read_text(encoding="utf-8"), template)


def test_subsection_inside_the_overview_passes() -> None:
    template = _template()
    body = _body(template, overview="#### Summary\n\nFixes rollout recovery.")
    check_pr_description(body, template)
    assert overview_content(body, template) == ["#### Summary", "Fixes rollout recovery."]
