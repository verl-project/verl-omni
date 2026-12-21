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
    evidence_content,
    has_ai_statement,
    load_template,
    overview_content,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md"
OVERVIEW = "Closes the reward loop under a stopped rollout server."
TESTS = "Ran `pytest tests/special_sanity -q`."
AI = "AI assistance (Codex) was used."


def _template() -> Template:
    return load_template(TEMPLATE)


def _body(
    template: Template,
    overview: str = OVERVIEW,
    test: str = TESTS,
    ai: str = AI,
    drop: tuple[str, ...] = (),
    headingless: bool = False,
) -> str:
    """Build a body with every template section; the test section may carry a whole section including its heading."""
    sections = []
    for index, title in enumerate(template.section_titles):
        if title in drop:
            continue
        heading = "" if headingless and index == 0 else f"### {title}\n\n"
        if title == "Test":
            sections.append(test if test.lstrip().startswith(("#", "<")) else f"{heading}{test}")
            continue
        sections.append(f"{heading}{overview if index == 0 else 'N/A'}")
    return "\n\n".join(sections) + f"\n\n{ai}\n"


def test_template_loads_its_parts() -> None:
    template = _template()
    assert template.overview_lines[0] == OVERVIEW_HEADING
    assert template.section_titles[0] == OVERVIEW_HEADING.removeprefix("### ")
    assert "Test" in template.section_titles
    assert "Checklist Before Submitting" in template.section_titles
    assert any(line.startswith("- **") for line in template.test_lines)
    assert not any(line.startswith(">") for line in template.test_lines)
    assert template.ai_checkbox.startswith("State whether AI assistance was used")


def test_empty_body_fails() -> None:
    with pytest.raises(PRDescriptionError, match="empty"):
        check_pr_description("", _template())


def test_real_description_passes() -> None:
    template = _template()
    check_pr_description(_body(template), template)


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
        check_pr_description(_body(template, headingless=True), template)


def test_placeholder_only_overview_fails() -> None:
    template = _template()
    placeholder = next(line for line in template.overview_lines if line.startswith(">"))
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(_body(template, overview=placeholder), template)
    unchanged_head = "\n".join(template.overview_lines) + "\n" + _body(template, drop=("What does this PR do?",))
    with pytest.raises(PRDescriptionError, match="haven't updated"):
        check_pr_description(unchanged_head, template)


def test_subsection_inside_the_overview_passes() -> None:
    template = _template()
    body = _body(template, overview="#### Summary\n\nFixes rollout recovery.")
    check_pr_description(body, template)
    assert overview_content(body, template) == ["Fixes rollout recovery."]


def test_a_hash_without_a_space_is_text_not_a_heading() -> None:
    template = _template()
    body = _body(template, overview="#1123 lands the loop; #training stays intact.")
    check_pr_description(body, template)
    assert overview_content(body, template) == ["#1123 lands the loop; #training stays intact."]


@pytest.mark.parametrize(
    ("overview", "expected"),
    [
        ("Fixes it.\n\n\t```\n\t### Not a heading, indented code", ["Fixes it."]),
        ("Fixes it.\n\n```a`b\n\nStill the overview.", ["Fixes it.", "Still the overview."]),
    ],
)
def test_only_common_mark_fences_hide_headings(overview: str, expected: list[str]) -> None:
    template = _template()
    body = _body(template, overview=overview)
    check_pr_description(body, template)
    assert overview_content(body, template) == expected


@pytest.mark.parametrize(
    "test_section", ["### Test\n\n````\n```\npytest\n````\n", "### Test\n\n```bash  \npytest\n```  \n"]
)
def test_a_fence_closes_only_with_a_delimiter_at_least_as_long(test_section: str) -> None:
    template = _template()
    body = _body(template, test=test_section)
    check_pr_description(body, template)
    assert "pytest" in evidence_content(body, template)


@pytest.mark.parametrize(
    "test_section",
    [
        "### Tests\n\npytest -q tests/trainer\n",
        "## Validation\n\n```\npytest -q\n43 passed\n```\n",
        "### Verification\n\n#### CPU\n\npytest\n\n#### GPU\n\n8xH100, 300 steps, reward curve attached\n",
        "<details>\n<summary>Tests</summary>\n\n### Test\n\npytest\n\n</details>\n",
    ],
)
def test_test_section_accepts_heading_aliases_and_nested_subsections(test_section: str) -> None:
    template = _template()
    check_pr_description(_body(template, test=test_section), template)


@pytest.mark.parametrize(
    "test_section",
    [
        "### Test\n\nRan pytest -q: 1082 passed. <!-- stale count -->\n",
        "### Test\n\n<!-- a note\nspanning lines -->pytest passed\n",
        "### Test\n\nRan pytest. <!-- a --> <!-- b\nstill hidden -->\n",
    ],
)
def test_visible_text_beside_html_comments_is_evidence(test_section: str) -> None:
    template = _template()
    check_pr_description(_body(template, test=test_section), template)


def test_visible_text_before_an_unclosed_comment_is_evidence() -> None:
    template = _template()
    body = _body(template, test="### Test\n\nRan pytest -q: 1082 passed. <!-- unclosed\n")
    assert evidence_content(body, template) == ["Ran pytest -q: 1082 passed."]


def test_template_text_kept_beside_real_evidence_passes() -> None:
    template = _template()
    check_pr_description(_body(template, test=f"### Test\n\n{template.test_lines[0]}\n\npytest\n"), template)


@pytest.mark.parametrize(
    "test_section",
    [
        "### Test\n\n",
        "<details>\n\n### Test\n\n</details>\n",
    ],
)
def test_placeholder_only_test_section_fails(test_section: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="test evidence"):
        check_pr_description(_body(template, test=test_section), template)


def test_a_kept_template_line_without_evidence_fails() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="test evidence"):
        check_pr_description(_body(template, test=f"### Test\n\n{template.test_lines[0]}\n"), template)


def test_the_whole_template_test_section_without_evidence_fails() -> None:
    template = _template()
    section = "### Test\n\n" + "\n\n".join(template.test_lines)
    with pytest.raises(PRDescriptionError, match="test evidence"):
        check_pr_description(_body(template, test=section), template)


def test_a_heading_inside_a_code_fence_does_not_end_the_section() -> None:
    template = _template()
    body = _body(template, test="### Test\n\n```markdown\n### Design\n```\n\npytest\n")
    check_pr_description(body, template)
    assert evidence_content(body, template) == ["### Design", "pytest"]


def test_a_tilde_fence_ignores_backticks_inside_it() -> None:
    template = _template()
    body = _body(template, test="### Test\n\n~~~text\n```\n### Design\n```\n~~~\n\npytest\n")
    check_pr_description(body, template)
    assert evidence_content(body, template) == ["```", "### Design", "```", "pytest"]


@pytest.mark.parametrize(
    "test_section",
    [
        "### Test\n\n#### CPU\n",
        "### Test\n\n```\n```\n",
        "### Test\n\n```bash\n```\n",
        "### Test\n\n<!--\n-->\n",
        "### Test\n\n<!-- a note -->\n",
        "### Test\n\n…\n",
        "### Test\n\n<!--\n```TODO\n-->\n",
        "### Test\n\n> Attach figures with `gh pr comment <pr> --body-file <file>` or drag-and-drop.\n",
    ],
)
def test_structural_markup_alone_is_not_test_evidence(test_section: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="test evidence"):
        check_pr_description(_body(template, test=test_section), template)


@pytest.mark.parametrize(
    "ai",
    [
        "### AI assistance\n\nCodex drafted the adapter; the author reviewed every line.",
        "AI-assisted: Claude wrote the tests.",
        "No AI assistance was used.",
        "OpenAI Codex assisted with the config plumbing.",
        "Drafted with Cursor; reviewed by hand.",
        "Claude wrote the tests.",
        "Gemini wrote the tests.",
        "State whether AI assistance was used — Cursor wrote the tests.",
        "## AI assistance\n\npi measured the calibration and wrote the checker.",
        "AI coding assistance was used to help draft the implementation.",
        "Made with [Cursor](https://cursor.com).",
        "🤖 Generated with [Claude Code](https://claude.com/claude-code).",
        "### AI assistance: Claude wrote the tests.",
        "## Claude wrote the tests.",
        "**AI assistance**\n\nClaude Code implemented the checker.",
        "**AI assistance:**\n\nClaude Code implemented the checker.",
        "_AI assistance_\n\nClaude Code implemented the checker.",
        "AI assistance:\n\nClaude Code implemented the checker.",
        "- **AI assistance**\n\nClaude Code implemented the checker.",
        "## AI assistance\n\n### Draft\n\nClaude wrote it.",
        "## AI assistance\n\n```\n### Draft\n```\n\nClaude wrote it.",
        "## AI assistance\n\n```html\n<!-- drafted with Claude -->\n```\n",
        "## AI assistance\n\n<!-- hidden -->Claude wrote it.\n",
        "## AI assistance\n\n<!-- hidden\nstill hidden -->\nClaude wrote it.\n",
        "Claude wrote it. <!-- unclosed\n",
        "<!-- a --> Claude wrote it. <!-- b\n-->",
        "`<!--` is literal syntax; Claude wrote the tests.",
        "> Quoted template note\n\nClaude wrote the tests.",
    ],
)
def test_ai_statement_forms_that_pass(ai: str) -> None:
    template = _template()
    check_pr_description(_body(template, ai=ai), template)


def test_an_ai_statement_appended_to_the_ticked_checklist_item_passes() -> None:
    template = _template()
    ai = f"- [x] {template.ai_checkbox}: AI assistance (Antigravity) was used to draft the docs."
    check_pr_description(_body(template, ai=ai), template)


@pytest.mark.parametrize(
    "ai",
    [
        "",
        "Extends the agent_loop so the rollout stays model-agnostic.",
        "See examples/alphagrpo_trainer/run.sh for the recipe.",
        "Before/after AI-generated samples attached.",
        "The distillation is assisted by the teacher policy.",
        "## AI-generated samples\n\nAttached below.",
        "### AI assistance\n",
        "🤖",
        "**AI assistance**",
        "AI assistance:",
        "### AI assistance\n\n<details>\n\n</details>",
        "```bash\n# AI assistance\npytest\n```",
        "**AI assistance:**",
        "**AI assistance.**",
        "**AI-assistance**",
        "AI-assistance:",
        "AI assisted:",
        "- AI assistance",
        "- **AI assistance**",
        "- [ ] AI assistance",
        "- [ ] **AI assistance:**",
        "### AI assistance\n\n- [ ] State whether AI assistance was used, which tool, and what it did.",
        "> AI assistance",
        "> **AI assistance**\n>\n> Claude Code implemented the checker.",
        "> Claude wrote the tests.",
        "<!-- Claude wrote the tests -->",
        "<!--\nClaude wrote the tests.\n-->",
        "<!-- Claude wrote the tests",
        "plain text <!-- Claude wrote the tests",
        "> Quoted template note\nClaude wrote the tests.",
        "> **AI assistance**\nClaude wrote the tests.",
        "1. AI assistance",
        "(AI assistance)",
        "### AI assistance\n\n---\n\nN/A\n\n**AI assistance**",
        "### AI assistance\n\n<!-- TODO -->",
        "### AI assistance\n\n<!--\nTODO\n-->\n",
        "### AI assistance\n\n🤖\n",
        "**AI assistance**\n\n### Design & Code Changes\n\nReviewed by hand.",
    ],
)
def test_ai_statement_forms_that_fail(ai: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="AI assistance"):
        check_pr_description(_body(template, ai=ai), template)


def test_a_label_that_opens_a_comment_does_not_count_its_hidden_lines() -> None:
    template = _template()
    body = _body(template, ai="**AI assistance** <!--\nClaude wrote the tests.\n-->")
    with pytest.raises(PRDescriptionError, match="AI assistance"):
        check_pr_description(body, template)


def test_a_comment_opened_on_a_malformed_fence_line_is_tracked() -> None:
    template = _template()
    body = _body(template, ai="```bad` <!-- hidden\nClaude wrote the tests.\n-->")
    assert has_ai_statement(body, template) is False


def test_a_lowercased_restated_checklist_item_is_not_a_statement() -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="AI assistance"):
        check_pr_description(_body(template, ai=template.ai_checkbox.lower()), template)


@pytest.mark.parametrize("tick", [" ", "x"])
def test_the_checklist_item_alone_is_not_a_statement(tick: str) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="AI assistance"):
        check_pr_description(_body(template, ai=f"- [{tick}] {template.ai_checkbox}"), template)


def test_a_restated_checklist_item_is_not_a_statement() -> None:
    template = _template()
    core = template.ai_checkbox.partition(",")[0]
    for line in (core, template.ai_checkbox.rstrip(".") + " N/A", f"- [x] **{template.ai_checkbox}**", f"* [ ] {core}"):
        with pytest.raises(PRDescriptionError, match="AI assistance"):
            check_pr_description(_body(template, ai=line), template)
