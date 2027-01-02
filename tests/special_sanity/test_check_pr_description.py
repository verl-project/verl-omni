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

import json
from pathlib import Path

import pytest
from check_pr_description import (
    OVERVIEW_HEADING,
    PRBodyLoadError,
    PRDescriptionError,
    PREvent,
    Template,
    check_pr_description,
    load_pr_event,
    load_template,
    overview_content,
)

TEMPLATE = Path(__file__).resolve().parents[2] / ".github" / "PULL_REQUEST_TEMPLATE.md"


def _template() -> Template:
    return load_template(TEMPLATE)


def _filled_checklist(
    template: Template,
    section: str,
    *,
    checked: bool = True,
    fill_values: bool = True,
    drop_indices: tuple[int, ...] = (),
) -> str:
    mark = "x" if checked else " "
    lines: list[str] = []
    for idx, item in enumerate(template.checklist_items[section]):
        if idx in drop_indices:
            continue
        text = item.text
        if fill_values and item.requires_value:
            text = text.removesuffix("...") + "https://github.com/verl-project/verl-omni/pulls?q=is%3Apr+example"
        lines.append(f"- [{mark}] {text}")
    return "\n".join(lines)


def _body(
    template: Template,
    overview: str = "Closes the reward loop.",
    drop: tuple[str, ...] = (),
    *,
    checked: bool = True,
    fill_values: bool = True,
    section_overrides: dict[str, str] | None = None,
) -> str:
    """Build a valid PR body with filled checklists and ``N/A`` in non-checklist sections."""
    overrides = section_overrides or {}
    sections = []
    for index, title in enumerate(template.section_titles):
        if title in drop:
            continue
        if title in overrides:
            content = overrides[title]
        elif index == 0:
            content = overview
        elif title in template.checklist_items:
            content = _filled_checklist(template, title, checked=checked, fill_values=fill_values)
        else:
            content = "N/A"
        sections.append(f"### {title}\n\n{content}")
    return "\n\n".join(sections) + "\n"


def test_template_loads_its_parts() -> None:
    template = _template()
    assert template.section_titles[0] == OVERVIEW_HEADING.removeprefix("### ")
    assert "Test" in template.section_titles
    assert any(line.startswith("> Add **concise** overview") for line in template.text)
    assert list(template.checklist_items) == ["Checklist"]
    assert len(template.checklist_items["Checklist"]) == 5
    value_items = [item for item in template.checklist_items["Checklist"] if item.requires_value]
    assert len(value_items) == 2


def test_empty_body_fails() -> None:
    with pytest.raises(PRDescriptionError, match="empty"):
        check_pr_description("", _template())


@pytest.mark.parametrize("section", ["Test", "API and Usage Example", "Design & Code Changes", "Checklist"])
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


def test_valid_ready_body_passes() -> None:
    template = _template()
    check_pr_description(_body(template), template)


@pytest.mark.parametrize("is_draft", [False, True])
def test_checklist_sections_with_na_only_fail(is_draft: bool) -> None:
    template = _template()
    body = _body(template, section_overrides={"Checklist": "N/A"})
    with pytest.raises(PRDescriptionError, match="Missing template checklist items"):
        check_pr_description(body, template, is_draft=is_draft)


def test_placeholder_only_overview_fails() -> None:
    template = _template()
    placeholder = next(line for line in template.text if line.startswith("> Add **concise** overview"))
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(_body(template, overview=placeholder), template)


@pytest.mark.parametrize("is_draft", [False, True])
def test_the_untouched_template_fails(is_draft: bool) -> None:
    template = _template()
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(TEMPLATE.read_text(encoding="utf-8"), template, is_draft=is_draft)


def test_subsection_inside_the_overview_passes() -> None:
    template = _template()
    body = _body(template, overview="#### Summary\n\nFixes rollout recovery.")
    check_pr_description(body, template)
    assert overview_content(body, template) == ["#### Summary", "Fixes rollout recovery."]


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("drop_idx", [0, 1, 2, 3, 4])
def test_dropped_checklist_item_fails_for_ready_and_draft(drop_idx: int, is_draft: bool) -> None:
    template = _template()
    dropped = template.checklist_items["Checklist"][drop_idx].text
    body = _body(
        template,
        checked=not is_draft,
        fill_values=not is_draft,
        section_overrides={
            "Checklist": _filled_checklist(
                template, "Checklist", checked=not is_draft, fill_values=not is_draft, drop_indices=(drop_idx,)
            )
        },
    )
    with pytest.raises(PRDescriptionError, match="Missing template checklist items") as exc_info:
        check_pr_description(body, template, is_draft=is_draft)
    assert dropped in str(exc_info.value)


@pytest.mark.parametrize("is_draft", [False, True])
def test_rewritten_checklist_items_fail(is_draft: bool) -> None:
    template = _template()
    body = _body(
        template,
        section_overrides={
            "Checklist": (
                "- [x] The human submitter reviewed the code and ran relevant tests.\n"
                "- [x] AI assisted with implementation."
            )
        },
    )
    with pytest.raises(PRDescriptionError, match="Missing template checklist items in '### Checklist'"):
        check_pr_description(body, template, is_draft=is_draft)


def test_unchecked_items_fail_on_ready_but_pass_on_draft() -> None:
    template = _template()
    body = _body(template, checked=False, fill_values=False)
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Unchecked checklist items") as exc_info:
        check_pr_description(body, template, is_draft=False)
    assert "Unfilled checklist placeholders" in str(exc_info.value)


def test_extra_unchecked_checkbox_in_checklist_section_fails_on_ready_only() -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + "\n- [ ] Finish GPU smoke run."
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Finish GPU smoke run"):
        check_pr_description(body, template, is_draft=False)


def test_unchecked_sub_checkbox_in_checklist_fails_and_does_not_fill_placeholder() -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + "\n  - [ ] ruff still failing"
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="ruff still failing"):
        check_pr_description(body, template, is_draft=False)

    ai_lines = []
    for idx, item in enumerate(template.checklist_items["Checklist"]):
        if idx == 3:
            ai_lines.append(f"- [x] {item.text.removesuffix('...')}\n  - [ ] TODO fill in AI tool")
        elif item.requires_value:
            ai_lines.append(f"- [x] {item.text.removesuffix('...')}https://github.com/verl-project/verl-omni/pulls")
        else:
            ai_lines.append(f"- [x] {item.text}")
    ai_body = _body(template, section_overrides={"Checklist": "\n".join(ai_lines)})
    with pytest.raises(PRDescriptionError, match="Unchecked checklist items") as exc_info:
        check_pr_description(ai_body, template, is_draft=False)
    assert "Unfilled checklist placeholders" in str(exc_info.value)


def test_unchecked_checkbox_outside_checklist_sections_is_allowed() -> None:
    template = _template()
    body = _body(template, section_overrides={"Test": "- [ ] Known gap: awaiting 8-GPU convergence run."})
    check_pr_description(body, template, is_draft=False)


def test_higher_level_heading_terminates_checklist_and_overview_sections() -> None:
    template = _template()
    body = _body(template) + "\n## Follow-up\n\n- [ ] Next PR task\n"
    check_pr_description(body, template, is_draft=False)

    placeholder = next(line for line in template.text if line.startswith("> Add **concise** overview"))
    overview_then_h2 = _body(template, overview=f"{placeholder}\n\n## Notes\n\nSeparate top-level section.")
    with pytest.raises(PRDescriptionError, match="placeholder"):
        check_pr_description(overview_then_h2, template, is_draft=False)


@pytest.mark.parametrize("item_idx", [0, 3])
@pytest.mark.parametrize(
    "suffix",
    [
        ": ...",
        ":",
        ".",
        ":\n  - ...",
        (
            ": ...\n  - See the [AI collaboration]"
            "(https://github.com/verl-project/verl-omni/blob/main/docs/community/ai-collaboration.md) guide."
        ),
    ],
)
def test_unfilled_placeholder_fails_on_ready_and_passes_on_draft(item_idx: int, suffix: str) -> None:
    template = _template()
    checklist_lines = []
    for idx, item in enumerate(template.checklist_items["Checklist"]):
        if idx == item_idx:
            stem = item.text.removesuffix(": ...")
            checklist_lines.append(f"- [x] {stem}{suffix}")
        elif item.requires_value:
            checklist_lines.append(f"- [x] {item.text.removesuffix('...')}None.")
        else:
            checklist_lines.append(f"- [x] {item.text}")
    body = _body(template, section_overrides={"Checklist": "\n".join(checklist_lines)})
    check_pr_description(body, template, is_draft=True)
    with pytest.raises(PRDescriptionError, match="Unfilled checklist placeholders"):
        check_pr_description(body, template, is_draft=False)


def test_checklist_accepts_link_stripped_notes_uppercase_x_and_sub_bullets() -> None:
    template = _template()
    checklist = "\n".join(
        [
            "- [X] Search for similar PRs. Paste at least one query link here: ...",
            "  - https://github.com/verl-project/verl-omni/pulls?q=is%3Apr+is%3Aopen+template",
            "- [x] Apply pre-commit checks: all hooks passed.",
            "- [x] Confirm a human submitter reviewed every changed line and takes responsibility for this PR.",
            "- [x] State whether AI assistance was used, which tool, and what it did.",
            "  - Antigravity helped write the checker and unit tests.",
            "- [X] Disclose AI-assisted comments, replies, and reviews clearly; human-written posts stay unmarked.",
        ]
    )
    body = _body(template, section_overrides={"Checklist": checklist})
    check_pr_description(body, template, is_draft=False)


def test_fenced_code_blocks_do_not_satisfy_sections_or_checklists() -> None:
    template = _template()
    fenced_checklist = "```markdown\n" + _filled_checklist(template, "Checklist") + "\n```"
    body = _body(template, section_overrides={"Checklist": fenced_checklist})
    with pytest.raises(PRDescriptionError, match="Missing template checklist items in '### Checklist'"):
        check_pr_description(body, template)

    fenced_section = _body(template, drop=("Test",)) + "\n```markdown\n### Test\n\nN/A\n```\n"
    with pytest.raises(PRDescriptionError, match="drops template sections: Test"):
        check_pr_description(fenced_section, template)


@pytest.mark.parametrize(
    ("duplicate_line", "expected_error"),
    [
        ("- [x] Search for similar PRs. Paste at least one query link here: ...", "Unfilled checklist placeholders"),
        ("- [ ] Apply pre-commit checks.", "Unchecked checklist items"),
    ],
)
def test_duplicate_item_cannot_hide_unchecked_or_unfilled_copy(duplicate_line: str, expected_error: str) -> None:
    template = _template()
    checklist = _filled_checklist(template, "Checklist") + f"\n{duplicate_line}"
    body = _body(template, section_overrides={"Checklist": checklist})
    with pytest.raises(PRDescriptionError, match=expected_error):
        check_pr_description(body, template, is_draft=False)


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"pull_request": {"body": "hello", "draft": False}}, PREvent("hello", False)),
        ({"pull_request": {"body": "wip", "draft": True}}, PREvent("wip", True)),
        ({"pull_request": {"body": None}}, PREvent("", False)),
    ],
)
def test_load_pr_event_reads_body_and_draft_flag(tmp_path: Path, payload: dict, expected: PREvent) -> None:
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(payload), encoding="utf-8")
    assert load_pr_event(event_file) == expected


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({}, "pull_request"),
        ({"pull_request": {"body": 0}}, "body"),
        ({"pull_request": {"body": []}}, "body"),
        ({"pull_request": {"body": "", "draft": "false"}}, "draft"),
    ],
)
def test_load_pr_event_rejects_malformed_payload(tmp_path: Path, payload: dict, match: str) -> None:
    event_file = tmp_path / "event.json"
    event_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PRBodyLoadError, match=match):
        load_pr_event(event_file)
