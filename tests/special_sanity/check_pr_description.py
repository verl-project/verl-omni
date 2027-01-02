# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

#!/usr/bin/env python3
"""Validate PR descriptions against the repository template sections and checklists."""

import json
import os
import re
from collections.abc import Iterator
from typing import NamedTuple

__all__ = [
    "OVERVIEW_HEADING",
    "OVERVIEW_TITLE",
    "ChecklistItem",
    "PRBodyLoadError",
    "PRDescriptionError",
    "PREvent",
    "Template",
    "TemplateFileError",
    "check_pr_description",
    "load_pr_event",
    "load_template",
    "main",
    "missing_sections",
    "overview_content",
    "template_file",
]

OVERVIEW_HEADING = "### What does this PR do?"
OVERVIEW_TITLE = OVERVIEW_HEADING.removeprefix("### ")
_SECTION_TITLE = re.compile(r"^ {0,3}###\s+(.+?)\s*#*\s*$")
_HIGHER_HEADING = re.compile(r"^ {0,3}#{1,2}(?:\s|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TASK_ITEM = re.compile(r"^( {0,3})[-*+]\s+\[([ xX])\](?:\s+(.*))?$")
_SUB_TASK_ITEM = re.compile(r"^[-*+]\s+\[([ xX])\](?:\s+(.*))?$")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TRAILING_PLACEHOLDER = re.compile(r":\s*(?:\.\.\.|…)\s*$")
_SUB_BULLET_PREFIX = re.compile(r"^[-*+]\s+")
_WHITESPACE = re.compile(r"\s+")


class TemplateFileError(Exception):
    pass


class PRBodyLoadError(Exception):
    pass


class PRDescriptionError(Exception):
    pass


class ChecklistItem(NamedTuple):
    """A required top-level checklist item parsed from the PR template."""

    text: str
    anchor: str
    requires_value: bool


class Template(NamedTuple):
    """The template's section titles, boilerplate lines, and per-section checklist items."""

    section_titles: list[str]
    text: frozenset[str]
    checklist_items: dict[str, tuple[ChecklistItem, ...]]


class PREvent(NamedTuple):
    """Pull request fields extracted from the GitHub Actions event payload."""

    body: str
    is_draft: bool


class _ParsedTaskItem(NamedTuple):
    checked: bool
    text: str
    sub_lines: tuple[str, ...]


template_file = os.path.join(os.getenv("GITHUB_WORKSPACE", "."), ".github", "PULL_REQUEST_TEMPLATE.md")


def load_template(path: str | os.PathLike[str]) -> Template:
    """Read the template's section titles, boilerplate lines, and checklist items."""
    try:
        with open(path, encoding="utf-8") as f:
            body = f.read()
    except OSError as e:
        raise TemplateFileError(f"Failed to read PR template at {path}: {e}") from e

    titles: list[str] = []
    boilerplate: set[str] = set()
    for line, in_fence in _iter_lines_with_fence_state(body):
        if not in_fence and (title := _title(line)) is not None:
            titles.append(title)
        elif line.strip():
            boilerplate.add(line.strip())

    if OVERVIEW_TITLE not in titles:
        raise TemplateFileError(f"PR template at {path} has no {OVERVIEW_HEADING!r} section.")

    section_lines = _collect_section_lines(body)
    checklist_items: dict[str, tuple[ChecklistItem, ...]] = {}
    for title in titles:
        parsed = _parse_section_task_items(section_lines.get(title.lower(), []))
        if parsed:
            checklist_items[title] = tuple(_parse_template_item(item.text) for item in parsed)

    return Template(titles, frozenset(boilerplate), checklist_items)


def load_pr_event(event_path: str | os.PathLike[str]) -> PREvent:
    """Read the pull request body and draft flag from the GitHub Actions event JSON."""
    try:
        with open(event_path, encoding="utf-8") as f:
            payload = json.load(f)
        pull_request = payload.get("pull_request")
        if not isinstance(pull_request, dict):
            raise ValueError("event payload has no 'pull_request' object")
        raw_body = pull_request.get("body")
        if raw_body is None:
            body = ""
        elif isinstance(raw_body, str):
            body = raw_body
        else:
            raise ValueError("'pull_request.body' must be a string or null")
        raw_draft = pull_request.get("draft")
        if raw_draft is None:
            is_draft = False
        elif isinstance(raw_draft, bool):
            is_draft = raw_draft
        else:
            raise ValueError("'pull_request.draft' must be a boolean or null")
        return PREvent(body=body, is_draft=is_draft)
    except Exception as e:
        raise PRBodyLoadError(f"Failed to read PR event from {event_path}: {e}") from e


def overview_content(body: str, template: Template) -> list[str] | None:
    """Return the overview's non-blank lines that are not template text, or None when the section is absent.

    The overview runs to the next level-1, level-2, or level-3 heading outside fenced code blocks; deeper
    subheadings stay part of it.
    """
    overview = OVERVIEW_TITLE.lower()
    in_overview = False
    found = False
    content: list[str] = []
    for line, in_fence in _iter_lines_with_fence_state(body):
        if not in_fence:
            if (title := _title(line)) is not None:
                if in_overview:
                    break
                if title.lower() == overview:
                    in_overview = True
                    found = True
                continue
            if in_overview and _HIGHER_HEADING.match(line):
                break
        if in_overview:
            text = line.strip()
            if text and text not in template.text:
                content.append(text)
    return content if found else None


def missing_sections(body: str, template: Template) -> list[str]:
    """Return the template's section titles the body lacks, compared without case."""
    titles = {
        title.lower()
        for line, in_fence in _iter_lines_with_fence_state(body)
        if not in_fence and (title := _title(line))
    }
    return [title for title in template.section_titles if title.lower() not in titles]


def check_pr_description(body: str, template: Template, *, is_draft: bool = False) -> None:
    """Validate a PR description against the template's sections, overview, and checklists."""
    if not body.strip():
        raise PRDescriptionError("The PR description is empty. Fill in the '### What does this PR do?' section.")
    missing = missing_sections(body, template)
    if missing:
        raise PRDescriptionError(
            f"The description drops template sections: {', '.join(missing)}. Keep every section of the template; "
            "write 'N/A' where a non-checklist section does not apply."
        )
    if not overview_content(body, template):
        raise PRDescriptionError(
            "The '### What does this PR do?' section holds only the template placeholder. Please replace "
            "the placeholder text with a concise description of what your PR does."
        )

    section_lines = _collect_section_lines(body)
    checklist_problems: list[str] = []
    for section, required_items in template.checklist_items.items():
        parsed_items = _parse_section_task_items(section_lines.get(section.lower(), []))
        checklist_problems.extend(
            _check_section_checklist(section, required_items, parsed_items, template.text, is_draft=is_draft)
        )

    if checklist_problems:
        guidance = (
            "Keep every checklist item from .github/PULL_REQUEST_TEMPLATE.md "
            "(draft PRs may leave boxes unchecked until ready for review)."
            if is_draft
            else "Keep every checklist item from .github/PULL_REQUEST_TEMPLATE.md, check every box, "
            "and fill in every '...' placeholder before requesting review."
        )
        raise PRDescriptionError("\n".join([*checklist_problems, guidance]))


def main() -> None:
    event_path = os.getenv("GITHUB_EVENT_PATH")
    if not event_path:
        raise OSError("GITHUB_EVENT_PATH is not set.")

    template = load_template(template_file)
    pr_event = load_pr_event(event_path)
    check_pr_description(pr_event.body, template, is_draft=pr_event.is_draft)

    if pr_event.is_draft:
        print("✅ The draft PR description keeps every template section and checklist item, and fills in the overview.")
    else:
        print(
            "✅ The PR description keeps every template section, fills in the overview, "
            "and completes every checklist item."
        )


def _title(line: str) -> str | None:
    match = _SECTION_TITLE.match(line)
    return match.group(1) if match else None


def _iter_lines_with_fence_state(text: str) -> Iterator[tuple[str, bool]]:
    """Yield ``(line, in_fence)`` while tracking CommonMark fenced code blocks."""
    active_fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if active_fence is None:
            match = _FENCE.match(line)
            if match:
                fence = match.group(1)
                # Backtick code fences cannot carry backticks in the info string.
                if fence[0] == "~" or "`" not in line[match.end() :]:
                    active_fence = (fence[0], len(fence))
                    yield line, True
                    continue
            yield line, False
        else:
            fence_char, fence_len = active_fence
            yield line, True
            if re.match(rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$", line):
                active_fence = None


def _normalize_text(text: str) -> str:
    """Normalize checklist text for prefix matching by stripping link URLs and inline code ticks."""
    stripped = _MARKDOWN_LINK.sub(r"\1", text).replace("`", "")
    return _WHITESPACE.sub(" ", stripped).strip().lower()


def _parse_template_item(text: str) -> ChecklistItem:
    requires_value = bool(_TRAILING_PLACEHOLDER.search(text))
    base = _TRAILING_PLACEHOLDER.sub("", text) if requires_value else text
    anchor = _normalize_text(base).rstrip(".:;")
    return ChecklistItem(text=text, anchor=anchor, requires_value=requires_value)


def _matches_anchor(text: str, anchor: str) -> bool:
    normalized = _normalize_text(text)
    if normalized == anchor:
        return True
    return normalized.startswith(anchor) and not normalized[len(anchor)].isalnum()


def _parse_section_task_items(section_lines: list[tuple[str, bool]]) -> list[_ParsedTaskItem]:
    """Parse top-level markdown checkboxes and their indented sub-lines within one section."""
    items: list[_ParsedTaskItem] = []
    current_indent: int | None = None
    current_checked = False
    current_text = ""
    current_sub: list[str] = []

    def flush() -> None:
        nonlocal current_indent, current_sub
        if current_indent is not None:
            items.append(_ParsedTaskItem(current_checked, current_text, tuple(current_sub)))
            current_indent = None
            current_sub = []

    for line, in_fence in section_lines:
        if in_fence:
            continue
        stripped = line.strip()
        if not stripped:
            continue
        expanded = line.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip(" "))
        match = _TASK_ITEM.match(line)
        if match and (current_indent is None or indent < current_indent + 2):
            flush()
            current_indent = indent
            current_checked = match.group(2).lower() == "x"
            current_text = (match.group(3) or "").strip()
        elif current_indent is not None and indent >= current_indent + 2:
            current_sub.append(stripped)
        else:
            flush()

    flush()
    return items


def _collect_section_lines(text: str) -> dict[str, list[tuple[str, bool]]]:
    """Group non-heading lines under each ``###`` section title (lowercased)."""
    sections: dict[str, list[tuple[str, bool]]] = {}
    current_section: str | None = None
    for line, in_fence in _iter_lines_with_fence_state(text):
        if not in_fence:
            if (title := _title(line)) is not None:
                current_section = title.lower()
                sections.setdefault(current_section, [])
                continue
            if _HIGHER_HEADING.match(line):
                current_section = None
                continue
        if current_section is not None:
            sections[current_section].append((line, in_fence))
    return sections


def _has_filled_value(item: _ParsedTaskItem, anchor: str, template_text: frozenset[str]) -> bool:
    """Return True when a placeholder item carries non-placeholder inline text or indented sub-lines."""
    punctuation_filler = ".… \t:-–—;/"
    if not _TRAILING_PLACEHOLDER.search(item.text):
        remainder = _normalize_text(item.text)[len(anchor) :]
        if remainder.strip(punctuation_filler):
            return True
    for sub_line in item.sub_lines:
        if sub_line in template_text:
            continue
        sub_task = _SUB_TASK_ITEM.match(sub_line)
        if sub_task:
            if sub_task.group(1) == " ":
                continue
            cleaned = (sub_task.group(2) or "").strip(punctuation_filler)
        else:
            cleaned = _SUB_BULLET_PREFIX.sub("", sub_line).strip(punctuation_filler)
        if cleaned:
            return True
    return False


def _unchecked_items(parsed_items: list[_ParsedTaskItem]) -> list[str]:
    """Collect unchecked top-level checkboxes and unchecked indented sub-checkboxes."""
    unchecked: list[str] = []
    for item in parsed_items:
        if not item.checked:
            unchecked.append(item.text)
        for sub_line in item.sub_lines:
            sub_task = _SUB_TASK_ITEM.match(sub_line)
            if sub_task and sub_task.group(1) == " ":
                unchecked.append((sub_task.group(2) or "").strip())
    return unchecked


def _check_section_checklist(
    section: str,
    required_items: tuple[ChecklistItem, ...],
    parsed_items: list[_ParsedTaskItem],
    template_text: frozenset[str],
    *,
    is_draft: bool,
) -> list[str]:
    """Validate one checklist section and return any human-readable failure messages."""
    missing: list[str] = []
    unfilled: list[str] = []
    for required in required_items:
        matches = [item for item in parsed_items if _matches_anchor(item.text, required.anchor)]
        if not matches:
            missing.append(required.text)
            continue
        if (
            not is_draft
            and required.requires_value
            and not all(_has_filled_value(match, required.anchor, template_text) for match in matches)
        ):
            unfilled.append(required.text)

    problems: list[str] = []
    if missing:
        problems.append(
            f"Missing template checklist items in '### {section}': " + "; ".join(repr(item) for item in missing)
        )
    if not is_draft:
        unchecked = _unchecked_items(parsed_items)
        if unchecked:
            problems.append(
                f"Unchecked checklist items in '### {section}': " + "; ".join(repr(item) for item in unchecked)
            )
        if unfilled:
            problems.append(
                f"Unfilled checklist placeholders in '### {section}' "
                "(replace '...' inline or add an indented sub-bullet): " + "; ".join(repr(item) for item in unfilled)
            )
    return problems


if __name__ == "__main__":
    main()
