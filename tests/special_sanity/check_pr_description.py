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
"""Reject a pull request description that does not follow the template.

Every template section must be present; the overview and the test section must hold more than the template text;
an AI-assistance statement is required.
"""

import json
import os
import re
from typing import NamedTuple

NUM_LINES = 5

OVERVIEW_HEADING = "### What does this PR do?"
OVERVIEW_TITLE = re.compile(re.escape(OVERVIEW_HEADING.removeprefix("### ")), re.IGNORECASE)
TEST_TITLE = re.compile(r"tests?|validation|verification|results?|evaluation", re.IGNORECASE)
AI_CHECKBOX_MARKER = "State whether AI"
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:\s+|$)(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(?:```|~~~)")
_CHECKBOX = re.compile(r"^\s*-\s*\[[ xX]\]\s*")
_HTML_WRAPPER = re.compile(r"^</?(?:details|summary)\b[^>]*>$", re.IGNORECASE)
_TOOL_NAME = r"Claude|GPT|Copilot|Cursor|Codex"
_ASSISTANCE = r"AI|assist\w*|generated|drafted|written|wrote|authored"
_AI_STATEMENT = re.compile(
    rf"\bAI[ -](?:assistance|assisted|tool)\b|#+\s*AI[- ]assist|\bNo AI\b|without AI|🤖"
    rf"|\b(?:{_TOOL_NAME})\b.{{0,40}}\b(?:{_ASSISTANCE})\b|\b(?:{_ASSISTANCE})\b.{{0,40}}\b(?:{_TOOL_NAME})\b",
    re.IGNORECASE | re.DOTALL,
)


# Custom exception types for clear error handling
class TemplateFileError(Exception):
    pass


class PRBodyLoadError(Exception):
    pass


class PRDescriptionError(Exception):
    pass


class Template(NamedTuple):
    """The template parts a description is compared against."""

    overview_lines: list[str]
    test_lines: list[str]
    ai_checkbox: str
    section_titles: list[str]


# Path to the PR template file
template_file = os.path.join(os.getenv("GITHUB_WORKSPACE", "."), ".github", "PULL_REQUEST_TEMPLATE.md")


def _section_lines(body: str, title: re.Pattern) -> list[str] | None:
    """Return the lines under the first heading whose title matches, up to the next same-or-shallower heading.

    Headings inside code fences are text. Deeper headings and their lines stay inside the section.
    """
    level: int | None = None
    collected: list[str] = []
    fenced = False
    for line in body.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading is None:
            if level is not None:
                collected.append(line)
            continue
        depth = len(heading.group(1))
        if level is None:
            if title.fullmatch(heading.group(2)):
                level = depth
            continue
        if depth <= level:
            break
        collected.append(line)
    return collected if level is not None else None


def _filled(lines: list[str] | None, template_lines: list[str]) -> list[str] | None:
    """Return the stripped non-blank lines that are neither template text nor an HTML wrapper, or None when absent."""
    if lines is None:
        return None
    return [
        text
        for text in (line.strip() for line in lines)
        if text and text not in template_lines and not _HTML_WRAPPER.match(text)
    ]


def _headings(body: str) -> list[str]:
    """Return every heading title outside code fences, in order."""
    titles: list[str] = []
    fenced = False
    for line in body.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading:
            titles.append(heading.group(2).strip())
    return titles


def load_template(path: str) -> Template:
    """Read the template's overview head, section titles, Test section and AI-assistance checklist item."""
    try:
        with open(path, encoding="utf-8") as f:
            body = f.read()
    except OSError as e:
        raise TemplateFileError(f"Failed to read PR template at {path}: {e}") from e
    overview_lines = [line.strip() for line in body.splitlines()[:NUM_LINES]]
    test_lines = _filled(_section_lines(body, TEST_TITLE), [])
    if test_lines is None:
        raise TemplateFileError(f"PR template at {path} has no Test section.")
    checkbox = next((line for line in body.splitlines() if AI_CHECKBOX_MARKER in line), None)
    if checkbox is None:
        raise TemplateFileError(f"PR template at {path} has no AI-assistance checklist item.")
    return Template(overview_lines, test_lines, _CHECKBOX.sub("", checkbox.strip()), _headings(body))


def load_pr_body(event_path):
    try:
        with open(event_path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("pull_request", {}).get("body", "") or ""
    except Exception as e:
        raise PRBodyLoadError(f"Failed to read PR body from {event_path}: {e}") from e


def overview_content(body, template: Template):
    """Return the overview section's non-blank lines that are not template text, or None when the section is absent."""
    return _filled(_section_lines(body, OVERVIEW_TITLE), template.overview_lines)


def evidence_content(body, template: Template):
    """Return the test section's non-blank lines that are not template text, or None when the section is absent."""
    return _filled(_section_lines(body, TEST_TITLE), template.test_lines)


def missing_sections(body, template: Template) -> list[str]:
    """Return the template's section titles the body lacks; the test section answers to its aliases."""
    titles = {title.lower() for title in _headings(body)}
    return [
        title
        for title in template.section_titles
        if title.lower() not in titles
        and not (TEST_TITLE.fullmatch(title) and _section_lines(body, TEST_TITLE) is not None)
    ]


def _statement_text(line: str, template: Template) -> str:
    """Return the part of a line that can be an AI-assistance statement.

    A line that carries the template's checklist item contributes only what follows that item; the item
    itself, ticked or not, truncated or with "N/A", is not a statement.
    """
    core, _, tail = template.ai_checkbox.rstrip(".").partition(",")
    checklist_item = re.compile(re.escape(core) + r"(?:" + re.escape(tail) + r")?", re.IGNORECASE)
    text = _CHECKBOX.sub("", re.sub(r"^\s*[-*+]\s+", "", line.strip())).strip("*_ ")
    found = checklist_item.search(text)
    return text[found.end() :].strip(" :.-—–") if found else text


def has_ai_statement(body, template: Template) -> bool:
    """True when a line states the AI assistance used."""
    return any(_AI_STATEMENT.search(text) for text in (_statement_text(line, template) for line in body.splitlines()))


def check_pr_description(body, template: Template):
    """Fail unless the body follows the template.

    Every template section must be present, the overview and the test section must hold more than the
    template text, and a line must state the AI assistance used; the template's own checklist item, ticked
    or not, truncated or with "N/A", is not a statement.
    """
    if not body.strip():
        raise PRDescriptionError("The PR description is empty. Fill in the '### What does this PR do?' section.")
    missing = missing_sections(body, template)
    if missing:
        raise PRDescriptionError(
            f"The description drops template sections: {', '.join(missing)}. Keep every section of the template; "
            "write 'N/A' where a section does not apply."
        )
    if [x.strip() for x in body.splitlines()[:NUM_LINES]] == template.overview_lines:
        raise PRDescriptionError(
            "It looks like you haven't updated the '### What does this PR do?' section. Please replace "
            "the placeholder text with a concise description of what your PR does."
        )
    if overview_content(body, template) in (None, []):
        raise PRDescriptionError(
            "The '### What does this PR do?' section holds only the template placeholder. Please replace "
            "the placeholder text with a concise description of what your PR does."
        )
    tests = evidence_content(body, template)
    if tests is None or tests == []:
        raise PRDescriptionError(
            "The description has no test evidence. Fill in the '### Test' section with the commands you ran "
            "and their results (or the experiment that validates the change)."
        )
    if not has_ai_statement(body, template):
        raise PRDescriptionError(
            "The description does not say whether AI assistance was used. State the tool and what it did, "
            "or that no AI assistance was used."
        )


def main():
    event_path = os.getenv("GITHUB_EVENT_PATH")
    if not event_path:
        raise OSError("GITHUB_EVENT_PATH is not set.")

    template = load_template(template_file)
    pr_body = load_pr_body(event_path)
    check_pr_description(pr_body, template)

    print("✅ The PR description keeps the template, carries test evidence and states its AI assistance.")


if __name__ == "__main__":
    main()
