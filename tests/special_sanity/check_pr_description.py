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
from collections.abc import Iterable
from typing import NamedTuple

NUM_LINES = 5

OVERVIEW_HEADING = "### What does this PR do?"
OVERVIEW_TITLE = re.compile(re.escape(OVERVIEW_HEADING.removeprefix("### ")), re.IGNORECASE)
TEST_TITLE = re.compile(r"tests?|validation|verification|results?|evaluation", re.IGNORECASE)
AI_CHECKBOX_MARKER = "State whether AI"
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:\s+|$)(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_STRUCTURE = re.compile(r"^ {0,3}(?:#{1,6}(?:\s+|$)|`{3,}|~{3,}|>)")
_CHECKBOX = re.compile(r"^\s*-\s*\[[ xX]\]\s*")
_HTML_WRAPPER = re.compile(r"^</?(?:details|summary)\b[^>]*>$", re.IGNORECASE)
_TOOL_NAME = r"Claude|GPT|Copilot|Cursor|Codex|Gemini"
_ASSISTANCE = r"AI|assist\w*|generated|drafted|written|wrote|authored|made"
_AI_STATEMENT = re.compile(
    rf"\bAI\b(?:[ -]\w+){{0,2}}[ -](?:assistance|assisted|tool)\b|\bNo AI\b|without AI"
    rf"|\b(?:{_TOOL_NAME})\b.{{0,40}}\b(?:{_ASSISTANCE})\b|\b(?:{_ASSISTANCE})\b.{{0,40}}\b(?:{_TOOL_NAME})\b",
    re.IGNORECASE | re.DOTALL,
)
_AI_LABEL_ONLY = re.compile(r"AI[- ]assist\w*", re.IGNORECASE)
_BLOCKQUOTE = re.compile(r"^ {0,3}>")
_LABEL_TRIM = "*_ :.—–\"'“”()[]|;"
_BLOCK_PREFIX = re.compile(r"^\s*(?:>\s*|[-*+]\s+|\d+[.)]\s+)")
_FILLER = re.compile(r"^(?:[\W\d_]*|N/?A|TBD|&nbsp;|<br\s*/?>|<hr\s*/?>)$", re.IGNORECASE)


_CODE_SPAN = re.compile(r"(`+)(.+?)\1")
_NEW_BLOCK = re.compile(
    r"^ {0,3}(?:#{1,6}(?:\s|$)|`{3,}|~{3,}|[-*+]\s|\d+[.)]\s|>|<[A-Za-z!/]|(?:-{3,}|\*{3,}|_{3,})\s*$)|^ {4}"
)


def _blank_code_spans(line: str) -> str:
    """Return the line with each inline code span's content blanked, so markers inside it are ignored."""
    return _CODE_SPAN.sub(lambda m: m.group(1) + " " * len(m.group(2)) + m.group(1), line)


def _visible_text(line: str, in_comment: bool) -> tuple[str, bool]:
    """Return the text of a line outside HTML comments, and whether a comment stays open after it.

    Markers inside inline code spans are literal. Positions are computed on a copy with the code spans
    blanked, which keeps them aligned with the original.
    """
    masked = _blank_code_spans(line)
    if in_comment:
        closer = masked.find("-->")
        if closer < 0:
            return "", True
        line, masked = line[closer + 3 :], masked[closer + 3 :]
    while True:
        opener = masked.find("<!--")
        if opener < 0:
            return line, False
        closer = masked.find("-->", opener + 4)
        if closer < 0:
            return line[:opener], True
        line = line[:opener] + line[closer + 3 :]
        masked = masked[:opener] + masked[closer + 3 :]


class _QuoteTracker:
    """Blockquote paragraph state: a lazy continuation line renders inside the quote."""

    def __init__(self) -> None:
        self.open = False

    def quoted(self, line: str) -> bool:
        """True when the line renders inside a blockquote: a ``>`` line or its lazy continuation."""
        if self.open:
            if not line.strip() or _NEW_BLOCK.match(line):
                self.open = False
            else:
                return True
        self.open = bool(_BLOCKQUOTE.match(line))
        return self.open


class _FenceTracker:
    """What a line hides from the parsers: a CommonMark fence or an HTML comment, whichever opened first.

    A fence closes only with its opening delimiter's character, at least as long; a comment closes
    with ``-->``. A fence line inside a comment and a comment opener inside a fence are plain text.
    """

    def __init__(self) -> None:
        self.closer: re.Pattern[str] | None = None
        self.in_comment = False

    def update(self, line: str) -> bool:
        """Fold a line into the state; True when the line opened or closed a fence."""
        if self.in_comment:
            _visible, self.in_comment = _visible_text(line, True)
            return False
        match = _FENCE.match(line)
        delimiter, info = ("", "") if match is None else (match.group(1), match.group(2))
        malformed = delimiter.startswith("`") and "`" in info
        if match is None or malformed:
            if self.closer is None:
                _visible, self.in_comment = _visible_text(line, False)
            return False
        if self.closer is None:
            self.closer = re.compile(rf"^ {{0,3}}{re.escape(delimiter[0])}{{{len(delimiter)},}}\s*$")
            return True
        if self.closer.match(line):
            self.closer = None
            return True
        return False

    @property
    def fenced(self) -> bool:
        return self.closer is not None

    @property
    def hidden(self) -> bool:
        return self.closer is not None or self.in_comment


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
    fence = _FenceTracker()
    for line in body.splitlines():
        fence.update(line)
        heading = None if fence.hidden else _HEADING.match(line)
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


def _is_content(line: str) -> bool:
    """True when a line holds content: non-blank, and neither a heading, a fence delimiter, an HTML
    wrapper nor filler."""
    text = line.strip()
    return bool(text) and not _HTML_WRAPPER.match(text) and not _STRUCTURE.match(text) and not _FILLER.match(text)


def _content_lines(
    lines: Iterable[str],
    template_lines: list[str],
    stop_level: int = 0,
    label_template: Template | None = None,
    in_comment: bool = False,
) -> list[str]:
    """Return the content lines of a section.

    Content is a non-blank line that is neither template text nor markup: headings, blockquotes, fence
    delimiters, HTML wrappers and filler are structure, and HTML comments are removed (a comment that
    spans lines hides everything up to its closing marker, fences included). Inside a fence every
    non-blank line counts; the text beside an HTML comment stays visible. The scan stops before a heading
    of level ``stop_level`` or shallower, and skips another bare AI-assistance label when ``label_template``
    is given.
    """
    content: list[str] = []
    fence = _FenceTracker()
    fence.in_comment = in_comment
    quote = _QuoteTracker()
    for raw in lines:
        was_in_comment = fence.in_comment
        if fence.update(raw):
            continue
        if was_in_comment or ("<!--" in _blank_code_spans(raw) and not fence.fenced):
            raw = _visible_text(raw, was_in_comment)[0]
        text = raw.strip()
        if fence.fenced:
            if text and text not in template_lines:
                content.append(text)
            continue
        if quote.quoted(raw) or not text:
            continue
        heading = _HEADING.match(raw)
        if heading and len(heading.group(1)) <= stop_level:
            break
        if label_template is not None:
            label = _line_text(raw, label_template)
            if not label or _AI_LABEL_ONLY.fullmatch(label.strip(_LABEL_TRIM)):
                continue
        if text not in template_lines and _is_content(raw):
            content.append(text)
    return content


def _filled(lines: list[str] | None, template_lines: list[str]) -> list[str] | None:
    """Return the content lines, or None when the section is absent."""
    if lines is None:
        return None
    return _content_lines(lines, template_lines)


def _headings(body: str) -> list[str]:
    """Return every heading title outside code fences, in order."""
    titles: list[str] = []
    fence = _FenceTracker()
    for line in body.splitlines():
        fence.update(line)
        heading = None if fence.hidden else _HEADING.match(line)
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
    core, separator, tail = template.ai_checkbox.rstrip(".").partition(",")
    checklist_item = re.compile(re.escape(core) + r"(?:" + re.escape(separator + tail) + r")?", re.IGNORECASE)
    text = _CHECKBOX.sub("", line.strip())
    while True:
        stripped = _BLOCK_PREFIX.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    text = text.strip("*_ ")
    found = checklist_item.search(text)
    return text[found.end() :].strip(" :.-—–") if found else text


def _line_text(line: str, template: Template) -> str:
    """Return the text that can carry a statement.

    A heading contributes its title; a checklist item only what follows it.
    """
    heading = _HEADING.match(line)
    return _statement_text(heading.group(2) if heading else line, template)


def _section_has_content(lines: list[str], label_index: int, template: Template, in_comment: bool = False) -> bool:
    """True when the lines after a label or heading hold content.

    The scan starts inside a comment when the label opened one, and stops at the next heading of the
    same or a shallower level.
    """
    label = _HEADING.match(lines[label_index])
    level = len(label.group(1)) if label else 7
    following = lines[label_index + 1 :]
    return bool(
        _content_lines(following, template.test_lines, stop_level=level, label_template=template, in_comment=in_comment)
    )


def has_ai_statement(body, template: Template) -> bool:
    """True when a line states the AI assistance used, or a heading or label carrying it is followed by content.

    A heading, a label, a marker, a blockquote or a comment alone is not a statement.
    """
    lines = body.splitlines()
    fence = _FenceTracker()
    quote = _QuoteTracker()
    for index, raw in enumerate(lines):
        was_in_comment = fence.in_comment
        if fence.update(raw) or fence.fenced:
            continue
        if was_in_comment or ("<!--" in _blank_code_spans(raw) and not fence.fenced):
            raw = _visible_text(raw, was_in_comment)[0]
        line = raw.strip()
        if quote.quoted(raw) or not line:
            continue
        text = _line_text(line, template)
        if not text:
            continue
        if _AI_LABEL_ONLY.fullmatch(text.strip(_LABEL_TRIM)):
            if _section_has_content(lines, index, template, in_comment=fence.in_comment):
                return True
        elif _AI_STATEMENT.search(text):
            return True
    return False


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
            "The description does not say whether AI assistance was used. State the tool and what it did, for "
            "example 'AI assistance: Gemini drafted the tests', or that no AI assistance was used."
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
