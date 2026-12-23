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
"""Plan protocol primitives shared by the dataset builder, loop, and scorer."""

from __future__ import annotations

import re
from collections.abc import Sequence

__all__ = [
    "MIN_PLAN_LINE_TOKENS",
    "blank_tool_payloads",
    "delta_subtasks",
    "plan_lines_from_prose",
    "strip_edit_lead_in",
]

MIN_PLAN_LINE_TOKENS = 4

# ASCII words plus CJK characters so Chinese/Japanese/Korean plans satisfy the token floor.
_TOKEN_RE = re.compile(r"[a-z0-9_']+|[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_PLAN_HEADER_RE = re.compile(r"^[ \t]*Plan[ \t]*:[ \t]*$", re.IGNORECASE | re.MULTILINE)
_PLAN_LINE_RE = re.compile(r"(?m)^[ \t]*(?:[-*+]|\d+[.)])\s+(.+)$")
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.IGNORECASE | re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>|</?think>", re.IGNORECASE | re.DOTALL)


def _spaces_for_match(match: re.Match[str]) -> str:
    return " " * (match.end() - match.start())


def blank_tool_payloads(text: str) -> str:
    """Replace ``<tool_call>`` and ``<think>`` blocks with same-length spaces.

    Args:
        text: Raw assistant text.

    Returns:
        Text of identical length with tool-call and think bodies replaced by spaces
        (without fabricating extra line breaks).
    """
    raw = text or ""
    without_think = _THINK_BLOCK_RE.sub(_spaces_for_match, raw)
    return _TOOL_CALL_BLOCK_RE.sub(_spaces_for_match, without_think)


def plan_lines_from_prose(prose: str, *, min_tokens: int = MIN_PLAN_LINE_TOKENS) -> list[str]:
    """Extract numbered or bulleted subtask prompts from assistant prose.

    ``<think>...</think>`` and ``<tool_call>...</tool_call>`` blocks are blanked
    before scanning so private reasoning and tool payloads cannot pose as plan items,
    and trailing text on the same line after a blanked ``<tool_call>`` is ignored.

    Args:
        prose: Assistant text with line breaks intact.
        min_tokens: Minimum distinct token count for each item.

    Returns:
        Plan item texts in order, each containing at least :data:`MIN_PLAN_LINE_TOKENS`
        distinct tokens. Empty when no plan is present.
    """
    raw = prose or ""
    without_think = _THINK_BLOCK_RE.sub(_spaces_for_match, raw)
    tool_spans = [(m.start(), m.end()) for m in _TOOL_CALL_BLOCK_RE.finditer(without_think)]
    text = _TOOL_CALL_BLOCK_RE.sub(_spaces_for_match, without_think)

    header = _PLAN_HEADER_RE.search(text)
    start_pos = header.end() if header else 0
    lines: list[str] = []
    for match in _PLAN_LINE_RE.finditer(text, start_pos):
        line_start = text.rfind("\n", 0, match.start()) + 1
        item_start = match.start(1)
        if any(tc_end > line_start and tc_start < item_start for tc_start, tc_end in tool_spans):
            continue
        line = match.group(1).strip()
        if len(set(_TOKEN_RE.findall(line.lower()))) >= min_tokens:
            lines.append(line)
    return lines


_PRESERVE_START = r"(?:keep|maintain|preserve|retain|do not change|without changing)"
_EDIT_VERB = r"(?:edit|add|refine|make|apply|render|enhance|integrate|illuminate|ensure|adjust|update)"

_LEAD_IN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^\s*{_PRESERVE_START}\b[^.\n]*?\b(?:and|then)\s+(?:{_EDIT_VERB}\b[^.\n]*?:|"
        rf"(?:edit|add|make|apply)\s+with\s+the\s+following\s+details?\s*[.:]|"
        rf"(?:make|apply)\s+the\s+following\s+(?:edits?|changes?|additions?|adjustments?|modifications?)\s*[.:])\s*",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^\s*{_PRESERVE_START}\b[^.\n]*?\.\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:now\s+|next\s+|then\s+)?(?:add|edit|refine|make|apply)\s+"
        r"(?:with\s+)?the\s+following\s+(?:details?|edits?|changes?|additions?|elements?)\s*[.:]\s*",
        re.IGNORECASE,
    ),
)


def strip_edit_lead_in(subtask: str) -> str:
    """Drop an edit-tool preservation lead-in from a UniCoT-Breakdown subtask.

    Args:
        subtask: Raw subtask description.

    Returns:
        Subtask text with any preservation/edit framing removed, or the stripped
        input unchanged if stripping would leave an empty string.
    """
    text = (subtask or "").strip()
    if not text:
        return ""
    for pattern in _LEAD_IN_PATTERNS:
        match = pattern.match(text)
        if match is None:
            continue
        retained = text[match.end() :].strip()
        if not retained:
            continue
        return retained
    return text


def delta_subtasks(subtasks: Sequence[str]) -> tuple[str, ...]:
    """Strip edit-tool lead-ins from source subtasks while preserving order.

    Args:
        subtasks: Source subtasks in order, without any sentinel.

    Returns:
        Non-empty subtask descriptions with edit lead-ins removed.
    """
    parts = []
    for subtask in subtasks:
        stripped = strip_edit_lead_in(str(subtask).strip())
        if stripped:
            parts.append(stripped)
    return tuple(parts)
