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
"""Sentence-aware clipping for judge text that reaches the policy."""

from __future__ import annotations

import re

__all__ = ["clip_to_sentences"]

# Split after CJK full stops (zero-width) or ASCII sentence enders followed by space
# so decimals like ``1.2`` stay intact.
_SENTENCE_END_RE = re.compile(r"(?<=[。！？])|(?<=[.!?])\s+")
_CJK_SENTENCE_ENDS = ("。", "！", "？")
_ELLIPSIS = "…"
_CLIP_SUFFIX = " …"


def clip_to_sentences(text: str, budget: int) -> str:
    """Clip ``text`` to whole sentences within ``budget`` characters.

    Args:
        text: Raw judge field text.
        budget: Maximum character length of the returned string, including any
            truncation ellipsis.

    Returns:
        Whitespace-collapsed ``text``, unchanged when it already fits; otherwise
        whole sentences (falling back to whole words, then character slicing) plus
        ``" …"`` fitting strictly within ``budget``. Empty input or non-positive
        ``budget`` returns ``""``.
    """
    if budget <= 0:
        return ""
    collapsed = re.sub(r"\s+", " ", (text or "").strip())
    if not collapsed or len(collapsed) <= budget:
        return collapsed
    content_budget = budget - len(_CLIP_SUFFIX)
    if content_budget <= 0:
        return _ELLIPSIS

    kept = ""
    for raw_sentence in _SENTENCE_END_RE.split(collapsed):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        sep = "" if (not kept or kept.endswith(_CJK_SENTENCE_ENDS)) else " "
        candidate = f"{kept}{sep}{sentence}"
        if len(candidate) > content_budget:
            break
        kept = candidate

    if not kept:
        if " " in collapsed:
            for word in collapsed.split():
                candidate = f"{kept} {word}" if kept else word
                if len(candidate) > content_budget:
                    break
                kept = candidate
        if not kept:
            # No spaces, or the first whitespace-delimited token exceeds budget (e.g. mixed CJK+English).
            kept = collapsed[:content_budget].rstrip()

    return f"{kept}{_CLIP_SUFFIX}" if kept else _ELLIPSIS
