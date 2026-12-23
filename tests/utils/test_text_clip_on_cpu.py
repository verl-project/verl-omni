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
"""CPU unit tests for sentence-aware judge text clipping."""

from __future__ import annotations

import pytest

from verl_omni.utils.agentic.text_clip import clip_to_sentences


@pytest.mark.parametrize("budget", [1, 2, 5, 10, 20, 40])
def test_clip_never_exceeds_budget(budget: int):
    text = "First sentence is here. Second sentence is much longer than the first one. Third sentence follows."
    clipped = clip_to_sentences(text, budget)
    assert len(clipped) <= budget


def test_empty_and_non_positive_budget():
    assert clip_to_sentences("", 20) == ""
    assert clip_to_sentences("hello world", 0) == ""
    assert clip_to_sentences("hello world", -5) == ""


def test_short_text_unchanged_after_whitespace_collapse():
    assert clip_to_sentences("  First   sentence.\nSecond.  ", 50) == "First sentence. Second."


def test_cjk_sentences_join_without_ascii_spaces():
    text = "第一句完整描述。第二句也很清晰。第三句超出预算会被截断。"
    clipped = clip_to_sentences(text, 18)
    assert len(clipped) <= 18
    assert clipped.startswith("第一句完整描述。第二句也很清晰。")
    assert "。第二" in clipped
    assert clipped.endswith(" …")


def test_mixed_cjk_english_long_first_token_falls_back_to_char_slice():
    text = "一张垂直构图的平面设计海报标题与主体说明 Sofa Mountain Slummerfest"
    clipped = clip_to_sentences(text, 14)
    assert len(clipped) <= 14
    assert clipped != "…"
    assert clipped.startswith("一张垂直构图的平面")
    assert clipped.endswith(" …")
