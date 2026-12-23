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
"""CPU unit tests for plan protocol parsing and reference lead-in stripping."""

from __future__ import annotations

from verl_omni.utils.agentic.plan_protocol import (
    blank_tool_payloads,
    delta_subtasks,
    plan_lines_from_prose,
    strip_edit_lead_in,
)


def test_plan_lines_from_prose_extracts_english_numbered_plan():
    prose = (
        "Plan:\n"
        "1. Warm morning sunlight across a rustic wooden cafe table with steam.\n"
        "2. Bold cream serif headline reading ARTISAN ROAST on a brown band.\n"
    )
    lines = plan_lines_from_prose(prose)
    assert len(lines) == 2
    assert lines[0].startswith("Warm morning sunlight")
    assert lines[1].startswith("Bold cream serif")


def test_plan_lines_from_prose_supports_cjk_plans():
    prose = (
        "1. 一张垂直构图的平面设计海报，纯色鲜艳宝蓝背景与插画老虎。\n"
        "2. 顶部巨大无衬线主标题与黑色书法字体中文标题沙发山打呼节。\n"
        "3. 海报\n"
    )
    lines = plan_lines_from_prose(prose)
    assert len(lines) == 2
    assert "宝蓝背景" in lines[0]
    assert "沙发山打呼节" in lines[1]


def test_think_block_bodies_are_stripped_not_just_tags():
    prose = (
        "<think>\n"
        "1. Internal draft line that should never be treated as a real plan.\n"
        "</think>\n"
        "1. Visible cafe poster illustration with morning sunlight and coffee steam.\n"
    )
    lines = plan_lines_from_prose(prose)
    assert len(lines) == 1
    assert "Visible cafe poster" in lines[0]
    assert "Internal draft" not in lines[0]


def test_tool_call_same_line_trailing_text_does_not_fabricate_line_start():
    call = '<tool_call>{"name": "generate_image", "arguments": {"prompt": "1. copied plan inside tool"}}</tool_call>'
    same_line = f"prefix {call} - trailing text that should not look like a bulleted plan"
    assert plan_lines_from_prose(same_line) == []
    col_zero = f"{call} 1. trailing numbered text right after a tool call on the same line"
    assert plan_lines_from_prose(col_zero) == []
    assert len(blank_tool_payloads(same_line)) == len(same_line)


def test_strip_edit_lead_in_and_delta_subtasks():
    raw = (
        "Keep the outline of the image unchanged and edit with the following details. "
        "Add a golden sunset behind the mountains.",
        "A snowy alpine village under a clear night sky.",
    )
    assert strip_edit_lead_in(raw[0]) == "Add a golden sunset behind the mountains."
    assert delta_subtasks(raw) == (
        "Add a golden sunset behind the mountains.",
        "A snowy alpine village under a clear night sky.",
    )


def test_plan_header_and_short_continuation_have_distinct_rules():
    from verl_omni.utils.agentic.plan_protocol import plan_lines_from_prose

    assert plan_lines_from_prose("1. A detailed floor plan: white walls blue doors and labeled rooms.")
    assert plan_lines_from_prose("1. A red fox.", min_tokens=1) == ["A red fox."]
    assert not plan_lines_from_prose("1. A red fox.")
