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
"""CPU checks: a rewritten diffusion prompt keeps every original non-text part."""

from verl_omni.agent_loop.single_turn_agent_loop import _prompt_keeping_original_media


def _user(content):
    return [{"role": "user", "content": content}]


def test_rewrite_without_media_gets_original_non_text_parts():
    original = _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "image", "image": "img-b"},
            {"type": "text", "text": "edit both"},
        ]
    )
    refined = _user("a rewritten prompt")

    kept = _prompt_keeping_original_media(original, refined)

    assert kept == _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "image", "image": "img-b"},
            {"type": "text", "text": "a rewritten prompt"},
        ]
    )


def test_rewrite_with_partial_media_still_gets_every_original_non_text_part():
    original = _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "video", "video": "clip-a"},
            {"type": "text", "text": "edit both"},
        ]
    )
    refined = _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "text", "text": "a rewritten prompt"},
        ]
    )

    kept = _prompt_keeping_original_media(original, refined)

    assert kept == _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "video", "video": "clip-a"},
            {"type": "text", "text": "a rewritten prompt"},
        ]
    )


def test_rewrite_without_user_message_still_gets_original_non_text_parts():
    original = _user(
        [
            {"type": "image", "image": "img-a"},
            {"type": "audio", "audio": "clip-a"},
            {"type": "text", "text": "edit both"},
        ]
    )
    refined = [{"role": "system", "content": "a rewritten prompt"}]

    kept = _prompt_keeping_original_media(original, refined)

    assert kept == [
        {"role": "system", "content": "a rewritten prompt"},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "img-a"},
                {"type": "audio", "audio": "clip-a"},
            ],
        },
    ]


def test_text_only_original_leaves_the_rewrite_unchanged():
    original = _user("plain text")
    refined = _user("a rewritten prompt")

    assert _prompt_keeping_original_media(original, refined) is refined
