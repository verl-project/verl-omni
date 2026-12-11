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
"""MiniMax H3 raw-text prompts and reference-media paths."""

from __future__ import annotations

from typing import Any

from verl.utils.tokenizer import normalize_token_ids

from verl_omni.agent_loop.diffusion_prompt import (
    DiffusionPreparedPrompt,
    DiffusionPromptRequest,
    pretokenized_prompt,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import MINIMAX_H3_TOKEN_ID_NATIVE_KEY, messages_to_text

__all__ = ["MiniMaxH3PromptMixin", "prepare_minimax_h3_prompt", "reference_media"]


def reference_media(messages: list[dict]) -> dict[str, list[Any]]:
    """Keep H3 reference paths and waveforms in their upstream input format."""
    media: dict[str, list[Any]] = {"images": [], "videos": [], "audios": []}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            media_type = item.get("type")
            if media_type == "image":
                media["images"].append(item["image"])
            elif media_type == "video":
                video = item["video"]
                start = item.get("start_time_seconds")
                media["videos"].append(video if start is None else {"path": video, "start_time_seconds": start})
            elif media_type == "audio":
                media["audios"].append(item["audio"])
    return {key: values for key, values in media.items() if values}


async def _tokenize_raw_text(request: DiffusionPromptRequest, messages: list[dict] | str) -> list[int]:
    text = messages_to_text(messages)
    if not text:
        raise ValueError("MiniMax H3 requires a non-empty text prompt.")
    prompt_length = request.rollout_config.prompt_length

    def _tokenize() -> list[int]:
        return request.tokenizer(
            text,
            padding=False,
            truncation=True,
            max_length=prompt_length,
            add_special_tokens=False,
        )["input_ids"]

    tokenized = await request.loop.run_in_executor(None, _tokenize)
    return normalize_token_ids(tokenized)


async def prepare_minimax_h3_prompt(request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
    """Tokenize H3 prompts verbatim, preserve raw reference media, and mark the ids native.

    Args:
        request: Prompt inputs for one sample.

    Returns:
        Prompt ids, negative-prompt ids, raw reference media, and sampling params
        with ``minimax_h3_token_id_native`` set.

    Raises:
        ValueError: The text prompt is empty, or multimodal input is present without
            a processor-backed Continuous Token builder.
    """
    media = reference_media(request.raw_prompt)
    request.ensure_multimodal_supported(bool(media))
    images = media.get("images")
    videos = media.get("videos")
    audios = media.get("audios")

    pretokenized = pretokenized_prompt(request)
    if pretokenized is not None:
        prompt_ids, sampling_params = pretokenized
    else:
        prompt_ids = await _tokenize_raw_text(request, request.raw_prompt)
        sampling_params = request.sampling_params
    if request.raw_negative_prompt is not None:
        negative_prompt_ids = await _tokenize_raw_text(request, request.raw_negative_prompt)
    else:
        negative_prompt_ids = None
    sampling_params = {**sampling_params, MINIMAX_H3_TOKEN_ID_NATIVE_KEY: True}
    return DiffusionPreparedPrompt(
        prompt_ids=prompt_ids,
        negative_prompt_ids=negative_prompt_ids,
        images=images,
        videos=videos,
        audios=audios,
        sampling_params=sampling_params,
    )


class MiniMaxH3PromptMixin:
    """Raw-text H3 prompts shared by every registered H3 rollout pipeline."""

    prepare_diffusion_prompt = staticmethod(prepare_minimax_h3_prompt)
