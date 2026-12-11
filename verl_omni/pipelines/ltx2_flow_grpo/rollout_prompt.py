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
"""LTX-2.3 raw-text prompts and processor-less first-frame images."""

from __future__ import annotations

from typing import Any

from verl.utils.tokenizer import normalize_token_ids

from verl_omni.agent_loop.diffusion_prompt import (
    DiffusionPreparedPrompt,
    DiffusionPromptRequest,
    pretokenized_prompt,
)
from verl_omni.agent_loop.utils import messages_to_text

__all__ = ["LTX2PromptMixin", "prepare_ltx2_prompt"]


async def _media(request: DiffusionPromptRequest) -> dict[str, Any]:
    """Extract VAE conditions independently of the text encoder's processor."""
    if request.processor is not None:
        return await request.extract_multimodal(request.raw_prompt)
    media = await request.dataset_cls.process_multi_modal_info(
        request.raw_prompt, image_patch_size=14, config=request.data_config
    )
    return {key: value for key, value in zip(("images", "videos", "audios"), media, strict=True) if value is not None}


async def _tokenize_raw_text(
    request: DiffusionPromptRequest,
    messages: Any,
    *,
    images: Any,
    videos: Any,
    audios: Any,
) -> list[int]:
    """Encode raw text with special tokens and right-side truncation."""
    if videos or audios:
        raise ValueError("LTX-2.3 TI2VA accepts one image but no reference video or audio.")
    if images is not None and len(images) > 1:
        raise ValueError(f"LTX-2.3 TI2VA expects exactly one image, got {len(images)}.")
    text = messages_to_text(messages)
    prompt_length = request.rollout_config.prompt_length

    def _tokenize() -> list[int]:
        return request.tokenizer(
            text,
            padding=False,
            truncation=True,
            max_length=prompt_length,
            add_special_tokens=True,
        )["input_ids"]

    tokenized = await request.loop.run_in_executor(None, _tokenize)
    return normalize_token_ids(tokenized)


async def prepare_ltx2_prompt(request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
    """Tokenize raw LTX prompts and pass at most one image outside the text-token stream.

    Args:
        request: Prompt inputs for one sample.

    Returns:
        Prompt ids, negative-prompt ids, and image media. Video and audio reference
        streams are rejected.

    Raises:
        ValueError: More than one image is present, or a reference video or audio is present.
    """
    media = await _media(request)
    images = media.get("images")
    videos = media.get("videos")
    audios = media.get("audios")
    pretokenized = pretokenized_prompt(request)
    if pretokenized is not None:
        prompt_ids, sampling_params = pretokenized
    else:
        prompt_ids = await _tokenize_raw_text(request, request.raw_prompt, images=images, videos=videos, audios=audios)
        sampling_params = request.sampling_params
    if request.raw_negative_prompt is not None:
        negative_prompt_ids = await _tokenize_raw_text(
            request,
            request.raw_negative_prompt,
            images=images,
            videos=videos,
            audios=audios,
        )
    else:
        negative_prompt_ids = None
    return DiffusionPreparedPrompt(
        prompt_ids=prompt_ids,
        negative_prompt_ids=negative_prompt_ids,
        images=images,
        videos=videos,
        audios=audios,
        sampling_params=sampling_params,
    )


class LTX2PromptMixin:
    """Raw-text LTX prompts shared by every registered LTX-2.3 rollout pipeline."""

    prepare_diffusion_prompt = staticmethod(prepare_ltx2_prompt)
