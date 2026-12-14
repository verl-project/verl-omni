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

"""LTX-2.3 composite loop: raw-text Gemma rewrite, then audio-video diffusion."""

from __future__ import annotations

from typing import Any

from verl.experimental.agent_loop.agent_loop import register

from verl_omni.agent_loop.single_turn_agent_loop import (
    ARAgentLoopOutput,
    CompositeSingleTurnAgentLoop,
    DiffusionAgentLoopOutput,
)
from verl_omni.agent_loop.utils import messages_to_text
from verl_omni.pipelines.ltx2_flow_grpo.agent_loop import LTX2DiffusionSingleTurnAgentLoop

__all__ = ["LTX2CompositeSingleTurnAgentLoop", "prefix_optimizer_prompt"]

# DualGRPO think-then-rewrite instruction. LTX tokenizes this as raw text.
OPTIMIZER_PROMPT = (
    "You are a Prompt Optimizer specializing in audio-video generation models. "
    "Your core task is to rewrite user-provided prompts into highly clear, easy-to-render versions.\n"
    "When rewriting, prioritize the following principles:\n"
    "1. Start from the user's prompt, do reasoning step by step to analyze the scene they want to generate.\n"
    "2. Focus on the final look and sound of the scene. "
    "Clarify the main subject's shape, color, motion, and the accompanying audio.\n"
    "3. If you are confident about what the user wants to generate, "
    "directly point it out in your explanation and the final revised prompt.\n"
    "4. If technical concepts are necessary but difficult for ordinary users to understand, "
    "translate them into intuitive visual and audio descriptions.\n"
    "5. Ensure the final revised prompt is consistent with the user's intent.\n\n"
    "After receiving the user's prompt that needs rewriting, first explain your reasoning for optimization. "
    'Then, output the final revised prompt in the fixed format of "Revised Prompt:\n". '
    "Where the specific revised content is filled in the next line.\n\n"
    "Prompt:\n"
)


def prefix_optimizer_prompt(messages: Any) -> list[dict[str, str]]:
    """Prepend the rewrite instruction without a chat template."""
    return [{"role": "user", "content": f"{OPTIMIZER_PROMPT}{messages_to_text(messages)}"}]


@register("ltx2_composite_single_turn_agent")
class LTX2CompositeSingleTurnAgentLoop(CompositeSingleTurnAgentLoop):
    """Two-stage LTX loop that keeps Gemma tokenization on the raw-text path.

    The first stage samples one rewrite. Each diffusion sample is tokenized from
    that rewrite, while a first-frame image stays on the original user message.
    ``ct_build_initial_tokens`` and ``process_multi_modal_info`` call the LTX flow
    loop by name.
    """

    def __init__(self, *args, **kwargs) -> None:
        LTX2DiffusionSingleTurnAgentLoop.__init__(self, *args, **kwargs)
        self._condition_messages = None

    def _assert_mm_supported(self, has_multi_modal: bool) -> None:
        """Allow a first-frame image without a multimodal processor."""
        LTX2DiffusionSingleTurnAgentLoop._assert_mm_supported(self, has_multi_modal)

    async def ct_build_initial_tokens(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> list[int]:
        """Encode prompts with the LTX raw-text tokenizer."""
        return await LTX2DiffusionSingleTurnAgentLoop.ct_build_initial_tokens(
            self,
            messages,
            tools=tools,
            images=images,
            videos=videos,
            audios=audios,
        )

    async def _run_ar(self, sampling_params: dict[str, Any], **kwargs) -> ARAgentLoopOutput:
        """Tokenize the optimizer instruction plus the raw user prompt."""
        prefixed = {**kwargs, "raw_prompt": prefix_optimizer_prompt(kwargs["raw_prompt"])}
        return await CompositeSingleTurnAgentLoop._run_ar(self, sampling_params, **prefixed)

    async def process_multi_modal_info(self, messages: list[dict]) -> dict[str, Any]:
        """Read the first frame from the original prompt, not the rewritten text."""
        if self._condition_messages is not None and messages is not self._condition_messages:
            messages = self._condition_messages
        return await LTX2DiffusionSingleTurnAgentLoop.process_multi_modal_info(self, messages)

    async def run(
        self, sampling_params: dict[str, Any], **kwargs
    ) -> tuple[ARAgentLoopOutput, list[DiffusionAgentLoopOutput]]:
        """Keep the original messages available while diffusion uses the rewrite."""
        self._condition_messages = kwargs.get("raw_prompt")
        try:
            return await CompositeSingleTurnAgentLoop.run(self, sampling_params, **kwargs)
        finally:
            self._condition_messages = None
