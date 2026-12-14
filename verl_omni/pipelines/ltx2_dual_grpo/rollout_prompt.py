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
"""LTX-2.3 DualGRPO prompts on the shared diffusion prompt hook."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from verl_omni.agent_loop.diffusion_prompt import DiffusionPreparedPrompt, DiffusionPromptRequest
from verl_omni.agent_loop.utils import messages_to_text
from verl_omni.pipelines.ltx2_flow_grpo.rollout_prompt import prepare_ltx2_prompt

__all__ = ["prefix_optimizer_prompt", "prepare_ltx2_dual_grpo_prompt"]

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


async def prepare_ltx2_dual_grpo_prompt(request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
    """Tokenize LTX DualGRPO prompts with the shared raw-text hook.

    The AR stage prefixes the rewrite instruction. The diffusion stage tokenizes
    the rewritten prompt the composite loop passes in, including any first-frame
    image that loop kept from the original user message.

    Args:
        request: Prompt inputs for one sample. ``sampling_params["stage"]`` selects
            the AR prefix.

    Returns:
        Prompt ids and media from ``prepare_ltx2_prompt``.
    """
    if request.sampling_params.get("stage") == "ar":
        request = replace(
            request,
            raw_prompt=prefix_optimizer_prompt(request.raw_prompt),
            prompt_token_ids=None,
        )
    return await prepare_ltx2_prompt(request)
