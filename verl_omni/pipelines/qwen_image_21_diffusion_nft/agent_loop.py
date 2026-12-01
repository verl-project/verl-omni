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
"""Prepare Qwen-Image 2.1 prompts and reference images for rollout."""

from verl.experimental.agent_loop.agent_loop import register

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop

from .prompt import prepare_reference_media, tokenize_prompt


@register("qwen_image_21_diffusion_single_turn_agent")
class QwenImage21DiffusionSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Use the diffusion agent loop with model-specific media preparation and tokenization."""

    async def process_multi_modal_info(self, messages):
        """Resize decoded references once for both prompt branches and rollout."""
        media = await super().process_multi_modal_info(messages)
        return await self.loop.run_in_executor(None, prepare_reference_media, media)

    async def ct_build_initial_tokens(self, messages, tools=None, images=None, videos=None, audios=None):
        """Apply the model template and preserve all image slots."""
        if tools:
            raise ValueError("Qwen-Image 2.1 does not accept tool messages.")
        media = {"images": images, "videos": videos, "audios": audios}
        ids = await self.loop.run_in_executor(None, tokenize_prompt, messages, media, self.processor)
        if len(ids) > self.rollout_config.prompt_length:
            raise ValueError("Model prompt exceeds rollout.prompt_length; image slots cannot be truncated.")
        return ids

    async def apply_chat_template(
        self,
        messages,
        tools=None,
        images=None,
        videos=None,
        audios=None,
        mm_processor_kwargs=None,
        remove_system_prompt=False,
    ):
        """Use the same tokenizer for the legacy and continuous-token entry points."""
        del mm_processor_kwargs, remove_system_prompt
        return await self.ct_build_initial_tokens(messages, tools, images, videos, audios)
