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

"""LTX-2.3 agent loop that matches the upstream raw-text tokenizer path."""

from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, register
from verl.utils.ray_utils import get_event_loop
from verl.utils.tokenizer import normalize_token_ids

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
from verl_omni.agent_loop.utils import messages_to_text as _messages_to_text


@register("ltx2_diffusion_single_turn_agent")
class LTX2DiffusionSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Tokenize raw LTX prompts exactly as ``LTX2Pipeline.encode_prompt`` does."""

    def __init__(
        self,
        trainer_config,
        server_manager,
        tokenizer,
        processor,
        dataset_cls,
        data_config,
        extra_tokenizer_map: dict[str, dict[str, Any]] | None = None,
        **kwargs,
    ) -> None:
        # LTX-2 uses its text encoder tokenizer as a raw-text tokenizer. Calling
        # AgentLoopBase.__init__ would probe its optional chat template with two
        # consecutive user messages, which strict templates reject before the
        # LTX-specific raw-text path gets a chance to run.
        del kwargs
        self.config = trainer_config.config
        self.rollout_config = self.config.actor_rollout_ref.rollout
        self.server_manager = server_manager
        self.tokenizer = tokenizer
        self.processor = processor
        self.dataset_cls = dataset_cls
        self.data_config = data_config.config
        self.apply_chat_template_kwargs = self.data_config.get("apply_chat_template_kwargs", {})
        self.mm_processor_kwargs = self.data_config.get("mm_processor_kwargs", {})
        self.extra_tokenizer_map = extra_tokenizer_map or {}
        self.system_prompt = []
        self.loop = get_event_loop()

    async def process_multi_modal_info(self, messages: list[dict]) -> dict[str, Any]:
        """Extract VAE conditions independently of the text encoder's processor."""
        if self.processor is not None:
            # Named call so a loop that is not a subclass can invoke this method.
            return await AgentLoopBase.process_multi_modal_info(self, messages)
        media = await self.dataset_cls.process_multi_modal_info(messages, image_patch_size=14, config=self.data_config)
        return {
            key: value for key, value in zip(("images", "videos", "audios"), media, strict=True) if value is not None
        }

    def _assert_mm_supported(self, has_multi_modal: bool) -> None:
        """Allow separately transported LTX first-frame images."""
        del has_multi_modal

    async def ct_build_initial_tokens(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
    ) -> list[int]:
        """Encode raw text with special tokens and right-side truncation."""
        del tools
        if videos or audios:
            raise ValueError("LTX-2.3 TI2VA accepts one image but no reference video or audio.")
        if images is not None and len(images) > 1:
            raise ValueError(f"LTX-2.3 TI2VA expects exactly one image, got {len(images)}.")
        text = _messages_to_text(messages)
        prompt_length = self.rollout_config.prompt_length
        tokenized = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer(
                text,
                padding=False,
                truncation=True,
                max_length=prompt_length,
                add_special_tokens=True,
            )["input_ids"],
        )
        return normalize_token_ids(tokenized)

    async def apply_chat_template(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        images: list[Any] | None = None,
        videos: list[Any] | None = None,
        audios: list[Any] | None = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        remove_system_prompt: bool = False,
    ) -> list[int]:
        """Encode raw text with special tokens and right-side truncation."""
        del mm_processor_kwargs, remove_system_prompt
        return await self.ct_build_initial_tokens(messages, tools=tools, images=images, videos=videos, audios=audios)
