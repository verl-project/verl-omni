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

from diffusers.image_processor import VaeImageProcessor
from PIL import Image
from verl.experimental.agent_loop.agent_loop import register
from vllm_omni.diffusion.models.qwen_image.pipeline_qwen_image_edit import calculate_dimensions

from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop


def _prepare_reference_media(media):
    """Resize references once so prompt image slots and VAE conditions use the same dimensions."""
    if media.get("videos") or media.get("audios"):
        raise ValueError("Qwen-Image 2.1 accepts text and up to four reference images.")
    images = media.get("images") or []
    if len(images) > 4:
        raise ValueError("Qwen-Image 2.1 accepts at most four reference images.")
    if not images:
        return media
    resizer = VaeImageProcessor(vae_scale_factor=16, do_convert_rgb=True)
    resized = []
    for image in images:
        if not isinstance(image, Image.Image):
            raise TypeError("Agent image decoding must produce PIL images.")
        width, height = calculate_dimensions(1024 * 1024, image.width / image.height)
        resized.append(resizer.resize(image, height=height, width=width))
    return {**media, "images": resized}


def _tokenize_prompt(messages, media, processor):
    """Tokenize the model template with resized references in their original order."""
    if processor is None:
        raise ValueError("Qwen-Image 2.1 requires the checkpoint's processor subfolder.")
    if len(messages) != 1 or messages[0]["role"] != "user":
        raise ValueError("Qwen-Image 2.1 NFT expects one user message; its system prompt is model-defined.")
    if media.get("videos") or media.get("audios"):
        raise ValueError("Qwen-Image 2.1 accepts text and up to four reference images.")
    content = messages[0]["content"]
    if isinstance(content, str):
        text = content
    else:
        if any(part["type"] not in ("text", "image", "image_url") for part in content):
            raise ValueError("Unsupported Qwen-Image 2.1 prompt content.")
        text = "".join(part["text"] for part in content if part["type"] == "text")
    images = media.get("images") or []
    if len(images) > 4:
        raise ValueError("Qwen-Image 2.1 accepts at most four reference images.")
    encoder_images = []
    for image in images:
        if not isinstance(image, Image.Image):
            raise TypeError("Agent image decoding must produce PIL images.")
        if image.mode == "RGBA":
            white = Image.new("RGB", image.size, (255, 255, 255))
            white.paste(image, mask=image.getchannel("A"))
            image = white
        encoder_images.append(image)
    prefix = " ".join(f"<image{index + 1}><|vision_start|><|image_pad|><|vision_end|>" for index in range(len(images)))
    formatted = (
        "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
        f"<|im_start|>user\n{prefix}{text or ' '}<|im_end|>\n<|im_start|>assistant\n"
    )
    kwargs = {"text": [formatted], "padding": True, "padding_side": "left", "return_tensors": "pt"}
    if encoder_images:
        kwargs["images"] = encoder_images
    encoded = processor(**kwargs)
    ids = encoded.input_ids[0][encoded.attention_mask[0].bool()].tolist()
    return ids


@register("qwen_image_21_diffusion_single_turn_agent")
class QwenImage21DiffusionSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Use the diffusion agent loop with model-specific media preparation and tokenization."""

    async def process_multi_modal_info(self, messages):
        """Resize decoded references once for both prompt branches and rollout."""
        media = await super().process_multi_modal_info(messages)
        return await self.loop.run_in_executor(None, _prepare_reference_media, media)

    async def ct_build_initial_tokens(self, messages, tools=None, images=None, videos=None, audios=None):
        """Apply the model template and preserve all image slots."""
        if tools:
            raise ValueError("Qwen-Image 2.1 does not accept tool messages.")
        media = {"images": images, "videos": videos, "audios": audios}
        ids = await self.loop.run_in_executor(None, _tokenize_prompt, messages, media, self.processor)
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
