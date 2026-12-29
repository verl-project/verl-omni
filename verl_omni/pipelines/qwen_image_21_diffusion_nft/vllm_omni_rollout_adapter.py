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
"""Roll out Qwen-Image 2.1 prompts and return NFT training inputs."""

from typing import Any

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from vllm_omni.diffusion.models.qwen_image_21 import pipeline_qwen_image_21
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import QwenImage21Pipeline
from vllm_omni.diffusion.utils.size_utils import normalize_min_aligned_size
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch, split_diffusion_output_by_request

from verl_omni.agent_loop.diffusion_prompt import DiffusionPreparedPrompt, DiffusionPromptRequest
from verl_omni.agent_loop.utils import messages_to_text
from verl_omni.pipelines.diffusion_rollout_output import (
    install_rollout_postprocessor,
    wants_decoded_preview,
    with_rollout_data,
    with_visual_artifacts,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.qwen_image_flow_grpo.common import QwenImageLoRAMixin
from verl_omni.pipelines.request_batch import requested_outputs_for_batch
from verl_omni.pipelines.rollout_media import DiffusionIOSpec, MediaSpec

install_rollout_postprocessor(pipeline_qwen_image_21, "get_qwen_image_21_post_process_func")


def _raw_condition_media(messages: list[dict] | dict | str) -> dict[str, list[Any]]:
    """Collect structured condition media without decoding or resizing it."""
    if isinstance(messages, str):
        return {}
    if isinstance(messages, dict):
        messages = [messages]

    media: dict[str, list[Any]] = {}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and (kind := item.get("type")) in ("image", "video", "audio"):
                media.setdefault(f"{kind}s", []).append(item[kind])
    return media


@VllmOmniPipelineBase.register("QwenImage21Pipeline", algorithm="diffusion_nft")
class QwenImage21DiffusionNFTPipeline(QwenImageLoRAMixin, QwenImage21Pipeline):
    """Generate NFT trajectories with the upstream pipeline's text and image preprocessing."""

    supports_request_batch = True
    supports_step_execution = False
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={
            "image_preview": MediaSpec("image", "decoded", "CHW"),
            "image_latent": MediaSpec("image", "latent", "LC"),
        }
    )

    @staticmethod
    async def prepare_diffusion_prompt(request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
        """Pass the original text and reference media to the upstream pipeline."""
        prompt_text = messages_to_text(request.raw_prompt)
        prompt_extra = {"prompt_text": prompt_text}
        if request.raw_negative_prompt is not None:
            prompt_extra["negative_prompt_text"] = messages_to_text(request.raw_negative_prompt)
        media = _raw_condition_media(request.raw_prompt)

        def encode_for_logging() -> list[int]:
            return request.tokenizer.encode(
                prompt_text, add_special_tokens=False, truncation=True, max_length=request.rollout_config.prompt_length
            )

        return DiffusionPreparedPrompt(
            prompt_ids=await request.loop.run_in_executor(None, encode_for_logging),
            negative_prompt_ids=None,
            images=media.get("images"),
            videos=media.get("videos"),
            audios=media.get("audios"),
            sampling_params=request.sampling_params,
            prompt_extra=prompt_extra,
        )

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch):
        """Return target latents, frozen conditions, and spatial layouts for NFT training."""
        if req.is_dummy_run():
            return super().forward(req)
        prompts = []
        negatives = []
        sampling = req.sampling_params_list[0]
        scale = sampling.true_cfg_scale if sampling.true_cfg_scale is not None else 1.0
        for item in req.prompts:
            if not isinstance(item, dict):
                raise ValueError("Qwen-Image 2.1 NFT rollout requires a structured prompt.")
            media = item.get("multi_modal_data") or {}
            if media.get("video") or media.get("audio"):
                raise ValueError("Qwen-Image 2.1 accepts text and up to four reference images.")
            images = media.get("image")
            if images is not None and not isinstance(images, list | tuple):
                images = [images]
            if images is not None and len(images) > 4:
                raise ValueError(
                    "Qwen-Image 2.1 NFT replay supports at most four reference images: "
                    "its condition layout has four slots per sample."
                )
            extra = item.get("extra_args") or {}
            prompt = extra.get("prompt_text")
            if not isinstance(prompt, str):
                raise ValueError("Qwen-Image 2.1 NFT rollout requires raw prompt_text.")
            prompts.append(prompt)
            if scale > 1:
                negative = extra.get("negative_prompt_text")
                if not isinstance(negative, str):
                    raise ValueError("Qwen-Image 2.1 CFG requires raw negative_prompt_text.")
                negatives.append(negative)

        height, width = normalize_min_aligned_size(
            sampling.height or 1024, sampling.width or 1024, self.vae_scale_factor * 2
        )
        repeats = max(sampling.num_outputs_per_prompt, 1)
        ctx = self._prepare_generation_context(
            prompt=prompts,
            negative_prompt=negatives or None,
            height=height,
            width=width,
            num_inference_steps=sampling.num_inference_steps or 40,
            sigmas=sampling.sigmas,
            num_images_per_prompt=repeats,
            generator=req.collate_request_generators(repeats, None),
            true_cfg_scale=scale,
            max_sequence_length=sampling.max_sequence_length or self._max_length,
            per_request_images=self._extract_request_images(req.prompts),
            latents=req.collate_request_tensors("latents", None),
            attention_kwargs={"attn_path": "mask"},
        )
        ctx["img_shapes"] = [shapes for shapes in ctx["img_shapes"] for _ in range(repeats)]
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            latents = self.diffuse(
                ctx["prompt_embeds"],
                ctx["prompt_embeds_mask"],
                ctx["negative_prompt_embeds"],
                ctx["negative_prompt_embeds_mask"],
                ctx["img_mask"],
                ctx["negative_img_mask"],
                ctx["latents"],
                ctx["image_latents"],
                ctx["img_shapes"],
                ctx["timesteps"],
                ctx["do_true_cfg"],
                scale,
                attention_kwargs=self.attention_kwargs,
                additional_transformer_kwargs={"return_dict": False, "kv_cache": None},
            )
        self._current_timestep = None
        output_type = sampling.output_type or "pil"
        decode = wants_decoded_preview(output_type, sampling, requested=requested_outputs_for_batch(req))
        decoded = self._decode_latents(latents, height, width, "pil" if decode else "latent")
        outputs = split_diffusion_output_by_request(decoded, req, num_outputs_per_prompt=repeats)
        conditions = ctx["image_latents"]
        if conditions is None:
            conditions = latents.new_empty((latents.shape[0], 0, latents.shape[-1]))
        shape_tensor = torch.zeros((latents.shape[0], 4, 3), dtype=torch.long, device=latents.device)
        for index, shapes in enumerate(ctx["img_shapes"]):
            if len(shapes) > 1:
                shape_tensor[index, : len(shapes) - 1] = torch.tensor(shapes[:-1], device=latents.device)
        target_shapes = torch.tensor([shapes[-1] for shapes in ctx["img_shapes"]], device=latents.device)
        for index, output in enumerate(outputs):
            rows = slice(index * repeats, (index + 1) * repeats)
            embeds = {
                key: ctx[key][rows]
                for key in (
                    "prompt_embeds",
                    "prompt_embeds_mask",
                    "negative_prompt_embeds",
                    "negative_prompt_embeds_mask",
                )
                if ctx[key] is not None
            }
            rl = {
                "latents_clean": latents[rows].float(),
                "train_timesteps": ctx["timesteps"].unsqueeze(0).expand(repeats, -1),
                "condition_image_rows": conditions[rows],
                "condition_image_row_count": torch.full((repeats, 1), conditions.shape[1], device=latents.device),
                "condition_image_shapes": shape_tensor[rows],
                "target_image_shape": target_shapes[rows],
                "prompt_token_tags": ctx["image_pad_mask"][rows],
            }
            if ctx["negative_image_pad_mask"] is not None:
                rl["negative_prompt_token_tags"] = ctx["negative_image_pad_mask"][rows]
            result = with_rollout_data(output, prompt_embeddings=embeds, rl=rl, to_cpu=True)
            outputs[index] = with_visual_artifacts(
                result,
                decoded=output.output if decode else None,
                latents=latents[rows],
                latent_layout="LC",
                output_type=output_type,
                context=f"pipeline={type(self).__name__}, request_id={req.request_ids[index]}",
                requested=(req.sampling_params_list[index].extra_args or {}).get("requested_outputs"),
            )
        return outputs
