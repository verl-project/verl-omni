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

"""Editing Mini rollout for DiffusionNFT with unrefined video rewards."""

from copy import copy

import torch
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.parallel_state import get_world_group
from vllm_omni.diffusion.models.vidu_s3 import pipeline_vidu_s3
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import ViduS3Pipeline, build_payload
from vllm_omni.diffusion.models.vidu_s3.utils import watermark_frames
from vllm_omni.diffusion.models.vidu_s3.weights import validate_export
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from verl_omni.pipelines.diffusion_rollout_output import (
    install_rollout_postprocessor,
    with_batched_media_artifacts,
    with_rollout_data,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.rollout_media import DiffusionIOSpec, MediaSpec

from .diffusers_training_adapter import ViduS3EditingNFT
from .editing_rollout import ViduS3EditingRolloutBackbone

install_rollout_postprocessor(pipeline_vidu_s3, "get_vidu_s3_post_process_func")


@VllmOmniPipelineBase.register("ViduS3Pipeline", algorithm="diffusion_nft")
class ViduS3EditingNFTPipeline(ViduS3Pipeline):
    """Emit the preview, clean target and the causal conditions of one Editing rollout."""

    supports_step_execution = False

    @staticmethod
    async def prepare_diffusion_prompt(request):
        from verl_omni.agent_loop.diffusion_prompt import DiffusionPreparedPrompt

        # The native encoder needs raw text and shared filesystem paths. Passing
        # these strings through the request avoids decoding/transferring the video twice.
        text, images, videos = [], [], []
        for message in request.raw_prompt:
            content = message["content"]
            if isinstance(content, str):
                text.append(content)
                continue
            for item in content:
                kind = item["type"]
                if kind == "text":
                    text.append(item["text"])
                elif kind == "image":
                    images.append(item["image"])
                elif kind == "video":
                    videos.append(item["video"])
                else:
                    raise ValueError(f"Unsupported Vidu Editing input {kind!r}")
        prompt = "\n".join(text).strip()
        if not prompt or len(videos) != 1 or len(images) not in (1, 2):
            raise ValueError("Editing needs an instruction, one source video and one or two reference images")
        if not all(isinstance(path, str) and path for path in (*images, *videos)):
            raise ValueError("Editing media must be shared filesystem paths")
        ids = request.prompt_token_ids
        if ids is None:
            ids = request.tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > request.rollout_config.prompt_length:
            raise ValueError("Editing prompt exceeds the configured rollout prompt length")
        params = dict(request.sampling_params)
        params["extra_args"] = {
            **(params.get("extra_args") or {}),
            "vidu_editing_prompt": prompt,
            "video_path": videos[0],
            "reference_image_paths": images,
        }
        return DiffusionPreparedPrompt(ids, None, None, None, None, params)

    supports_request_batch = False
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={
            "video_preview": MediaSpec("video", "decoded", "TCHW", fps=24),
            "video_latent": MediaSpec("video", "latent", "CTHW"),
        }
    )

    def ensure_loaded(self):
        if self.task != "editing" or self.variant != "mini" or self.checkpoint.backbone_precision != "bf16":
            raise ValueError("Editing DiffusionNFT requires model_variant=editing-mini and backbone_precision=bf16")
        if getattr(self, "transformer", None) is None:
            validate_export(self.checkpoint.backbone, "editing", "mini", precision="bf16")
            super().ensure_loaded()
            transformer = ViduS3EditingRolloutBackbone(
                path=self.checkpoint.backbone,
                task=self.task,
                gemm_backend="bf16",
                device=self.device,
            )
            transformer.enable_rollout_lora()
            self.transformer = transformer

    @torch.no_grad()
    def load_weights(self, weights):
        self.ensure_loaded()
        # FSDP's diffusion exporter prefixes the backbone with "transformer.".
        # PEFT can leave a base_layer segment in the initial base sync.
        state = self.transformer.state_dict(keep_vars=True)
        loaded = set()
        for name, tensor in weights:
            prefix, _, inner = name.partition(".")
            key = inner.replace(".base_layer.", ".")
            if prefix != "transformer" or key not in state:
                raise ValueError(f"Unknown Vidu Editing rollout parameter {name!r}")
            param = state[key]
            if param.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {name}: {param.shape} vs {tensor.shape}")
            param.copy_(tensor)
            loaded.add(name)
        return loaded

    @torch.inference_mode()
    def forward(self, request):
        group = get_world_group()
        if group.world_size != 1:
            raise NotImplementedError("Editing Mini NFT currently supports one device per rollout replica")
        self.ensure_loaded()
        if request.is_dummy_run():
            return DiffusionOutput(output=None)
        text = (request.sampling_params.extra_args or {}).get("vidu_editing_prompt")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Editing rollout requires the original instruction")
        # Batch.prompts is derived from the individual requests. Keep the scheduler's prompt intact.
        native_request = copy(request.requests[0])
        native_request.prompt = text
        batch_request = DiffusionRequestBatch(requests=[native_request])
        payload = build_payload(batch_request, self.task, cache=self.conditioning)
        inputs = self._prepare_rollout(payload, group)
        # The native media encoder pads short clips to at least nine frames.
        # Wan emits one head frame and four frames per later latent, so omit
        # whole trailing chunks invisible to the reward.
        target_chunks = 1 + (payload["num_frames"] - 1 + 3) // 4
        source = inputs.cond[:, :, :target_chunks]
        batch = self.transformer.sample_editing_clip(
            source,
            inputs.ref_latents,
            inputs.prompt_embeds[0],
            inputs.prompt_masks[0],
            inputs.seed,
        )
        del inputs
        latent = batch["latents_clean"]
        remaining = payload["num_frames"]
        codec = self.load_vae()
        previews = []
        try:
            for chunk in latent.split(1, dim=2):
                decoded = codec.decode_chunk(chunk.to(self.device))
                count = min(remaining, decoded.shape[2])
                frames = watermark_frames(decoded[:, :, :count])
                previews.append(frames.transpose(1, 2).clamp(-1, 1).mul(127.5).add(127.5).byte().cpu())
                remaining -= count
                if remaining == 0:
                    break
        finally:
            del codec
            self.release()
        if remaining:
            raise ValueError("Decoded Editing preview is shorter than requested")
        preview = torch.cat(previews, dim=1)
        embeds = {k: batch.pop(k) for k in ("prompt_embeds", "prompt_embeds_mask")}
        batch["train_timesteps"] = ViduS3EditingNFT.build_scheduler(None).timesteps.unsqueeze(0)
        base = with_rollout_data(DiffusionOutput(output=preview), prompt_embeddings=embeds, rl=batch, media_key="video")
        sampling = request.sampling_params
        extra = sampling.extra_args or {}
        return with_batched_media_artifacts(
            base,
            data={"video_preview": preview, "video_latent": latent},
            specs=self.diffusion_io_spec.artifacts,
            primary="video_latent" if extra.get("output_type", sampling.output_type) == "latent" else "video_preview",
            preview="video_preview",
            context="Vidu S3 Editing Mini DiffusionNFT",
            requested=extra.get("requested_outputs"),
        )
