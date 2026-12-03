from contextvars import ContextVar
from dataclasses import replace
from typing import Any

import torch
from vllm_omni.diffusion.models.magi2.pipeline_magi2 import (
    MAGI2_AUDIO_SAMPLE_RATE,
    Magi2Pipeline,
)

from verl_omni.pipelines.diffusion_rollout_output import (
    contains_meta_tensor,
    with_batched_media_artifacts,
    with_rollout_data,
)
from verl_omni.pipelines.magi2_diffusion_nft.common import prepare_magi2_request_prompt
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.rollout_media import DiffusionIOSpec, MediaSpec

__all__ = ["Magi2DiffusionNFTRolloutAdapter"]


@VllmOmniPipelineBase.register("Magi2PreviewTransformer", algorithm="magi2_diffusion_nft")
class Magi2DiffusionNFTRolloutAdapter(Magi2Pipeline):
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={
            "video_preview": MediaSpec("video", "decoded", "THWC", fps=12.5),
            "audio": MediaSpec("audio", "decoded", "CT", sample_rate=MAGI2_AUDIO_SAMPLE_RATE),
            "video_latent": MediaSpec("video", "latent", "CTHW"),
            "audio_latent": MediaSpec("audio", "latent", "LC"),
        }
    )

    def __init__(self, *, od_config: Any, **kwargs: Any) -> None:
        super().__init__(od_config=od_config, **kwargs)
        self._nft_capture: ContextVar[dict[str, Any] | None] = ContextVar("magi2_nft_capture", default=None)
        self._native_sample = self.sampler.sample
        self.sampler.sample = self._capture_sample

    def _capture_sample(self, sampler_input: Any):
        result = self._native_sample(sampler_input)
        self._nft_capture.set(
            {
                "sampler_input": sampler_input,
                "video_latent": result[0],
                "audio_latent": result[1],
            }
        )
        return result

    def forward(self, request: Any):
        sampling, extra_args = prepare_magi2_request_prompt(request)
        token = self._nft_capture.set(None)
        try:
            output = super().forward(request)
        finally:
            capture = self._nft_capture.get()
            self._nft_capture.reset(token)

        if capture is None:
            return output

        video_latent = capture["video_latent"].clone()
        audio_latent = capture["audio_latent"].clone()
        sampler_input = capture["sampler_input"]
        video_timesteps = self._as_timestep_tensor(sampler_input.video_t_list)
        audio_timesteps = self._as_timestep_tensor(sampler_input.audio_t_list)

        if video_timesteps.shape != audio_timesteps.shape or not torch.equal(video_timesteps, audio_timesteps):
            raise ValueError("MAGI-2 video and audio scheduler timesteps must match for DiffusionNFT.")

        prompt_embeds = sampler_input.txt_feat
        prompt_embeds_mask = torch.ones(
            prompt_embeds.shape[:2],
            dtype=torch.long,
            device=prompt_embeds.device,
        )
        train_timesteps = video_timesteps.unsqueeze(0)

        rl = {
            "video_latents_clean": video_latent,
            "audio_latents_clean": audio_latent,
            "train_timesteps": train_timesteps,
        }

        ref_image_fields = (
            "ref_image_feat",
            "ref_image_feat_len",
            "ref_image_special_token_embedding",
        )
        ref_image_values = {name: getattr(sampler_input, name, None) for name in ref_image_fields}
        present_ref_image_fields = [value is not None for value in ref_image_values.values()]

        if any(present_ref_image_fields) and not all(present_ref_image_fields):
            raise ValueError("MAGI-2 reference-image training fields must be provided together.")

        rl.update({name: value for name, value in ref_image_values.items() if value is not None})

        has_meta_output = contains_meta_tensor(output.output)
        payload = output.output["payload"]
        metadata = dict(output.output.get("metadata") or {})
        video = payload["video"]
        audio = payload["audio"]

        base_output = replace(
            output,
            output={
                "payload": {"video": video},
                "metadata": metadata,
            },
        )
        result = with_rollout_data(
            base_output,
            prompt_embeddings={
                "prompt_embeds": prompt_embeds,
                "prompt_embeds_mask": prompt_embeds_mask,
            },
            rl=rl,
            to_cpu=not has_meta_output,
        )

        if has_meta_output or video is None or audio is None:
            return result

        video_tensor = torch.as_tensor(video).unsqueeze(0)
        audio_tensor = torch.as_tensor(audio).transpose(0, 1).unsqueeze(0)
        output_type = extra_args.get("output_type", sampling.output_type)

        return with_batched_media_artifacts(
            result,
            data={
                "video_preview": video_tensor,
                "audio": audio_tensor,
                "video_latent": video_latent,
                "audio_latent": audio_latent,
            },
            specs=self.diffusion_io_spec.artifacts,
            primary="video_latent" if output_type == "latent" else "video_preview",
            preview="video_preview",
            audio="audio",
            context=f"pipeline={type(self).__name__}, request_id={request.request_id}",
            requested=extra_args.get("requested_outputs"),
        )

    @staticmethod
    def _as_timestep_tensor(timesteps: Any) -> torch.Tensor:
        if isinstance(timesteps, torch.Tensor):
            return timesteps.detach().reshape(-1)
        return torch.stack(tuple(timesteps)).detach().reshape(-1)
