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

"""MiniMax H3 vLLM-Omni rollout adapter for DiffusionART."""

from dataclasses import replace
from functools import partial
from typing import Any

import torch
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
    MINIMAX_H3_IMGVID_COND_TIMESTEP,
    minimax_h3_denoise_loop,
)

from verl_omni.pipelines.minimax_h3_diffusion_nft.common import VIDEO_ROW_WIDTH, pack_video_audio_rows
from verl_omni.pipelines.minimax_h3_diffusion_nft.vllm_omni_rollout_adapter import MiniMaxH3DiffusionNFTPipeline
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.rollout_request import condition_images_from_payload

__all__ = ["MiniMaxH3DiffusionARTPipeline"]


@VllmOmniPipelineBase.register("MiniMaxH3Pipeline", algorithm="diffusion_art")
class MiniMaxH3DiffusionARTPipeline(MiniMaxH3DiffusionNFTPipeline):
    """Official MiniMax H3 text-to-audio-video sampler that keeps every visited joint state.

    DiffusionART regresses the velocity at the states an ODE rollout visited. The official Euler sampler is
    that ODE, so this adapter runs it unchanged and records its ``T + 1`` fp32 ``[video | audio]`` row states
    as ``all_latents`` (the last one is the clean endpoint). H3 denoises video and audio on different sigma
    grids: ``all_timesteps`` is the video schedule, ``all_segment_timesteps`` ``(T, 2)`` holds both and
    ``video_seq_len`` is the split position. No log-probabilities are computed; the old-policy velocity at
    each state is recomputed by the actor's ``old`` LoRA adapter.

    A request records every state when ``sde_window_size`` is unset (training) and none when it is ``0``
    (validation, whose long high-resolution trajectories are never trained on). A request that carries
    reference images, audio or video is rejected before anything is encoded.
    """

    def __init__(self, *, od_config: Any, prefix: str = "") -> None:
        super().__init__(od_config=od_config, prefix=prefix)
        self._art_record = False
        self._art_trajectory: dict[str, torch.Tensor] | None = None

    def forward(self, request: Any):
        """Generate video+audio and attach the recorded ODE states to the DiffusionNFT training tensors."""
        for prompt in request.prompts:
            if not isinstance(prompt, dict):
                continue
            media = prompt.get("multi_modal_data") or {}
            if condition_images_from_payload(prompt) or any(media.get(key) is not None for key in ("audio", "video")):
                raise ValueError(
                    "MiniMax H3 DiffusionART supports text-to-audio-video requests only; this request carries "
                    "reference media."
                )
        extra_args = request.sampling_params.extra_args or {}
        noise_level, logprobs = extra_args.get("noise_level"), extra_args.get("logprobs")
        if float(noise_level or 0.0) != 0.0 or logprobs:
            raise ValueError(
                "DiffusionART rolls out a deterministic ODE without log-probs; got "
                f"noise_level={noise_level}, logprobs={logprobs} (set actor_rollout_ref.rollout.algo.noise_level=0.0 "
                "and actor_rollout_ref.rollout.calculate_log_probs=False)."
            )
        window = extra_args.get("sde_window_size")
        if window not in (None, 0):
            raise ValueError(
                "MiniMax H3 DiffusionART records every ODE state (sde_window_size unset) or none "
                f"(sde_window_size=0), got sde_window_size={window}."
            )
        self._art_record = window is None
        try:
            output = super().forward(request)
        finally:
            self._art_record = False
            trajectory, self._art_trajectory = self._art_trajectory, None
        if trajectory is None:
            return output
        segment_timesteps = trajectory["all_segment_timesteps"]
        output.output["metadata"]["rl"].update(
            all_segment_timesteps=segment_timesteps, video_seq_len=trajectory["video_seq_len"]
        )
        return replace(
            output, trajectory_latents=trajectory["all_latents"], trajectory_timesteps=segment_timesteps[..., 0]
        )

    def _denoise(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the official denoising pass and, for a training request, record the state after every step.

        The recorded pass repeats ``MiniMaxH3Pipeline.diffuse`` with a step callback that keeps the rows.
        """
        task = str(kwargs.get("task", "t2va"))
        if task != "t2va":
            raise NotImplementedError(f"MiniMax H3 DiffusionART supports text-to-audio-video only, got task={task!r}.")
        if not self._art_record:
            return super()._denoise(**kwargs)
        if self._art_trajectory is not None:
            raise NotImplementedError(
                "MiniMax H3 DiffusionART records one denoising pass per request; latent refine and continuation "
                "windows run several."
            )
        request_context = kwargs.pop("request_context", None)
        request_noise = request_context if request_context is not None else {}
        inputs = self._build_denoise_inputs(
            **kwargs,
            precomputed_initial_noise=request_noise.pop("precomputed_initial_noise", None),
            precomputed_visual_condition_noise=request_noise.pop("precomputed_visual_condition_noise", None),
        )
        branch = inputs["branch"]
        sigmas_video, sigmas_audio = inputs["sigmas_video"], inputs["sigmas_audio"]
        if inputs["sampler"] != "euler":
            raise ValueError(f"MiniMax H3 DiffusionART needs the Euler ODE sampler, got sampler={inputs['sampler']!r}.")
        if sigmas_video[-1] != 0.0 or sigmas_audio[-1] != 0.0:
            raise ValueError(
                "MiniMax H3 DiffusionART expects both sigma schedules to end at 0, got "
                f"video {sigmas_video[-1]} and audio {sigmas_audio[-1]}."
            )
        if not (bool(branch.update_mask.all()) and bool(branch.audio_update_mask.all())):
            raise ValueError("MiniMax H3 DiffusionART expects a layout without condition rows.")
        if inputs.get("keep_steps") is not None:
            raise ValueError(
                "MiniMax H3 DiffusionART cannot train on a pass that switches to the base layout mid-loop "
                f"(keep_steps={inputs['keep_steps']})."
            )

        states = [pack_video_audio_rows(inputs["video_rows"], inputs["audio_rows"]).cpu()]
        transformer = self._transformer_for_task(task)
        registry = getattr(transformer, "_hook_registry", None)
        if registry is not None:
            registry.reset_hook(TeaCacheHook._HOOK_NAME)
        cache_runtime = getattr(self, "_cache_dit_runtime", None)
        if cache_runtime is not None:
            cache_runtime.refresh(len(sigmas_video) - 1)
        with self._resident_dit_layers_on_device(enabled=transformer is self.transformer) as offloader:
            workspaces = None
            if offloader is not None and request_context is not None:
                layout = tuple(kwargs[name] for name in ("task", "latent_t", "latent_h", "latent_w", "audio_t"))
                layout += (branch.seq_len, branch.used_len)
                workspaces = request_context.setdefault("dit_workspace_bytes", {})
                begin_step = partial(offloader.begin_step, workspace=workspaces.get(layout))
            else:
                begin_step = offloader.begin_step if offloader is not None else None
            with self.progress_bar(total=len(sigmas_video) - 1) as progress:

                def record(step: int, video_rows: torch.Tensor, audio_rows: torch.Tensor) -> None:
                    del step
                    states.append(pack_video_audio_rows(video_rows, audio_rows).cpu())
                    progress.update()

                video_rows, audio_rows = minimax_h3_denoise_loop(
                    sampler=inputs["sampler"],
                    model=transformer,
                    positive=branch,
                    initial_video_rows=inputs["video_rows"],
                    initial_audio_rows=inputs["audio_rows"],
                    keyframe_cond_rows=inputs["cond_anchor"],
                    audio_ref_rows=inputs["audio_anchor"],
                    sigmas_video=sigmas_video,
                    sigmas_audio=sigmas_audio,
                    device=self.device,
                    imgvid_cond_noise_aug_for_inference=MINIMAX_H3_IMGVID_COND_TIMESTEP,
                    audio_cond_noise_aug_for_inference=MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
                    video_edit=inputs["video_edit"],
                    audio_edit=inputs["audio_edit"],
                    begin_step=begin_step,
                    update_progress=record,
                )
            if workspaces is not None and offloader.cache is not None:
                workspaces[layout] = offloader.cache.workspace
        if len(states) != len(sigmas_video):
            raise RuntimeError(
                f"MiniMax H3 DiffusionART recorded {len(states)} states for {len(sigmas_video)} sigmas; the "
                "sampler did not report every step."
            )
        num_train_timesteps = 1000.0
        self._art_trajectory = {
            "all_latents": torch.stack(states, dim=1),
            "all_segment_timesteps": num_train_timesteps
            * torch.tensor([sigmas_video[:-1], sigmas_audio[:-1]], dtype=torch.float32).T.unsqueeze(0),
            "video_seq_len": torch.tensor([inputs["video_rows"].shape[0] * VIDEO_ROW_WIDTH]),
        }
        return self._unpack_denoised_rows(
            branch,
            video_rows,
            audio_rows,
            latent_t=kwargs["latent_t"],
            latent_h=kwargs["latent_h"],
            latent_w=kwargs["latent_w"],
            audio_t=kwargs["audio_t"],
        )
