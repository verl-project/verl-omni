from typing import Any

import torch


def prepare_magi2_request_prompt(request: Any) -> tuple[Any, dict[str, Any]]:
    if request.num_reqs != 1:
        raise ValueError("MAGI-2 currently supports exactly one request.")

    native_request = request.requests[0]
    sampling = native_request.sampling_params
    extra_args = dict(sampling.extra_args or {})
    raw_prompt = extra_args.pop("magi2_raw_prompt", None)
    extra_args.pop("native_prompt_tokens", None)

    if not isinstance(raw_prompt, str) or not raw_prompt.strip():
        raise ValueError("MAGI-2 requires the original non-empty text prompt.")

    original_prompt = native_request.prompt
    if isinstance(original_prompt, dict):
        multimodal = original_prompt.get("multi_modal_data") or {}
        if original_prompt.get("negative_prompt_ids") is not None:
            raise ValueError("MAGI-2 uses its native negative prompt, not negative_prompt_ids.")
    else:
        multimodal = {}

    if not isinstance(multimodal, dict):
        raise ValueError("MAGI-2 multi_modal_data must be a mapping.")

    unexpected = set(multimodal) - {"image"}
    if unexpected:
        raise ValueError(f"MAGI-2 does not support these modalities: {sorted(unexpected)}")

    images = multimodal.get("image")
    if isinstance(images, (list, tuple)) and len(images) > 1:
        raise ValueError("MAGI-2 accepts at most one reference image.")

    native_request.prompt = {
        "prompt": raw_prompt,
        "multi_modal_data": multimodal,
    }
    sampling.extra_args = extra_args
    return sampling, extra_args


def scheduler_sigma(scheduler: Any, timestep: torch.Tensor, device: torch.device) -> torch.Tensor:
    schedule_timesteps = scheduler.timesteps.to(device=device)
    timestep = timestep.to(device=device, dtype=schedule_timesteps.dtype).reshape(-1)

    indices = []
    for value in timestep:
        matches = (schedule_timesteps == value).nonzero(as_tuple=False).flatten()
        if matches.numel() == 0:
            raise ValueError(f"Timestep {value.item()} is not present in the scheduler")
        indices.append(matches[1 if matches.numel() > 1 else 0])

    if scheduler.sigmas.ndim != 1 or scheduler.sigmas.numel() <= max(indices).item():
        raise ValueError("Scheduler sigmas must contain an entry for every timestep index")

    indices = torch.stack(indices).to(device=device)
    sigmas = scheduler.sigmas.to(device=device)
    return sigmas[indices]


def validate_scheduler_pair(video_scheduler: Any, audio_scheduler: Any) -> None:
    video_timesteps = video_scheduler.timesteps
    audio_timesteps = audio_scheduler.timesteps

    if video_timesteps.shape != audio_timesteps.shape:
        raise ValueError("Video and audio scheduler timestep shapes must match")

    if not torch.equal(video_timesteps.cpu(), audio_timesteps.cpu()):
        raise ValueError("Video and audio scheduler timesteps must match")

    if video_scheduler.sigmas.shape != audio_scheduler.sigmas.shape:
        raise ValueError("Video and audio scheduler sigma shapes must match")

    if not torch.equal(video_scheduler.sigmas.cpu(), audio_scheduler.sigmas.cpu()):
        raise ValueError("Video and audio scheduler sigmas must match")


def noise_latents(
    clean: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
) -> dict[str, torch.Tensor]:
    if clean.shape != noise.shape:
        raise ValueError(f"Clean latent shape {clean.shape} does not match noise shape {noise.shape}")

    if not clean.is_floating_point() or not noise.is_floating_point():
        raise TypeError("Clean latents and noise must be floating-point tensors")

    if clean.device != noise.device:
        raise ValueError("Clean latents and noise must be on the same device")

    sigma = sigma.to(device=clean.device, dtype=torch.float32).reshape(-1)

    if sigma.shape[0] != clean.shape[0]:
        raise ValueError("Sigma batch dimension must match the latent batch dimension")

    if not torch.isfinite(sigma).all() or torch.any((sigma < 0) | (sigma > 1)):
        raise ValueError("Sigma values must be finite and within [0, 1]")

    sigma_expanded = sigma.view(-1, *([1] * (clean.ndim - 1)))
    xt = (1.0 - sigma_expanded) * clean.float() + sigma_expanded * noise.float()

    return {
        "x0": clean,
        "xt": xt.to(dtype=clean.dtype),
        "t_expanded": sigma_expanded,
    }


def noise_video_audio(
    video_clean: torch.Tensor,
    audio_clean: torch.Tensor,
    video_noise: torch.Tensor,
    audio_noise: torch.Tensor,
    video_sigma: torch.Tensor,
    audio_sigma: torch.Tensor,
) -> dict[str, dict[str, torch.Tensor]]:
    return {
        "video": noise_latents(video_clean, video_noise, video_sigma),
        "audio": noise_latents(audio_clean, audio_noise, audio_sigma),
    }


def build_native_model_input(model_input_cls, micro_batch, step, loss_context):
    prompt_embeds = micro_batch["prompt_embeds"]
    prompt_embeds_mask = micro_batch["prompt_embeds_mask"]

    if prompt_embeds.is_nested:
        prompt_embeds = prompt_embeds.to_padded_tensor(0)
    if prompt_embeds_mask.is_nested:
        prompt_embeds_mask = prompt_embeds_mask.to_padded_tensor(0)

    if prompt_embeds.ndim != 3 or prompt_embeds_mask.shape != prompt_embeds.shape[:2]:
        raise ValueError("MAGI-2 requires prompt embeddings [B,L,D] and a matching [B,L] mask.")

    video = loss_context["video"]["xt"]
    audio = loss_context["audio"]["xt"]
    timestep = micro_batch["train_timesteps"][:, step]

    batch_size, _, video_frames, video_height, video_width = video.shape
    audio_length = audio.shape[1]

    if audio.shape[0] != batch_size or prompt_embeds.shape[0] != batch_size:
        raise ValueError("MAGI-2 video, audio, and prompt embedding batch sizes must match.")

    if prompt_embeds_mask.sum(dim=1).min().item() <= 0:
        raise ValueError("MAGI-2 requires at least one valid text token per sample.")

    ref_image = {
        name: micro_batch.get(name)
        for name in (
            "ref_image_feat",
            "ref_image_feat_len",
            "ref_image_special_token_embedding",
        )
    }

    present = [value is not None for value in ref_image.values()]
    if any(present) and not all(present):
        raise ValueError(
            "MAGI-2 reference image features, lengths, and special-token embeddings must be provided together."
        )

    for name, value in ref_image.items():
        if value is not None and (value.ndim == 0 or value.shape[0] != batch_size):
            raise ValueError(f"MAGI-2 {name} batch dimension must match the video batch.")

    normalized_timestep = timestep.to(device=video.device, dtype=torch.float32) / 1000.0

    return model_input_cls(
        x_t=video,
        audio_x_t=audio,
        audio_feat_len=[audio_length] * batch_size,
        txt_feat=prompt_embeds,
        txt_feat_len=prompt_embeds_mask.sum(dim=1).to(torch.long).tolist(),
        t=normalized_timestep,
        per_token_video_t=normalized_timestep.view(batch_size, 1, 1, 1, 1).expand(
            batch_size, 1, video_frames, video_height, video_width
        ),
        per_token_audio_t=normalized_timestep.view(batch_size, 1, 1).expand(batch_size, audio_length, 1),
        **ref_image,
    )
