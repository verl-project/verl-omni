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
"""vLLM-Omni rollout adapter for Cosmos3 T2I and first-frame I2V FlowGRPO."""

from __future__ import annotations

import functools
import io
import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from vllm.model_executor.models.utils import AutoWeightsLoader, is_pp_missing_parameter
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.cosmos3 import pipeline_cosmos3
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from verl_omni.agent_loop.diffusion_prompt import (
    DiffusionPreparedPrompt,
    DiffusionPromptRequest,
    pretokenized_prompt,
)
from verl_omni.agent_loop.utils import messages_to_text
from verl_omni.pipelines.diffusion_rollout_output import (
    install_rollout_postprocessor,
    rollout_output,
    wants_decoded_preview,
    with_visual_artifacts,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.rollout_media import DiffusionIOSpec, MediaSpec
from verl_omni.pipelines.rollout_request import prompt_ids_from_payload
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

from .capabilities import (
    Cosmos3CheckpointCapabilities,
    inspect_cosmos3_checkpoint,
    resolve_cosmos3_task,
    validate_cosmos3_task_and_media,
)
from .common import (
    COSMOS3_TOKEN_ID_NATIVE_KEY,
    configure_cosmos3_scheduler,
    format_cosmos3_prompts,
    is_cosmos3_cfg_active,
    map_cosmos3_lora_update_to_engine,
    normalize_cosmos3_token_ids,
    pad_token_ids_to_length,
    resolve_cosmos3_flow_shift,
    resolve_cosmos3_guidance_interval,
    resolve_cosmos3_guidance_scale,
    snap_cosmos3_geometry,
    tokenize_cosmos3_prompt,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Cosmos3FlowGRPOPipeline",
    "install_cosmos3_rollout_preprocessor",
    "prepare_cosmos3_prompt",
]


def _is_cosmos3_flow_grpo_config(od_config: Any) -> bool:
    custom_args = getattr(od_config, "custom_pipeline_args", None)
    if not isinstance(custom_args, Mapping):
        return False
    pipeline_class = str(custom_args.get("pipeline_class") or "")
    return pipeline_class.endswith("Cosmos3FlowGRPOPipeline")


def _unwrap_single_condition_image(raw_image: Any) -> Any:
    if isinstance(raw_image, list | tuple):
        if len(raw_image) == 0:
            return None
        if len(raw_image) == 1:
            return raw_image[0]
        raise ValueError(f"Cosmos3 first-frame I2V accepts at most 1 reference image, got {len(raw_image)}.")
    return raw_image


def wrap_cosmos3_preprocessor(preprocess: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Wrap upstream Cosmos3 preprocessing for verl-omni image lists and pretokenized prompts.

    Normalizes 1-element ``list[PIL.Image]`` payloads to a single image before
    calling upstream preprocessing, snaps requested height/width to multiples of 32
    so conditioning crops match latent geometry, and skips text safety checks on
    empty string placeholders carried by pretokenized rollout requests.
    """

    @functools.wraps(preprocess)
    def wrapped(request: Any) -> Any:
        prompt = getattr(request, "prompt", None)
        sampling_params = getattr(request, "sampling_params", None)
        is_pretokenized = False
        had_guardrails_override = False
        original_guardrails_value = None
        extra_args = getattr(sampling_params, "extra_args", None) if sampling_params is not None else None

        if isinstance(prompt, Mapping):
            prompt_copy = dict(prompt)
            raw_ids = prompt_ids_from_payload(prompt_copy)
            is_pretokenized = raw_ids is not None and not prompt_copy.get("prompt")

            mm_data = prompt_copy.get("multi_modal_data")
            if isinstance(mm_data, Mapping) and "image" in mm_data:
                mm_copy = dict(mm_data)
                unwrapped = _unwrap_single_condition_image(mm_copy["image"])
                if unwrapped is None:
                    mm_copy.pop("image", None)
                else:
                    mm_copy["image"] = unwrapped
                prompt_copy["multi_modal_data"] = mm_copy
            request.prompt = prompt_copy

            if sampling_params is not None and sampling_params.height is not None and sampling_params.width is not None:
                mm_after = prompt_copy.get("multi_modal_data") or {}
                has_image = isinstance(mm_after, Mapping) and mm_after.get("image") is not None
                task_hint = (
                    extra_args.get("task")
                    if isinstance(extra_args, Mapping)
                    else getattr(sampling_params, "task", None)
                )
                if task_hint in (None, "t2i", "i2v"):
                    task = resolve_cosmos3_task(
                        task_hint,
                        num_frames=int(getattr(sampling_params, "num_frames", None) or 1),
                        has_reference_image=has_image,
                    )
                    if task == "t2i" or int(getattr(sampling_params, "num_frames", None) or 1) > 1:
                        snapped_h, snapped_w, snapped_frames = snap_cosmos3_geometry(
                            int(sampling_params.height),
                            int(sampling_params.width),
                            int(getattr(sampling_params, "num_frames", None) or (1 if task == "t2i" else 5)),
                            task=task,
                        )
                        sampling_params.height = snapped_h
                        sampling_params.width = snapped_w
                        if getattr(sampling_params, "num_frames", None) is not None:
                            sampling_params.num_frames = snapped_frames

        if is_pretokenized and sampling_params is not None:
            if not isinstance(extra_args, dict):
                extra_args = dict(extra_args or {})
                sampling_params.extra_args = extra_args
            had_guardrails_override = "guardrails" in extra_args
            original_guardrails_value = extra_args.get("guardrails")
            extra_args["guardrails"] = False

        try:
            return preprocess(request)
        finally:
            if is_pretokenized and isinstance(extra_args, dict):
                if had_guardrails_override:
                    extra_args["guardrails"] = original_guardrails_value
                else:
                    extra_args.pop("guardrails", None)

    return wrapped


def install_cosmos3_rollout_preprocessor(module: Any = pipeline_cosmos3) -> None:
    """Wrap ``get_cosmos3_pre_process_func`` once on ``module``."""
    factory = module.get_cosmos3_pre_process_func
    if getattr(factory, "_preserves_rollout_preprocess", False) is True:
        return

    def wrapped_factory(od_config: Any) -> Callable[[Any], Any]:
        # FlowGRPO rollouts run without interactive guardrail sidecars unless explicitly enabled.
        if _is_cosmos3_flow_grpo_config(od_config):
            model_cfg = dict(getattr(od_config, "model_config", None) or {})
            if "guardrails" not in model_cfg:
                model_cfg["guardrails"] = False
                od_config.model_config = model_cfg
        return wrap_cosmos3_preprocessor(factory(od_config))

    wrapped_factory._preserves_rollout_preprocess = True
    module.get_cosmos3_pre_process_func = wrapped_factory


install_rollout_postprocessor(pipeline_cosmos3, "get_cosmos3_post_process_func")
install_cosmos3_rollout_preprocessor(pipeline_cosmos3)


def _coerce_pil_image(raw: Any) -> Image.Image:
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, Mapping):
        if "image" in raw and raw["image"] is not None:
            return _coerce_pil_image(raw["image"])
        if "bytes" in raw and raw["bytes"] is not None:
            with Image.open(io.BytesIO(raw["bytes"])) as opened:
                return opened.convert("RGB")
        if "path" in raw and raw["path"] is not None:
            with Image.open(raw["path"]) as opened:
                return opened.convert("RGB")
    if isinstance(raw, bytes | bytearray):
        with Image.open(io.BytesIO(raw)) as opened:
            return opened.convert("RGB")
    if isinstance(raw, str | Path):
        with Image.open(raw) as opened:
            return opened.convert("RGB")
    raise TypeError(f"Unsupported Cosmos3 reference image payload type: {type(raw).__name__}.")


def _extract_media_from_messages(messages: Any) -> dict[str, list[Any]]:
    """Extract reference media directly from structured chat messages without ``qwen_vl_utils``."""
    media: dict[str, list[Any]] = {"images": [], "videos": [], "audios": []}
    if not isinstance(messages, list | tuple):
        return {}
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, list | tuple):
            continue
        for item in content:
            if not isinstance(item, Mapping):
                continue
            media_type = item.get("type")
            if media_type == "image":
                raw_img = item.get("image") if item.get("image") is not None else item
                media["images"].append(_coerce_pil_image(raw_img))
            elif media_type == "video":
                media["videos"].append(item.get("video", item))
            elif media_type == "audio":
                media["audios"].append(item.get("audio", item))
    return {key: values for key, values in media.items() if values}


async def _extract_media(request: DiffusionPromptRequest) -> dict[str, Any]:
    """Extract reference media without requiring a Hugging Face processor or ``qwen_vl_utils``."""
    extracted = _extract_media_from_messages(request.raw_prompt)
    if extracted:
        return extracted
    if request.processor is not None:
        return await request.extract_multimodal(request.raw_prompt)
    return {}


def _capabilities_from_tokenizer(tokenizer: Any) -> Cosmos3CheckpointCapabilities | None:
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if not isinstance(name_or_path, str) or not name_or_path:
        return None
    tokenizer_dir = Path(name_or_path).expanduser()
    candidate = tokenizer_dir.parent if tokenizer_dir.name == "text_tokenizer" else tokenizer_dir
    if not (candidate / "model_index.json").is_file():
        return None
    return inspect_cosmos3_checkpoint(candidate)


async def prepare_cosmos3_prompt(request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
    """Validate task/media, snap geometry, and tokenize Cosmos3 positive/negative prompts once.

    Args:
        request: Per-sample prompt request from ``DiffusionSingleTurnAgentLoop``.

    Returns:
        Prepared prompt containing formatted positive and negative token IDs,
        optional first-frame reference image, and snapped sampling parameters.

    Raises:
        ValueError: Invalid task/media combination, unsupported checkpoint variant,
            missing chat template, or ``max_sequence_length > rollout.prompt_length``.
    """
    media = await _extract_media(request)
    images = media.get("images") or None
    videos = media.get("videos") or None
    audios = media.get("audios") or None

    sampling_params = dict(request.sampling_params)
    num_images = len(images) if images is not None else 0
    raw_num_frames = int(sampling_params.get("num_frames") or 1)
    task = resolve_cosmos3_task(
        sampling_params.get("task"),
        num_frames=raw_num_frames,
        has_reference_image=num_images > 0,
    )

    capabilities = _capabilities_from_tokenizer(request.tokenizer)
    validate_cosmos3_task_and_media(
        capabilities,
        task,
        num_images=num_images,
        has_video=bool(videos),
        has_audio=bool(audios),
    )

    raw_height = int(sampling_params.get("height") or (640 if task == "t2i" else 480))
    raw_width = int(sampling_params.get("width") or (640 if task == "t2i" else 832))
    height, width, num_frames = snap_cosmos3_geometry(raw_height, raw_width, raw_num_frames, task=task)
    frame_rate = float(sampling_params.get("frame_rate") or 24.0)

    prompt_length = int(request.rollout_config.prompt_length)
    max_seq_len = int(sampling_params.get("max_sequence_length") or prompt_length)
    if max_seq_len > prompt_length:
        raise ValueError(
            f"Cosmos3 max_sequence_length ({max_seq_len}) exceeds rollout.prompt_length ({prompt_length}). "
            "Set rollout.pipeline.max_sequence_length <= rollout.prompt_length so EOS and <|vision_start|> "
            "framing tokens are never truncated."
        )

    sampling_params.update(
        {
            "task": task,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "frame_rate": frame_rate,
            "max_sequence_length": max_seq_len,
        }
    )

    use_system_prompt = bool(
        sampling_params.get(
            "use_system_prompt",
            capabilities.default_use_system_prompt if capabilities is not None else False,
        )
    )
    use_duration_template = bool(
        sampling_params.get(
            "use_duration_template",
            (task == "i2v") if capabilities is not None else False,
        )
    )
    use_resolution_template = bool(
        sampling_params.get(
            "use_resolution_template",
            capabilities.default_use_resolution_template if capabilities is not None else False,
        )
    )
    sampling_params.update(
        {
            "use_system_prompt": use_system_prompt,
            "use_duration_template": use_duration_template,
            "use_resolution_template": use_resolution_template,
        }
    )
    negative_metadata_mode = str(sampling_params.get("negative_metadata_mode", "inverse"))
    system_prompt = sampling_params.get("system_prompt")

    pretokenized = pretokenized_prompt(request)
    if pretokenized is not None:
        prompt_ids, pretok_sampling = pretokenized
        sampling_params = {**sampling_params, **pretok_sampling}
        if len(prompt_ids) > max_seq_len:
            raise ValueError(
                f"Pre-tokenized Cosmos3 prompt length {len(prompt_ids)} exceeds max_sequence_length={max_seq_len}."
            )
    else:
        pos_text = messages_to_text(request.raw_prompt)
        neg_text = messages_to_text(request.raw_negative_prompt) if request.raw_negative_prompt is not None else ""
        formatted_pos, _ = format_cosmos3_prompts(
            pos_text,
            neg_text,
            task=task,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            use_duration_template=use_duration_template,
            use_resolution_template=use_resolution_template,
            negative_metadata_mode=negative_metadata_mode,
        )

        def _encode_pos() -> list[int]:
            return tokenize_cosmos3_prompt(
                request.tokenizer,
                formatted_pos,
                max_sequence_length=max_seq_len,
                use_system_prompt=use_system_prompt,
                system_prompt=system_prompt,
                is_t2i=(task == "t2i"),
            )

        prompt_ids = await request.loop.run_in_executor(None, _encode_pos)

    raw_neg_text = messages_to_text(request.raw_negative_prompt) if request.raw_negative_prompt is not None else ""
    _, formatted_neg = format_cosmos3_prompts(
        "",
        raw_neg_text,
        task=task,
        height=height,
        width=width,
        num_frames=num_frames,
        frame_rate=frame_rate,
        use_duration_template=use_duration_template,
        use_resolution_template=use_resolution_template,
        negative_metadata_mode=negative_metadata_mode,
    )

    def _encode_neg() -> list[int]:
        return tokenize_cosmos3_prompt(
            request.tokenizer,
            formatted_neg,
            max_sequence_length=max_seq_len,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
            is_t2i=(task == "t2i"),
        )

    negative_prompt_ids = await request.loop.run_in_executor(None, _encode_neg)
    sampling_params[COSMOS3_TOKEN_ID_NATIVE_KEY] = True

    return DiffusionPreparedPrompt(
        prompt_ids=prompt_ids,
        negative_prompt_ids=negative_prompt_ids,
        images=images,
        videos=None,
        audios=None,
        sampling_params=sampling_params,
    )


def _select_sde_steps(
    num_steps: int,
    *,
    sde_window_size: int | None,
    sde_window_range: list[int] | tuple[int, int] | None,
    sde_contiguous: bool,
    seed: int,
) -> list[int]:
    """Select contiguous or sparse stochastic transition step indices."""
    if num_steps <= 0:
        raise ValueError(f"Cosmos3 num_inference_steps must be positive, got {num_steps}.")
    if sde_window_size is None:
        if num_steps == 1:
            return [0]
        return list(range(num_steps - 1))

    window_size = int(sde_window_size)
    low = int(sde_window_range[0]) if sde_window_range is not None else 0
    high = min(int(sde_window_range[1]), num_steps) if sde_window_range is not None else num_steps
    if low < 0 or window_size <= 0 or high - low < window_size:
        raise ValueError(
            f"Invalid Cosmos3 SDE window: size={window_size}, range={sde_window_range}, num_steps={num_steps}."
        )
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if sde_contiguous:
        start = int(torch.randint(low, high - window_size + 1, (1,), generator=generator).item())
        return list(range(start, start + window_size))

    order = torch.randperm(high - low, generator=generator)[:window_size].tolist()
    return sorted(low + int(index) for index in order)


def _is_dummy_request(req: Any) -> bool:
    is_dummy = getattr(req, "is_dummy_run", None)
    if callable(is_dummy) and is_dummy():
        return True
    request_ids = getattr(req, "request_ids", None)
    if isinstance(request_ids, list) and DUMMY_DIFFUSION_REQUEST_ID in request_ids:
        return True
    return getattr(req, "request_id", None) == DUMMY_DIFFUSION_REQUEST_ID


@VllmOmniPipelineBase.register("Cosmos3OmniPipeline", algorithm="flow_grpo")
@VllmOmniPipelineBase.register("Cosmos3OmniDiffusersPipeline", algorithm="flow_grpo")
class Cosmos3FlowGRPOPipeline(Cosmos3OmniDiffusersPipeline):
    """Cosmos3 T2I and first-frame I2V FlowGRPO rollout pipeline for vLLM-Omni."""

    supports_request_batch = False
    prepare_diffusion_prompt = staticmethod(prepare_cosmos3_prompt)

    diffusion_io_spec = DiffusionIOSpec(
        artifacts={
            "image_preview": MediaSpec("image", "decoded", "CHW"),
            "image_latent": MediaSpec("image", "latent", "CTHW"),
            "video_preview": MediaSpec("video", "decoded", "TCHW"),
            "video_latent": MediaSpec("video", "latent", "CTHW"),
        }
    )

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        self._cosmos3_capabilities = inspect_cosmos3_checkpoint(od_config.model)
        super().__init__(od_config=od_config, prefix=prefix)
        if hasattr(self, "set_progress_bar_config"):
            self.set_progress_bar_config(disable=True)
        self._initial_weights_loaded = False
        self.sde_scheduler = FlowMatchSDEDiscreteScheduler()
        self._flow_grpo_trajectory: dict[str, Any] | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Run full checkpoint checks at startup; allow incremental bucket syncs afterward."""
        if not self._initial_weights_loaded:
            loaded = super().load_weights(weights)
            self._initial_weights_loaded = True
            return loaded

        state = self.state_dict()
        allowed = set(state.keys())
        tp_aware = {name for name, param in self.named_parameters() if hasattr(param, "weight_loader")}

        def _remapped_bucket() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                clean_name = name.replace(".base_layer.", ".")
                if clean_name in allowed or clean_name in tp_aware:
                    yield clean_name, tensor
                    continue
                remapped = self._remap_ckpt_key(clean_name)
                if remapped is None:
                    continue
                if is_pp_missing_parameter(remapped, self.transformer):
                    continue
                if remapped in allowed or remapped in tp_aware:
                    yield remapped, tensor

        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(_remapped_bucket())
        self.transformer.post_load_weights()
        self.transformer.eval()
        self.transformer.reset_cache()
        return loaded

    def map_lora_update_to_engine(
        self,
        tensors: dict[str, torch.Tensor],
        peft_config: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Translate actor Diffusers LoRA tensors and config into vLLM-Omni Cosmos3 names."""
        if hasattr(self, "transformer") and hasattr(self.transformer, "reset_cache"):
            self.transformer.reset_cache()
        return map_cosmos3_lora_update_to_engine(tensors, peft_config)

    def _predict_guided_velocity(
        self,
        *,
        full_latents: torch.Tensor,
        t: torch.Tensor,
        cond_ids: torch.Tensor,
        cond_mask: torch.Tensor,
        uncond_ids: torch.Tensor,
        uncond_mask: torch.Tensor,
        guidance_scale: float,
        guidance_interval: tuple[float, float] | None,
        shared_kwargs: dict[str, Any],
        cond_cache: tuple[Any, Any],
        uncond_cache: tuple[Any, Any],
    ) -> tuple[torch.Tensor, tuple[Any, Any], tuple[Any, Any]]:
        """Run one Cosmos3 cond/uncond denoising step in FP32 with cached UND K/V."""
        timestep = t.unsqueeze(0)
        self.transformer.cached_kv, self.transformer.cached_freqs_gen = cond_cache
        noise_cond = self._predict_noise_via_pp_driver(
            _cache_context="cond",
            hidden_states=full_latents,
            timestep=timestep,
            text_ids=cond_ids,
            text_mask=cond_mask,
            action_latents=None,
            sound_latents=None,
            shared_kwargs=shared_kwargs,
        )
        if cond_cache[0] is None:
            cond_cache = (self.transformer.cached_kv, self.transformer.cached_freqs_gen)

        if is_cosmos3_cfg_active(t, guidance_scale, guidance_interval):
            self.transformer.cached_kv, self.transformer.cached_freqs_gen = uncond_cache
            noise_uncond = self._predict_noise_via_pp_driver(
                _cache_context="uncond",
                hidden_states=full_latents,
                timestep=timestep,
                text_ids=uncond_ids,
                text_mask=uncond_mask,
                action_latents=None,
                sound_latents=None,
                shared_kwargs=shared_kwargs,
            )
            if uncond_cache[0] is None:
                uncond_cache = (self.transformer.cached_kv, self.transformer.cached_freqs_gen)
            velocity = noise_uncond.float() + float(guidance_scale) * (noise_cond.float() - noise_uncond.float())
        else:
            velocity = noise_cond.float()

        return velocity, cond_cache, uncond_cache

    def diffuse(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        cond_ids: torch.Tensor,
        cond_mask: torch.Tensor,
        uncond_ids: torch.Tensor,
        uncond_mask: torch.Tensor,
        guidance_scale: float,
        shared_kwargs: dict[str, Any],
        *,
        image_latent: torch.Tensor | None = None,
        guidance_interval: tuple[float, float] | None = None,
        scheduler: FlowMatchSDEDiscreteScheduler | None = None,
        generator: torch.Generator | None = None,
        noise_level: float = 0.0,
        sde_type: str = "sde",
        selected_steps: set[int] | None = None,
        record_logprobs: bool = False,
        **unused_kwargs: Any,
    ) -> torch.Tensor:
        """Run the FP32 FlowMatch SDE loop while isolating I2V frame 0 before stepping."""
        if scheduler is not None and not isinstance(scheduler, FlowMatchSDEDiscreteScheduler):
            return super().diffuse(
                latents=latents,
                timesteps=timesteps,
                cond_ids=cond_ids,
                cond_mask=cond_mask,
                uncond_ids=uncond_ids,
                uncond_mask=uncond_mask,
                guidance_scale=guidance_scale,
                shared_kwargs=shared_kwargs,
                image_latent=image_latent,
                guidance_interval=guidance_interval,
                scheduler=scheduler,
                generator=generator,
                **unused_kwargs,
            )
        del unused_kwargs
        step_scheduler = scheduler if scheduler is not None else self.sde_scheduler
        is_i2v = image_latent is not None
        if is_i2v:
            reference = image_latent.to(device=latents.device, dtype=torch.float32)
            x_gen = latents[:, :, 1:].to(dtype=torch.float32)
        else:
            reference = None
            x_gen = latents.to(dtype=torch.float32)

        selected = set(selected_steps or ())
        recorded_latents: list[torch.Tensor] = []
        recorded_next_latents: list[torch.Tensor] = []
        recorded_timesteps: list[torch.Tensor] = []
        recorded_log_probs: list[torch.Tensor] = []

        self.transformer.reset_cache()
        self.transformer.reset_pp_step()
        cond_cache: tuple[Any, Any] = (None, None)
        uncond_cache: tuple[Any, Any] = (None, None)

        try:
            for step_index, t in enumerate(timesteps):
                full_latents = torch.cat([reference, x_gen], dim=2) if is_i2v else x_gen
                velocity, cond_cache, uncond_cache = self._predict_guided_velocity(
                    full_latents=full_latents,
                    t=t,
                    cond_ids=cond_ids,
                    cond_mask=cond_mask,
                    uncond_ids=uncond_ids,
                    uncond_mask=uncond_mask,
                    guidance_scale=guidance_scale,
                    guidance_interval=guidance_interval,
                    shared_kwargs=shared_kwargs,
                    cond_cache=cond_cache,
                    uncond_cache=uncond_cache,
                )
                policy_velocity = velocity[:, :, 1:] if is_i2v else velocity

                is_selected = step_index in selected and float(noise_level) > 0.0
                step_noise_level = float(noise_level) if is_selected else 0.0
                y_gen, log_prob, _, _ = step_scheduler.sample_previous_step(
                    sample=x_gen.float(),
                    model_output=policy_velocity.float(),
                    timestep=t.expand(x_gen.shape[0]),
                    generator=generator,
                    noise_level=step_noise_level,
                    sde_type=sde_type,
                    return_logprobs=is_selected and record_logprobs,
                    return_sqrt_dt=False,
                )
                if is_selected:
                    recorded_latents.append(x_gen.detach().cpu())
                    recorded_next_latents.append(y_gen.detach().cpu())
                    recorded_timesteps.append(t.detach().cpu())
                    if record_logprobs and log_prob is not None:
                        recorded_log_probs.append(log_prob.detach().cpu())
                x_gen = y_gen
        finally:
            self.transformer.reset_cache()

        final_latents = torch.cat([reference, x_gen], dim=2) if is_i2v else x_gen

        if recorded_latents:
            self._flow_grpo_trajectory = {
                "trajectory_latents": torch.stack(recorded_latents, dim=1),
                "all_next_latents": torch.stack(recorded_next_latents, dim=1),
                "trajectory_timesteps": torch.stack(recorded_timesteps, dim=0).unsqueeze(0),
                "trajectory_log_probs": torch.stack(recorded_log_probs, dim=1) if recorded_log_probs else None,
                "condition_image_latents": reference.detach().cpu() if is_i2v else None,
            }
        else:
            self._flow_grpo_trajectory = None
        return final_latents

    def _resolve_prompt_token_lists(
        self,
        prompt_data: Any,
        *,
        task: str,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        max_sequence_length: int,
        sp: Any,
    ) -> tuple[list[int], list[int]]:
        capabilities = getattr(self, "_cosmos3_capabilities", None)
        use_system_prompt = bool(
            self._get_sp_param(
                sp,
                "use_system_prompt",
                capabilities.default_use_system_prompt if capabilities is not None else False,
            )
        )
        use_duration_template = bool(
            self._get_sp_param(
                sp,
                "use_duration_template",
                (task == "i2v") if capabilities is not None else False,
            )
        )
        use_resolution_template = bool(
            self._get_sp_param(
                sp,
                "use_resolution_template",
                capabilities.default_use_resolution_template if capabilities is not None else False,
            )
        )
        negative_metadata_mode = str(self._get_sp_param(sp, "negative_metadata_mode", "inverse"))
        system_prompt = self._get_sp_param(sp, "system_prompt", None)

        if isinstance(prompt_data, Mapping):
            cond_raw = prompt_ids_from_payload(prompt_data)
            uncond_raw = prompt_data.get("negative_prompt_ids")
            if cond_raw is not None:
                cond_ids = normalize_cosmos3_token_ids(cond_raw)
                if uncond_raw is not None:
                    uncond_ids = normalize_cosmos3_token_ids(uncond_raw)
                else:
                    _, formatted_neg = format_cosmos3_prompts(
                        "",
                        str(prompt_data.get("negative_prompt") or ""),
                        task=task,
                        height=height,
                        width=width,
                        num_frames=num_frames,
                        frame_rate=frame_rate,
                        use_duration_template=use_duration_template,
                        use_resolution_template=use_resolution_template,
                        negative_metadata_mode=negative_metadata_mode,
                    )
                    uncond_ids = tokenize_cosmos3_prompt(
                        self.tokenizer,
                        formatted_neg,
                        max_sequence_length=max_sequence_length,
                        use_system_prompt=use_system_prompt,
                        system_prompt=system_prompt,
                        is_t2i=(task == "t2i"),
                    )
                return cond_ids, uncond_ids
            raw_prompt = str(prompt_data.get("prompt") or "")
            raw_neg = str(prompt_data.get("negative_prompt") or "")
        else:
            raw_prompt = str(prompt_data or "")
            raw_neg = ""

        formatted_pos, formatted_neg = format_cosmos3_prompts(
            raw_prompt,
            raw_neg,
            task=task,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            use_duration_template=use_duration_template,
            use_resolution_template=use_resolution_template,
            negative_metadata_mode=negative_metadata_mode,
        )
        cond_ids = tokenize_cosmos3_prompt(
            self.tokenizer,
            formatted_pos,
            max_sequence_length=max_sequence_length,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
            is_t2i=(task == "t2i"),
        )
        uncond_ids = tokenize_cosmos3_prompt(
            self.tokenizer,
            formatted_neg,
            max_sequence_length=max_sequence_length,
            use_system_prompt=use_system_prompt,
            system_prompt=system_prompt,
            is_t2i=(task == "t2i"),
        )
        return cond_ids, uncond_ids

    @torch.no_grad()
    def forward(self, req: OmniDiffusionRequest | DiffusionRequestBatch) -> DiffusionOutput:
        """Generate one Cosmos3 T2I or I2V sample and return named artifacts plus RL payload."""
        if _is_dummy_request(req):
            return super().forward(req)

        prompts = getattr(req, "prompts", None)
        if prompts is not None:
            if len(prompts) != 1:
                raise ValueError(f"Cosmos3FlowGRPOPipeline requires B=1 requests, got {len(prompts)} prompts.")
            prompt_data = prompts[0]
        else:
            prompt_data = getattr(req, "prompt", "")

        sp = req.sampling_params
        extra_args = dict(getattr(sp, "extra_args", None) or {})
        additional_info = (prompt_data.get("additional_information") or {}) if isinstance(prompt_data, Mapping) else {}
        image_tensor = additional_info.get("preprocessed_image")
        video_tensor = additional_info.get("preprocessed_video")
        audio_tensor = additional_info.get("preprocessed_audio")

        task = resolve_cosmos3_task(
            self._get_sp_param(sp, "task", None),
            num_frames=int(getattr(sp, "num_frames", None) or 1),
            has_reference_image=image_tensor is not None,
        )
        validate_cosmos3_task_and_media(
            self._cosmos3_capabilities,
            task,
            num_images=1 if image_tensor is not None else 0,
            has_video=video_tensor is not None,
            has_audio=audio_tensor is not None,
        )
        is_i2v = task == "i2v"

        default_h = 640 if task == "t2i" else 480
        default_w = 640 if task == "t2i" else 832
        raw_height = int(sp.height or default_h)
        raw_width = int(sp.width or default_w)
        raw_frames = int(sp.num_frames or (1 if task == "t2i" else 5))
        height, width, num_frames = snap_cosmos3_geometry(raw_height, raw_width, raw_frames, task=task)
        frame_rate = float(self._get_sp_param(sp, "frame_rate", 24.0) or 24.0)
        num_inference_steps = int(sp.num_inference_steps or 10)
        guidance_scale = resolve_cosmos3_guidance_scale(
            {
                "guidance_scale": self._get_sp_param(sp, "guidance_scale", None),
                "true_cfg_scale": self._get_sp_param(sp, "true_cfg_scale", None),
            },
            default=1.0,
        )
        flow_shift = resolve_cosmos3_flow_shift(
            {
                "flow_shift": self._get_sp_param(sp, "flow_shift", None),
                "video_flow_shift": self._get_sp_param(sp, "video_flow_shift", None),
            },
            task=task,
        )
        has_explicit_interval = "guidance_interval" in extra_args or hasattr(sp, "guidance_interval")
        guidance_interval = resolve_cosmos3_guidance_interval(
            task,
            self._get_sp_param(sp, "guidance_interval", None),
            explicitly_set=has_explicit_interval,
        )
        max_sequence_length = int(self._get_sp_param(sp, "max_sequence_length", 512) or 512)

        cond_list, uncond_list = self._resolve_prompt_token_lists(
            prompt_data,
            task=task,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            max_sequence_length=max_sequence_length,
            sp=sp,
        )
        cond_ids = torch.tensor([cond_list], dtype=torch.long, device=self.device)
        cond_mask = torch.ones_like(cond_ids)
        uncond_ids = torch.tensor([uncond_list], dtype=torch.long, device=self.device)
        uncond_mask = torch.ones_like(uncond_ids)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        padded_cond_ids, padded_cond_mask = pad_token_ids_to_length(cond_list, max_sequence_length, pad_token_id=pad_id)
        padded_uncond_ids, padded_uncond_mask = pad_token_ids_to_length(
            uncond_list, max_sequence_length, pad_token_id=pad_id
        )

        generator = sp.generator
        seed = self._resolve_seed(sp, generator)
        if generator is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        if is_i2v:
            latents, velocity_mask, image_latent = self._prepare_latents_i2v(
                image_tensor, height, width, num_frames, generator
            )
        else:
            latents = self._prepare_latents(height, width, 1, generator)
            velocity_mask = None
            image_latent = None

        video_shape = (int(latents.shape[2]), int(latents.shape[3]), int(latents.shape[4]))
        shared_kwargs: dict[str, Any] = {"video_shape": video_shape, "fps": frame_rate}
        if velocity_mask is not None:
            shared_kwargs["noisy_frame_mask"] = velocity_mask

        noise_level = float(self._get_sp_param(sp, "noise_level", 0.0) or 0.0)
        sde_type = str(self._get_sp_param(sp, "sde_type", "cps" if is_i2v else "sde") or ("cps" if is_i2v else "sde"))
        sde_window_size = self._get_sp_param(sp, "sde_window_size", None)
        sde_window_range = self._get_sp_param(sp, "sde_window_range", None)
        sde_contiguous = bool(self._get_sp_param(sp, "sde_contiguous", True))
        record_logprobs = bool(self._get_sp_param(sp, "logprobs", False))

        window_seed = self._get_sp_param(sp, "sde_window_seed", None)
        global_steps = int(self._get_sp_param(sp, "global_steps", 1) or 1)
        resolved_window_seed = int(window_seed) + max(global_steps - 1, 0) if window_seed is not None else int(seed)
        selected_steps = (
            set(
                _select_sde_steps(
                    num_inference_steps,
                    sde_window_size=sde_window_size,
                    sde_window_range=sde_window_range,
                    sde_contiguous=sde_contiguous,
                    seed=resolved_window_seed,
                )
            )
            if noise_level > 0.0
            else set()
        )

        _, timesteps = configure_cosmos3_scheduler(
            self.sde_scheduler,
            num_inference_steps,
            flow_shift,
            device=self.device,
        )

        self._flow_grpo_trajectory = None
        try:
            final_latents = self.diffuse(
                latents=latents,
                timesteps=timesteps,
                cond_ids=cond_ids,
                cond_mask=cond_mask,
                uncond_ids=uncond_ids,
                uncond_mask=uncond_mask,
                guidance_scale=guidance_scale,
                shared_kwargs=shared_kwargs,
                image_latent=image_latent,
                guidance_interval=guidance_interval,
                scheduler=self.sde_scheduler,
                generator=generator,
                noise_level=noise_level,
                sde_type=sde_type,
                selected_steps=selected_steps,
                record_logprobs=record_logprobs,
            )
            trajectory = self._flow_grpo_trajectory
        finally:
            self._flow_grpo_trajectory = None

        output_type = extra_args.get("output_type", sp.output_type) or "image"
        modality = "video" if is_i2v else "image"
        requested = extra_args.get("requested_outputs")
        decode = wants_decoded_preview(output_type, sp, modality=modality, requested=requested)

        decoded_media: torch.Tensor | None = None
        if decode:
            decoded_5d = self._decode_latents(final_latents).detach().cpu().float()
            if is_i2v:
                decoded_media = decoded_5d.permute(0, 2, 1, 3, 4).contiguous()
            else:
                decoded_media = decoded_5d[:, :, 0, :, :].contiguous()

        rl_payload: dict[str, Any] | None = None
        if trajectory is not None:
            rl_payload = {
                "all_next_latents": trajectory["all_next_latents"],
                "cond_input_ids": padded_cond_ids,
                "cond_attention_mask": padded_cond_mask,
                "uncond_input_ids": padded_uncond_ids,
                "uncond_attention_mask": padded_uncond_mask,
            }
            if trajectory["condition_image_latents"] is not None:
                rl_payload["condition_image_latents"] = trajectory["condition_image_latents"]

        final_latents_cpu = final_latents.detach().cpu().float()
        base = rollout_output(
            media=decoded_media if decoded_media is not None else final_latents_cpu,
            media_key=modality,
            trajectory_latents=trajectory["trajectory_latents"] if trajectory is not None else None,
            trajectory_timesteps=trajectory["trajectory_timesteps"] if trajectory is not None else None,
            trajectory_log_probs=trajectory["trajectory_log_probs"] if trajectory is not None else None,
            rl=rl_payload,
            to_cpu=False,
        )
        request_id = getattr(req, "request_id", None) or (
            req.request_ids[0] if getattr(req, "request_ids", None) else "unknown"
        )
        return with_visual_artifacts(
            base,
            decoded=decoded_media,
            latents=final_latents_cpu,
            latent_layout="CTHW",
            output_type=output_type,
            context=f"pipeline={type(self).__name__}, request_id={request_id}",
            requested=requested,
            modality=modality,
            decoded_layout="TCHW" if is_i2v else "CHW",
            pixel_range="minus_one_one",
            fps=frame_rate if (is_i2v and decoded_media is not None) else None,
        )
