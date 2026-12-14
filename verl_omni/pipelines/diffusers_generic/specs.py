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

"""Per-model field maps and per-algorithm trajectory layouts for the diffusers ``__call__`` rollout.

A field map says which ``__call__`` kwarg carries the CFG scale, how one step's transformer calls are
laid out under CFG, which transformer kwargs are shipped to the trainer under which names, and how
agent-loop token ids become ``__call__`` prompt-embedding kwargs (through the existing verl-omni
prompt mixins). A trajectory layout says what the trainer adapter of one algorithm reads back.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from verl_omni.pipelines.flux_dance_grpo.vllm_omni_rollout_adapter import (
    FLUX_CLIP_TOKENS_KEY,
    FLUX_T5_TOKENS_KEY,
    FluxDanceGRPOPipelineWithLogProb,
)
from verl_omni.pipelines.flux_dance_grpo.vllm_omni_rollout_adapter import (
    extract_extra_prompt_ids as flux_extra_prompt_ids,
)
from verl_omni.pipelines.qwen_image_flow_grpo.common import QwenImageTokenIdPromptMixin
from verl_omni.pipelines.request_batch import collate_prompt_mask, collate_prompt_rows
from verl_omni.pipelines.sd3_flow_grpo.common import SD3_CLIP_TOKENS_KEY, SD3_T5_TOKENS_KEY, SD3TokenIdPromptMixin
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import (
    extract_extra_prompt_ids as sd3_extra_prompt_ids,
)

__all__ = [
    "FLOW_GRPO_LAYOUT",
    "FLUX_DANCE_GRPO_LAYOUT",
    "FLUX_SPEC",
    "QWEN_IMAGE_SPEC",
    "SD3_SPEC",
    "DiffusersRolloutSpec",
    "PipeView",
    "TrajectoryLayout",
    "negative_prompt_texts",
]


class PipeView:
    """Expose a diffusers pipeline's components, the device and ``od_config`` to the prompt mixins.

    Args:
        pipe: The loaded diffusers ``DiffusionPipeline``.
        device: Device the text encoders run on.
        od_config: vLLM-Omni diffusion config (the mixins read ``od_config.dtype``).
    """

    def __init__(self, pipe: nn.Module, device: torch.device, od_config: Any):
        self._pipe = pipe
        self.device = device
        self.od_config = od_config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipe, name)


#: ``(view, prompts, do_cfg, max_sequence_length) -> __call__ prompt kwargs``, or ``None`` when the requests
#: carry no token ids for this model (the text prompts are used then).
TokenIdEncoder = Callable[[PipeView, list, bool, int], dict[str, torch.Tensor] | None]


@dataclass(frozen=True)
class DiffusersRolloutSpec:
    """Per-model field map.

    Attributes:
        ship: Trainer ``prompt_embeddings`` name -> transformer forward kwarg of the cond call. The uncond
            call fills the same names with a ``negative_`` prefix. A missing ``prompt_embeds_mask`` becomes ones.
        cfg_layout: How one step's transformer calls carry CFG: one call on ``[uncond; cond]``, or two calls,
            cond first.
        encode_token_ids: Token-id prompt encoder.
        cfg_kwarg: ``__call__`` kwarg that holds the CFG scale; CFG runs when it is above 1. ``None``: no CFG.
        cfg_source: Sampling-params field the CFG scale is read from.
        cfg_default: CFG scale when the request leaves it unset.
        distilled_guidance_default: ``guidance_scale`` default of a guidance-distilled model (FLUX), read from
            ``sampling.guidance_scale`` when the request sets it.
        broadcast: Shipped names whose transformer kwarg has no batch axis (expanded to the batch).
        cfg_needs_negative: CFG runs only with negative embeddings (diffusers' ``do_true_cfg``). SD3 instead
            encodes an empty negative prompt itself.
        num_inference_steps: Denoising steps when the request leaves them unset.
        max_sequence_length: Text length when the request leaves it unset.
        same_noise_ids: ``prompts -> token ids per request`` that seed the initial noise, so one prompt's
            generations start from the same noise; ``None`` keeps the per-request generators.
    """

    ship: Mapping[str, str]
    cfg_layout: Literal["batched_uncond_first", "sequential_cond_first"]
    encode_token_ids: TokenIdEncoder
    cfg_kwarg: str | None = None
    cfg_source: Literal["guidance_scale", "true_cfg_scale"] = "guidance_scale"
    cfg_default: float = 1.0
    distilled_guidance_default: float | None = None
    broadcast: tuple[str, ...] = ()
    cfg_needs_negative: bool = True
    num_inference_steps: int = 28
    max_sequence_length: int = 512
    same_noise_ids: Callable[[list], list[list[int]] | None] | None = None


@dataclass(frozen=True)
class TrajectoryLayout:
    """What the trainer adapter of one (architecture, algorithm) reads back, and its rollout defaults.

    Attributes:
        trajectory: ``window``: ``all_latents`` is ``(B, W + 1, ...)`` and the trainer pairs ``latents[:, k]``
            with ``latents[:, k + 1]``. ``pairs``: ``all_latents`` and ``rl.all_next_latents`` are
            ``(B, T, ...)``, after DanceGRPO transition selection.
        sigmas: ``pipeline`` keeps the schedule the pipeline sets (the trainer's for SD3 and Qwen-Image).
            ``shifted`` passes ``sd3_time_shift(shift, linspace(1, 0, N + 1))[:N]`` to an identity-shift
            scheduler, as the trainer's ``build_scheduler`` does.
        noise_level: Default SDE noise level.
        sde_type: Default SDE type.
        default_window_range: ``sde_window_range`` when the request leaves it unset; ``None`` is all steps.
        full_window_end: End of every row's window when ``sde_window_size`` is unset, counted back from the
            number of steps (``1``: the last step is deterministic).
        default_shift: Time shift for ``shifted`` sigmas when the request leaves it unset.
        x0_preview: Decode the last step's ``x0`` prediction instead of the final latents.
    """

    trajectory: Literal["window", "pairs"]
    sigmas: Literal["pipeline", "shifted"]
    noise_level: float
    sde_type: str
    default_window_range: tuple[int, int] | None = (0, 5)
    full_window_end: int = 1
    default_shift: float = 3.0
    x0_preview: bool = False


FLOW_GRPO_LAYOUT = TrajectoryLayout(trajectory="window", sigmas="pipeline", noise_level=0.7, sde_type="sde")
# flux_dance_grpo/diffusers_training_adapter.py reads rl.all_next_latents and builds the shifted sigmas.
FLUX_DANCE_GRPO_LAYOUT = TrajectoryLayout(
    trajectory="pairs",
    sigmas="shifted",
    noise_level=1.0,
    sde_type="dance_sde",
    default_window_range=None,
    full_window_end=0,
    x0_preview=True,
)


def negative_prompt_texts(prompts: list) -> list[str] | None:
    """Each request's ``negative_prompt`` text (``""`` when unset), or ``None`` when no request sets one."""
    texts = ["" if isinstance(prompt, str) else (prompt.get("negative_prompt") or "") for prompt in prompts]
    return texts if any(texts) else None


class _SD3View(SD3TokenIdPromptMixin, PipeView):
    pass


class _QwenImageView(QwenImageTokenIdPromptMixin, PipeView):
    pass


def _sd3_encode(view: PipeView, prompts: list, do_cfg: bool, max_sequence_length: int) -> dict | None:
    ids = sd3_extra_prompt_ids(prompts)
    if ids is None:
        return None
    sd3 = _SD3View(view._pipe, view.device, view.od_config)
    kwargs = {}
    kwargs["prompt_embeds"], kwargs["pooled_prompt_embeds"] = sd3.encode_prompt_from_token_ids(
        clip_prompt_ids=ids[SD3_CLIP_TOKENS_KEY],
        t5_prompt_ids=ids[SD3_T5_TOKENS_KEY],
        max_sequence_length=max_sequence_length,
    )
    negative = sd3_extra_prompt_ids(prompts, key="negative_extra_prompt_ids") if do_cfg else None
    if negative is not None:
        kwargs["negative_prompt_embeds"], kwargs["negative_pooled_prompt_embeds"] = sd3.encode_prompt_from_token_ids(
            clip_prompt_ids=negative[SD3_CLIP_TOKENS_KEY],
            t5_prompt_ids=negative[SD3_T5_TOKENS_KEY],
            max_sequence_length=max_sequence_length,
        )
    elif do_cfg and (texts := negative_prompt_texts(prompts)) is not None:
        kwargs["negative_prompt"] = texts
    return kwargs


def _qwen_image_rows(view: PipeView, prompts: list, prefix: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    ids, lengths = collate_prompt_rows(prompts, (f"{prefix}prompt_ids",), None, device=view.device, field_name="ids")
    if ids is None:
        return None, None
    mask = collate_prompt_mask(
        prompts,
        (f"{prefix}prompt_mask",),
        None,
        device=view.device,
        field_name="mask",
        token_lengths=lengths,
        target_seq_len=max(lengths),
    )
    return ids, mask


def _qwen_image_encode(view: PipeView, prompts: list, do_cfg: bool, max_sequence_length: int) -> dict | None:
    ids, mask = _qwen_image_rows(view, prompts, "")
    if ids is None:
        return None
    qwen = _QwenImageView(view._pipe, view.device, view.od_config)
    kwargs = {}
    kwargs["prompt_embeds"], kwargs["prompt_embeds_mask"] = qwen.encode_prompt(
        ids, attention_mask=mask, max_sequence_length=max_sequence_length
    )
    negative_ids, negative_mask = _qwen_image_rows(view, prompts, "negative_") if do_cfg else (None, None)
    if negative_ids is not None:
        kwargs["negative_prompt_embeds"], kwargs["negative_prompt_embeds_mask"] = qwen.encode_prompt(
            negative_ids, attention_mask=negative_mask, max_sequence_length=max_sequence_length
        )
    elif do_cfg and (texts := negative_prompt_texts(prompts)) is not None:
        kwargs["negative_prompt"] = texts
    return kwargs


def _flux_encode(view: PipeView, prompts: list, do_cfg: bool, max_sequence_length: int) -> dict | None:
    ids = flux_extra_prompt_ids(prompts)
    if ids is None:
        return None
    prompt_embeds, pooled_prompt_embeds, _ = FluxDanceGRPOPipelineWithLogProb.encode_prompt_from_token_ids(
        view,
        clip_prompt_ids=ids[FLUX_CLIP_TOKENS_KEY],
        t5_prompt_ids=ids[FLUX_T5_TOKENS_KEY],
        max_sequence_length=max_sequence_length,
        num_images_per_prompt=1,
    )
    return {"prompt_embeds": prompt_embeds, "pooled_prompt_embeds": pooled_prompt_embeds}


def _flux_t5_ids(prompts: list) -> list[list[int]] | None:
    ids = flux_extra_prompt_ids(prompts)
    return None if ids is None else ids[FLUX_T5_TOKENS_KEY]


# diffusers pipeline_stable_diffusion_3.py: one transformer call on cat([uncond, cond]) per step.
SD3_SPEC = DiffusersRolloutSpec(
    ship={"prompt_embeds": "encoder_hidden_states", "pooled_prompt_embeds": "pooled_projections"},
    cfg_layout="batched_uncond_first",
    encode_token_ids=_sd3_encode,
    cfg_kwarg="guidance_scale",
    cfg_default=0.0,
    cfg_needs_negative=False,
    max_sequence_length=256,
)
# diffusers pipeline_qwenimage.py: cond call, then uncond call, then norm-rescaled true CFG.
QWEN_IMAGE_SPEC = DiffusersRolloutSpec(
    ship={"prompt_embeds": "encoder_hidden_states", "prompt_embeds_mask": "encoder_hidden_states_mask"},
    cfg_layout="sequential_cond_first",
    encode_token_ids=_qwen_image_encode,
    cfg_kwarg="true_cfg_scale",
    cfg_source="true_cfg_scale",
    cfg_default=4.0,
    num_inference_steps=50,
    max_sequence_length=1024,
)
# diffusers pipeline_flux.py: distilled guidance embedding, no true CFG (as the native DanceGRPO adapter).
FLUX_SPEC = DiffusersRolloutSpec(
    ship={
        "prompt_embeds": "encoder_hidden_states",
        "pooled_prompt_embeds": "pooled_projections",
        "text_ids": "txt_ids",
        "image_ids": "img_ids",
    },
    cfg_layout="sequential_cond_first",
    encode_token_ids=_flux_encode,
    distilled_guidance_default=3.5,
    broadcast=("text_ids", "image_ids"),
    num_inference_steps=16,
    same_noise_ids=_flux_t5_ids,
)
