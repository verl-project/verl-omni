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

"""FlowGRPO-family rollouts through a diffusers pipeline's own ``__call__`` on vLLM-Omni's diffusers backend.

The pipeline's ``__call__`` runs the denoise loop; :class:`TrajectoryScheduler`, swapped in as
``pipe.scheduler``, does the SDE step and records the trajectory, and a forward pre-hook on the
transformer records the prompt tensors it is called with. Each registered subclass names its field
map (:class:`DiffusersRolloutSpec`) and the trajectory layout its trainer adapter reads back.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from peft import LoraConfig
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import nn
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter import DiffusersAdapterPipeline
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from verl_omni.pipelines.diffusion_rollout_output import rollout_output, with_visual_artifacts
from verl_omni.pipelines.flux_dance_grpo.common import sd3_time_shift, select_dance_grpo_transitions
from verl_omni.pipelines.model_base import VllmOmniDiffusersPipelineBase
from verl_omni.pipelines.request_batch import (
    requested_outputs_for_batch,
    sample_per_sample_sde_windows,
    split_diffusion_output_by_request,
)
from verl_omni.pipelines.rollout_media import DiffusionIOSpec, MediaSpec
from verl_omni.pipelines.rollout_request import prompt_ids_from_payload
from verl_omni.pipelines.utils import seeded_or_entropy_generator
from verl_omni.pipelines.wan22_dance_grpo.common import seed_from_prompt_ids

from .scheduler import RolloutState, TrajectoryScheduler
from .specs import (
    FLOW_GRPO_LAYOUT,
    FLUX_DANCE_GRPO_LAYOUT,
    FLUX_SPEC,
    QWEN_IMAGE_SPEC,
    SD3_SPEC,
    DiffusersRolloutSpec,
    PipeView,
    TrajectoryLayout,
    negative_prompt_texts,
)

__all__ = [
    "DiffusersRolloutPipeline",
    "FluxDanceGRPODiffusersPipelineWithLogProb",
    "QwenImageDiffusersPipelineWithLogProb",
    "StableDiffusion3DiffusersPipelineWithLogProb",
]

_TRANSFORMER_PREFIX = "transformer."
_MODULE_NAMES = ("transformer", "vae", "text_encoder", "text_encoder_2", "text_encoder_3")
_LORA_ADAPTER = "default"


def _extra(extra_args: dict, key: str, default: Any) -> Any:
    value = extra_args.get(key)
    return default if value is None else value


def _strip_transformer_prefix(name: str, inner: str = "") -> str | None:
    if not name.startswith(_TRANSFORMER_PREFIX):
        return None
    return name[len(_TRANSFORMER_PREFIX) :].removeprefix(inner)


def _copy_checked(received: Iterable[tuple[str | None, str, torch.Tensor]], targets: dict[str, torch.Tensor]) -> None:
    """Copy ``(key, synced name, tensor)`` into ``targets[key]`` after checking every name and shape."""
    copies = []
    for key, name, tensor in received:
        target = targets.get(key) if key is not None else None
        if target is None:
            raise KeyError(f"Synced weight {name!r} has no matching transformer parameter.")
        if target.shape != tensor.shape:
            raise ValueError(f"Synced weight {name!r} has shape {tuple(tensor.shape)}, expected {tuple(target.shape)}.")
        copies.append((target, tensor))
    with torch.no_grad():
        for target, tensor in copies:
            target.copy_(tensor)


class DiffusersRolloutPipeline(DiffusersAdapterPipeline):
    """FlowGRPO-family rollout through a diffusers pipeline's ``__call__``.

    ``DiffusersAdapterPipeline`` loads the checkpoint with ``from_pretrained``; vLLM-Omni's server,
    sleep/wake and weight transfer are unchanged, and the denoiser is the diffusers transformer the
    trainer optimizes. Subclasses register per (architecture, algorithm) and set ``rollout_spec``,
    ``trajectory_layout`` and ``diffusion_io_spec``.
    """

    supports_request_batch = True
    rollout_spec: ClassVar[DiffusersRolloutSpec]
    trajectory_layout: ClassVar[TrajectoryLayout]
    diffusion_io_spec: ClassVar[DiffusionIOSpec]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__(od_config=od_config)
        self.device = get_local_device()
        self._lora_peft_config: dict[str, Any] | None = None
        DiffusersAdapterPipeline.load_weights(self)
        pipe = self._pipeline
        if not isinstance(pipe.scheduler, FlowMatchEulerDiscreteScheduler):
            raise NotImplementedError(
                f"{type(self).__name__} needs a FlowMatchEulerDiscreteScheduler checkpoint, got "
                f"{type(pipe.scheduler).__name__}."
            )
        # Registered as submodules so the loader's ``.to(device)`` and module discovery see them.
        for name in _MODULE_NAMES:
            module = getattr(pipe, name, None)
            if isinstance(module, nn.Module):
                setattr(self, name, module)
        # Identity shift for explicit shifted sigmas, as the trainer's build_scheduler.
        overrides = {"use_dynamic_shifting": False, "shift": 1.0} if self.trajectory_layout.sigmas == "shifted" else {}
        self.scheduler = TrajectoryScheduler.from_config(pipe.scheduler.config, **overrides)
        pipe.scheduler = self.scheduler
        self.vae_scale_factor = pipe.vae_scale_factor
        self.default_sample_size = pipe.default_sample_size

    @torch.no_grad()
    def forward(self, req: OmniDiffusionRequest | DiffusionRequestBatch) -> DiffusionOutput | list[DiffusionOutput]:
        """Generate images and the FlowGRPO trajectory for one request or a packed batch.

        Args:
            req: One request, or a batch whose requests share sampling params.

        Returns:
            One output per request, with ``trajectory_latents`` / ``trajectory_log_probs`` /
            ``trajectory_timesteps`` and the shipped ``prompt_embeddings``.

        Raises:
            NotImplementedError: If ``num_outputs_per_prompt`` is above 1.
            ValueError: If requests carry token ids but no prompt this model can encode.
        """
        batch = req if isinstance(req, DiffusionRequestBatch) else DiffusionRequestBatch(requests=[req])
        outputs = self._rollout(batch)
        return outputs if isinstance(req, DiffusionRequestBatch) else outputs[0]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Copy synced transformer weights in place.

        Every pair is checked before any tensor is copied, so a bad bucket leaves the weights unchanged.
        Once :meth:`load_lora_tensors` has added the adapter, a wrapped linear's base weight still takes
        its plain name.

        Args:
            weights: ``(name, tensor)`` pairs named ``transformer.<diffusers parameter name>``,
                as the trainer exports them.

        Raises:
            KeyError: If a name is not a parameter or buffer of the transformer.
            ValueError: If a tensor's shape does not match its parameter.
        """
        adapter = {id(param) for param in self._lora_parameters().values()}
        targets = {
            name.replace(".base_layer.", "."): tensor
            for name, tensor in (*self.transformer.named_parameters(), *self.transformer.named_buffers())
            if id(tensor) not in adapter
        }
        _copy_checked(((_strip_transformer_prefix(name), name, tensor) for name, tensor in weights), targets)

    def load_lora_tensors(self, peft_config: dict[str, Any], weights: dict[str, torch.Tensor]) -> None:
        """Hold the actor's LoRA adapter unmerged on the transformer, the way the trainer runs it.

        vLLM-Omni's LoRA manager wraps only its own linear layers, so the weight sync hands the adapter
        here instead of to ``add_lora``. The first call adds a PEFT adapter built from ``peft_config``
        through ``add_adapter`` and moves it to the base layers' device and dtype, as the trainer's LoRA
        setup does (peft keeps a bf16 model's adapter in fp32). The adapter is added without its
        initializer: every tensor is overwritten, and an init such as PiSSA would rewrite the synced base
        weights. Every call copies the synced tensors in place, all checked before any is copied; a first
        sync that fails the check removes the adapter again.

        Args:
            peft_config: The actor adapter's ``LoraConfig`` as a dict.
            weights: Every adapter tensor, named ``transformer.<module>.lora_A.weight`` or
                ``transformer.<module>.lora_B.weight`` (a ``base_model.model.`` after the prefix is accepted).

        Raises:
            NotImplementedError: If the adapter is DoRA or trains base-layer biases.
            ValueError: If ``peft_config`` differs from the adapter already added, a tensor is missing,
                or a shape does not match.
            KeyError: If a name is not a LoRA tensor of the transformer.
        """
        first_sync = self._lora_peft_config is None
        if first_sync:
            if peft_config.get("use_dora") or peft_config.get("bias", "none") != "none":
                raise NotImplementedError(
                    "The diffusers-backend rollout holds plain LoRA adapters only, not DoRA or trained base-layer "
                    "biases. Set actor_rollout_ref.model.lora.merge=True to sync merged weights instead."
                )
            config_fields = {field.name for field in dataclasses.fields(LoraConfig) if field.init}
            config = {key: value for key, value in peft_config.items() if key in config_fields}
            self.transformer.add_adapter(
                LoraConfig(**{**config, "init_lora_weights": False}), adapter_name=_LORA_ADAPTER
            )
            # add_adapter builds its modules in training mode, which would leave a nonzero lora_dropout active.
            self.transformer.eval()
            for module in self.transformer.modules():
                base = next(module.get_base_layer().parameters(), None) if isinstance(module, BaseTunerLayer) else None
                if base is not None:
                    for name, param in module.named_parameters():
                        if not name.startswith("base_layer."):
                            param.data = param.data.to(device=base.device, dtype=base.dtype)
            self._lora_peft_config = dict(peft_config)
        elif peft_config != self._lora_peft_config:
            raise ValueError("The synced LoRA peft_config differs from the adapter loaded on the rollout transformer.")
        targets = self._lora_parameters()
        received = [
            (_strip_transformer_prefix(name, inner="base_model.model."), name, tensor)
            for name, tensor in weights.items()
        ]
        try:
            missing = sorted(targets.keys() - {key for key, _, _ in received})
            if missing:
                raise ValueError(f"LoRA sync left {len(missing)} adapter tensors unset, e.g. {missing[:3]}.")
            _copy_checked(received, targets)
        except (KeyError, ValueError):
            if first_sync:
                # The adapter was added uninitialized for this sync; leave the base model as it was.
                self.transformer.delete_adapters(_LORA_ADAPTER)
                self._lora_peft_config = None
            raise

    def _lora_parameters(self) -> dict[str, nn.Parameter]:
        """The adapter's parameters, keyed by their name in a PEFT checkpoint (adapter name dropped)."""
        if self._lora_peft_config is None:
            return {}
        params = {}
        for name, param in self.transformer.named_parameters():
            parts = name.split(".")
            if _LORA_ADAPTER in parts:
                parts.remove(_LORA_ADAPTER)
                params[".".join(parts)] = param
        return params

    def _rollout(self, batch: DiffusionRequestBatch) -> list[DiffusionOutput]:
        sampling = batch.sampling_params_list[0]
        cfg_kwargs, do_cfg = self._cfg_kwargs(sampling)
        max_sequence_length = sampling.max_sequence_length or self.rollout_spec.max_sequence_length
        warmup = all(request.request_id == DUMMY_DIFFUSION_REQUEST_ID for request in batch.requests)
        prompt_kwargs = None if warmup else self._prompt_kwargs(batch.prompts or [], do_cfg, max_sequence_length)
        if prompt_kwargs is None:
            return [DiffusionOutput(output=None) for _ in range(batch.num_reqs)]
        if (
            do_cfg
            and self.rollout_spec.cfg_needs_negative
            and not any(k.startswith("negative_") for k in prompt_kwargs)
        ):
            do_cfg = False  # diffusers' do_true_cfg needs a negative prompt
        if sampling.num_outputs_per_prompt > 1:
            raise NotImplementedError(f"{type(self).__name__} supports num_outputs_per_prompt=1 only.")

        generators = self._request_generators(batch)
        output_type = sampling.output_type or (sampling.extra_args or {}).get("output_type") or "image"
        requested = requested_outputs_for_batch(batch)
        decode = output_type != "latent" or "image_preview" in requested
        num_steps = sampling.num_inference_steps or self.rollout_spec.num_inference_steps
        call = {
            "height": sampling.height or self.default_sample_size * self.vae_scale_factor,
            "width": sampling.width or self.default_sample_size * self.vae_scale_factor,
            "num_inference_steps": num_steps,
            "max_sequence_length": max_sequence_length,
            "generator": self._initial_generators(sampling, batch.prompts or [], generators),
            "output_type": "pt" if decode else "latent",
            "return_dict": False,
            **cfg_kwargs,
            **prompt_kwargs,
        }
        if self.trajectory_layout.sigmas == "shifted":
            call["sigmas"] = self._shifted_sigmas(sampling, num_steps)
        media, calls, state = self._call_pipeline(call, self._rollout_state(sampling, generators))

        result, latents = self._rollout_output(sampling, state, calls, do_cfg, generators)
        result = with_visual_artifacts(
            result,
            decoded=media.float() if decode else None,
            latents=latents,
            latent_layout=self.diffusion_io_spec.artifacts["image_latent"].layout,
            output_type=output_type,
            pixel_range="zero_one",
            context=f"pipeline={type(self).__name__}, request_id={batch.request_ids}",
            requested=requested,
        )
        return split_diffusion_output_by_request(result, batch, num_outputs_per_prompt=1)

    def _cfg_kwargs(self, sampling: Any) -> tuple[dict[str, Any], bool]:
        spec = self.rollout_spec
        kwargs: dict[str, Any] = {}
        do_cfg = False
        if spec.cfg_kwarg is not None:
            if spec.cfg_source == "guidance_scale":
                scale = sampling.guidance_scale if sampling.guidance_scale_provided else spec.cfg_default
            elif spec.cfg_source == "true_cfg_scale":
                scale = spec.cfg_default if sampling.true_cfg_scale is None else sampling.true_cfg_scale
            else:
                raise ValueError(f"Unknown cfg_source {spec.cfg_source!r}")
            kwargs[spec.cfg_kwarg] = scale
            do_cfg = scale > 1
        if spec.distilled_guidance_default is not None:
            provided = sampling.guidance_scale_provided
            kwargs["guidance_scale"] = sampling.guidance_scale if provided else spec.distilled_guidance_default
        return kwargs, do_cfg

    def _prompt_kwargs(self, prompts: list, do_cfg: bool, max_sequence_length: int) -> dict[str, Any] | None:
        """Return ``__call__`` prompt kwargs: token-id embeddings when the requests carry them, else text."""
        view = PipeView(self._pipeline, self.device, self.od_config)
        kwargs = self.rollout_spec.encode_token_ids(view, prompts, do_cfg, max_sequence_length)
        if kwargs is not None:
            return kwargs
        texts = [prompt if isinstance(prompt, str) else (prompt.get("prompt") or "") for prompt in prompts]
        if not any(texts):
            if any(isinstance(prompt, dict) and prompt_ids_from_payload(prompt) is not None for prompt in prompts):
                raise ValueError(
                    f"{type(self).__name__} received prompt ids without text or per-text-encoder ids. "
                    "Configure actor_rollout_ref.model.extra_tokenizers for this model."
                )
            return None
        text_kwargs: dict[str, Any] = {"prompt": texts}
        if do_cfg and (negative := negative_prompt_texts(prompts)) is not None:
            text_kwargs["negative_prompt"] = negative
        return text_kwargs

    def _request_generators(self, batch: DiffusionRequestBatch) -> list[torch.Generator]:
        for request in batch.requests:
            params = request.sampling_params
            if params.generator is None:
                params.generator = seeded_or_entropy_generator(params.seed, self.device)
        return batch.collate_request_generators(1, None)

    def _initial_generators(
        self, sampling: Any, prompts: list, generators: list[torch.Generator]
    ) -> list[torch.Generator]:
        """Return the initial-noise generators; the SDE noise keeps the per-request ``generators``."""
        same_noise_ids = self.rollout_spec.same_noise_ids
        token_ids = same_noise_ids(prompts) if same_noise_ids is not None else None
        if token_ids is None:
            return generators
        # One prompt's generations start from the same noise, as the native DanceGRPO adapter.
        steps = (sampling.extra_args or {}).get("global_steps")
        return [torch.Generator(device=self.device).manual_seed(seed_from_prompt_ids(row, steps)) for row in token_ids]

    def _shifted_sigmas(self, sampling: Any, num_steps: int) -> np.ndarray:
        shift = float(_extra(sampling.extra_args or {}, "shift", self.trajectory_layout.default_shift))
        sigmas = sd3_time_shift(shift, torch.from_numpy(np.linspace(1.0, 0.0, num_steps + 1)).float())
        return sigmas[:num_steps].numpy()

    def _rollout_state(self, sampling: Any, generators: list[torch.Generator]) -> RolloutState:
        extra = sampling.extra_args or {}
        layout = self.trajectory_layout
        strategy = _extra(extra, "timestep_sample_strategy", "random_subset")
        if layout.trajectory == "pairs" and strategy == "random_subset" and extra.get("sde_window_size") is not None:
            raise ValueError("random_subset requires the full trajectory; unset sde_window_size")
        return RolloutState(
            noise_level=float(_extra(extra, "noise_level", layout.noise_level)),
            sde_type=_extra(extra, "sde_type", layout.sde_type),
            # DanceGRPO's transition selection needs them; the native adapter always computes them too.
            logprobs=layout.trajectory == "pairs" or bool(_extra(extra, "logprobs", True)),
            generator=generators,
            sample_windows=functools.partial(self._sample_windows, extra, generators),
            x0_at_last_step=layout.x0_preview,
        )

    def _sample_windows(
        self, extra: dict, generators: list[torch.Generator], num_timesteps: int, batch_size: int
    ) -> list[tuple[int, int]]:
        size = extra.get("sde_window_size")
        if size is None:
            return [(0, num_timesteps - self.trajectory_layout.full_window_end)] * batch_size
        window_range = _extra(extra, "sde_window_range", self.trajectory_layout.default_window_range)
        if isinstance(window_range, str):
            window_range = ast.literal_eval(window_range)
        if window_range is None:
            window_range = (0, num_timesteps)
        if len(window_range) != 2:
            raise ValueError(f"sde_window_range must contain exactly [start, end], got {window_range!r}")
        start, end = int(window_range[0]), min(int(window_range[1]), num_timesteps)
        if end - start < int(size):
            raise ValueError(
                f"sde_window_range {list(window_range)} has no {size}-step window within {num_timesteps} steps"
            )
        return sample_per_sample_sde_windows(
            sde_window_size=int(size),
            sde_window_range=(start, end),
            num_timesteps=num_timesteps,
            batch_size=batch_size,
            generator=generators,
            device=self.device,
        )

    def _call_pipeline(self, call: dict[str, Any], state: RolloutState) -> tuple[Any, list[dict], RolloutState]:
        """Run ``__call__`` with the trajectory scheduler recording; return media, transformer kwargs, state."""
        calls: list[dict] = []
        dtype = self.transformer.dtype

        def record_call(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict] | None:
            if len(calls) < 2:
                calls.append(dict(kwargs))
            # The trainer's FSDP2 module casts floating inputs to its param dtype (cast_forward_inputs=True).
            cast = {
                key: value.to(dtype)
                for key, value in kwargs.items()
                if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != dtype
            }
            return (args, {**kwargs, **cast}) if cast else None

        handle = self.transformer.register_forward_pre_hook(record_call, with_kwargs=True)
        self.scheduler.begin_rollout(state)
        try:
            media = self._pipeline(**call)[0]
        finally:
            handle.remove()
            state = self.scheduler.end_rollout()
        if state.steps_taken != len(self.scheduler.timesteps):
            raise RuntimeError(f"Scheduler ran {state.steps_taken} of {len(self.scheduler.timesteps)} steps.")
        return media, calls, state

    def _rollout_output(
        self, sampling: Any, state: RolloutState, calls: list[dict], do_cfg: bool, generators: list[torch.Generator]
    ) -> tuple[DiffusionOutput, torch.Tensor]:
        """Build the rollout output and return it with the latents behind the preview."""
        rows = state.records
        if any(not row for row in rows):
            raise RuntimeError("A row recorded no SDE step.")
        timesteps = torch.stack([torch.stack([record[0] for record in row]) for row in rows])
        log_probs = (
            torch.stack([torch.stack([record[3] for record in row]) for row in rows]) if state.logprobs else None
        )
        embeddings = self._shipped_embeddings(calls, do_cfg, len(rows))
        if self.trajectory_layout.trajectory == "window":
            latents = torch.stack([torch.stack([row[0][1]] + [record[2] for record in row]) for row in rows])
            result = rollout_output(
                media=None,
                trajectory_latents=latents,
                trajectory_log_probs=log_probs,
                trajectory_timesteps=timesteps,
                prompt_embeddings=embeddings,
            )
            return result, state.final_latents
        extra = sampling.extra_args or {}
        current, next_latents, timesteps, log_probs = select_dance_grpo_transitions(
            torch.stack([torch.stack([record[1] for record in row]) for row in rows]),
            torch.stack([torch.stack([record[2] for record in row]) for row in rows]),
            timesteps,
            log_probs,
            strategy=_extra(extra, "timestep_sample_strategy", "random_subset"),
            fraction=float(_extra(extra, "timestep_fraction", 0.6)),
            drop_last=bool(_extra(extra, "drop_last_transition", True)),
            generator=generators,
        )
        result = rollout_output(
            media=None,
            trajectory_latents=current,
            trajectory_log_probs=log_probs,
            trajectory_timesteps=timesteps,
            prompt_embeddings=embeddings,
            rl={"all_next_latents": next_latents},
        )
        return result, state.last_x0

    def _cfg_branches(self, calls: list[dict], do_cfg: bool, batch_size: int) -> dict[str, dict]:
        """Split the first step's transformer kwargs into ``{"": cond, "negative_": uncond}``."""
        if not calls:
            raise RuntimeError("The transformer was never called.")
        if not do_cfg:
            return {"": calls[0]}
        if self.rollout_spec.cfg_layout == "sequential_cond_first":
            if len(calls) < 2:
                raise RuntimeError("Expected a cond and an uncond transformer call under CFG.")
            return {"": calls[0], "negative_": calls[1]}
        branches: dict[str, dict] = {"": {}, "negative_": {}}
        for key, value in calls[0].items():
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 2 * batch_size:
                branches["negative_"][key], branches[""][key] = value.chunk(2)
            else:
                branches["negative_"][key] = branches[""][key] = value
        return branches

    def _shipped_embeddings(self, calls: list[dict], do_cfg: bool, batch_size: int) -> dict[str, Any]:
        """Return the prompt tensors the transformer saw at the first step, under the trainer's names."""
        spec = self.rollout_spec
        shipped: dict[str, Any] = {}
        for prefix, kwargs in self._cfg_branches(calls, do_cfg, batch_size).items():
            for name, key in spec.ship.items():
                value = kwargs.get(key)
                if name in spec.broadcast:
                    value = value.unsqueeze(0).expand(batch_size, *value.shape)
                shipped[prefix + name] = value
            if shipped.get(prefix + "prompt_embeds_mask") is None:  # diffusers drops all-ones masks
                embeds = shipped[prefix + "prompt_embeds"]
                shipped[prefix + "prompt_embeds_mask"] = torch.ones(
                    embeds.shape[:2], dtype=torch.int64, device=embeds.device
                )
        if not do_cfg:
            for name in [*spec.ship, "prompt_embeds_mask"]:
                shipped.setdefault("negative_" + name, None)
        return shipped


_IMAGE_PREVIEW = MediaSpec("image", "decoded", "CHW")


@VllmOmniDiffusersPipelineBase.register("StableDiffusion3Pipeline", algorithm="flow_grpo")
class StableDiffusion3DiffusersPipelineWithLogProb(DiffusersRolloutPipeline):
    """SD3.5 FlowGRPO rollout through diffusers ``StableDiffusion3Pipeline.__call__``."""

    supports_request_batch = True
    rollout_spec = SD3_SPEC
    trajectory_layout = FLOW_GRPO_LAYOUT
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={"image_preview": _IMAGE_PREVIEW, "image_latent": MediaSpec("image", "latent", "CHW")}
    )


@VllmOmniDiffusersPipelineBase.register("QwenImagePipeline", algorithm="flow_grpo")
class QwenImageDiffusersPipelineWithLogProb(DiffusersRolloutPipeline):
    """Qwen-Image FlowGRPO rollout through diffusers ``QwenImagePipeline.__call__``."""

    supports_request_batch = True
    rollout_spec = QWEN_IMAGE_SPEC
    trajectory_layout = FLOW_GRPO_LAYOUT
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={"image_preview": _IMAGE_PREVIEW, "image_latent": MediaSpec("image", "latent", "LC")}
    )


@VllmOmniDiffusersPipelineBase.register("FluxPipeline", algorithm="dance_grpo")
class FluxDanceGRPODiffusersPipelineWithLogProb(DiffusersRolloutPipeline):
    """FLUX.1 DanceGRPO rollout through diffusers ``FluxPipeline.__call__``; the preview decodes ``x0``."""

    supports_request_batch = True
    rollout_spec = FLUX_SPEC
    trajectory_layout = FLUX_DANCE_GRPO_LAYOUT
    diffusion_io_spec = DiffusionIOSpec(
        artifacts={"image_preview": _IMAGE_PREVIEW, "image_latent": MediaSpec("image", "latent", "LC")}
    )
