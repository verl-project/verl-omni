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

import functools
import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch
from diffusers import ModelMixin, SchedulerMixin
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.workers.config import DiffusionModelConfig

if TYPE_CHECKING:
    from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan
    from verl_omni.utils.duplex.replay_payload import DuplexReplay
    from verl_omni.utils.duplex.trajectory import DuplexTrajectory
    from verl_omni.workers.config import OmniModelConfig

logger = logging.getLogger(__name__)


class DiffusionModelBase(ABC):
    """Abstract base class for diffusion model training helpers.

    Different diffusion models have very different forward / sampling logic.
    Subclass this ABC and implement the three abstract methods to plug your
    model into the verl training loop.

    To register, decorate your subclass with
    ``@DiffusionModelBase.register("name", algorithm="...")``. The *name* must match the
    ``_class_name`` value in the pipeline's ``model_index.json`` (which is
    auto-detected into ``DiffusionModelConfig.architecture``). The *algorithm*
    must match ``DiffusionModelConfig.algorithm``.

    Example::

        @DiffusionModelBase.register("QwenImagePipeline", algorithm="flow_grpo")
        class QwenImage(DiffusionModelBase):
            ...
    """

    _registry: dict[tuple[str, str], type["DiffusionModelBase"]] = {}

    @classmethod
    def register(cls, architecture: str, algorithm: str):
        """Class decorator that registers a subclass for ``(architecture, algorithm)``."""

        def decorator(subclass: type["DiffusionModelBase"]) -> type["DiffusionModelBase"]:
            cls._registry[(architecture, algorithm)] = subclass
            return subclass

        return decorator

    @classmethod
    def get_class(cls, model_config: DiffusionModelConfig) -> type["DiffusionModelBase"]:
        """Return the registered subclass for ``(architecture, algorithm)``."""
        return cls.get_class_by_name(model_config.architecture, model_config.algorithm, model_config.external_lib)

    @classmethod
    def peek_class(cls, architecture: str, algorithm: str) -> Optional[type["DiffusionModelBase"]]:
        """Return the registered adapter for ``(architecture, algorithm)`` or ``None`` (non-fatal)."""
        return cls._registry.get((architecture, algorithm))

    @classmethod
    def get_class_by_name(
        cls,
        architecture: str,
        algorithm: str,
        external_lib: Optional[str] = None,
    ) -> type["DiffusionModelBase"]:
        """Resolve an adapter before a full ``DiffusionModelConfig`` exists."""
        key = (architecture, algorithm)
        if external_lib is not None:
            from verl.utils.misc.import_utils import import_external_libs

            import_external_libs(external_lib)
        try:
            return cls._registry[key]
        except KeyError:
            registered = sorted(cls._registry.keys())
            raise NotImplementedError(
                f"No diffusion model registered for (architecture={architecture!r}, "
                f"algorithm={algorithm!r}). Registered: {registered}. "
                f"Set ``external_lib`` in DiffusionModelConfig to load your implementation."
            ) from None

    @staticmethod
    def _flow_time(micro_batch, step, scheduler):
        timestep = micro_batch["train_timesteps"][:, step]
        scale = getattr(scheduler.config, "num_train_timesteps", None)
        if scale is None:
            raise ValueError(
                "Converting `train_timesteps` to flow time requires "
                f"scheduler.config.num_train_timesteps, but {type(scheduler).__name__} does not define it."
            )
        tu.assign_non_tensor(micro_batch, num_train_timesteps=int(scale))
        return timestep, timestep.float() / float(scale)

    @staticmethod
    def _noise_latents(micro_batch, clean_key, noise_key, step, time):
        x0 = micro_batch[clean_key]
        t = time.view(-1, *([1] * (x0.ndim - 1)))
        noise = micro_batch.get(noise_key, None)
        if noise is None:
            noise = torch.randn_like(x0.float())
        elif noise.ndim == x0.ndim + 1:
            noise = noise[:, step]
        return {"x0": x0, "xt": (1.0 - t) * x0 + t * noise, "t_expanded": t}

    # Adapter used for the detached loss-reference prediction.
    old_policy_adapter: str = "old"

    # Whether the loss consumes the adapter-disabled ``ref_forward_prediction``; ``False`` skips that forward.
    uses_reference_prediction: bool = True

    @classmethod
    def forward_reference(cls, module, model_config, model_inputs, negative_model_inputs):
        """Forward for the adapter-disabled pretrained reference."""
        return cls.forward(module, model_config, model_inputs, negative_model_inputs)

    @classmethod
    def forward_backward_batch(
        cls, engine: Any, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> Any:
        """Optional custom actor update; return ``None`` to use the engine default."""
        return None

    @classmethod
    def configure_optimizers(cls, engine: Any) -> None:
        """Optionally replace the primary optimizer after the engine builds it."""
        return None

    @classmethod
    def after_optimizer_step(cls, engine: Any, data: TensorDict) -> None:
        """Optional hook that runs after the primary optimizer step succeeds."""
        return None

    @classmethod
    def validate_engine_config(cls, engine_config) -> None:
        """Validate adapter requirements before engine initialization."""
        return

    @classmethod
    def configure_gradient_checkpointing(cls, module, engine_config) -> None:
        """Enable standard checkpointing unless the NFT adapter overrides it."""
        module.enable_gradient_checkpointing()

    @classmethod
    def prepare_training_inputs(
        cls, micro_batch: TensorDict, step: int, scheduler
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Prepare the default NFT noising context using the scheduler's timestep scale."""
        timestep, time = cls._flow_time(micro_batch, step, scheduler)
        context = cls._noise_latents(micro_batch, "latents_clean", "forward_noise", step, time)
        return context["xt"], timestep, context

    @staticmethod
    def prepare_model_outputs(predictions: dict, loss_context: dict) -> dict:
        """Combine policy predictions with algorithm-owned loss context."""
        return {**loss_context, **predictions}

    @staticmethod
    def prepare_loss_inputs(micro_batch: TensorDict, step: int) -> dict:
        """Slice per-timestep fields and retain per-sample group metadata."""
        inputs = {
            key: micro_batch[key][:, step]
            for key in ("reward_prob", "advantages")
            if micro_batch.get(key, None) is not None
        }
        inputs.update(
            {key: micro_batch[key] for key in ("group_index", "group_size") if micro_batch.get(key, None) is not None}
        )
        return inputs

    @classmethod
    def build_module(cls, model_config: DiffusionModelConfig, torch_dtype: torch.dtype) -> Optional[torch.nn.Module]:
        """Load the model without ``diffusers.AutoModel``.

        Return ``None`` to use the default ``AutoModel`` path.
        Override this for models that diffusers cannot load.
        """
        return None

    @classmethod
    def fsdp2_load_plan(cls, model_config: DiffusionModelConfig) -> Optional["FSDP2LoadPlan"]:
        """Opt into checkpoint loading after FSDP2 has sharded the meta model.

        Return a plan that builds the model in its checkpoint dtypes and loads
        local state after LoRA injection and sharding. The default keeps the
        regular model loading path.
        """
        return None

    @classmethod
    def diffusers_model_class(cls, model_config: DiffusionModelConfig):
        """Optionally select a concrete Diffusers class for the standard FSDP loader."""
        return None

    @classmethod
    def configure_train_mode(cls, module: torch.nn.Module) -> None:
        """Hook called after ``module.train()`` for architecture-specific overrides."""
        return

    @classmethod
    def preserve_fp32_modules(cls) -> bool:
        """Whether to preserve diffusers ``_keep_in_fp32_modules`` during model loading.

        Models whose FSDP wrapping units contain both fp32 and reduced-precision
        parameters should override this and return ``False``.
        """
        return True

    @classmethod
    def fsdp_cast_forward_inputs(cls) -> bool:
        """Whether FSDP mixed precision casts root forward inputs to ``param_dtype``.

        Adapters that must preserve exact ``float32`` scalar or timestep inputs
        (such as fractional FlowMatch timesteps) should override this to return
        ``False`` and cast floating activations explicitly in
        :meth:`prepare_model_inputs`.
        """
        return True

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config) -> list[str]:
        """Submodule name components to leave unsharded under FSDP2 (default: none).

        FSDP2 only — under ``strategy=fsdp`` the engine raises when a
        non-empty list is declared. Declare a subtree whose forward is
        skipped for some micro-batches: unsharded forwards emit no
        collectives, so the skip cannot desync ranks. Ignored parameters
        must stay frozen — FSDP2 does not synchronize their gradients.
        """
        return []

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        """Validate LoRA settings; default no-op. Override for rollout-sync-constrained models."""
        return

    @classmethod
    def veomni_export_fp32_module_names(cls, transformer: torch.nn.Module) -> set[str]:
        """Return exact base module paths for FP32 rollout export before key remapping.

        By default, select the types VeOmni excludes from mixed precision. Each
        path covers only tensors owned directly by that module. Override this
        hook when rollout needs a different selection, or return an empty set
        to disable module-level FP32 exceptions. Full-model and LoRA base
        exports always preserve persistent FP32 buffers.
        """
        get_ignored = getattr(transformer, "get_ignore_modules_in_mixed_precision", None)
        ignored_types = get_ignored() if get_ignored is not None else None
        if not ignored_types:
            return set()
        return {name for name, layer in transformer.named_modules() if isinstance(layer, ignored_types)}

    @classmethod
    def veomni_export_weight_keys(
        cls, params: dict[str, torch.Tensor], module: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Map VeOmni base and adapter keys into the rollout checkpoint namespace."""
        from verl.utils.tensor.model import convert_weight_keys

        return convert_weight_keys(params, module)

    @classmethod
    def configure_veomni_lora(cls, transformer: torch.nn.Module) -> None:
        """Adapt the base transformer after VeOmni inserts LoRA layers, before parallelization."""
        return

    @classmethod
    def prepare_processor_files(cls, model_path: str) -> Optional[str]:
        """Prepare model-specific processor files before ``hf_processor()`` loads them.

        Override this when a model ships a ``processor`` directory that needs
        adapter-owned config fixes before Hugging Face can load it. Return an
        alternate processor path when the model directory should not be
        modified in place.
        """
        return None

    @classmethod
    def get_optimizer_param_groups(
        cls, module: torch.nn.Module, model_config: DiffusionModelConfig
    ) -> Optional[list[dict[str, Any]]]:
        """Return optimizer groups for the wrapped FSDP module, or None to use all parameters."""
        return None

    @classmethod
    def configure_trainable_params(
        cls,
        module: torch.nn.Module,
        model_config: DiffusionModelConfig,
    ) -> None:
        """Hook called after module build to set ``requires_grad`` on trainable params.

        Args:
            module: The loaded model module (pre-FSDP).
            model_config: The ``DiffusionModelConfig``.
        """
        return

    @classmethod
    @abstractmethod
    def build_scheduler(cls, model_config: DiffusionModelConfig) -> SchedulerMixin:
        """Build and configure the diffusion scheduler for this model.
        The returned scheduler should have timesteps and sigmas already set.

        Args:
            model_config (DiffusionModelConfig): the configuration of the diffusion model.
        """
        pass

    @classmethod
    @abstractmethod
    def set_timesteps(cls, scheduler: SchedulerMixin, model_config: DiffusionModelConfig, device: str):
        """Set timesteps and sigmas on the scheduler and move them to *device*.

        Args:
            scheduler (SchedulerMixin): the scheduler used for the diffusion process.
            model_config (DiffusionModelConfig): the configuration of the diffusion model.
            device (str): the device to move the timesteps and sigmas to.
        """
        pass

    @classmethod
    @abstractmethod
    def prepare_model_inputs(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_prompt_embeds_mask: torch.Tensor,
        micro_batch: TensorDict,
        step: int,
    ) -> tuple[dict, Optional[dict]]:
        """Build architecture-specific inputs for a model forward.
        For reverse-trajectory algorithms, ``latents`` and ``timesteps`` usually
        contain the full rollout trajectory and ``step`` selects the current
        slice. For forward-process objectives, callers may pass an already
        selected/noised latent and timestep directly.
        The caller is responsible for universal pre-processing (common tensor extraction
        and nested-embed unpadding) before invoking this method.

        Args:
            module (ModelMixin): the diffusion transformer module.
            model_config (DiffusionModelConfig): the configuration of the diffusion model.
            latents (torch.Tensor): latent tensor from the micro-batch; either a full trajectory
                of shape (B, T, ...) or a selected/noised latent of shape (B, ...).
            timesteps (torch.Tensor): timestep tensor from the micro-batch; either a full
                trajectory of shape (B, T) or a selected timestep of shape (B,).
            prompt_embeds: dense prompt embeddings of shape (B, L, D), or None for models
                that use other conditioning inputs.
            prompt_embeds_mask: attention mask of shape (B, L), or None if absent.
            negative_prompt_embeds: dense negative prompt embeddings of shape (B, L, D), or None.
            negative_prompt_embeds_mask: attention mask for negative embeddings, or None.
            micro_batch (TensorDict): the full micro-batch, available for architecture-specific
                metadata (e.g. height, width, vae_scale_factor).
            step (int): the current denoising step index.
        """
        pass

    @classmethod
    @abstractmethod
    def forward_and_sample_previous_step(
        cls,
        module: ModelMixin,
        scheduler: SchedulerMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]],
        scheduler_inputs: Optional[TensorDict | dict[str, torch.Tensor]],
        step: int,
    ):
        """Forward the model and sample the previous step.
        Used for RL-algorithms based on reversed-sampling (FlowGRPO, DanceGRPO, etc.).

        Args:
            module (ModelMixin): the diffusion model to be forwarded.
            scheduler (SchedulerMixin): the scheduler used for the diffusion process.
            model_config (DiffusionModelConfig): the configuration of the diffusion model.
            model_inputs (dict[str, torch.Tensor]): the inputs to the diffusion model.
            negative_model_inputs (Optional[dict[str, torch.Tensor]]): the negative inputs for guidance.
            scheduler_inputs (Optional[TensorDict | dict[str, torch.Tensor]]): the extra inputs for the scheduler,
                which may contain the latents and timesteps.
            step (int): the current step in the diffusion process.

        Returns:
            tuple: ``(log_prob, prev_sample_mean, std_dev_t, sqrt_dt)``
        """
        pass

    @classmethod
    def forward(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Run a single model prediction.
        Used both for forward-process objectives (noising clean latents ``x0 -> xt``
        then optimizing predictions directly) and as the prediction step inside
        reverse-sampling algorithms (FlowGRPO et al.). Model adapters only need to
        override this when prediction requires extra handling such as CFG, negative
        inputs, or output conversion.
        """
        return module(**model_inputs)[0]


class DiffusionI2IModelBase(DiffusionModelBase):
    """Base class for image-conditioned diffusion model training helpers.

    Inherits all T2I logic from :class:`DiffusionModelBase`. Adds a two-step
    condition injection hook:

    1. ``prepare_condition`` extracts condition tensors from ``micro_batch``.
    2. ``inject_condition`` merges condition tensors into ``model_inputs``.

    The training dispatcher requires I2I adapters to return a non-empty
    condition. ``inject_condition`` itself remains a no-op for direct callers
    that pass ``None``.

    The default ``inject_condition`` implements a common concat-crop pattern:
    concatenate ``image_latents`` onto ``hidden_states``
    along the token dimension and set ``_target_seq_len`` so that
    :meth:`DiffusionI2IModelBase.forward` slices the prediction back to the
    noise segment. Models with non-concat conditioning (Wan I2V, LTX2 I2AV)
    override ``inject_condition``.
    """

    @classmethod
    def forward(
        cls,
        module: ModelMixin,
        model_config: DiffusionModelConfig,
        model_inputs: dict[str, torch.Tensor],
        negative_model_inputs: Optional[dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Run concat-conditioned I2I prediction and keep the target-token prefix."""
        model_inputs = dict(model_inputs)
        target_seq_len = model_inputs.pop("_target_seq_len", None)
        if negative_model_inputs is not None:
            negative_model_inputs = dict(negative_model_inputs)
            negative_target_seq_len = negative_model_inputs.pop("_target_seq_len", None)
            if target_seq_len is None:
                target_seq_len = negative_target_seq_len
            elif negative_target_seq_len is not None and negative_target_seq_len != target_seq_len:
                raise ValueError(
                    "Positive and negative I2I inputs have different target sequence lengths: "
                    f"{target_seq_len} and {negative_target_seq_len}."
                )
        noise_pred = super().forward(module, model_config, model_inputs, negative_model_inputs)
        if target_seq_len is None:
            return noise_pred
        if noise_pred.shape[1] < target_seq_len:
            raise ValueError(
                f"forward: model output seq_len ({noise_pred.shape[1]}) < "
                f"target_seq_len ({target_seq_len}). The condition concat may "
                f"have been dropped or the model truncated the output."
            )
        return noise_pred[:, :target_seq_len]

    @classmethod
    def prepare_condition(
        cls,
        micro_batch: TensorDict,
        latents: torch.Tensor,
        step: int,
    ) -> Optional[dict]:
        """Extract condition fields from ``micro_batch``.

        T2I default returns ``None``. I2I adapters override this to pull
        model-specific condition tensors from the micro-batch and return them
        under the keys that :meth:`inject_condition` expects. The default
        concat-crop implementation requires ``image_latents``. Adapters that
        need position metadata or non-concat conditioning must override
        :meth:`inject_condition`.

        Note: the *micro-batch* keys carrying condition tensors must not
        collide with keys the MFU FLOPs counter interprets as the denoised
        latent (``image_latents``, ``latents_clean``, ``all_latents``,
        ``audio_latents``). Use a distinct key such as
        ``condition_image_latents`` on the micro-batch, then map it to the
        ``image_latents`` slot in the returned condition dict.

        Args:
            micro_batch (TensorDict): the full micro-batch.
            latents (torch.Tensor): the latent tensor for the current step.
            step (int): the current denoising step index.

        Returns:
            Optional[dict]: a flat dict of condition tensors, or ``None``
            when no condition is present (T2I degenerate path).
        """
        return None

    @classmethod
    def inject_condition(
        cls,
        model_inputs: dict,
        negative_model_inputs: Optional[dict],
        condition: Optional[dict],
    ) -> tuple[dict, Optional[dict]]:
        """Merge condition tensors into ``model_inputs``.

        Default implementation: concatenate ``image_latents`` onto
        ``hidden_states`` along the token dimension and set
        ``_target_seq_len`` so that
        :meth:`DiffusionI2IModelBase.forward` slices the prediction back.

        When ``condition`` is ``None`` or empty, this is a no-op (T2I
        degenerate path). Models with non-concat conditioning (Wan I2V,
        LTX2 I2AV) override this method.

        """
        if not condition:
            return model_inputs, negative_model_inputs

        image_latents = condition.get("image_latents")
        if image_latents is None:
            raise ValueError("inject_condition requires condition['image_latents']")

        # Guard: "image_latents" is reserved by the MFU FLOPs counter.
        if "image_latents" in model_inputs:
            raise ValueError(
                "inject_condition: 'image_latents' found in model_inputs; "
                "this key is reserved by the MFU FLOPs counter for the denoised "
                "latent. The rollout adapter likely output 'image_latents' instead "
                "of 'condition_image_latents'. Check the rollout adapter's "
                "rl metadata keys."
            )

        hidden_states = model_inputs["hidden_states"]
        if image_latents.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "inject_condition: condition image_latents batch size "
                f"({image_latents.shape[0]}) does not match hidden_states batch size "
                f"({hidden_states.shape[0]})."
            )

        if image_latents.dim() != 3:
            raise ValueError(
                f"inject_condition: condition image_latents must be 3-D "
                f"(batch, seq, dim), got shape {image_latents.shape}"
            )

        target_seq_len = hidden_states.shape[1]
        for inputs in (model_inputs, negative_model_inputs):
            if inputs is None:
                continue
            inputs["hidden_states"] = torch.cat(
                [
                    inputs["hidden_states"],
                    image_latents.to(
                        device=inputs["hidden_states"].device,
                        dtype=inputs["hidden_states"].dtype,
                    ),
                ],
                dim=1,
            )
            inputs["_target_seq_len"] = target_seq_len

        return model_inputs, negative_model_inputs


def _with_rollout_sp_context(method: Callable) -> Callable:
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        from vllm_omni.diffusion.forward_context import get_forward_context

        ctx = get_forward_context()
        previous = ctx.sp_plan_hooks_applied
        ctx.sp_plan_hooks_applied = True
        try:
            return method(*args, **kwargs)
        finally:
            ctx.sp_plan_hooks_applied = previous

    return wrapped


def apply_rollout_parallel_setup(pipeline: Any, od_config: Any) -> None:
    """Apply the VAE and DiT sequence-parallel setup that custom pipeline loading skips."""
    # TODO: drop once the custom_pipeline loader runs initialize_model's setup, including VAE slicing.
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeMixin
    from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, get_sp_plan_from_model
    from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel

    parallel_config = od_config.parallel_config
    vae = getattr(pipeline, "vae", None)
    if parallel_config.vae_patch_parallel_size > 1:
        if not isinstance(vae, DistributedVaeMixin):
            raise ValueError(f"{type(pipeline).__name__} does not support vae_patch_parallel_size > 1.")
        od_config.vae_use_tiling = True
        vae.set_parallel_size(parallel_config.vae_patch_parallel_size, mode=parallel_config.vae_parallel_mode)
    if od_config.vae_use_tiling and hasattr(vae, "use_tiling"):
        vae.use_tiling = True  # Only honor an explicit request; keep each VAE's constructor default otherwise.

    if parallel_config.sequence_parallel_size <= 1:
        return
    dits = {name: getattr(pipeline, name, None) for name in getattr(pipeline, "_dit_modules", ())}
    dits = {name: dit for name, dit in dits.items() if dit is not None}
    plans = {name: get_sp_plan_from_model(dit) for name, dit in dits.items()}
    validate_native = getattr(pipeline, "validate_native_rollout_sequence_parallelism", None)
    if validate_native is not None:
        if not dits or any(plans.values()):
            raise ValueError("Native rollout sequence parallelism requires DiT modules without generic SP plans.")
        validate_native(parallel_config)
        return
    if not dits or not all(plans.values()):
        raise ValueError(f"{type(pipeline).__name__} does not support rollout sequence parallelism.")
    sp_config = SequenceParallelConfig(
        ulysses_degree=parallel_config.ulysses_degree,
        ring_degree=parallel_config.ring_degree,
        allgather_degree=parallel_config.allgather_degree,
    )
    for name, dit in dits.items():
        apply_sequence_parallel(dit, sp_config, plans[name])

    # Inference creates fresh contexts after load_model's context has exited.
    for name in ("forward", "denoise_step", "post_decode"):
        method = getattr(pipeline, name, None)
        if method is not None:
            setattr(pipeline, name, _with_rollout_sp_context(method))


class VllmOmniPipelineBase:
    """Registry base for vllm-omni custom diffusion pipeline classes.

    To register, decorate your custom pipeline class with
    ``@VllmOmniPipelineBase.register("name", algorithm="...")``. The *name* must match the
    ``_class_name`` value in the pipeline's ``model_index.json`` (which is
    auto-detected into ``DiffusionModelConfig.architecture``). The *algorithm*
    must match ``DiffusionModelConfig.algorithm``.

    Example::

        @VllmOmniPipelineBase.register("QwenImagePipeline", algorithm="flow_grpo")
        class QwenImagePipelineWithLogProb(QwenImagePipeline):
            ...

    Pipelines that shard sequences internally can implement
    ``validate_native_rollout_sequence_parallelism(parallel_config)`` to
    validate their process groups before serving requests.
    """

    _registry: dict[tuple[str, str], type] = {}

    @classmethod
    def register(cls, architecture: str, algorithm: str):
        """Class decorator that registers a pipeline for ``(architecture, algorithm)``."""

        def decorator(subclass: type) -> type:
            if "supports_request_batch" not in subclass.__dict__:
                subclass.supports_request_batch = False
            cls._registry[(architecture, algorithm)] = subclass
            if subclass.__dict__.get("_rollout_parallel_init_wrapped", False):
                return subclass
            init = subclass.__init__

            @functools.wraps(init)
            def __init__(self, *args, **kwargs):
                od_config = kwargs.get("od_config")
                if od_config is None:
                    raise TypeError("Registered rollout pipelines require od_config as a keyword argument.")
                init(self, *args, **kwargs)
                if type(self) is subclass:  # registered subclasses of registered classes apply it once
                    apply_rollout_parallel_setup(self, od_config)

            subclass.__init__ = __init__
            subclass._rollout_parallel_init_wrapped = True
            return subclass

        return decorator

    @classmethod
    def get_class(cls, architecture: str, algorithm: str) -> type | None:
        """Return the registered pipeline class for ``(architecture, algorithm)``, or ``None``."""
        return cls._registry.get((architecture, algorithm))

    @classmethod
    def get_pipeline_path(cls, architecture: str, algorithm: str) -> str | None:
        """Return the fully-qualified dotted import path for ``(architecture, algorithm)``, or ``None``."""
        pipeline_cls = cls.get_class(architecture, algorithm)
        if pipeline_cls is None:
            return None
        return f"{pipeline_cls.__module__}.{pipeline_cls.__qualname__}"

    @staticmethod
    def build_ar_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
        """Build AR ``position_ids`` for one padded sample.

        Default is standard 1D text positions of shape ``(1, seq_len)``. Composite
        AR+DiT adapters that need a model-specific layout (e.g. multi-channel
        M-RoPE) override this as a ``@staticmethod`` on the registered pipeline
        class; :meth:`resolve_ar_position_ids` dispatches to that override.
        """
        from verl.utils.tensor.model import compute_position_id_with_mask

        return compute_position_id_with_mask(attention_mask)

    @classmethod
    def resolve_ar_position_ids(
        cls,
        architecture: str | None,
        algorithm: str | None,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Dispatch AR ``position_ids`` to the registered rollout adapter, if any."""
        pipeline_cls = cls.get_class(architecture, algorithm) if architecture and algorithm else None
        builder = getattr(pipeline_cls, "build_ar_position_ids", None) if pipeline_cls is not None else None
        if builder is None:
            return cls.build_ar_position_ids(attention_mask)
        return builder(attention_mask)

    @classmethod
    def resolve_diffusion_prompt_preparer(cls, architecture: str | None, algorithm: str | None) -> Callable | None:
        """Return ``prepare_diffusion_prompt`` for ``(architecture, algorithm)``, or None.

        None keeps Continuous Token prompt construction in ``diffusion_single_turn_agent``.
        A rollout class overrides the hook as a staticmethod, the same dispatch as
        :meth:`resolve_ar_position_ids`.

        Args:
            architecture: ``DiffusionModelConfig.architecture``.
            algorithm: ``DiffusionModelConfig.algorithm``.

        Returns:
            The override, or None when this pair keeps the default prompt path.
        """
        if not architecture or not algorithm:
            return None
        pipeline_cls = cls.get_class(architecture, algorithm)
        if pipeline_cls is None:
            return None
        try:
            return pipeline_cls.prepare_diffusion_prompt
        except AttributeError:
            return None


class VllmOmniDiffusersPipelineBase(VllmOmniPipelineBase):
    """Registry of rollout pipelines for vLLM-Omni's diffusers backend.

    The rollout uses this registry instead of :class:`VllmOmniPipelineBase` when
    ``engine_kwargs.vllm_omni.diffusion_load_format`` is ``diffusers``. Its
    pipelines subclass vLLM-Omni's ``DiffusersAdapterPipeline``, so the denoiser
    is the diffusers module the trainer optimizes.
    """

    _registry: dict[tuple[str, str], type] = {}


class OmniModelBase(ABC):
    """Abstract base class for omni model training adapters.

    Different omni models (Qwen3-Omni, future models) have multi-stage
    architectures with thinker, talker, and codec components.  Subclass
    this ABC and implement the abstract methods to plug your model into
    the verl RL training loop.

    Unlike diffusion models, omni models are AR language models — the
    adapter is **algorithm-agnostic**.  RL algorithm selection (GSPO,
    GRPO, RLOO, etc.) is handled by verl's existing config fields
    ``actor.policy_loss.loss_mode`` and ``algorithm.adv_estimator``.

    To register, decorate your subclass with::

        @OmniModelBase.register("Qwen3OmniMoeForConditionalGeneration", stage="thinker")
        class Qwen3OmniThinkerAdapter(OmniModelBase):
            ...

    The registry key is ``(architecture, stage)`` where *architecture*
    matches the HF config ``architectures[0]`` and *stage* is
    ``thinker``, ``talker``, or ``all``.
    """

    _registry: dict[tuple[str, str], type["OmniModelBase"]] = {}
    auto_model_class: Any = None
    supports_proximal_anchor_reuse: bool = False

    @classmethod
    def register(cls, architecture: str, stage: str = "thinker"):
        """Class decorator that registers a subclass for ``(architecture, stage)``."""

        def decorator(subclass: type["OmniModelBase"]) -> type["OmniModelBase"]:
            cls._registry[(architecture, stage)] = subclass
            return subclass

        return decorator

    @classmethod
    def get_class(cls, model_config) -> type["OmniModelBase"]:
        """Return the registered subclass for ``(architecture, model_stage)``.

        Args:
            model_config: An ``OmniModelConfig`` instance (or any config object
                with ``architecture`` and ``model_stage`` attributes).

        Returns:
            type[OmniModelBase]: The registered adapter class.

        Raises:
            NotImplementedError: If no adapter is registered for the given
                ``(architecture, stage)`` key.
        """
        return cls.get_class_by_name(
            model_config.architecture,
            model_config.model_stage,
            getattr(model_config, "external_lib", None),
        )

    @classmethod
    def peek_class(cls, architecture: str, stage: str) -> Optional[type["OmniModelBase"]]:
        """Return the registered adapter for ``(architecture, stage)`` or ``None``."""
        return cls._registry.get((architecture, stage))

    @classmethod
    def get_class_by_name(
        cls,
        architecture: str,
        stage: str,
        external_lib: Optional[str] = None,
    ) -> type["OmniModelBase"]:
        """Return the registered subclass for ``(architecture, stage)``.

        Args:
            architecture: HF config ``architectures[0]`` value.
            stage: ``thinker``, ``talker``, or ``all``.
            external_lib: Optional external library to import before lookup.

        Returns:
            type[OmniModelBase]: The registered adapter class.

        Raises:
            NotImplementedError: If no adapter is registered for the given key.
        """
        key = (architecture, stage)
        if external_lib is not None:
            from verl.utils.misc.import_utils import import_external_libs

            import_external_libs(external_lib)
        try:
            return cls._registry[key]
        except KeyError:
            registered = sorted(cls._registry.keys())
            raise NotImplementedError(
                f"No omni model registered for (architecture={architecture!r}, "
                f"stage={stage!r}). Registered: {registered}. "
                f"Set ``external_lib`` to load your training adapter."
            ) from None

    @classmethod
    def setup_veomni(cls, model_config, engine_config) -> None:
        """Opt into VeOmni before model loading; validate settings and install integrations.

        Override in the existing (architecture, stage) adapter. Keep optional
        VeOmni imports inside the hook so FSDP users do not need that package.
        The default rejects unported adapters instead of silently selecting an
        incompatible model implementation.
        """
        raise NotImplementedError(f"{cls.__name__} does not support the VeOmni backend.")

    @classmethod
    def prepare_veomni_inputs(cls, model_inputs: dict[str, Any], micro_batch, model_config) -> dict[str, Any]:
        """Adapt packed inputs after verl's VeOmni transforms, before LM loss inputs.

        This hook may modify the input dictionary or return a replacement.
        The shared ``prepare_model_inputs`` replay hook still runs afterwards.
        """
        return model_inputs

    @classmethod
    def get_veomni_loss_module(cls, module: torch.nn.Module) -> torch.nn.Module:
        """Return the module whose forward invokes the language-model loss."""
        return module

    @classmethod
    def configure_veomni_trainable_params(cls, module: torch.nn.Module, model_config) -> None:
        """Set requires_grad after VeOmni parallelization, before optimizer creation.

        Do not replace modules here: VeOmni already owns their distributed
        layout. This hook is not called for forward-only reference engines.
        """
        return

    @classmethod
    def register_auto_classes(cls) -> None:
        """Register optional model-package classes with Transformers auto APIs."""
        return

    @classmethod
    def register_true_on_policy_implementations(cls) -> dict[str, str]:
        """Register the Transformers kernels used under ``true_on_policy``.

        Returns:
            The ``*_implementation`` names to build the HF config with, e.g.
            ``{"attn_implementation": ..., "experts_implementation": ...}``.
        """
        raise NotImplementedError(f"{cls.__name__} does not support true_on_policy.")

    @classmethod
    @abstractmethod
    def get_strip_modules(cls, model_config) -> list[str]:
        """Return submodule prefixes to strip before FSDP init.

        Multi-stage omni models contain components that are not trained
        in every run (e.g. the talker and codec are dead weight during
        thinker-only training).  Stripping them before FSDP wrapping
        saves memory and avoids sharding unused parameters.

        Args:
            model_config: The ``OmniModelConfig``.

        Returns:
            list[str]: Submodule attribute names to delete.  For
            thinker-only training this is typically ``["talker",
            "code2wav", "code_predictor"]``; for all-stage training an
            empty list.
        """
        pass

    @classmethod
    @abstractmethod
    def configure_processor(cls, model_path: str, model_config) -> Any:
        """Load and configure the multimodal processor.

        Returns a processor object that handles text, image, audio, and
        video inputs.  Must provide ``apply_chat_template``, ``__call__``,
        ``tokenizer``, and ``chat_template``.

        Called by the omni trainer at init time instead of verl's
        default ``hf_processor`` helper.

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured processor (model-specific type).
        """
        pass

    @classmethod
    @abstractmethod
    def configure_tokenizer(cls, model_path: str, model_config) -> Any:
        """Load and configure the tokenizer.

        Handles model-specific setup such as loading ``chat_template``
        from a separate JSON file.

        Called by the omni trainer at init time instead of verl's
        default ``hf_tokenizer`` helper.

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured tokenizer (model-specific type).
        """
        pass

    @classmethod
    def configure_model(cls, module, model_config):
        """Configure the model after loading and before FSDP wrapping.

        Default implementation strips the submodules returned by
        ``get_strip_modules``.  Override to also:

        - Redirect ``forward()`` and embedding accessors to the
          trainable sub-component.
        - Force ``tie_word_embeddings=False`` for FSDP compatibility.
        - Unfuse MoE experts for PEFT / LoRA.

        Args:
            module: The loaded model (before FSDP wrapping).
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured module.
        """
        for submod_name in cls.get_strip_modules(model_config):
            if hasattr(module, submod_name):
                delattr(module, submod_name)

        return module

    @classmethod
    def prepare_megatron_config(cls, model_config, engine_config):
        """Validate Megatron support and return the backend's model-config view.

        Called before the Megatron engine initializes. Implementations must
        reject unsupported configurations and preserve the original config
        used by the processor and rollout. FSDP adapters need not implement it.
        """
        raise NotImplementedError(f"{cls.__name__} does not support Megatron training.")

    @classmethod
    def get_megatron_forward(cls) -> Callable:
        """Return the pipeline's model-forward callable for the packed THD LM engine.

        The callable consumes the prepared token and multimodal inputs plus
        verl's logits-processing arguments, and returns THD-postprocessed
        output. Import optional Megatron dependencies inside the override.
        """
        raise NotImplementedError(f"{cls.__name__} does not provide a Megatron forward.")

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config) -> list[str]:
        """Submodule name components to leave unsharded under FSDP2 (default: none).

        FSDP2 only — under ``strategy=fsdp`` the engine raises when a
        non-empty list is declared. Declare a subtree whose forward is
        skipped for some micro-batches: unsharded forwards emit no
        collectives, so the skip cannot desync ranks. Ignored parameters
        must stay frozen — FSDP2 does not synchronize their gradients.
        """
        return []

    @classmethod
    def prepare_model_inputs(cls, model_inputs: dict[str, Any], micro_batch, model_config) -> dict[str, Any]:
        """Add model-native rollout data to an actor replay forward call.

        ``model_inputs`` contains the standard language-model inputs prepared
        by verl. A trainable Talker stage may also need trajectory or conditioning
        data retained under a model-defined key in the per-sample rollout
        ``extra_fields``. ``AgentLoopWorker`` batches each such key into the top
        level of ``micro_batch``. A model adapter can validate its own namespaced
        payload and return the exact inputs required to replay the sampled policy
        sequence.

        The default keeps the standard autoregressive path unchanged. An
        adapter that overrides this hook must fail closed when required fields
        or shapes are missing instead of reconstructing a different trajectory.
        """
        return model_inputs

    @classmethod
    def adapt_model_outputs(
        cls,
        model_output: dict[str, Any],
        output: Any,
        output_args: dict[str, Any],
        micro_batch: TensorDict,
        model_config: "OmniModelConfig",
    ) -> dict[str, Any]:
        """Replace per-position log-probabilities after verl's own output preparation.

        The FSDP engine calls this on every actor forward — ``old_log_probs``,
        the update ``log_probs`` and ``ref_log_prob`` — with the output verl's
        ``prepare_model_outputs`` produced, the model's raw output, and the
        arguments verl prepared. An adapter overrides it when the policy's
        training measure differs from verl's per-token log-softmax over the
        sampled ids; the override reads the raw ``output`` and returns a
        mapping of the same keys.

        Args:
            model_output: The mapping verl's output preparation returned.
            output: The model's raw forward output.
            output_args: The per-forward arguments verl prepared (the
                ``prepare_model_inputs`` second element).
            micro_batch: The actor micro-batch.
            model_config: The ``OmniModelConfig``.

        Returns:
            The ``model_output`` to train on; the base returns it unchanged.
        """
        return model_output


class OmniRolloutPipelineBase:
    """Registry for omni model vLLM-Omni pipeline topologies.

    Each registered entry provides model-specific topology defaults for
    running the model as a multi-stage pipeline in vLLM-Omni.

    To register, decorate your subclass with::

        @OmniRolloutPipelineBase.register("qwen3_omni_moe")
        class Qwen3OmniRolloutAdapter(OmniRolloutPipelineBase):
            ...

    Registration uses a ``model_type`` key matching vLLM-Omni's pipeline
    registry names (e.g. ``qwen3_omni_moe``).
    """

    _registry: dict[str, type["OmniRolloutPipelineBase"]] = {}
    supports_async_chunk = True

    @classmethod
    def register(cls, model_type: str):
        """Class decorator that registers a rollout adapter for ``model_type``."""

        def decorator(subclass: type["OmniRolloutPipelineBase"]) -> type["OmniRolloutPipelineBase"]:
            cls._registry[model_type] = subclass
            return subclass

        return decorator

    @classmethod
    def get_class(cls, model_type: str) -> type["OmniRolloutPipelineBase"] | None:
        """Return the registered rollout adapter for ``model_type``, or ``None``.

        Returns ``None`` when the model type is not registered — unlike
        ``OmniModelBase.get_class``, which raises on miss.
        Rollout adapters are optional: a model may use default pipeline
        topology or external runner configuration.
        """
        return cls._registry.get(model_type)

    @classmethod
    def postprocess_agent_loop_output(cls, output, *, tokenizer, response_length: int):
        """Map model-native rollout data to the policy sequence used by RL.

        Adapters for an omni model's autoregressive Talker stage should put the
        sampled policy tokens in ``response_ids`` and align ``response_mask``
        and optional ``response_logprobs`` one-to-one. Architecture-specific
        trajectory and conditioning data stays under a model-defined, namespaced
        key in ``extra_fields``. ``AgentLoopWorker`` later exposes that key at the
        top level of the actor micro-batch for
        :meth:`OmniModelBase.prepare_model_inputs`.

        The default preserves the standard text-token output unchanged.
        """
        return output

    duplex_rollout_supported: bool = False
    duplex_sample_rate_hz: int | None = None
    duplex_unit_samples: int | None = None
    duplex_audio_embeddings_per_second: float | None = None

    @classmethod
    def duplex_audio_tokens_for_samples(cls, sample_count: int) -> int:
        """Return the audio embeddings of a clip of ``sample_count`` PCM samples.

        A duplex adapter declares its audio geometry on the class —
        ``duplex_sample_rate_hz``, ``duplex_unit_samples`` (the PCM samples of
        one engine unit) and ``duplex_audio_embeddings_per_second`` — and
        implements this mapping; the duplex agent loop refuses an adapter that
        leaves any of them undeclared.

        Args:
            sample_count: The clip's PCM sample count.

        Returns:
            The clip's audio-embedding count.
        """
        raise NotImplementedError(f"{cls.__name__} does not declare a duplex audio geometry.")

    @classmethod
    def build_duplex_replay(
        cls,
        trajectory: "DuplexTrajectory",
        *,
        processor: Any,
        instructions: str,
        model_path: str | None,
        pg_tokens: str,
    ) -> "DuplexReplay":
        """Build the training replay of one assembled duplex episode.

        The replay is the exact token sequence the engine ran, with explicit
        audio bounds, per-unit layouts carrying their audio-clock intervals,
        the effective ``instructions`` and the framing (``sample_rate_hz``,
        ``unit_samples``); the actor's forward and the rule rewards read it
        through ``extra_fields``. An adapter whose ``duplex_rollout_supported`` is
        ``True`` implements it.

        Args:
            trajectory: The assembled ``DuplexTrajectory``.
            processor: The model's processor.
            instructions: The session's system text — the value
                :meth:`duplex_session_config` passed to the session; the
                adapter owns any default it substitutes for a falsy value.
            model_path: The actor model path (reference assets resolve from it).
            pg_tokens: The policy-gradient token mode (``"control"`` or
                ``"all"``).

        Returns:
            The replay.
        """
        raise NotImplementedError(f"{cls.__name__} does not support duplex rollout.")

    @classmethod
    def duplex_session_config(cls, model_path: str | None, instructions: str | None = None) -> dict[str, Any]:
        """Return the ``open_session`` fields the adapter owns.

        Merged into the duplex agent loop's session config: the driver's own
        keys (``action_capture``, ``seed``, ``temperature`` and
        ``extra_body.auto_response``) win, and a nested ``extra_body`` merges
        key-wise. ``modalities`` stays the adapter's: omit it to let the
        deployment's default output modalities apply, or name ``["text"]`` for
        a text-only duplex deployment. Return the fields a duplex session of
        this model needs beyond the driver's own.

        Args:
            model_path: The actor model path, or ``None`` when the loop has
                no actor checkpoint configured.
            instructions: The episode's system text (the same value
                :meth:`build_duplex_replay` lays into the replay context). An
                adapter whose engine plugin honours session ``instructions``
                forwards it here — the loop refuses a row that carries
                instructions the session config does not pass on, because the
                replay would then score a context the session never ran. A
                falsy value selects the model's default.

        Returns:
            The adapter's session-config fields; none by default.
        """
        return {}

    @classmethod
    @abstractmethod
    def build_stage_configs(cls, pipeline_mode: str = "thinker_only") -> list:
        """Return per-stage pipeline topology for vLLM-Omni.

        Each adapter defines its own *pipeline_mode* vocabulary
        (e.g. ``thinker_only`` / ``full`` for omni models,
        ``ar_only`` / ``dit_only`` for diffusion hybrids).

        Args:
            pipeline_mode: Model-specific mode selector.

        Returns:
            list: One frozen topology object per pipeline stage.
        """
        pass

    @classmethod
    def rollout_flags(cls, pipeline_mode="thinker_only") -> dict[int, dict]:
        """Return per-stage rollout flags for *pipeline_mode*.

        Returns a ``dict[int, dict]`` mapping stage IDs to flags the
        rollout engine should apply (e.g. ``return_hidden_states``,
        ``final_output``).  Default returns an empty dict — models that
        don't need rollout-specific flags get this for free.

        Subclasses override to add model-specific flags like
        ``return_hidden_states`` on intermediate AR stages in omni
        pipelines.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            dict[int, dict]: Per-stage flags (empty dict by default).
        """
        return {}

    @classmethod
    def weight_sync_stage_ids(cls, pipeline_mode="thinker_only") -> list[int] | None:
        """Return stages that receive actor weights, or all stages by default."""
        return None

    @classmethod
    def expert_parallel_stage_ids(cls, pipeline_mode="thinker_only") -> frozenset[int]:
        """Return stages whose MoE layers may run under expert parallelism.

        vLLM-Omni takes EP as a per-stage flag over the ranks that stage already
        spans, so the deploy config carries a flag rather than a size. The default
        empty set keeps dense pipelines on the fail-closed path.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            frozenset[int]: Stage IDs that may receive ``enable_expert_parallel``.
        """
        return frozenset()

    @classmethod
    def expert_parallel_pipelines(cls) -> dict[str, frozenset[int]]:
        """Return registered pipelines that opt into expert parallelism.

        Returns:
            dict[str, frozenset[int]]: Pipeline model_type to its EP stage IDs,
            omitting pipelines that opt out.
        """
        supported: dict[str, frozenset[int]] = {}
        for model_type, adapter_cls in cls._registry.items():
            stage_ids = adapter_cls.expert_parallel_stage_ids()
            if stage_ids:
                supported[model_type] = stage_ids
        return supported

    @classmethod
    def policy_stage_id(cls, pipeline_mode="thinker_only") -> int:
        """Return the stage whose sampling parameters and logprobs define the policy."""
        return 0

    @classmethod
    def get_pipeline_id(cls, pipeline_mode: str = "thinker_only") -> str:
        """Return the vLLM-Omni pipeline model_type for *pipeline_mode*.

        The returned string is used as the ``pipeline`` field in the
        generated deploy-config YAML so that the engine resolves the
        same :class:`~vllm_omni.config.stage_config.PipelineConfig` that
        the stages returned by :meth:`build_stage_configs` belong to.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            str: vLLM-Omni pipeline ``model_type``.
        """
        for model_type, cls_ref in cls._registry.items():
            if cls_ref is cls:
                return model_type
        return ""

    @classmethod
    def ensure_pipeline_registered(cls, pipeline_mode: str = "thinker_only") -> None:
        """Ensure the pipeline for *pipeline_mode* is in vLLM-Omni's registry.

        Called before the deploy-config YAML is consumed so the engine
        can look up the correct :class:`PipelineConfig` by its
        ``model_type``.
        """
        return

    @classmethod
    def deploy_config_overrides(cls, pipeline_mode: str = "thinker_only") -> dict:
        """Return top-level deploy-config fields this mode requires.

        Merged into the deploy-config YAML the AR strategy writes for the
        pipeline — e.g. a duplex rollout declares ``session_mode: duplex``.
        The driver's ``async_chunk`` default is written after the merge.
        Default: none.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            dict: Deploy-config key-value overrides.
        """
        return {}

    @classmethod
    def get_engine_hf_overrides(cls, pipeline_mode: str = "thinker_only") -> dict:
        """Return HF config overrides per *pipeline_mode*.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            dict: HF config key-value overrides.
        """
        return {}

    @classmethod
    def get_stage_engine_extras(cls, stage_id: int, pipeline_mode: str = "thinker_only", *, model_config) -> dict:
        """Return per-stage ``engine_extras`` to inject into the deploy config.

        Args:
            stage_id: The pipeline stage ID.
            pipeline_mode: The mode used to build the stages.
            model_config: The ``OmniModelConfig``.

        Returns:
            dict: Extra key-value pairs merged into the stage's engine args.
        """
        return {}

    @classmethod
    def prepare_engine_prompt(
        cls,
        prompt_ids: list[int],
        model_config,
        multi_modal_data: dict,
        mm_processor_kwargs: Optional[dict] = None,
    ) -> dict | None:
        """Build an architecture-specific rollout prompt when required."""
        return None

    @classmethod
    def combine_engine_outputs(cls, outputs: list, prompt: dict) -> tuple[Any, dict[str, Any]]:
        """Select the policy output and collect architecture-specific fields.

        Overriding this hook opts an adapter into retaining and assembling
        multiple final stage outputs. The default preserves single-output AR
        behavior.
        """
        if not outputs:
            raise RuntimeError("The omni rollout engine returned no outputs.")
        if len(outputs) != 1:
            raise NotImplementedError(
                "An omni rollout adapter with multiple final outputs must implement combine_engine_outputs()."
            )
        return outputs[0], {}


class DiffusionModelARBase:
    """Base class for composite AR training adapters.

    Used only when ``model_type=diffusion_composite_model``. DiT setup stays on
    ``DiffusionModelBase``; this class configures the AR module built by
    ``CompositeARFSDPEngineWithLMHead``. Packages that do not train the AR must
    not register a subclass — ``peek_class`` returns ``None`` and the engine
    skips AR setup.

    Register with ``@DiffusionModelARBase.register(architecture, algorithm)``.
    The worked example is Qwen-Image Dual-GRPO's ``ar_training_adapter.py``.

    Note that ``model_config`` here reuses diffusion model configurations.
    """

    _registry: dict[tuple[str, str], type["DiffusionModelARBase"]] = {}

    @classmethod
    def register(cls, architecture: str, algorithm: str):
        """Class decorator that registers a subclass for ``(architecture, algorithm)``."""

        def decorator(subclass: type["DiffusionModelARBase"]) -> type["DiffusionModelARBase"]:
            cls._registry[(architecture, algorithm)] = subclass
            return subclass

        return decorator

    @classmethod
    def peek_class(cls, model_config) -> Optional[type["DiffusionModelARBase"]]:
        """Return the registered AR adapter, or ``None`` when AR is not trained."""
        external_lib: Optional[str] = getattr(model_config, "external_lib", None)
        if external_lib is not None:
            from verl.utils.misc.import_utils import import_external_libs

            import_external_libs(external_lib)
        return cls._registry.get((model_config.architecture, model_config.algorithm))

    @classmethod
    def get_class(cls, model_config) -> type["DiffusionModelARBase"]:
        """Return the registered AR adapter, or raise when none is registered."""
        adapter = cls.peek_class(model_config)
        if adapter is None:
            registered = sorted(cls._registry.keys())
            raise NotImplementedError(
                f"No composite AR adapter registered for "
                f"(architecture={model_config.architecture!r}, "
                f"algorithm={model_config.algorithm!r}). Registered: {registered}. "
                f"Add ``ar_training_adapter.py`` only when the text encoder is trained."
            )
        return adapter

    @classmethod
    def configure_module(cls, module: torch.nn.Module, model_config) -> None:
        """Post-build AR setup before FSDP wrap. Default is a no-op."""
        return

    @classmethod
    def maybe_configure_module(cls, module: torch.nn.Module, model_config) -> None:
        """Run ``configure_module`` when an AR adapter is registered; otherwise no-op."""
        adapter = cls.peek_class(model_config)
        if adapter is not None:
            adapter.configure_module(module, model_config)

    @classmethod
    def get_fsdp_ignored_module_names(cls, model_config) -> list[str]:
        """Submodule name components to leave unsharded under FSDP2 (default: none).

        FSDP2 only. Declare a frozen subtree whose forward is skipped on some
        micro-batches so the skip cannot desync ranks. Ignored parameters must
        stay frozen — FSDP2 does not synchronize their gradients.
        """
        return []
