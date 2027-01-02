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
"""FSDP engines for diffusion models."""

import gc
import itertools
import json
import logging
import os
import shutil
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Any, Callable, Iterator, Optional

import torch
import torch.distributed
from accelerate import init_empty_weights
from tensordict import TensorDict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.tensor import DTensor
from verl.trainer.config import CheckpointConfig
from verl.utils.distributed.determinism import enable_full_determinism
from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.logger.metric import AggregationType, Metric
from verl.utils.misc import hdfs_io
from verl.utils.misc.fs import copy_to_local
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.profiler.memory_utils import aggressive_empty_cache
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.model import convert_weight_keys
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager
from verl.workers.engine.fsdp.utils.fsdp_utils import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
    create_device_mesh,
    fsdp2_clip_grad_norm_,
    fsdp2_load_full_state_dict,
    fsdp_version,
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    get_sharding_strategy,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.workers.engine.spec import ShardSpec
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.model_base import DiffusionModelARBase, DiffusionModelBase
from verl_omni.tools.fsdp2_shard_loading import FSDP2LoadPlan, fsdp2_load_step
from verl_omni.utils.misc.config import resolve_lora_config
from verl_omni.workers.config import DiffusionModelConfig
from verl_omni.workers.engine.diffusion_loss_inputs import PPO_LOSS_STEP_FIELDS, prepare_ppo_loss_data
from verl_omni.workers.engine.fsdp.diffusion_compile import _maybe_compile_repeated_blocks
from verl_omni.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2
from verl_omni.workers.engine.lora_adapter_mixin import LoRAAdapterMixin, set_lora_input_casting
from verl_omni.workers.engine.lora_export import export_lora_for_sync
from verl_omni.workers.utils.diffusion import (
    build_scheduler,
    forward,
    forward_and_sample_previous_step,
    prepare_model_inputs,
    prepare_noisy_latents,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()


@contextmanager
def _require_named_lora_state(module: torch.nn.Module) -> Iterator[None]:
    """Allow missing frozen weights on resume, but never leave a policy at its initial values."""
    if len(getattr(module, "peft_config", {}) or {}) < 2:
        yield
        return

    missing = None

    def record_missing(_module, incompatible_keys):
        nonlocal missing
        missing = next((key for key in incompatible_keys.missing_keys if "lora_" in key), None)

    # The checkpoint manager loads adapter-only shards with strict=False.
    # Wait for its barrier before reporting an incomplete shard to all ranks.
    with module.register_load_state_dict_post_hook(record_missing):
        yield
    missing_by_rank = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(missing_by_rank, missing)
    for rank, key in enumerate(missing_by_rank):
        if key is not None:
            raise ValueError(f"Cannot resume named LoRA policies: rank {rank} is missing {key}")


def _validate_checkpoint_base(module: torch.nn.Module, checkpoint_path: str) -> None:
    config = getattr(module, "config", None)
    if not hasattr(config, "base_identity"):
        return
    config_path = f"{checkpoint_path.rstrip('/')}/huggingface/config.json"
    if not hdfs_io.exists(config_path):
        return
    with open(copy_to_local(config_path), encoding="utf-8") as file:
        saved_identity = json.load(file).get("base_identity")
    if saved_identity is not None and saved_identity != config.base_identity:
        raise ValueError("Cannot resume from a different or unpinned base checkpoint")


def _cast_loaded_diffusers_module(
    module: torch.nn.Module,
    torch_dtype: torch.dtype,
    *,
    preserve_fp32_modules: bool = True,
) -> None:
    """Cast to ``torch_dtype`` while preserving fp32 islands and non-persistent buffers.

    ``from_pretrained`` applies ``torch_dtype`` to checkpoint tensors except
    ``_keep_in_fp32_modules`` entries, leaving non-persistent buffers (such as
    rotary ``inv_freq``) in their init dtype. Modules built via ``from_config``
    start in fp32, so they must land on the same layout — otherwise FSDP2
    shards differ between rank 0 and meta-initialized ranks and collectives
    mismatch.
    """
    raw_keep = getattr(module, "_keep_in_fp32_modules", None) if preserve_fp32_modules else None
    fp32_modules = (raw_keep,) if isinstance(raw_keep, str) else tuple(raw_keep or ())
    if fp32_modules:
        logger.info(
            "Casting to %s except fp32 islands declared by %s._keep_in_fp32_modules=%s",
            torch_dtype,
            type(module).__name__,
            list(fp32_modules),
        )
    for prefix, submodule in module.named_modules():
        if prefix and fp32_modules and any(part in fp32_modules for part in prefix.split(".")):
            continue
        for name, param in submodule.named_parameters(recurse=False):
            if param.is_floating_point() and name not in fp32_modules:
                param.data = param.data.to(torch_dtype)
        non_persistent = submodule._non_persistent_buffers_set
        for name, buf in submodule.named_buffers(recurse=False):
            if buf.is_floating_point() and name not in non_persistent and name not in fp32_modules:
                buf.data = buf.data.to(torch_dtype)


def _fsdp_param_dtype(
    module: torch.nn.Module,
    configured_dtype: torch.dtype,
    *,
    preserve_fp32_modules: bool = True,
) -> Optional[torch.dtype]:
    """Disable FSDP casting only for declared fp32 islands that are preserved."""
    if preserve_fp32_modules and getattr(module, "_keep_in_fp32_modules", None):
        return None
    return configured_dtype


class DiffusersFSDPEngine(LoRAAdapterMixin, BaseEngine, ABC):
    """Base Diffusers engine using PyTorch FullyShardedDataParallel (FSDP).

    Supports model sharding, activation/optimizer offloading, LoRA, and sequence parallelism.
    """

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        """
        Initialize the DiffusersFSDPEngine.

        Sets up distributed device meshes, LoRA, and offload policies based on config.

        Args:
            config: Configuration object with FSDP and model settings.
        """
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.aux_optimizers: dict[str, torch.optim.Optimizer] = {}
        self.aux_lr_schedulers: dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
        self.expected_aux_optimizers: tuple[str, ...] = ()
        self._pending_aux_optimizer_state: dict[str, dict] | None = None
        self.raise_on_non_finite_optimizer_step = False

        self.mode = None

        self.rank = torch.distributed.get_rank()

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            enable_full_determinism(seed=self.engine_config.seed)

        # set FSDP offload params
        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = self.model_config.lora_rank > 0
        # FSDP2 CPUOffloadPolicy owns param placement; a manual model.to(device) would
        # leave shards on CPU and crash state_dict()/weight-sync (upstream verl#5995).
        # Set True in _build_fsdp_module to skip that manual load.
        self._uses_fsdp2_cpu_offload_policy = False

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def is_mp_src_rank_with_outputs(self):
        if self.ulysses_device_mesh is not None:
            is_collect = self.ulysses_device_mesh["ulysses"].get_local_rank() == 0
        else:
            is_collect = True
        return is_collect

    def initialize(self):
        """
        Build the model, optimizer, and learning rate scheduler under FSDP.

        Applies device, dtype, and precision configurations, including mixed precision.
        Sets up checkpoint manager and FLOPs counter.
        """
        # This is used to import external_lib into the huggingface systems
        self._build_model_optimizer()

        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.module,
            optimizer=self.optimizer,
            lr_scheduler=self.lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def _init_device_mesh(self):
        world_size = torch.distributed.get_world_size()
        from torch.distributed.device_mesh import init_device_mesh

        fsdp_size = self.engine_config.fsdp_size

        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_sequence_parallel_size
        dp_size = self.get_data_parallel_size()
        if self.ulysses_sequence_parallel_size > 1:
            import diffusers
            from packaging import version

            if version.parse(diffusers.__version__) < version.parse("0.38.0"):
                raise RuntimeError(
                    f"Ulysses sequence parallelism requires diffusers >= 0.38.0 (found {diffusers.__version__}). "
                )

            # diffusers' ContextParallelConfig.setup() unconditionally accesses self._mesh["ring", "ulysses"],
            # so the mesh must have both named dimensions even though ring attention is not used.
            self.ulysses_device_mesh = init_device_mesh(
                device_name,
                mesh_shape=(dp_size, 1, self.ulysses_sequence_parallel_size),
                mesh_dim_names=["dp", "ring", "ulysses"],
            )

        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

    def _build_module_from_registry(self, torch_dtype: torch.dtype) -> Optional[torch.nn.Module]:
        """Try loading via ``DiffusionModelBase.build_module()``.

        Returns ``None`` if the registry has no custom loader, so the
        caller falls back to ``diffusers.AutoModel``.
        """
        model_cls = DiffusionModelBase.get_class(self.model_config)
        module = model_cls.build_module(self.model_config, torch_dtype)
        if module is None:
            return None

        logger.warning(
            "Built %s via DiffusionModelBase custom loader; engine-level hooks "
            "(attention processors, gradient-checkpointing wrappers, LoRA, "
            "dtype upcast) may be partially effective or silently inactive. "
            "See the docstring of _build_module_from_registry.",
            type(module).__name__,
        )

        try:
            module.to(torch_dtype)
        except AttributeError:
            raise TypeError(
                f"{type(module).__name__} returned by build_module() has no to() method. "
                "Custom models must be torch.nn.Module instances."
            ) from None

        if self.model_config.enable_gradient_checkpointing:
            try:
                self._configure_gradient_checkpointing(module)
            except AttributeError:
                raise NotImplementedError(
                    f"Gradient checkpointing is enabled in config, but {type(module).__name__} "
                    "does not implement enable_gradient_checkpointing(). "
                    "Either implement it or set enable_gradient_checkpointing=False."
                ) from None
            logger.info(
                "Gradient checkpointing enabled on %s via enable_gradient_checkpointing().",
                type(module).__name__,
            )

        module.can_generate = lambda: False
        return module

    def _configure_gradient_checkpointing(self, module):
        module.enable_gradient_checkpointing()

    def _model_dtype(self) -> torch.dtype:
        from verl.utils.tensor.torch_dtypes import PrecisionType

        torch_dtype = self.engine_config.model_dtype

        if torch_dtype is None:
            # if it is training, we force torch_dtype to fp32
            torch_dtype = torch.float32 if not self.engine_config.forward_only else torch.bfloat16

        return PrecisionType.to_dtype(torch_dtype)

    def _build_module(self):
        from diffusers import AutoModel

        torch_dtype = self._model_dtype()
        module = self._build_module_from_registry(torch_dtype)
        if module is not None:
            return module

        # Default path: load via diffusers AutoModel
        init_context = get_init_weight_context_manager(use_meta_tensor=True, mesh=self.device_mesh)

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")

            load_path = self.model_config.config_path or self.model_config.local_path
            load_kwargs = {
                "trust_remote_code": self.model_config.trust_remote_code,
                "subfolder": "" if self.model_config.config_path else self.model_config.transformer_subfolder,
            }
            # Ranks on meta get their weights from rank 0 when FSDP wraps the module,
            # but diffusers' from_pretrained still reads every checkpoint tensor
            # under init_empty_weights. from_config reads only the config JSON.
            model_cls = DiffusionModelBase.get_class(self.model_config)
            loader = model_cls.diffusers_model_class(self.model_config) or AutoModel
            if init_context is init_empty_weights:
                if loader is AutoModel:
                    module = loader.from_config(load_path, **load_kwargs)
                else:
                    module = loader.from_config(loader.load_config(load_path, subfolder=load_kwargs["subfolder"]))
            else:
                module = loader.from_pretrained(load_path, torch_dtype=torch_dtype, **load_kwargs)
            try:
                module.set_attention_backend(self.model_config.attn_backend)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to apply configured attention backend {self.model_config.attn_backend!r}. "
                    "The validated backend cannot be downgraded after startup; install the required "
                    "attention dependency or select a supported backend explicitly."
                ) from e

            # Keep architecture-declared fp32 islands unless the adapter marks
            # them as incompatible with its FSDP wrapping units.
            _cast_loaded_diffusers_module(
                module,
                torch_dtype,
                preserve_fp32_modules=model_cls.preserve_fp32_modules(),
            )

            if self.model_config.enable_gradient_checkpointing:
                self._configure_gradient_checkpointing(module)

            # patch for checkpoint saving
            def save_config(self, save_directory: str | os.PathLike):
                output_config_file = os.path.join(save_directory, "config.json")
                with open(output_config_file, "w", encoding="utf-8") as f:
                    json.dump(self, f, indent=4, sort_keys=True)

            module.can_generate = lambda: False
            module.config.save_pretrained = save_config.__get__(module.config)

        return module

    def _build_fsdp_module(self, module, load_plan: FSDP2LoadPlan | None = None):
        # TODO(ziheng): need to improve
        from torch.distributed.fsdp import CPUOffload, MixedPrecision
        from verl.utils.tensor.torch_dtypes import PrecisionType

        mixed_precision_config = self.engine_config.mixed_precision or {}
        reduce_dtype = PrecisionType.to_dtype(mixed_precision_config.get("reduce_dtype", "fp32"))
        buffer_dtype = PrecisionType.to_dtype(mixed_precision_config.get("buffer_dtype", "fp32"))
        model_cls = DiffusionModelBase.get_class(self.model_config)
        cast_forward_inputs = bool(model_cls.fsdp_cast_forward_inputs())

        # Adapters may declare frozen subtrees to keep unsharded (fsdp2 only).
        ignored_names = list(model_cls.get_fsdp_ignored_module_names(self.model_config))
        if ignored_names and self.engine_config.strategy != "fsdp2":
            raise NotImplementedError(
                f"{type(self).__name__}: FSDP2-ignored module names require strategy=fsdp2, "
                f"got {self.engine_config.strategy!r}."
            )

        # A load plan already built every parameter in its checkpoint dtype.
        param_dtype = None
        if load_plan is None:
            param_dtype = _fsdp_param_dtype(
                module,
                PrecisionType.to_dtype(mixed_precision_config.get("param_dtype", "bf16")),
                preserve_fp32_modules=model_cls.preserve_fp32_modules(),
            )
        # PEFT must cast inputs when FSDP leaves FP32 LoRA weights in place.
        if param_dtype is None and getattr(self.model_config, "lora_dtype", None) is not None:
            set_lora_input_casting(module, enabled=True)
        mixed_precision = MixedPrecision(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            buffer_dtype=buffer_dtype,
            cast_root_forward_inputs=cast_forward_inputs,
        )

        auto_wrap_policy = get_fsdp_wrap_policy(
            module=module,
            config=self.engine_config.wrap_policy,
            is_lora=self.model_config.lora_rank > 0,
        )

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Note: We force turn off CPUOffload because it causes incorrect results when using grad accumulation
        if self.engine_config.strategy == "fsdp":
            # cpu_offload:
            # - actor: None
            # - critic: None
            # - ref: CPUOffload(offload_params=True)

            # We force reference policy to use CPUOffload to save memory.
            # We force turn off CPUOffload for actor because it causes incorrect results when using grad accumulation
            cpu_offload = None
            if self.engine_config.forward_only:
                cpu_offload = CPUOffload(offload_params=True)
                self._is_offload_param = False
                self._is_offload_optimizer = False

            module = FSDP(
                module,
                param_init_fn=init_fn,
                auto_wrap_policy=auto_wrap_policy,
                device_id=get_device_id(),
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                sync_module_states=True,
                device_mesh=self.device_mesh,
                forward_prefetch=self.engine_config.forward_prefetch,
                use_orig_params=self.engine_config.use_orig_params,
                cpu_offload=cpu_offload,
            )
        elif self.engine_config.strategy == "fsdp2":
            # - actor: offload_policy
            # - critic: offload_policy
            # - ref: CPUOffloadPolicy(pin_memory=True)
            assert CPUOffloadPolicy is not None, "PyTorch version >= 2.4 is required for using fully_shard API (FSDP2)"
            mp_policy = MixedPrecisionPolicy(
                param_dtype=param_dtype,
                reduce_dtype=reduce_dtype,
                cast_forward_inputs=cast_forward_inputs,
            )
            offload_policy = None
            if self.engine_config.offload_policy or self.engine_config.forward_only:
                self._is_offload_param = False
                self._is_offload_optimizer = False
                offload_policy = CPUOffloadPolicy(pin_memory=True)
                self._uses_fsdp2_cpu_offload_policy = True

            fsdp_kwargs = {
                "mesh": fsdp_mesh,
                "mp_policy": mp_policy,
                "offload_policy": offload_policy,
                "reshard_after_forward": self.engine_config.reshard_after_forward,
            }
            full_state = module.state_dict() if load_plan is None else None
            apply_fsdp2(module, fsdp_kwargs, self.engine_config, ignored_names=ignored_names)
            if load_plan is None:
                fsdp2_load_full_state_dict(module, full_state, fsdp_mesh, offload_policy)
            else:
                with fsdp2_load_step(fsdp_mesh), torch.no_grad():
                    module.to_empty(device=torch.device(fsdp_mesh.device_type))
                    load_plan.load_local_state(module, fsdp_mesh, self.engine_config.seed)
        else:
            raise NotImplementedError(f"Unknown strategy {self.engine_config.strategy}")

        if param_dtype is not None:
            module._verl_fsdp_param_dtype = param_dtype

        if torch.distributed.get_world_size() == 1 and fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.FULL_STATE_DICT,
                state_dict_config=FullStateDictConfig(),
            )
        elif fsdp_version(module) == 1:
            FSDP.set_state_dict_type(
                module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        return module

    def _build_scheduler(self):
        return build_scheduler(self.model_config)

    def _build_optimizer(self, module):
        from verl.workers.config.optimizer import build_optimizer

        adapter = DiffusionModelBase.get_class(self.model_config)
        groups = adapter.get_optimizer_param_groups(module, self.model_config)
        if groups is None:
            return build_optimizer(module.parameters(), self.optimizer_config)
        if self.engine_config.strategy == "fsdp" and not self.engine_config.use_orig_params:
            raise ValueError("Optimizer parameter groups require use_orig_params=True under FSDP1 or use FSDP2")
        return build_optimizer(groups, self.optimizer_config)

    def _build_lr_scheduler(self, optimizer):
        from verl.utils.tensor.torch_functional import (
            get_constant_schedule_with_warmup,
            get_cosine_schedule_with_warmup,
        )

        optim_config = self.optimizer_config

        total_steps = optim_config.total_training_steps
        num_warmup_steps = optim_config.lr_warmup_steps
        lr_scheduler_type = optim_config.lr_scheduler_type
        min_lr_ratio = optim_config.min_lr_ratio
        num_cycles = optim_config.num_cycles
        zero_indexed_step = optim_config.zero_indexed_step
        if num_warmup_steps <= 0:
            num_warmup_steps_ratio = optim_config.lr_warmup_steps_ratio
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        if self.rank == 0:
            print(f"Total steps: {total_steps}, num_warmup_steps: {num_warmup_steps}")

        if lr_scheduler_type == "constant":
            lr_scheduler = get_constant_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=num_warmup_steps)
        elif lr_scheduler_type == "cosine":
            lr_scheduler = get_cosine_schedule_with_warmup(
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_steps,
                min_lr_ratio=min_lr_ratio,
                num_cycles=num_cycles,
                zero_indexed_step=zero_indexed_step,
            )
        else:
            raise NotImplementedError(f"LR scheduler type {lr_scheduler_type} is not supported")
        return lr_scheduler

    def ensure_aux_optimizer(self, name: str, params, optimizer_config) -> None:
        """Lazily build an auxiliary optimizer and restore its checkpoint state."""
        if name in self.aux_optimizers:
            return
        from verl.workers.config.optimizer import build_optimizer

        optimizer = build_optimizer(params, optimizer_config)
        self.aux_optimizers[name] = optimizer
        self.aux_lr_schedulers[name] = self._build_lr_scheduler(optimizer)
        pending = self._pending_aux_optimizer_state
        state = pending.pop(name, None) if pending is not None else None
        if pending is not None and not pending:
            self._pending_aux_optimizer_state = None
        if state is not None:
            self._restore_aux_optimizer_state(name, state)

    def _restore_aux_optimizer_state(self, name: str, state: dict) -> None:
        if state.get("optimizer") is not None:
            self.aux_optimizers[name].load_state_dict(state["optimizer"])
        if state.get("lr_scheduler") is not None:
            self.aux_lr_schedulers[name].load_state_dict(state["lr_scheduler"])

    def _prepare_sharded_load_module(self, load_plan: FSDP2LoadPlan) -> torch.nn.Module:
        from verl.utils.tensor.torch_dtypes import PrecisionType

        if (
            self.engine_config.strategy != "fsdp2"
            or self.engine_config.offload_policy
            or self.engine_config.forward_only
        ):
            raise ValueError(
                "The FSDP2 load plan requires strategy=fsdp2 with forward_only=false and offload_policy=false"
            )
        if self._is_lora and resolve_lora_config(self.model_config).adapter_path is not None:
            raise ValueError("The FSDP2 load plan expects new adapters. Restore adapter weights from a checkpoint.")
        model_dtype = self._model_dtype()
        param_dtype = (self.engine_config.mixed_precision or {}).get("param_dtype")
        if param_dtype is not None and PrecisionType.to_dtype(param_dtype) != model_dtype:
            raise ValueError(
                f"FSDP2 load plan requires mixed_precision.param_dtype={param_dtype!r} to match "
                f"model_dtype={model_dtype}. Set them to the same dtype or omit mixed_precision.param_dtype."
            )
        with torch.device("meta"):
            module = load_plan.build_module(model_dtype)
        if self.model_config.enable_gradient_checkpointing:
            self._configure_gradient_checkpointing(module)
        module.can_generate = lambda: False
        return module

    def _prepare_training_module(self, module: torch.nn.Module) -> torch.nn.Module:
        from diffusers import ContextParallelConfig

        if self._is_lora:
            module = self._build_lora_module(module)
        else:
            DiffusionModelBase.get_class(self.model_config).configure_trainable_params(module, self.model_config)

        if self.use_ulysses_sp:
            sp_size = self.ulysses_sequence_parallel_size
            module.enable_parallelism(
                config=ContextParallelConfig(ulysses_degree=sp_size, mesh=self.ulysses_device_mesh)
            )

        # Compile after adapter injection and before FSDP2 installs its sharding hooks.
        _maybe_compile_repeated_blocks(module, self.model_config, self.engine_config)
        return module

    def _build_model_optimizer(self):
        from verl.utils.tensor.model import print_model_size

        model_cls = DiffusionModelBase.get_class(self.model_config)
        load_plan = model_cls.fsdp2_load_plan(self.model_config)
        if load_plan is None:
            module = self._prepare_training_module(self._build_module())
            scheduler = self._build_scheduler()
        else:
            if self.device_mesh.ndim != 1:
                raise ValueError("The FSDP2 load plan requires a 1D mesh")
            with fsdp2_load_step(self.device_mesh):
                module = self._prepare_training_module(self._prepare_sharded_load_module(load_plan))
                for name, tensor in (*module.named_parameters(), *module.named_buffers()):
                    if not tensor.is_meta:
                        raise ValueError(f"FSDP2 load plan must build all parameters and buffers on meta: {name}")
                scheduler = self._build_scheduler()

        # Synchronize all distributed processes before proceeding
        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(module)
        log_gpu_memory_usage("After init model from Diffusers AutoModel", logger=logger)

        # Wrap model with FSDP for distributed training (sharding, mixed precision, etc.)
        log_gpu_memory_usage("Before FSDP", logger=None)
        if load_plan is None:
            module = self._build_fsdp_module(module)
        else:
            module = self._build_fsdp_module(module, load_plan=load_plan)
        log_gpu_memory_usage("After FSDP", logger=None)

        if not self.engine_config.forward_only:
            # Initialize optimizer with model parameters and config settings
            optimizer = self._build_optimizer(module)
            # Create learning rate scheduler with warmup and decay settings
            lr_scheduler = self._build_lr_scheduler(optimizer)
        else:
            optimizer = None
            lr_scheduler = None

        self.module = module
        self.scheduler = scheduler
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        if not self.engine_config.forward_only:
            DiffusionModelBase.get_class(self.model_config).configure_optimizers(self)

    def train_mode(self, **kwargs):
        """
        Return a context manager that switches to training mode with FSDP-specific handling.

        Includes parameter and optimizer offload entry/exit.
        """
        return EngineTrainModeCtx(self, **kwargs)

    def train_batch(self, data: TensorDict, loss_function: Callable) -> Any:
        outputs = super().train_batch(data, loss_function)
        DiffusionModelBase.get_class(self.model_config).after_optimizer_step(self, data)
        return outputs

    def eval_mode(self, **kwargs):
        """
        Return a context manager that switches to evaluation mode with FSDP-specific handling.

        Includes activation offload entry/exit.
        """
        return EngineEvalModeCtx(self, **kwargs)

    def get_data_parallel_rank(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh["dp"].get_local_rank()
        else:
            return torch.distributed.get_rank()

    def get_data_parallel_size(self):
        return torch.distributed.get_world_size() // self.ulysses_sequence_parallel_size

    def get_data_parallel_group(self):
        if self.ulysses_device_mesh is not None:
            return self.ulysses_device_mesh.get_group(mesh_dim="dp")
        else:
            return torch.distributed.group.WORLD

    def get_model_parallel_group(self):
        raise NotImplementedError

    def get_context_parallel_group(self):
        raise NotImplementedError

    @staticmethod
    def _materialize_step_scalars(output_lst):
        """Batch the transfer of detached losses and mean metrics before DP aggregation."""
        pending = defaultdict(list)
        for output in output_lst:
            losses = output.get("loss", [])
            for index, value in enumerate(losses):
                if isinstance(value, torch.Tensor):
                    pending[value.device, value.dtype].append((losses, index, value))
            for metrics in output.get("metrics", []):
                for key, value in metrics.items():
                    if isinstance(value, torch.Tensor):
                        pending[value.device, value.dtype].append((metrics, key, value))

        for entries in pending.values():
            values = torch.stack([value.reshape(()) for _, _, value in entries]).tolist()
            for (container, key, _), value in zip(entries, values, strict=True):
                if isinstance(key, str):
                    value = Metric(aggregation=AggregationType.MEAN, value=value)
                container[key] = value

    def postprocess_batch_func(self, output_lst, indices, data: TensorDict):
        self._materialize_step_scalars(output_lst)
        model_output = {}
        losses = []
        aggregated_metrics = {}

        for output in output_lst:
            # model output list
            model_output_lst = {}
            if "model_output" in output:
                for model_output_dict in output["model_output"]:
                    for key, val in model_output_dict.items():
                        model_output_lst.setdefault(key, []).append(val)
                for key, val in model_output_lst.items():
                    model_output.setdefault(key, []).append(torch.stack(val, dim=1))  # (bsz, steps, ...)
            # loss
            if "loss" in output:
                losses.append(output["loss"])

            # metrics
            if "metrics" in output:
                for metrics in output["metrics"]:
                    append_to_dict(aggregated_metrics, metrics)

        # concat results from micro batches
        for key, val in model_output.items():
            model_output[key] = torch.concat(val, dim=0)  # (global_bsz, steps, ...)

        output = {
            "model_output": model_output,  # a dict of tensors in shape (global_bsz, steps, ...)
            "loss": losses,  # micro-batch step-wise losses
            "metrics": aggregated_metrics,
        }

        return output

    @staticmethod
    def _unpad_nested_embeds(
        embeds: torch.Tensor, mask: torch.Tensor | None, key: str = "prompt_embeds"
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Restore dense embeddings and their mask, if supplied."""
        lengths = embeds.offsets().diff()
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or not mask.is_nested:
                raise ValueError(f"Nested {key} requires a nested {key}_mask.")
            if not torch.equal(lengths, mask.offsets().diff()):
                raise ValueError(f"Nested {key} and {key}_mask must have matching per-sample lengths.")

        batch_size = embeds.size(0)
        max_seq_len = lengths.max().item()
        embeds = torch.nested.to_padded_tensor(
            embeds, padding=0, output_size=(batch_size, max_seq_len, embeds.size(-1))
        )
        if mask is not None:
            mask = torch.nested.to_padded_tensor(mask, padding=0, output_size=(batch_size, max_seq_len))
        return embeds, mask

    @staticmethod
    def _pad_embeds_for_sp(
        embeds: torch.Tensor, mask: torch.Tensor | None, sp_size: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Pad the sequence dimension to a multiple of sp_size and mask added tokens."""
        pad_len = -embeds.size(1) % sp_size
        if pad_len:
            if mask is None:
                mask = embeds.new_ones(embeds.shape[:2], dtype=torch.bool)
            embeds = torch.nn.functional.pad(embeds, (0, 0, 0, pad_len))
            mask = torch.nn.functional.pad(mask, (0, pad_len))
        return embeds, mask

    def _prepare_prompt_tensor(
        self, embeds: torch.Tensor | None, mask: torch.Tensor | None, key: str
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not isinstance(embeds, torch.Tensor):
            return embeds, mask
        if embeds.is_nested:
            embeds, mask = self._unpad_nested_embeds(embeds, mask, key)
        elif isinstance(mask, torch.Tensor) and mask.is_nested:
            raise ValueError(f"Dense {key} requires a dense {key}_mask.")
        if self.use_ulysses_sp:
            embeds, mask = self._pad_embeds_for_sp(embeds, mask, self.ulysses_sequence_parallel_size)
        return embeds, mask

    def _unpad_condition_rows(self, micro_batch: TensorDict) -> None:
        """Restore dense condition rows in place and check the declared row counts.

        Adapters slice rows with ``[:, :count]``, which the jagged dimension produced
        by ``embeds_padding_2_no_padding`` does not support.
        """
        restored = {}
        for key in self.model_config.condition_row_fields:
            values = micro_batch.get(key, None)
            if not isinstance(values, torch.Tensor):
                continue
            mask_key = f"{key}_mask"
            mask = micro_batch.get(mask_key, None)
            if values.is_nested:
                if mask is None:
                    raise ValueError(f"Nested {key} requires a nested {mask_key}.")
                values, mask = self._unpad_nested_embeds(values, mask, key)
                restored[key] = values
                restored[mask_key] = mask
            elif isinstance(mask, torch.Tensor) and mask.is_nested:
                raise ValueError(f"Dense {key} requires a dense {mask_key}.")

            count_key = key.replace("_rows", "_row_count")
            counts = micro_batch.get(count_key, None)
            if isinstance(mask, torch.Tensor) and isinstance(counts, torch.Tensor):
                declared = counts.reshape(counts.shape[0], -1)[:, 0].to(mask.device)
                valid = mask.long().sum(dim=1)
                if not torch.equal(valid, declared):
                    raise ValueError(
                        f"{mask_key} valid rows {valid.tolist()} do not match {count_key} {declared.tolist()}."
                    )

        # Validate every modality before updating the batch.
        micro_batch.update(restored)

    @abstractmethod
    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        """Run forward/backward over a batch; implemented by algorithm-specific subclasses."""
        pass

    @abstractmethod
    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        """Build model inputs for one diffusion step; implemented by algorithm-specific subclasses."""
        pass

    @abstractmethod
    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        """Post-process raw model output; implemented by algorithm-specific subclasses."""
        pass

    @abstractmethod
    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        """Run one diffusion step forward (and loss); implemented by algorithm-specific subclasses."""
        pass

    def optimizer_zero_grad(self):
        """
        Zero gradients and enforce FSDP grad-clipping logic.
        """
        self.optimizer.zero_grad()
        for optimizer in self.aux_optimizers.values():
            optimizer.zero_grad()

    def _optimizer_step_impl(
        self, optimizer, clip_grad, *, zero_grad_after: bool, raise_on_non_finite: bool, parameters=None
    ):
        if parameters is None:
            if isinstance(self.module, FSDP):
                grad_norm = self.module.clip_grad_norm_(clip_grad)
            elif isinstance(self.module, FSDPModule):
                grad_norm = fsdp2_clip_grad_norm_(self.module.parameters(), max_norm=clip_grad)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), max_norm=clip_grad)
        elif isinstance(self.module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(parameters, max_norm=clip_grad)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=clip_grad)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if not torch.isfinite(grad_norm):
            optimizer.zero_grad()
            if raise_on_non_finite:
                raise FloatingPointError(f"Optimizer produced a non-finite gradient norm: {grad_norm}.")
            logger.warning("grad_norm is not finite: %s; skipping this optimizer step.", grad_norm)
        else:
            optimizer.step()
        if zero_grad_after:
            optimizer.zero_grad()
        return grad_norm.item()

    def optimizer_step(self):
        """
        Clip gradients, skip update if non-finite, and step optimizer.

        Returns:
            grad_norm (float): Norm of gradients before clipping.
        """
        assert self.optimizer_config.clip_grad is not None
        return self._optimizer_step_impl(
            self.optimizer,
            self.optimizer_config.clip_grad,
            zero_grad_after=False,
            raise_on_non_finite=self.raise_on_non_finite_optimizer_step,
        )

    def aux_optimizer_step(self, name: str, clip_grad: float) -> float:
        """Step an auxiliary optimizer with fail-closed gradient validation."""
        optimizer = self.aux_optimizers[name]
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        return self._optimizer_step_impl(
            optimizer,
            clip_grad,
            zero_grad_after=True,
            raise_on_non_finite=True,
            parameters=parameters,
        )

    def lr_scheduler_step(self):
        """
        Advance FSDP scheduler and return updated learning rate.
        """
        self.lr_scheduler.step()
        for scheduler in self.aux_lr_schedulers.values():
            scheduler.step()
        lr = self.lr_scheduler.get_last_lr()[0]  # only return the first group
        return lr

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move FSDP model and/or optimizer to CPU or GPU with offload support.
        Note that this function executes irrespective of offload config. It serves as manual control
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        if self.engine_config.forward_only:
            # force cpu_offload
            return

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_fsdp_model_to_gpu(self.module)
            if optimizer and self.optimizer is not None:
                load_fsdp_optimizer(self.optimizer, device)
            if optimizer:
                for aux_optimizer in self.aux_optimizers.values():
                    load_fsdp_optimizer(aux_optimizer, device)
        elif device == "cpu":
            if model:
                offload_fsdp_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_fsdp_optimizer(self.optimizer)
            if optimizer:
                for aux_optimizer in self.aux_optimizers.values():
                    offload_fsdp_optimizer(aux_optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def _aux_optimizer_state_path(self, local_path: str) -> str:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        return os.path.join(local_path, f"aux_optim_world_size_{world_size}_rank_{rank}.pt")

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        """
        Save FSDP checkpoint, handling parameter offload as needed.
        """
        origin_module_device = next(self.module.parameters()).device.type
        if (self._is_offload_param or origin_module_device == "cpu") and not getattr(
            self, "_uses_fsdp2_cpu_offload_policy", False
        ):
            load_fsdp_model_to_gpu(self.module)

        save_aux = bool(self.aux_optimizers) and (
            self.checkpoint_manager.should_save_optimizer or self.checkpoint_manager.should_save_extra
        )
        state_path = None
        if save_aux:
            os.makedirs(local_path, exist_ok=True)
            state_path = self._aux_optimizer_state_path(local_path)
            torch.save(
                {
                    name: {
                        "optimizer": optimizer.state_dict() if self.checkpoint_manager.should_save_optimizer else None,
                        "lr_scheduler": self.aux_lr_schedulers[name].state_dict()
                        if self.checkpoint_manager.should_save_extra
                        else None,
                    }
                    for name, optimizer in self.aux_optimizers.items()
                },
                state_path,
            )
        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
        if save_aux and hdfs_path is not None:
            hdfs_io.makedirs(hdfs_path, exist_ok=True)
            hdfs_io.copy(src=state_path, dst=os.path.join(hdfs_path, os.path.basename(state_path)))
        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)
        gc.collect()
        aggressive_empty_cache(force_sync=True)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        """
        Load FSDP checkpoint, restoring parameters and optimizer state.
        """
        import torch

        _validate_checkpoint_base(self.module, local_path)
        local_state_path = self._aux_optimizer_state_path(local_path)
        remote_state_path = self._aux_optimizer_state_path(hdfs_path) if hdfs_path is not None else None
        requires_aux = bool(self.aux_optimizers) or bool(self.expected_aux_optimizers)
        load_aux = self.checkpoint_manager.should_load_optimizer or self.checkpoint_manager.should_load_extra
        state = None
        if requires_aux and load_aux:
            source = (
                local_state_path if os.path.exists(local_state_path) or remote_state_path is None else remote_state_path
            )
            state = torch.load(copy_to_local(source), map_location="cpu", weights_only=False)
        elif load_aux and os.path.exists(local_state_path):
            state = torch.load(local_state_path, map_location="cpu", weights_only=False)
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.module)

        with _require_named_lora_state(self.module):
            self.checkpoint_manager.load_checkpoint(
                local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
            )

        self._pending_aux_optimizer_state = None
        if state is not None:
            pending = {
                name: {
                    "optimizer": entry.get("optimizer") if self.checkpoint_manager.should_load_optimizer else None,
                    "lr_scheduler": entry.get("lr_scheduler") if self.checkpoint_manager.should_load_extra else None,
                }
                for name, entry in state.items()
            }
            for name in list(self.aux_optimizers):
                if name in pending:
                    self._restore_aux_optimizer_state(name, pending.pop(name))
            self._pending_aux_optimizer_state = pending or None

        torch.distributed.barrier()
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.optimizer)
            for optimizer in self.aux_optimizers.values():
                offload_fsdp_optimizer(optimizer)

    def get_per_tensor_param(
        self, layered_summon=False, base_sync_done=False, adapter_name: str | None = None, **kwargs
    ):
        """Export the transformer weights for a rollout-engine weight sync."""
        log_gpu_memory_usage("Before load_fsdp_model_to_gpu", logger=logger)

        # FSDP2 CPUOffloadPolicy owns CPU<->GPU placement; calling model.to(device) here
        # fails the _apply tensor swap on the CPU-resident params. The per-DTensor
        # gather in lora_export still produces GPU tensors for the sync.
        if not self._uses_fsdp2_cpu_offload_policy:
            load_fsdp_model_to_gpu(self.module)

        log_gpu_memory_usage("After load_fsdp_model_to_gpu", logger=logger)

        def _offload_to_cpu():
            log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=logger)
            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.module)
            log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=logger)

        # "transformer." prefix keeps the names compatible with the rollout engine.
        return export_lora_for_sync(
            self.module,
            model_config=self.model_config,
            base_sync_done=base_sync_done,
            adapter_name=adapter_name,
            layered_summon=layered_summon,
            is_diffusers=True,
            key_prefix="transformer.",
            adapter_context=lambda: self.use_adapter(adapter_name) if adapter_name is not None else nullcontext(),
            offload_fn=_offload_to_cpu,
        )

    def _prepare_timestep_staging(self, data: TensorDict, timesteps_key: str) -> tuple[dict[str, int], list[str]]:
        """Validate CPU inputs and describe the Qwen-Image fields consumed by each step."""
        timesteps = data.get(timesteps_key, None)
        if not isinstance(timesteps, torch.Tensor) or timesteps.ndim != 2 or 0 in timesteps.shape:
            raise ValueError("Timestep staging requires a nonempty (batch, timesteps) tensor.")
        num_steps = timesteps.shape[1]
        shared_keys = [
            "prompt_embeds",
            "prompt_embeds_mask",
            "negative_prompt_embeds",
            "negative_prompt_embeds_mask",
            "height",
            "width",
            "vae_scale_factor",
            "gradient_accumulation_steps",
            "sp_size",
        ]
        if timesteps_key == "all_timesteps":
            shared_keys.append("valid_trajectory")
            latents = data.get("all_latents", None)
            if not isinstance(latents, torch.Tensor) or latents.ndim != 4 or latents.shape[1] != num_steps + 1:
                raise ValueError("Staged PPO all_latents must have shape (batch, timesteps + 1, tokens, channels).")
            required = ("all_timesteps", "all_latents", "advantages", "prompt_embeds")
            step_fields = dict.fromkeys(("all_timesteps", *PPO_LOSS_STEP_FIELDS), 1)
            step_fields["all_latents"] = 2
        else:
            latents = data.get("latents_clean", None)
            if not isinstance(latents, torch.Tensor) or latents.ndim != 3:
                raise ValueError("Staged NFT latents_clean must have shape (batch, tokens, channels).")
            required = ("train_timesteps", "reward_prob", "latents_clean", "prompt_embeds", "prompt_embeds_mask")
            step_fields = {"train_timesteps": 1, "reward_prob": 1}
            shared_keys.append("latents_clean")
            noise = data.get("forward_noise", None)
            if noise is not None:
                if not isinstance(noise, torch.Tensor):
                    raise ValueError("Staged NFT forward_noise must be a tensor.")
                if noise.shape == latents.shape:
                    shared_keys.append("forward_noise")
                elif noise.shape == (latents.shape[0], num_steps, *latents.shape[1:]):
                    step_fields["forward_noise"] = 1
                else:
                    raise ValueError("Staged NFT forward_noise must match latents_clean or add a timestep dimension.")
        for key in required:
            if not isinstance(data.get(key, None), torch.Tensor):
                raise ValueError(f"Timestep staging requires tensor input {key!r}.")
        step_fields = {key: width for key, width in step_fields.items() if data.get(key, None) is not None}
        for key, width in step_fields.items():
            value = data[key]
            if not isinstance(value, torch.Tensor) or value.ndim < 2 or value.shape[1] != num_steps + width - 1:
                raise ValueError(f"Staged input {key!r} has an incompatible timestep dimension.")
        for key, value in data.select(*shared_keys, *step_fields, strict=False).items():
            if isinstance(value, torch.Tensor) and (value.device.type != "cpu" or value.requires_grad):
                raise ValueError(f"Timestep staging requires CPU inputs without gradients, got {key!r}.")
        return step_fields, shared_keys

    def _iter_staged_steps(
        self,
        micro_batch: TensorDict,
        step_fields: dict[str, int],
        shared_keys: list[str],
        num_steps: int,
        chunk_size: int,
    ) -> Iterator[TensorDict]:
        """Yield timestep views whose shared storage must be treated as read-only."""
        device = get_device_id()
        shared = micro_batch.select(*shared_keys, strict=False).to(device)
        trailing_endpoints = {}
        for start in range(0, num_steps, chunk_size):
            end = min(start + chunk_size, num_steps)
            staged = {}
            for key, width in step_fields.items():
                previous = trailing_endpoints.pop(key, None)
                first = start if previous is None else start + 1
                staged[key] = micro_batch[key][:, first : end + width - 1].to(device)
                if chunk_size > 1 and width == 2 and end < num_steps:
                    trailing_endpoints[key] = staged[key][:, -1:].clone()
                if previous is not None:
                    staged[key] = torch.cat((previous, staged[key]), dim=1)
                    del previous
            for offset in range(end - start):
                step_batch = shared.clone(recurse=False)
                for key, width in step_fields.items():
                    step_batch[key] = staged[key] if chunk_size == 1 else staged[key][:, offset : offset + width]
                yield step_batch
                del step_batch
            del staged

    def get_per_tensor_param_shard(self, **kwargs):
        """Like :meth:`get_per_tensor_param`, but yields each rank's *local* shard
        ``(name, local_flat_shard, ShardSpec)`` instead of all-gathering full
        tensors. Consumed by the ``omni_delta_sharded`` checkpoint engine, which byte-diffs
        each rank's shard against a pinned snapshot; non-LoRA base path only. Names
        match the full export (``convert_weight_keys`` plus the ``transformer.``
        prefix) so HF coordinates are what the rollout pipelines already load, and
        the cast rule matches too (DTensors bf16, plain tensors native) so the
        pinned diff base is bit-identical to the seed sync's full export.
        """
        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if hasattr(peft_model, "peft_config"):
            raise NotImplementedError(
                "omni_delta_sharded shard export supports full-weight training only; LoRA runs "
                "keep the adapter (merge=false) or merged full-weight (merge=true) sync paths."
            )

        # Staging rule mirrors verl's FSDP engine: FSDP1's sharded state-dict export runs
        # through the unshard machinery and needs GPU-resident params; FSDP2 state_dict()
        # only collects DTensor refs and the generator below stages each shard lazily.
        _needs_staging = fsdp_version(self.module) == 1
        if _needs_staging and not self._uses_fsdp2_cpu_offload_policy:
            load_fsdp_model_to_gpu(self.module)
        params = self.module.state_dict()
        params = convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
        if _needs_staging and self._is_offload_param:
            offload_fsdp_model_to_cpu(self.module)

        device = get_device_id()

        def _gen():
            for name, param in params.items():
                spec = ShardSpec.from_param(param)
                p = param.to(device, non_blocking=True)
                # Same cast rule as the full export: DTensors bf16, plain tensors
                # native dtype. The pinned diff base must be bit-identical to what
                # the seed (full) export sent the rollout, or steady deltas drift
                # from the nccl path on FSDP1 / non-DTensor entries.
                if isinstance(param, DTensor) and p.is_floating_point():
                    p = p.to(torch.bfloat16, non_blocking=True)
                local = p.to_local() if hasattr(p, "to_local") else p
                yield f"transformer.{name}", local.reshape(-1), spec

        return _gen(), None

    def _hf_delta_entry(self, name, spec, place, lidx, lval):
        """Per-param HF delta entry builder: diffusers params are identity params
        (weight name == HF name after conversion, coordinates translate directly)."""
        from verl.workers.engine.utils import _hf_entry_identity

        if spec.to_hf_chunk is not None:
            raise NotImplementedError(
                f"{name}: the diffusers engine only handles identity params; "
                "converter specs belong to the engine that declared them"
            )
        return _hf_entry_identity(name, spec, place, lidx, lval)

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Yield the delta engine's steady payloads -- FINAL HF-coordinate entries
        ``(slots, dtype_str, counts, hf_idx, hf_val, gather_group)`` per parameter,
        byte-diffed against the pinned shard snapshot. Requires a prior
        :meth:`prime_delta_snapshots` call (the delta engine primes right after the
        seed sync)."""
        from verl.workers.engine.utils import hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen, _ = self.get_per_tensor_param_shard()
        return hf_delta_export(gen, self._delta_shard_snap, self._hf_delta_entry), None

    def _gradient_sync_context(self, *, is_last_micro_batch: bool):
        """Reuse verl FSDPEngine: skip reduce-scatter until the last accumulation step."""
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

        return FSDPEngine._gradient_sync_context(self, is_last_micro_batch=is_last_micro_batch)

    def _run_forward_backward_batch(
        self,
        data: TensorDict,
        loss_function: Callable,
        forward_only: bool,
        *,
        timesteps_key: str,
    ) -> dict:
        stage_inputs = tu.get_non_tensor_data(data, "enable_timestep_staging", default=False) and not forward_only
        if stage_inputs:
            step_fields, shared_keys = self._prepare_timestep_staging(data, timesteps_key)
            chunk_size = tu.get_non_tensor_data(data, "timestep_staging_chunk_size", default=1)
            if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
                raise ValueError("timestep_staging_chunk_size must be a positive integer.")
        num_timesteps = int(data[timesteps_key].shape[1])
        return_model_output = tu.get_non_tensor_data(data, "return_model_output", default=False)
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        gradient_accumulation_steps = len(micro_batches) * num_timesteps
        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()
        defer_sync = (not forward_only) and tu.get_non_tensor_data(
            data, "use_no_sync_for_gradient_accumulation", default=False
        )
        n_micro = len(micro_batches)

        for micro_idx, micro_batch in enumerate(micro_batches):
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            if stage_inputs:
                timestep_batches = self._iter_staged_steps(
                    micro_batch, step_fields, shared_keys, num_timesteps, chunk_size
                )
            else:
                timestep_batches = itertools.repeat(micro_batch.to(get_device_id()), num_timesteps)
            meta_info_lst = {"model_output": [], "loss": [], "metrics": []}
            # Forward and backward for each timestep
            with ctx:
                for step, step_batch in enumerate(timestep_batches):
                    is_last = micro_idx == n_micro - 1 and step == num_timesteps - 1
                    sync_ctx = self._gradient_sync_context(is_last_micro_batch=is_last) if defer_sync else nullcontext()
                    with sync_ctx:
                        loss, meta_info = self.forward_step(
                            step_batch,
                            loss_function=loss_function,
                            forward_only=forward_only,
                            step=0 if stage_inputs else step,
                        )
                        if not forward_only:
                            loss.backward()
                            if not return_model_output:
                                # Training consumers only need metrics; do not retain every timestep's latents.
                                meta_info.pop("model_output", None)
                    for key, val in meta_info.items():
                        meta_info_lst[key].append(val)
                    del step_batch
            output_lst.append(meta_info_lst)
            del timestep_batches

        # postprocess and return
        return self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)


@EngineRegistry.register(model_type="diffusion_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu", "xpu", "mlu"])
class PPODiffusersFSDPEngine(DiffusersFSDPEngine):
    """Diffusers FSDP engine with PPO forward/backward and I/O preparation."""

    supports_training_model_output = True

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        if (
            not forward_only
            and "reuse_proximal_anchor" in data
            and any(isinstance(module, torch.nn.Dropout) and module.p > 0 for module in self.module.modules())
        ):
            raise ValueError(
                "trainer.reuse_proximal_anchor=true requires a training forward without dropout, but the actor has "
                "active dropout modules, e.g. from the lora_dropout of an adapter loaded from model.lora_adapter_path."
            )
        custom_output = DiffusionModelBase.get_class(self.model_config).forward_backward_batch(
            self, data, loss_function, forward_only
        )
        if custom_output is not None:
            return custom_output
        return self._run_forward_backward_batch(data, loss_function, forward_only, timesteps_key="all_timesteps")

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        """
        Extract and pre-process universal tensors, then delegate architecture-specific
        input construction to the registered DiffusionModelBase subclass.

        Handles common tensor extraction and nested-embed unpadding here.
        Architecture-specific input dict construction is delegated to the model registry.
        """
        latents = micro_batch["all_latents"]
        timesteps = micro_batch["all_timesteps"]
        prompt_embeds, prompt_embeds_mask = self._prepare_prompt_tensor(
            tu.get(micro_batch, "prompt_embeds"), tu.get(micro_batch, "prompt_embeds_mask"), "prompt_embeds"
        )
        negative_prompt_embeds, negative_prompt_embeds_mask = self._prepare_prompt_tensor(
            tu.get(micro_batch, "negative_prompt_embeds"),
            tu.get(micro_batch, "negative_prompt_embeds_mask"),
            "negative_prompt_embeds",
        )
        self._unpad_condition_rows(micro_batch)
        return prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            micro_batch=micro_batch,
            step=step,
        )

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        log_prob, prev_sample_mean, std_dev_t, sqrt_dt = output
        return {
            "log_probs": log_prob,
            "prev_sample_mean": prev_sample_mean,
            "std_dev_t": std_dev_t,
            "sqrt_dt": sqrt_dt,
        }

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        model_inputs, negative_model_inputs = self.prepare_model_inputs(micro_batch=micro_batch, step=step)
        raw_output = forward_and_sample_previous_step(
            module=self.module,
            scheduler=self.scheduler,
            model_config=self.model_config,
            model_inputs=model_inputs,
            negative_model_inputs=negative_model_inputs,
            scheduler_inputs=micro_batch,
            step=step,
        )
        model_output = self.prepare_model_outputs(output=raw_output, micro_batch=micro_batch)

        if loss_function is not None:
            data = prepare_ppo_loss_data(micro_batch, step)
            tu.assign_non_tensor(data, defer_diffusion_metrics=True)
            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device_name)
            metrics = {}

        output = {
            # Training callers can ask for the log-probs; the other outputs are latent-sized.
            "model_output": model_output if forward_only else {"log_probs": model_output["log_probs"].detach()},
            "loss": loss.detach(),
            "metrics": metrics,
        }

        return loss, output


@EngineRegistry.register(
    model_type="diffusion_dpo_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu", "xpu", "mlu"]
)
class DPODiffusersFSDPEngine(DiffusersFSDPEngine):
    """Diffusers FSDP engine variant for diffusion DPO."""

    def _prepare_noisy_latents(self, micro_batch: TensorDict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latents = micro_batch.get("latents_clean", None)
        if latents is None:
            raise KeyError("Diffusion DPO training requires `latents_clean` in the micro batch.")

        return prepare_noisy_latents(
            latents=latents,
            scheduler=self.scheduler,
            noise=micro_batch.get(
                "noise", None
            ),  # if noise is not provided, sample noise and timesteps in the forward step
            timesteps=micro_batch.get(
                "timesteps", None
            ),  # if timesteps is not provided, sample timesteps in the forward step
        )

    def _prepare_prompt_embeds(
        self,
        prompt_embeds: torch.Tensor,
        prompt_embeds_mask: torch.Tensor | None,
        negative_prompt_embeds: torch.Tensor | None,
        negative_prompt_embeds_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Apply common nested-tensor and sequence-parallel padding to prompt embeds."""
        if not isinstance(prompt_embeds, torch.Tensor):
            raise TypeError("DPO requires a prompt_embeds tensor.")
        if not isinstance(prompt_embeds_mask, torch.Tensor):
            prompt_embeds_mask = None
        if not isinstance(negative_prompt_embeds, torch.Tensor):
            negative_prompt_embeds = None
        if not isinstance(negative_prompt_embeds_mask, torch.Tensor):
            negative_prompt_embeds_mask = None

        prompt_embeds, prompt_embeds_mask = self._prepare_prompt_tensor(
            prompt_embeds, prompt_embeds_mask, "prompt_embeds"
        )
        negative_prompt_embeds, negative_prompt_embeds_mask = self._prepare_prompt_tensor(
            negative_prompt_embeds, negative_prompt_embeds_mask, "negative_prompt_embeds"
        )
        return prompt_embeds, prompt_embeds_mask, negative_prompt_embeds, negative_prompt_embeds_mask

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        del step

        noisy_latents, noise, timesteps = self._prepare_noisy_latents(micro_batch)
        latent = micro_batch["latents_clean"].to(device=noise.device, dtype=noise.dtype)
        prompt_embeds = micro_batch["prompt_embeds"]
        prompt_embeds_mask = micro_batch.get("prompt_embeds_mask", None)
        negative_prompt_embeds = micro_batch.get("negative_prompt_embeds", None)
        negative_prompt_embeds_mask = micro_batch.get("negative_prompt_embeds_mask", None)
        prompt_embeds, prompt_embeds_mask, negative_prompt_embeds, negative_prompt_embeds_mask = (
            self._prepare_prompt_embeds(
                prompt_embeds=prompt_embeds,
                prompt_embeds_mask=prompt_embeds_mask,
                negative_prompt_embeds=negative_prompt_embeds,
                negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            )
        )

        model_inputs, negative_model_inputs = prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=noisy_latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            micro_batch=micro_batch,
            step=0,
        )
        return model_inputs, negative_model_inputs, {"noise": noise, "latent": latent, "timesteps": timesteps}

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        del micro_batch

        noise_pred, dpo_context = output

        return {
            "noise_pred": noise_pred,
            "noise": dpo_context["noise"],
            "latent": dpo_context["latent"],
            "timesteps": dpo_context["timesteps"],
        }

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        gradient_accumulation_steps = len(micro_batches)

        output_lst = []

        ctx = torch.no_grad() if forward_only else nullcontext()

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            meta_info_lst = {"model_output": [], "loss": [], "metrics": []}
            with ctx:
                # DPO is a one-shot flow-matching objective over final image latents,
                # not a reversed-sampling objective over every rollout timestep.
                loss, meta_info = self.forward_step(
                    micro_batch,
                    loss_function=loss_function,
                    forward_only=forward_only,
                    step=None,  # use random step for DPO
                )

                if not forward_only:
                    loss.backward()

                for key, val in meta_info.items():
                    meta_info_lst[key].append(val)

            output_lst.append(meta_info_lst)

        # postprocess and return
        return self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        model_inputs, negative_model_inputs, dpo_context = self.prepare_model_inputs(micro_batch=micro_batch, step=step)
        noise_pred = forward(
            module=self.module,
            model_config=self.model_config,
            model_inputs=model_inputs,
            negative_model_inputs=negative_model_inputs,
        )
        model_output = self.prepare_model_outputs(output=(noise_pred, dpo_context), micro_batch=micro_batch)

        if loss_function is not None:
            data = tu.get_tensordict({"sample_level_rewards": micro_batch["sample_level_rewards"]})
            uid = tu.get_non_tensor_data(micro_batch, "uid", default=None)
            tu.assign_non_tensor(
                data,
                gradient_accumulation_steps=tu.get_non_tensor_data(
                    micro_batch, "gradient_accumulation_steps", default=None
                ),
                sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=None),
            )
            if uid is not None:
                tu.assign_non_tensor(data, uid=uid)
            if micro_batch.get("ref_noise_pred", None) is not None:
                ref_noise_pred = micro_batch["ref_noise_pred"]
                if ref_noise_pred.ndim == model_output["noise_pred"].ndim + 1 and ref_noise_pred.shape[1] == 1:
                    ref_noise_pred = ref_noise_pred[:, 0]
                data["ref_noise_pred"] = ref_noise_pred
            if micro_batch.get("teacher_noise_pred", None) is not None:
                teacher_noise_pred = micro_batch["teacher_noise_pred"]
                if teacher_noise_pred.ndim == model_output["noise_pred"].ndim + 1 and teacher_noise_pred.shape[1] == 1:
                    teacher_noise_pred = teacher_noise_pred[:, 0]
                data["teacher_noise_pred"] = teacher_noise_pred
            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device_name)
            metrics = {}

        output = {
            "model_output": model_output,
            "loss": loss.detach().item(),
            "metrics": metrics,
        }

        return loss, output


@EngineRegistry.register(
    model_type="diffusion_nft_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu", "xpu", "mlu"]
)
class NFTDiffusersFSDPEngine(DiffusersFSDPEngine):
    """Diffusers FSDP engine for direct-preference / forward-process objectives (e.g. DiffusionNFT)."""

    _old_module: torch.nn.Module | None = None
    _reference_module: torch.nn.Module | None = None

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        DiffusionModelBase.get_class(model_config).validate_engine_config(engine_config)
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

    def initialize(self) -> None:
        """Keep the optimizer on the current policy and shard the frozen policies separately."""
        adapter_class = DiffusionModelBase.get_class(self.model_config)
        if self._is_lora or not getattr(adapter_class, "uses_old_prediction", True):
            return super().initialize()

        settings = resolve_lora_config(self.model_config)
        if settings.enabled or settings.adapters != ("default", "old"):
            raise ValueError("Full-weight training requires policy_state_adapters=[default, old] without LoRA.")
        if self.engine_config.strategy != "fsdp2" or self.use_ulysses_sp:
            raise ValueError("Full-weight policy snapshots require FSDP2 without sequence parallelism.")
        if self.engine_config.param_offload and not self.engine_config.offload_policy:
            raise ValueError("Use FSDP2 offload_policy for full-weight policy snapshots.")
        if adapter_class.fsdp2_load_plan(self.model_config) is not None:
            raise ValueError(
                "Full-weight policy snapshots do not support FSDP2 load plans. Use LoRA or the standard loader."
            )

        super().initialize()
        # The trainer copies current into old before restoring any saved policy state.
        self._old_module = self._build_frozen_policy()
        if adapter_class.uses_reference_prediction:
            self._reference_module = self._build_frozen_policy()
            self._reference_module.load_state_dict(self.module.state_dict())
        # The reference is rebuilt from the base model. The lagging rollout policy cannot be inferred from current.
        self._old_checkpoint_manager = FSDPCheckpointManager(
            model=self._old_module,
            checkpoint_config=CheckpointConfig(save_contents=["model"], load_contents=["model"]),
        )

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        if self._old_module is not None and self.checkpoint_manager.should_save_model:
            self._old_checkpoint_manager.save_checkpoint(
                local_path=os.path.join(local_path, "old_policy"), global_step=global_step
            )
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep, **kwargs)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        super().load_checkpoint(local_path, hdfs_path, del_local_after_load, **kwargs)
        if self._old_module is not None and self.checkpoint_manager.should_load_model:
            self._old_checkpoint_manager.load_checkpoint(
                local_path=os.path.join(local_path, "old_policy"), del_local_after_load=del_local_after_load
            )

    def _build_frozen_policy(self) -> torch.nn.Module:
        module = self._build_module().requires_grad_(False).eval()
        policy = self._build_fsdp_module(module)
        # Frozen policies have no backward pass to release the root's gathered weights.
        policy.set_reshard_after_forward(True)
        return policy

    def copy_adapter(self, source: str = "default", target: str = "old") -> None:
        """Handle the trainer's policy copy for either PEFT or full weights."""
        if self._old_module is None:
            return super().copy_adapter(source, target)
        self.ema_update_adapter(source, target, decay=0.0)

    @torch.no_grad()
    def ema_update_adapter(self, source: str = "default", target: str = "old", decay: float = 0.0) -> None:
        """Refresh old weights on each rank without gathering the full transformer."""
        if self._old_module is None:
            return super().ema_update_adapter(source, target, decay)
        if (source, target) != ("default", "old") or not 0.0 <= decay <= 1.0:
            raise ValueError("Full weights require default -> old with decay in [0, 1].")
        current = self.module.state_dict()
        if decay == 0.0:
            self._old_module.load_state_dict(current)
            return
        for name, weight in self._old_module.state_dict().items():
            source_weight = current[name]
            if isinstance(weight, DTensor):
                weight, source_weight = weight.to_local(), source_weight.to_local()
            if weight.is_floating_point():
                weight.lerp_(source_weight, 1.0 - decay)
            else:
                weight.copy_(source_weight)

    def get_per_tensor_param(
        self, layered_summon: bool = False, base_sync_done: bool = False, adapter_name: str | None = None, **kwargs
    ) -> tuple[Iterator[tuple[str, torch.Tensor]], dict | None]:
        """Select the rollout policy before the full-weight exporter reads its state dict."""
        if self._old_module is None or adapter_name in (None, "default"):
            return super().get_per_tensor_param(layered_summon, base_sync_done, adapter_name, **kwargs)
        if adapter_name != "old":
            raise ValueError(f"Unknown full-weight rollout policy: {adapter_name!r}")
        return export_lora_for_sync(
            self._old_module,
            model_config=self.model_config,
            base_sync_done=base_sync_done,
            is_diffusers=True,
            key_prefix="transformer.",
        )

    def _configure_gradient_checkpointing(self, module):
        DiffusionModelBase.get_class(self.model_config).configure_gradient_checkpointing(module, self.engine_config)

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        custom_output = DiffusionModelBase.get_class(self.model_config).forward_backward_batch(
            self, data, loss_function, forward_only
        )
        if custom_output is not None:
            return custom_output
        return self._run_forward_backward_batch(data, loss_function, forward_only, timesteps_key="train_timesteps")

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
        latents, timesteps, loss_context = DiffusionModelBase.get_class(self.model_config).prepare_training_inputs(
            micro_batch, step, self.scheduler
        )

        prompt_embeds = micro_batch["prompt_embeds"]
        prompt_embeds_mask = micro_batch["prompt_embeds_mask"]
        negative_prompt_embeds = micro_batch.get("negative_prompt_embeds", None)
        negative_prompt_embeds_mask = micro_batch.get("negative_prompt_embeds_mask", None)
        if not isinstance(prompt_embeds, torch.Tensor):
            raise TypeError("NFT requires a prompt_embeds tensor.")
        prompt_embeds, prompt_embeds_mask = self._prepare_prompt_tensor(
            prompt_embeds, prompt_embeds_mask, "prompt_embeds"
        )
        negative_prompt_embeds, negative_prompt_embeds_mask = self._prepare_prompt_tensor(
            negative_prompt_embeds, negative_prompt_embeds_mask, "negative_prompt_embeds"
        )
        self._unpad_condition_rows(micro_batch)
        model_inputs, negative_model_inputs = prepare_model_inputs(
            module=self.module,
            model_config=self.model_config,
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            micro_batch=micro_batch,
            step=step,
        )
        return model_inputs, negative_model_inputs, loss_context

    def prepare_model_outputs(self, output, micro_batch: TensorDict):
        predictions, loss_context = output
        return DiffusionModelBase.get_class(self.model_config).prepare_model_outputs(predictions, loss_context)

    def forward_step(self, micro_batch: TensorDict, loss_function, forward_only, step):
        model_inputs, negative_model_inputs, loss_context = self.prepare_model_inputs(
            micro_batch=micro_batch, step=step
        )

        adapter_class = DiffusionModelBase.get_class(self.model_config)
        predictions = {}
        if getattr(adapter_class, "uses_old_prediction", True):
            old_context = (
                self.use_adapter(adapter_class.old_policy_adapter) if self._old_module is None else nullcontext()
            )
            with old_context, torch.no_grad():
                old_prediction = forward(
                    module=self.module if self._old_module is None else self._old_module,
                    model_config=self.model_config,
                    model_inputs=model_inputs,
                    negative_model_inputs=negative_model_inputs,
                )
                predictions["old_prediction"] = (
                    old_prediction.detach()
                    if isinstance(old_prediction, torch.Tensor)
                    else tuple(prediction.detach() for prediction in old_prediction)
                )

        predictions["forward_prediction"] = forward(
            module=self.module,
            model_config=self.model_config,
            model_inputs=model_inputs,
            negative_model_inputs=negative_model_inputs,
        )

        if adapter_class.uses_reference_prediction:
            ref_context = self.disable_adapter() if self._reference_module is None else nullcontext()
            with torch.no_grad(), ref_context:
                ref_forward_prediction = adapter_class.forward_reference(
                    module=self.module if self._reference_module is None else self._reference_module,
                    model_config=self.model_config,
                    model_inputs=model_inputs,
                    negative_model_inputs=negative_model_inputs,
                )
                predictions["ref_forward_prediction"] = (
                    ref_forward_prediction.detach()
                    if isinstance(ref_forward_prediction, torch.Tensor)
                    else tuple(prediction.detach() for prediction in ref_forward_prediction)
                )

        model_output = self.prepare_model_outputs(output=(predictions, loss_context), micro_batch=micro_batch)

        if loss_function is not None:
            loss_inputs = DiffusionModelBase.get_class(self.model_config).prepare_loss_inputs(micro_batch, step)
            data = tu.get_tensordict(loss_inputs)
            tu.assign_non_tensor(
                data,
                gradient_accumulation_steps=tu.get_non_tensor_data(
                    micro_batch, "gradient_accumulation_steps", default=None
                ),
                sp_size=tu.get_non_tensor_data(micro_batch, "sp_size", default=None),
            )
            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            prediction = predictions["forward_prediction"]
            if not isinstance(prediction, torch.Tensor):
                prediction = prediction[0]
            loss = torch.tensor(1.0, device=prediction.device)
            metrics = {}

        output = {
            "model_output": model_output,
            "loss": loss.detach().item(),
            "metrics": metrics,
        }
        return loss, output


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: DiffusersFSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, DiffusersFSDPEngine)
        super().__enter__()
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, DiffusersFSDPEngine)

        # https://pytorch.org/docs/stable/notes/fsdp.html#fsdp-notes
        # unshard the root FSDP module
        if self.engine.engine_config.fsdp_size > 1:
            if fsdp_version(self.engine.module) == 1:
                self.engine.module._handle.reshard(True)
            elif fsdp_version(self.engine.module) == 2:
                self.engine.module.reshard()

        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: DiffusersFSDPEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, DiffusersFSDPEngine)
        super().__enter__()
        self.engine.module.train()
        DiffusionModelBase.get_class(self.engine.model_config).configure_train_mode(self.engine.module)

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, DiffusersFSDPEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


class CompositeARFSDPEngineWithLMHead(FSDPEngineWithLMHead):
    """Autoregressive backend for composite training.

    Pipeline-specific setup goes through ``DiffusionModelARBase`` after verl
    builds the language-model module. Under FSDP2, ``super()._build_fsdp_module``
    runs with verl-omni ``apply_fsdp2`` so adapter-declared frozen subtrees stay
    unsharded. Packages that do not train the AR leave the registry empty and
    both hooks become no-ops.
    """

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
        diffusion_model_config: DiffusionModelConfig,
    ):
        super().__init__(
            model_config=model_config,
            engine_config=engine_config,
            optimizer_config=optimizer_config,
            checkpoint_config=checkpoint_config,
        )
        self.diffusion_model_config = diffusion_model_config

    def _build_module(self):
        """Dispatch AR setup through ``DiffusionModelARBase`` when registered.

        The DiT adapter is not consulted: this module is verl's language-model engine.
        """
        module = super()._build_module()
        DiffusionModelARBase.maybe_configure_module(module, self.diffusion_model_config)
        return module

    def _build_fsdp_module(self, module):
        """Reuse verl's FSDP wrap; under FSDP2 inject AR ``ignored_names``.

        verl's ``FSDPEngine._build_fsdp_module`` calls upstream
        ``verl.workers.engine.fsdp.utils.fsdp_utils.apply_fsdp2`` without ``ignored_names``. For FSDP2
        we temporarily point that call at ``verl_omni.workers.engine.fsdp.utils.fsdp_utils.apply_fsdp2``
        with names from ``DiffusionModelARBase.get_fsdp_ignored_module_names``.
        FSDP1 keeps the parent path unchanged.
        """
        if self.engine_config.strategy != "fsdp2":
            return super()._build_fsdp_module(module)

        ar_cls = DiffusionModelARBase.peek_class(self.diffusion_model_config)
        ignored_names = (
            list(ar_cls.get_fsdp_ignored_module_names(self.diffusion_model_config)) if ar_cls is not None else []
        )

        import verl.workers.engine.fsdp.transformer_impl as transformer_impl

        from verl_omni.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2 as omni_apply_fsdp2

        def apply_fsdp2_with_ignored(model, fsdp_kwargs, config):
            return omni_apply_fsdp2(model, fsdp_kwargs, config, ignored_names=ignored_names)

        original_apply_fsdp2 = transformer_impl.apply_fsdp2
        transformer_impl.apply_fsdp2 = apply_fsdp2_with_ignored
        try:
            return super()._build_fsdp_module(module)
        finally:
            transformer_impl.apply_fsdp2 = original_apply_fsdp2


@EngineRegistry.register(model_type="diffusion_composite_model", backend=["fsdp", "fsdp2"], device=["cuda", "npu"])
class CompositeFSDPEngine(BaseEngine):
    """Composite engine delegating to separate AR and DiT FSDP backends.
    Intialize two seperate engines.
    Two seperate paths for inference, since rollout phase got intermediate results as inputs.

    With ``model.freeze_diffusion=true``, only the AR engine is built and
    :meth:`next_stage` stays on the AR sub-engine (DiT rollout still lives in
    the separate rollout worker).
    """

    DIT_CHECKPOINT_SUBDIR = "transformer"
    AR_CHECKPOINT_SUBDIR = "text_encoder"

    def build_ar_hf_model_config(self, diffusion_model_config: DiffusionModelConfig) -> HFModelConfig:
        """Build an HF config pointing at the diffusion pipeline text-encoder subfolder."""
        subfolder = getattr(diffusion_model_config, "text_encoder_subfolder", None) or self.AR_CHECKPOINT_SUBDIR
        text_encoder_path = os.path.join(diffusion_model_config.local_path, subfolder)
        ar_target_modules = getattr(diffusion_model_config.ar, "target_modules", None)
        if ar_target_modules is None:
            ar_target_modules = getattr(diffusion_model_config, "target_modules", None)
        return HFModelConfig(
            path=text_encoder_path,
            trust_remote_code=diffusion_model_config.trust_remote_code,
            use_shm=diffusion_model_config.use_shm,
            enable_gradient_checkpointing=diffusion_model_config.enable_gradient_checkpointing,
            use_fused_kernels=bool(getattr(diffusion_model_config, "use_fused_kernels", False)),
            lora_rank=diffusion_model_config.lora_rank,
            lora_alpha=diffusion_model_config.lora_alpha,
            target_modules=ar_target_modules,
            target_parameters=diffusion_model_config.target_parameters,
            exclude_modules=diffusion_model_config.exclude_modules,
            lora_adapter_path=getattr(diffusion_model_config, "lora_adapter_path", None),
            lora=getattr(diffusion_model_config, "lora", {}),  # currently only support "merge: True"
            load_tokenizer=False,
            override_config=diffusion_model_config.ar.override_config,
        )

    @staticmethod
    def build_ar_optimizer_config(
        optimizer_config: FSDPOptimizerConfig,
        model_config: DiffusionModelConfig,
    ) -> FSDPOptimizerConfig:
        """Copy the DiT optimizer and overlay ``model.ar.optim`` fields that are set."""
        overrides = {
            key: value for key, value in model_config.ar.optim.items() if value is not None and key != "_target_"
        }
        return type(optimizer_config)(**{**dict(optimizer_config), **overrides})

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: FSDPEngineConfig,
        optimizer_config: FSDPOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.rank = torch.distributed.get_rank()
        self.mode = None
        self.freeze_diffusion = bool(getattr(model_config, "freeze_diffusion", False))

        # seperate engines, composite modules
        ar_model_config = self.build_ar_hf_model_config(model_config)
        ar_model_config.model_type = "language_model"
        ar_optimizer_config = self.build_ar_optimizer_config(optimizer_config, model_config)
        self.ar_engine = CompositeARFSDPEngineWithLMHead(
            model_config=ar_model_config,
            engine_config=engine_config,
            optimizer_config=ar_optimizer_config,
            checkpoint_config=checkpoint_config,
            diffusion_model_config=model_config,
        )
        if self.freeze_diffusion:
            self.dit_engine = None
        else:
            model_config.model_type = "diffusion_model"
            self.dit_engine = PPODiffusersFSDPEngine(
                model_config=model_config,
                engine_config=engine_config,
                optimizer_config=optimizer_config,
                checkpoint_config=checkpoint_config,
            )

        # default: first stage
        self.ar_stage = True
        self.current_engine = self.ar_engine
        # train_mini_batch nests one train_mode around every mini-batch. Depth
        # lets the stage advance once per actor update instead of once per mini-batch.
        self._mode_depth = 0
        self._stage_switch_pending = False

    def initialize(self) -> None:
        self.ar_engine.initialize()
        if self.dit_engine is not None:
            self.dit_engine.initialize()
            # Rollout sync and disable_adapter assume matched PEFT on both sides.
            self._assert_matched_peft_contract()

    @staticmethod
    def _unwrap_peft_model(engine) -> Any | None:
        """Return the PEFT-wrapped module for ``engine``, or ``None`` if full-weight."""
        if engine is None:
            return None
        module = getattr(engine, "module", None)
        peft_model = getattr(module, "_fsdp_wrapped_module", module) if module is not None else None
        if peft_model is None or not hasattr(peft_model, "peft_config"):
            return None
        return peft_model

    def _assert_matched_peft_contract(self) -> None:
        """Reject DiT/AR PEFT mismatches (both full weights or both LoRA only)."""
        if self.dit_engine is None:
            return
        dit_peft = self._unwrap_peft_model(self.dit_engine)
        ar_peft = self._unwrap_peft_model(self.ar_engine)
        if (dit_peft is None) == (ar_peft is None):
            return
        dit_mode = "LoRA" if dit_peft is not None else "full weights"
        ar_mode = "LoRA" if ar_peft is not None else "full weights"
        raise ValueError(
            "CompositeFSDPEngine requires both AR and DiT to use the same training mode "
            f"(both full weights or both LoRA); got DiT={dit_mode}, AR={ar_mode}. "
            "Mismatched PEFT breaks rollout weight sync and disable_adapter."
        )

    def next_stage(self, data: TensorDict | None = None) -> None:
        """Switch stage and engine.

        Default is to toggle. Pass ``toggle_on=False`` on ``data`` to keep the
        current engine (e.g. AR old_log_prob when DiT old_log_prob is skipped).
        """
        if data is not None and not tu.get_non_tensor_data(data, "toggle_on", default=True):
            return
        # When ``freeze_diffusion``, train AR only.
        # Stage stays on AR after every infer/train call.
        if self.freeze_diffusion:
            self.ar_stage = True
            self.current_engine = self.ar_engine
            return

        self.ar_stage = not self.ar_stage
        if self.ar_stage:
            self.current_engine = self.ar_engine
        else:
            self.current_engine = self.dit_engine

    @property
    def is_param_offload_enabled(self) -> bool:
        return self.current_engine.is_param_offload_enabled

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self.current_engine.is_optimizer_offload_enabled

    def train_mode(self, **kwargs):
        return _CompositeEngineCtx(self, mode="train", **kwargs)

    def eval_mode(self, **kwargs):
        return _CompositeEngineCtx(self, mode="eval", **kwargs)

    def optimizer_zero_grad(self) -> None:
        self.current_engine.optimizer_zero_grad()

    def optimizer_step(self) -> float:
        return self.current_engine.optimizer_step()

    def lr_scheduler_step(self):
        return self.current_engine.lr_scheduler_step()

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only: bool = False):
        # Seperate forward backward stages
        return self.current_engine.forward_backward_batch(data, loss_function, forward_only=forward_only)

    def train_batch(self, data: TensorDict, loss_function: Callable) -> Any:
        # ``TrainingWorker.train_mini_batch`` calls this once per mini-batch while an
        # outer train_mode is still active.
        # Advance the stage when that outermost context exits.
        # A bare train_batch (no surrounding train mode) still switches immediately.
        outputs = super().train_batch(data, loss_function)
        if self._mode_depth == 0:
            self.next_stage(data)
        else:
            self._stage_switch_pending = True
        return outputs

    def infer_batch(self, data: TensorDict, loss_function: Optional[Callable] = None) -> Any:
        outputs = super().infer_batch(data, loss_function)
        self.next_stage(data)
        return outputs

    def get_data_parallel_rank(self):
        return self.current_engine.get_data_parallel_rank()

    def get_data_parallel_size(self):
        return self.current_engine.get_data_parallel_size()

    def get_data_parallel_group(self):
        return self.current_engine.get_data_parallel_group()

    def is_mp_src_rank_with_outputs(self):
        return self.current_engine.is_mp_src_rank_with_outputs()

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        self.ar_engine.to(device=device, model=model, optimizer=optimizer, grad=grad)
        if self.dit_engine is not None:
            self.dit_engine.to(device=device, model=model, optimizer=optimizer, grad=grad)

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        if self.dit_engine is not None:
            dit_path = os.path.join(local_path, self.DIT_CHECKPOINT_SUBDIR)
            self.dit_engine.save_checkpoint(
                local_path=dit_path,
                hdfs_path=hdfs_path,
                global_step=global_step,
                max_ckpt_to_keep=max_ckpt_to_keep,
                **kwargs,
            )
        else:
            # AR-only: clear leftover transformer/ from a prior joint step in this folder.
            dit_path = os.path.join(local_path, self.DIT_CHECKPOINT_SUBDIR)
            if os.path.isdir(dit_path):
                if self.rank == 0:
                    shutil.rmtree(dit_path)
                torch.distributed.barrier()
        ar_path = os.path.join(local_path, self.AR_CHECKPOINT_SUBDIR)
        self.ar_engine.save_checkpoint(
            local_path=ar_path,
            hdfs_path=hdfs_path,
            global_step=global_step,
            max_ckpt_to_keep=max_ckpt_to_keep,
            **kwargs,
        )
        torch.distributed.barrier()
        gc.collect()
        aggressive_empty_cache(force_sync=True)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        dit_path = os.path.join(local_path, self.DIT_CHECKPOINT_SUBDIR)
        has_dit_checkpoint = os.path.isdir(dit_path)
        if self.freeze_diffusion:
            if has_dit_checkpoint:
                raise ValueError(
                    f"Checkpoint {local_path!r} contains {self.DIT_CHECKPOINT_SUBDIR}/ from joint "
                    "AR+DiT training, but actor_rollout_ref.model.freeze_diffusion=true skips the DiT "
                    "engine and would restore only AR state. Resume from an AR-only checkpoint, or "
                    "point trainer.default_local_dir at a new directory."
                )
        elif not has_dit_checkpoint:
            raise ValueError(
                f"Checkpoint {local_path!r} has no {self.DIT_CHECKPOINT_SUBDIR}/ subdirectory, but "
                "actor_rollout_ref.model.freeze_diffusion=false requires joint AR+DiT state. Resume "
                "from a joint checkpoint, or set freeze_diffusion=true for AR-only training with a "
                "new trainer.default_local_dir."
            )
        if self.dit_engine is not None:
            self.dit_engine.load_checkpoint(
                local_path=dit_path,
                hdfs_path=hdfs_path,
                del_local_after_load=del_local_after_load,
                **kwargs,
            )
        ar_path = os.path.join(local_path, self.AR_CHECKPOINT_SUBDIR)
        self.ar_engine.load_checkpoint(
            local_path=ar_path,
            hdfs_path=hdfs_path,
            del_local_after_load=del_local_after_load,
            **kwargs,
        )
        torch.distributed.barrier()

    # TODO: (susan) to be tested after vllm-omni support text_encoder lora update
    def _merge_composite_peft_configs(
        self,
        dit_peft: dict[str, Any] | None,
        ar_peft: dict[str, Any] | None,
        model_config: DiffusionModelConfig | None = None,
    ) -> dict[str, Any] | None:
        """Build one rollout ``peft_config`` with shared hyperparameters plus per-component exports."""
        if dit_peft is None and ar_peft is None:
            return None

        merged: dict[str, Any] = {}
        if model_config is not None and model_config.lora_rank > 0:
            default_config = {  # shared basic configs
                "r": model_config.lora_rank,
                "lora_alpha": model_config.lora_alpha,
                "target_parameters": model_config.target_parameters,
                "exclude_modules": model_config.exclude_modules,
                "bias": "none",
            }
            merged.update(default_config)

        for export in (dit_peft, ar_peft):
            if export is None:
                continue
            if not isinstance(export, dict):
                export = export.to_dict()  # LoRAConfig
            for key, value in export.items():
                if key not in merged:
                    merged[key] = value
                else:
                    if isinstance(merged[key], dict) and isinstance(value, dict):
                        merged[key].update(value)
                    elif isinstance(merged[key], list) and isinstance(value, list):
                        merged[key].extend(value)
                    elif key == "target_modules":
                        merged[key] = sorted(set(merged[key]) | set(value))
                    else:
                        if merged[key] != value:
                            print(
                                f"AR and DiT PEFT config {key} cannot be merged: {merged[key]} and {value}."
                                "Skipping merge, keep first config."
                            )

        return merged

    def get_lora_peft_config(self, adapter_name: str = "default") -> dict[str, Any] | None:
        """PEFT metadata for colocated diffusion rollout LoRA apply."""
        self._assert_matched_peft_contract()
        # currently only support lora.merge=True
        merge_lora = resolve_lora_config(self.model_config).merge
        if self.dit_engine is None:
            ar_peft_model = self._unwrap_peft_model(self.ar_engine)
            if ar_peft_model is None or merge_lora:
                return None
            ar_peft_config = ar_peft_model.peft_config.get(adapter_name, None)
            return self._merge_composite_peft_configs(None, ar_peft_config, self.model_config)

        dit_peft_model = self._unwrap_peft_model(self.dit_engine)
        # no lora peft config (contract: AR is also full-weight)
        if dit_peft_model is None:
            return None

        dit_peft_config = dit_peft_model.peft_config.get(adapter_name, None)
        ar_peft_model = self._unwrap_peft_model(self.ar_engine)
        ar_peft_config = ar_peft_model.peft_config.get(adapter_name, None)

        peft_config = None
        if not merge_lora:
            peft_config = self._merge_composite_peft_configs(dit_peft_config, ar_peft_config, self.model_config)
        return peft_config

    def get_per_tensor_param(
        self, layered_summon=False, base_sync_done=False, adapter_name: str | None = None, **kwargs
    ):
        self._assert_matched_peft_contract()

        if self.dit_engine is None:
            dit_params = None
            dit_peft = None
        else:
            dit_params, dit_peft = self.dit_engine.get_per_tensor_param(
                layered_summon=layered_summon,
                base_sync_done=base_sync_done,
                adapter_name=adapter_name,
                **kwargs,
            )
        ar_params, ar_peft = self.ar_engine.get_per_tensor_param(
            layered_summon=layered_summon,
            base_sync_done=base_sync_done,
            adapter_name=adapter_name,
            **kwargs,
        )
        # currently only support lora.merge=True
        merge_lora = resolve_lora_config(self.model_config).merge

        def ar_only() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in ar_params:
                yield f"text_encoder.{name}", tensor

        def merged() -> Iterator[tuple[str, torch.Tensor]]:
            yield from dit_params
            for name, tensor in ar_params:
                yield f"text_encoder.{name}", tensor

        merged_peft_config = (
            None if merge_lora else self._merge_composite_peft_configs(dit_peft, ar_peft, self.model_config)
        )
        return merged() if dit_params is not None else ar_only(), merged_peft_config

    def get_per_tensor_param_shard(self, **kwargs):
        """Merge DiT + AR local shards for ``omni_delta_sharded`` (full-weight only).

        DiT already yields ``transformer.*`` names; AR names from verl's FSDP engine
        are unprefixed and get the same ``text_encoder.`` prefix as
        :meth:`get_per_tensor_param`. When ``freeze_diffusion`` is set only AR
        shards are exported (rollout DiT keeps its base weights).
        """
        self._assert_matched_peft_contract()
        if self._unwrap_peft_model(self.ar_engine) is not None:
            raise NotImplementedError(
                "omni_delta_sharded shard export supports full-weight training only; LoRA runs "
                "keep the adapter (merge=false) or merged full-weight (merge=true) sync paths."
            )

        if self.dit_engine is not None:
            dit_gen, _ = self.dit_engine.get_per_tensor_param_shard(**kwargs)
        else:
            dit_gen = None
        ar_gen, _ = self.ar_engine.get_per_tensor_param_shard(**kwargs)

        def ar_only():
            for name, local, spec in ar_gen:
                yield f"text_encoder.{name}", local, spec

        def merged():
            yield from dit_gen
            for name, local, spec in ar_gen:
                yield f"text_encoder.{name}", local, spec

        return merged() if dit_gen is not None else ar_only(), None

    def _hf_delta_entry(self, name, spec, place, lidx, lval):
        """Identity HF delta entry for both DiT and AR composite weights."""
        from verl.workers.engine.utils import _hf_entry_identity

        if spec.to_hf_chunk is not None:
            raise NotImplementedError(
                f"{name}: CompositeFSDPEngine only handles identity params; "
                "converter specs belong to the engine that declared them"
            )
        return _hf_entry_identity(name, spec, place, lidx, lval)

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Steady ``omni_delta_sharded`` payloads over the merged DiT+AR shard export.

        Snapshot state lives on this composite (via :meth:`prime_delta_snapshots`),
        not on the sub-engines, so deltas stay consistent with the merged names.
        """
        from verl.workers.engine.utils import hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen, _ = self.get_per_tensor_param_shard()
        return hf_delta_export(gen, self._delta_shard_snap, self._hf_delta_entry), None

    def disable_adapter(self):
        self._assert_matched_peft_contract()
        # Full-weight composite: verl's AR ``disable_adapter`` and DiT PEFT helpers
        # both assume a PEFT module; no-op when neither side injected LoRA.
        if self._unwrap_peft_model(self.ar_engine) is None:
            return nullcontext()

        ar_ctx = self.ar_engine.disable_adapter()
        # freeze_diffusion: no DiT engine — AR PEFT only.
        if self.dit_engine is None:
            return ar_ctx
        dit_ctx = self.dit_engine.disable_adapter()

        class _CombinedAdapterCtx:
            def __enter__(self_inner):
                ar_ctx.__enter__()
                dit_ctx.__enter__()
                return self_inner

            def __exit__(self_inner, exc_type, exc_val, exc_tb):
                dit_ctx.__exit__(exc_type, exc_val, exc_tb)
                ar_ctx.__exit__(exc_type, exc_val, exc_tb)

        return _CombinedAdapterCtx()


class _CompositeEngineCtx:
    """Enter/exit train/eval mode on the current AR or DiT sub-engine."""

    def __init__(self, engine: CompositeFSDPEngine, mode: str, **kwargs):
        self.engine = engine
        self.mode = mode
        self.kwargs = kwargs
        self._subcontexts: list = []

    def __enter__(self):
        self.engine._mode_depth = getattr(self.engine, "_mode_depth", 0) + 1
        try:
            self.engine.mode = self.mode
            if self.mode == "train":
                self._subcontexts = [
                    self.engine.current_engine.train_mode(**self.kwargs),
                ]
            else:
                self._subcontexts = [
                    self.engine.current_engine.eval_mode(**self.kwargs),
                ]
            for ctx in self._subcontexts:
                ctx.__enter__()
            return self
        except Exception:
            self.engine._mode_depth -= 1
            raise

    def __exit__(self, exc_type, exc_value, traceback):
        for ctx in reversed(self._subcontexts):
            ctx.__exit__(exc_type, exc_value, traceback)
        self._subcontexts = []
        self.engine.mode = None
        self.engine._mode_depth = getattr(self.engine, "_mode_depth", 1) - 1
        if self.engine._mode_depth == 0 and getattr(self.engine, "_stage_switch_pending", False):
            self.engine._stage_switch_pending = False
            if exc_type is None:
                self.engine.next_stage()
