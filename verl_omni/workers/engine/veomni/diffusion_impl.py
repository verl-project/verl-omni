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
import gc
import importlib.metadata
import logging
import os
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from typing import Callable, Optional

import torch
import torch.distributed
from packaging.version import Version
from tensordict import TensorDict
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from veomni.distributed.offloading import (
    build_activation_offloading_context,
    load_model_to_gpu,
    load_optimizer,
    offload_model_to_cpu,
    offload_optimizer,
)
from veomni.distributed.parallel_state import use_parallel_state
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models import build_foundation_model
from veomni.optim import build_lr_scheduler, build_optimizer
from verl.trainer.config import CheckpointConfig
from verl.utils.distributed.determinism import enable_full_determinism
from verl.utils.distributed.device import get_device_id, get_device_name
from verl.utils.misc.py_functional import append_to_dict
from verl.utils.profiler.memory_utils import aggressive_empty_cache
from verl.utils.tensor import tensordict_utils as tu
from verl.utils.tensor.torch_dtypes import PrecisionType
from verl.workers.engine.base import BaseEngine, BaseEngineCtx, EngineRegistry
from verl.workers.engine.fsdp.utils.checkpoint_manager import FSDPCheckpointManager
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.utils import build_scheduler, forward_and_sample_previous_step, prepare_model_inputs
from verl_omni.utils.config import resolve_lora_config
from verl_omni.workers.config import (
    DiffusionModelConfig,
    VeOmniDiffusionEngineConfig,
    VeOmniDiffusionOptimizerConfig,
)
from verl_omni.workers.engine.diffusion_loss_inputs import prepare_ppo_loss_data
from verl_omni.workers.engine.veomni.lora_utils import _reject_veomni_moe_expert_lora, _validate_veomni_lora_support

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
device_name = get_device_name()


def _veomni_version_at_least(min_version: str) -> bool:
    try:
        version = importlib.metadata.version("veomni")
    except importlib.metadata.PackageNotFoundError:
        return False
    if not isinstance(version, str) or not version:
        return False
    try:
        return Version(version) >= Version(min_version)
    except ValueError:
        return False


def _veomni_supports_veomni_eager() -> bool:
    return _veomni_version_at_least("0.1.15")


def _apply_veomni_determinism(seed: int) -> None:
    """Apply verl's determinism settings, then VeOmni's helper when it reads the strict env.

    VeOmni 0.1.15 reads ``VEOMNI_DETERMINISM_STRICT`` in its own helper; older
    versions keep verl's helper and its ``warn_only=True`` only.
    """
    enable_full_determinism(seed=seed)
    if not _veomni_version_at_least("0.1.15"):
        return
    from veomni.utils.helper import enable_full_determinism as veomni_enable_full_determinism

    veomni_enable_full_determinism(seed=seed)


def _in_engine_parallel_state(method):
    """Run ``method`` with this engine's ``ParallelState`` as VeOmni's global state.

    VeOmni's build, forward and grad-norm code reads the global state, which is the
    first engine's when actor and reference engines share a process.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with use_parallel_state(self._parallel_state):
            return method(self, *args, **kwargs)

    return wrapper


class _VeOmniFSDPCheckpointManager(FSDPCheckpointManager):
    """Read LoRA settings from VeOmni's wrapper, which has no PEFT ``peft_config``."""

    def _has_lora(self) -> bool:
        return hasattr(self.model, "veomni_lora_config")

    def _get_lora_train_meta(self, unwrap_model: torch.nn.Module) -> dict[str, int | str | None] | None:
        if not self._has_lora():
            return None
        config = unwrap_model.get_lora_config()
        return {"r": config.r, "lora_alpha": int(config.lora_alpha), "task_type": config.task_type}


@EngineRegistry.register(model_type="diffusion_model", backend=["veomni"], device=["cuda", "npu"])
class VeOmniDiffusionEngine(BaseEngine):
    """VeOmni-backed diffusion training engine for verl-omni RL loops."""

    model_fwd_context = nullcontext()
    model_bwd_context = nullcontext()

    def __init__(
        self,
        model_config: DiffusionModelConfig,
        engine_config: VeOmniDiffusionEngineConfig,
        optimizer_config: VeOmniDiffusionOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()

        self._adapter = DiffusionModelBase.get_class(model_config)
        is_lora = resolve_lora_config(model_config).enabled
        self._local_lora_adapter_path = _validate_veomni_lora_support(model_config) if is_lora else None

        self._fp32_modules: set[str] = set()
        self._adapter.validate_engine_config(engine_config)
        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        self.mode = None
        self.rank = torch.distributed.get_rank()

        self._init_device_mesh()

        if self.engine_config.full_determinism:
            _apply_veomni_determinism(self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload
        self._is_lora = is_lora

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def _init_device_mesh(self):
        from veomni.arguments import AcceleratorConfig, FSDPConfig
        from veomni.distributed import parallel_state

        if self.engine_config.ulysses_parallel_size != 1:
            raise NotImplementedError("VeOmni diffusion backend does not support Ulysses SP yet.")

        world_size = torch.distributed.get_world_size()
        dp_size = world_size // self.engine_config.ulysses_parallel_size
        fsdp_size = self.engine_config.fsdp_size
        if fsdp_size < 0 or fsdp_size >= dp_size:
            dp_replicate_size = 1
            dp_shard_size = dp_size
        else:
            if dp_size % fsdp_size != 0:
                raise ValueError(f"Data parallel size ({dp_size}) must be divisible by fsdp_size ({fsdp_size}).")
            dp_replicate_size = dp_size // fsdp_size
            dp_shard_size = fsdp_size

        # AcceleratorConfig derives dp_size from $WORLD_SIZE and fails with a bare assertion on a mismatch.
        env_world_size = int(os.getenv("WORLD_SIZE", "1"))
        if env_world_size != world_size:
            raise ValueError(f"VeOmni reads WORLD_SIZE={env_world_size}, but the process group has {world_size} ranks.")
        accelerator = AcceleratorConfig(
            dp_replicate_size=dp_replicate_size,
            dp_shard_size=dp_shard_size,
            ep_size=self.engine_config.expert_parallel_size,
            ulysses_size=self.engine_config.ulysses_parallel_size,
            init_device=self.engine_config.init_device,
            fsdp_config=FSDPConfig(fsdp_mode="fsdp2"),
        )
        # Unnamed, and kept per engine: a colocated reference engine may use another fsdp_size.
        state = parallel_state.init_parallel_state_from_config(accelerator, name=None)

        self._parallel_state = state
        self.device_mesh = state.device_mesh
        self.ulysses_device_mesh = None
        self.ulysses_sequence_parallel_size = self.engine_config.ulysses_parallel_size
        self.use_ulysses_sp = state.sp_enabled

    def _build_ops_config(self):
        from veomni.arguments import OpsImplementationConfig

        supported_attention = ["eager", "flash_attention_2_hub", "flash_attention_3_hub"]
        if _veomni_supports_veomni_eager():
            supported_attention.append("veomni_eager")
        supported_attention = tuple(supported_attention)
        if self.engine_config.attn_implementation not in supported_attention:
            raise ValueError(
                f"veomni_config.attn_implementation={self.engine_config.attn_implementation!r} is not supported "
                f"by the VeOmni diffusion engine; use one of {supported_attention}."
            )
        ops_kwargs = {
            field.name: getattr(self.engine_config, field.name)
            for field in fields(OpsImplementationConfig)
            if hasattr(self.engine_config, field.name)
        }
        mlp_impl = ops_kwargs.get("gated_mlp_implementation")
        if mlp_impl is None:
            mlp_impl = getattr(self.engine_config, "swiglu_mlp_implementation", None)
        ops_kwargs["gated_mlp_implementation"] = "eager" if mlp_impl is None else mlp_impl
        return OpsImplementationConfig(**ops_kwargs)

    def _get_veomni_model_paths(self) -> tuple[str, str]:
        from veomni.utils.fs import copy_to_local, is_non_local

        def resolve(path: str) -> str:
            return copy_to_local(path.rstrip("/"), verbose=True) if is_non_local(path) else path

        weights_path = resolve(os.path.join(self.model_config.local_path, self.model_config.transformer_subfolder))
        config_path = resolve(self.model_config.config_path) if self.model_config.config_path else weights_path
        return config_path, weights_path

    def _build_scheduler(self):
        return build_scheduler(self.model_config)

    def _build_veomni_lora_config(self) -> dict:
        """Translate the verl-omni LoRA fields into VeOmni's ``lora_config`` dict (empty: no LoRA)."""
        if not self._is_lora:
            return {}

        try:
            __import__("veomni.lora")
        except ModuleNotFoundError as e:
            if e.name != "veomni.lora":
                raise
            raise RuntimeError("VeOmni diffusion LoRA requires the pinned VeOmni wheel (veomni==0.1.14).") from e

        if self._local_lora_adapter_path is not None:
            return {"lora_adapter": self._local_lora_adapter_path}

        target_modules = self.model_config.target_modules
        # VeOmni has no "all-linear" shorthand and otherwise injects zero adapters.
        if target_modules == "all-linear":
            raise ValueError(
                "VeOmni diffusion backend does not support target_modules='all-linear'; "
                "list the modules explicitly, e.g. "
                "actor_rollout_ref.model.target_modules=[to_q,to_k,to_v,to_out.0]."
            )

        return {
            "rank": self.model_config.lora_rank,
            "alpha": self.model_config.lora_alpha,
            "lora_modules": target_modules,
            "exclude_modules": self.model_config.exclude_modules,
        }

    @_in_engine_parallel_state
    def _build_model_optimizer(self):
        from veomni.arguments import MixedPrecisionConfig, OptimizerConfig

        mixed_precision = MixedPrecisionConfig(
            enable=self.engine_config.mixed_precision,
            param_dtype=self.engine_config.mixed_precision_param_dtype,
            reduce_dtype=self.engine_config.mixed_precision_reduce_dtype,
            output_dtype=self.engine_config.mixed_precision_output_dtype,
            cast_forward_inputs=self.engine_config.mixed_precision_cast_forward_inputs,
        )
        if self.engine_config.init_device != "meta":
            raise ValueError(
                f"Please use init_device: meta for FSDP2 training; got {self.engine_config.init_device!r}."
            )
        lora_config = self._build_veomni_lora_config()
        ops_implementation = self._build_ops_config()
        config_path, weights_path = self._get_veomni_model_paths()

        module = build_foundation_model(
            config_path=config_path,
            weights_path=weights_path,
            torch_dtype="float32" if mixed_precision.enable else "bfloat16",
            init_device=self.engine_config.init_device,
            ops_implementation=ops_implementation,
        )

        parallelize_kwargs = {}
        if lora_config:
            from veomni.lora import VeOmniLoraConfig, VeOmniLoraModel, resolve_fused_moe_lora_targets
            from veomni.utils.helper import print_device_mem_info
            from veomni.utils.model_utils import pretty_print_trainable_parameters

            # Wrap the model before parallelization; otherwise no adapter is injected.
            adapter_path = lora_config.get("lora_adapter")
            if adapter_path is not None:
                module = VeOmniLoraModel.from_pretrained(module, adapter_path, is_trainable=True)
            else:
                lora_config = resolve_fused_moe_lora_targets(module, lora_config)
                module = VeOmniLoraModel(module, VeOmniLoraConfig.from_yaml(lora_config))
            if not any(
                param.requires_grad and {"lora_A", "lora_B"} & set(name.split("."))
                for name, param in module.named_parameters()
            ):
                raise ValueError(
                    "LoRA configuration produced no trainable adapters. Select at least one Linear or MoE target."
                )
            self._adapter.configure_veomni_lora(module.get_base_model())
            pretty_print_trainable_parameters(module)
            print_device_mem_info("VRAM usage after building model")
            _reject_veomni_moe_expert_lora(module)
            parallelize_kwargs = {"adapter_path": adapter_path, "is_peft_model": True}
        else:
            self._adapter.configure_trainable_params(module, self.model_config)

        base = module.get_base_model() if lora_config else module
        self._fp32_modules = self._adapter.veomni_export_fp32_module_names(base)
        index_path = os.path.join(weights_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            from veomni.models.checkpoint import parse_fqn_to_index_mapping_from_json

            parallelize_kwargs["fqn_to_index_mapping"] = parse_fqn_to_index_mapping_from_json(index_path)
        parallel_plan = module.get_parallel_plan() if hasattr(module, "get_parallel_plan") else None
        module = build_parallelize_model(
            module,
            init_device=self.engine_config.init_device,
            weights_path=weights_path,
            enable_reshard_after_forward=self.engine_config.reshard_after_forward,
            mixed_precision=mixed_precision,
            enable_gradient_checkpointing=self.model_config.enable_gradient_checkpointing,
            enable_reentrant=self.engine_config.enable_reentrant,
            enable_forward_prefetch=self.engine_config.forward_prefetch,
            broadcast_model_weights_from_rank0=True,
            cpu_load_param_name=getattr(parallel_plan, "cpu_load_param_name", None),
            **parallelize_kwargs,
        )
        module.train()

        self.module = module
        self.scheduler = self._build_scheduler()
        self.optimizer, self.lr_scheduler = None, None
        if not self.engine_config.forward_only:
            optim = OptimizerConfig(
                type=self.optimizer_config.optimizer,
                lr=self.optimizer_config.lr,
                betas=tuple(self.optimizer_config.betas),
                lr_min=self.optimizer_config.lr_min,
                lr_start=self.optimizer_config.lr_start,
                lr_warmup_ratio=self.optimizer_config.lr_warmup_steps_ratio,
                lr_decay_style=self.optimizer_config.lr_scheduler_type,
                lr_decay_ratio=self.optimizer_config.lr_decay_ratio,
                weight_decay=self.optimizer_config.weight_decay,
                max_grad_norm=self.optimizer_config.clip_grad,
            )
            self.optimizer = build_optimizer(
                module,
                lr=optim.lr,
                betas=optim.betas,
                weight_decay=optim.weight_decay,
                eps=self.optimizer_config.eps,
                fused=self.optimizer_config.fused,
                optimizer_type=optim.type,
                no_decay_modules=optim.no_decay_modules,
                no_decay_params=optim.no_decay_params,
                optimizer_config=optim,
            )
            total_training_steps = self.optimizer_config.total_training_steps
            if total_training_steps is None or total_training_steps < 0:
                raise ValueError(
                    "optim.total_training_steps must be set before building the lr scheduler, "
                    f"got {total_training_steps}."
                )
            self.lr_scheduler = build_lr_scheduler(
                self.optimizer,
                train_steps=total_training_steps,
                lr=optim.lr,
                lr_min=optim.lr_min,
                lr_decay_style=optim.lr_decay_style,
                lr_decay_ratio=optim.lr_decay_ratio,
                lr_warmup_ratio=optim.lr_warmup_ratio,
                lr_start=optim.lr_start,
            )
        self.model_fwd_context, self.model_bwd_context = build_activation_offloading_context(
            enable_activation=self.engine_config.enable_activation_offload,
            enable_gradient_checkpointing=self.model_config.enable_gradient_checkpointing,
            activation_gpu_limit=self.engine_config.activation_gpu_limit,
        )
        if (
            self.engine_config.enable_activation_offload
            and self.model_config.enable_gradient_checkpointing
            and not self.engine_config.enable_reentrant
            and self.engine_config.activation_gpu_limit > 0
        ):
            logger.warning(
                "veomni_config.activation_gpu_limit=%s has no effect when enable_gradient_checkpointing=True "
                "and enable_reentrant=False; PyTorch non-reentrant checkpointing bypasses model_bwd_context.",
                self.engine_config.activation_gpu_limit,
            )

    def initialize(self):
        self._build_model_optimizer()
        self.checkpoint_manager = _VeOmniFSDPCheckpointManager(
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

    def train_mode(self, **kwargs):
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        return EngineEvalModeCtx(self, **kwargs)

    def get_data_parallel_rank(self):
        return self._parallel_state.dp_rank

    def get_data_parallel_size(self):
        return self._parallel_state.dp_size

    def get_data_parallel_group(self):
        return self._parallel_state.dp_group

    def is_mp_src_rank_with_outputs(self):
        ps = self._parallel_state
        return ps.sp_rank == 0 if ps.sp_enabled else True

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
        for key in ("condition_video_rows", "condition_audio_rows", "condition_image_rows"):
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

    def prepare_model_inputs(self, micro_batch: TensorDict, step: int):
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
        fwd_ctx = nullcontext() if forward_only else self.model_fwd_context
        with fwd_ctx:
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

    @_in_engine_parallel_state
    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        num_timesteps = int(data["all_timesteps"].shape[1])
        return_model_output = tu.get_non_tensor_data(data, "return_model_output", default=False)
        tu.assign_non_tensor(data, sp_size=self.ulysses_sequence_parallel_size)
        tu.assign_non_tensor(data, use_dynamic_bsz=False)

        micro_batches, indices = prepare_micro_batches(
            data=data, dp_group=self.get_data_parallel_group(), same_micro_num_in_dp=True
        )

        gradient_accumulation_steps = len(micro_batches) * num_timesteps
        output_lst = []
        ctx = torch.no_grad() if forward_only else nullcontext()

        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            tu.assign_non_tensor(micro_batch, gradient_accumulation_steps=gradient_accumulation_steps)
            meta_info_lst = {"model_output": [], "loss": [], "metrics": []}
            with ctx:
                for step in range(num_timesteps):
                    # custom_save_on_cpu only lowers cur_gpu_ram_in_mb on unpack, so autograd branches that backward
                    # never visits (e.g. log_prob in mean-only losses) would use up the budget across timesteps.
                    for offload_ctx in (self.model_fwd_context, self.model_bwd_context):
                        if hasattr(offload_ctx, "cur_gpu_ram_in_mb"):
                            offload_ctx.cur_gpu_ram_in_mb = 0.0

                    loss, meta_info = self.forward_step(
                        micro_batch, loss_function=loss_function, forward_only=forward_only, step=step
                    )

                    if not forward_only:
                        with self.model_bwd_context:
                            loss.backward()
                        if not return_model_output:
                            # Training consumers only need metrics; do not retain every timestep's latents.
                            meta_info.pop("model_output", None)

                    for key, val in meta_info.items():
                        meta_info_lst[key].append(val)

            output_lst.append(meta_info_lst)

        return self.postprocess_batch_func(output_lst=output_lst, indices=indices, data=data)

    def postprocess_batch_func(self, output_lst, indices, data: TensorDict):
        model_output = {}
        losses = []
        aggregated_metrics = {}

        for output in output_lst:
            model_output_lst = {}
            if "model_output" in output:
                for model_output_dict in output["model_output"]:
                    for key, val in model_output_dict.items():
                        model_output_lst.setdefault(key, []).append(val)
                for key, val in model_output_lst.items():
                    model_output.setdefault(key, []).append(torch.stack(val, dim=1))

            if "loss" in output:
                losses.append(output["loss"])

            if "metrics" in output:
                for metrics in output["metrics"]:
                    append_to_dict(aggregated_metrics, metrics)

        for key, val in model_output.items():
            model_output[key] = torch.concat(val, dim=0)

        return {
            "model_output": model_output,
            "loss": losses,
            "metrics": aggregated_metrics,
        }

    def optimizer_zero_grad(self):
        self.optimizer.zero_grad()

    @_in_engine_parallel_state
    def optimizer_step(self):
        assert self.optimizer_config.clip_grad is not None

        if hasattr(self.module, "clip_grad_norm_"):
            grad_norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), self.optimizer_config.clip_grad)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        if not torch.isfinite(grad_norm):
            logger.warning("grad_norm is not finite: %s; skipping this optimizer step.", grad_norm)
            self.optimizer.zero_grad()
        else:
            self.optimizer.step()
        return grad_norm.item()

    def lr_scheduler_step(self):
        self.lr_scheduler.step()
        return self.lr_scheduler.get_last_lr()[0]

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        device_name = get_device_name()
        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_model_to_gpu(self.module, get_device_id())
            if optimizer and self.optimizer is not None:
                load_optimizer(self.optimizer, get_device_id())
            gc.collect()
        elif device == "cpu":
            if model:
                offload_model_to_cpu(self.module)
            if optimizer and self.optimizer is not None:
                offload_optimizer(self.optimizer)

    @contextmanager
    def _checkpoint_device(self):
        on_cpu = next(self.module.parameters()).device.type == "cpu"
        try:
            if on_cpu:
                load_model_to_gpu(self.module, get_device_id())
            yield
            torch.distributed.barrier()
        finally:
            if on_cpu or self._is_offload_param:
                offload_model_to_cpu(self.module)

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: Optional[str] = None,
        global_step: int = 0,
        max_ckpt_to_keep: Optional[int] = None,
        **kwargs,
    ) -> None:
        with self._checkpoint_device():
            self.checkpoint_manager.save_checkpoint(
                local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
            )
        gc.collect()
        aggressive_empty_cache(force_sync=True)

    def load_checkpoint(
        self, local_path: str, hdfs_path: Optional[str] = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        try:
            with self._checkpoint_device():
                self.checkpoint_manager.load_checkpoint(
                    local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
                )
        finally:
            if self._is_offload_optimizer and self.optimizer is not None:
                offload_optimizer(self.optimizer)

    def _get_lora_model_and_config(self, adapter_name: str | None):
        from veomni.lora import is_veomni_lora_model

        peft_model = getattr(self.module, "_fsdp_wrapped_module", self.module)
        if not is_veomni_lora_model(peft_model):
            raise RuntimeError(
                "LoRA is configured but the VeOmni module is not a LoRA model; the adapter "
                "was never injected, so a sync would ship frozen base weights."
            )

        # A named adapter would survive into the sync keys and bind zero rollout layers.
        requested_adapter = adapter_name or "default"
        if requested_adapter != "default":
            raise NotImplementedError(
                f"VeOmni diffusion backend exports the 'default' adapter only; got "
                f"rollout adapter {requested_adapter!r}. Old/EMA-policy rollouts require "
                "actor_rollout_ref.actor.strategy=fsdp2."
            )

        return peft_model, peft_model.get_lora_config(requested_adapter)

    def get_lora_peft_config(self, adapter_name: str = "default") -> dict | None:
        """Return collective-free LoRA metadata for colocated and checkpoint-engine sync."""
        if not self._is_lora:
            return None
        _, config = self._get_lora_model_and_config(adapter_name)
        return config.to_peft_dict()

    def _lora_per_tensor_param(self, base_sync_done: bool, adapter_name: str | None):
        """Return PEFT adapter weights or base weights with original module paths for FP32 selection."""
        from veomni.lora.state_dict import get_lora_state_dict

        peft_model, lora_config = self._get_lora_model_and_config(adapter_name)
        base_model = None
        if base_sync_done:
            params = get_lora_state_dict(peft_model, adapter_name=adapter_name or "default", config=lora_config)
            # vLLM only strips base_model.model at the start of a key; keeping it binds no layers.
            params = {name.removeprefix("base_model.model."): param for name, param in params.items()}
            if not params:
                raise RuntimeError(
                    "VeOmni LoRA export produced no adapter tensors for "
                    f"adapter={adapter_name or 'default'!r}; the rollout would keep the previous policy."
                )
        else:
            base_model = peft_model.get_base_model()
            params = {name: param for name, param in base_model.state_dict().items() if "lora_" not in name}

        return params, lora_config.to_peft_dict(), base_model

    def get_per_tensor_param(self, **kwargs):
        """Export rollout weights, leaving offloaded base shards on CPU for adapter-only syncs."""
        base_sync_done = kwargs.get("base_sync_done", False)
        adapter_only = self._is_lora and base_sync_done
        if not (self._is_offload_param and adapter_only):
            load_model_to_gpu(self.module, get_device_id())

        peft_config_dict = None
        if self._is_lora:
            params, peft_config_dict, base_model = self._lora_per_tensor_param(
                base_sync_done=base_sync_done,
                adapter_name=kwargs.get("adapter_name"),
            )
        else:
            base_model = self.module
            params = base_model.state_dict()

        module = getattr(self.module, "_fsdp_wrapped_module", self.module)

        def export_keys(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            if self._is_lora and not base_sync_done:
                weights = {name.replace(".base_layer.", "."): param for name, param in weights.items()}
            return self._adapter.veomni_export_weight_keys(weights, module)

        fp32_weights = {}
        if self._fp32_modules:
            fp32_weights = {k: v for k, v in params.items() if k.rpartition(".")[0] in self._fp32_modules}
        if base_model is not None:
            # Only state_dict entries are persistent. Map them in the same namespace as the base weights.
            for name, buffer in base_model.named_buffers(remove_duplicate=False):
                if buffer.dtype == torch.float32 and name in params:
                    fp32_weights[name] = buffer
        fp32_keys = set(export_keys(fp32_weights)) if fp32_weights else set()
        params = export_keys(params)

        if self._is_offload_param:
            offload_model_to_cpu(self.module)

        device = get_device_id()
        export_dtype = PrecisionType.to_dtype(self.engine_config.model_dtype)

        def param_generator():
            for name, param in params.items():
                # Offloaded shards must return to the collective device before the gather.
                tensor = param.to(device, non_blocking=True)
                if isinstance(tensor, DTensor):
                    tensor = tensor.full_tensor()
                dtype = torch.float32 if name in fp32_keys else export_dtype
                if tensor.is_floating_point() and tensor.dtype != dtype:
                    tensor = tensor.to(dtype, non_blocking=True)
                yield f"transformer.{name}", tensor

        return param_generator(), peft_config_dict

    @contextmanager
    def disable_adapter(self):
        """Temporarily bypass the LoRA adapters (used for the reference policy)."""
        if not self._is_lora:
            yield
            return

        from veomni.lora.layers import is_lora_linear

        saved = [(module, module.active_adapter) for module in self.module.modules() if is_lora_linear(module)]
        if not saved:
            raise RuntimeError("LoRA is configured but no VeOmni LoRA layers were injected.")

        try:
            # LoraLinear.forward falls back to the base output when the adapter is unknown.
            for module, _ in saved:
                module.active_adapter = "__verl_omni_disabled__"
            yield
        finally:
            for module, adapter in saved:
                module.active_adapter = adapter


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniDiffusionEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniDiffusionEngine)
        super().__enter__()
        self.engine.module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniDiffusionEngine)
        if self.engine._parallel_state.fsdp_enabled:
            # FSDPModule.reshard() is non-recursive; reshard child blocks as well as root.
            for module in self.engine.module.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: VeOmniDiffusionEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, VeOmniDiffusionEngine)
        super().__enter__()
        self.engine.module.train()
        self.engine._adapter.configure_train_mode(self.engine.module)

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, VeOmniDiffusionEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)
