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

import json
import logging
import os
from copy import copy
from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING
from verl.base_config import BaseConfig
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.misc.fs import copy_to_local, exists
from verl.utils.misc.import_utils import import_external_libs
from verl.workers.config.model import MtpConfig

from verl_omni.utils.misc.config import resolve_lora_config
from verl_omni.utils.misc.fs import resolve_model_local_dir

from .rollout import DiffusionPipelineConfig, DiffusionRolloutAlgoConfig

__all__ = [
    "DIFFUSION_TQ_CACHE_SCOPE",
    "DiffusionModelAROptimizerConfig",
    "DiffusionModelARConfig",
    "DiffusionModelConfig",
    "DiffusionTrajectoryFieldsConfig",
]

logger = logging.getLogger(__name__)

DIFFUSION_TQ_KEYS = "_diffusion_tq_keys"
DIFFUSION_TQ_CACHE_SCOPE = "_diffusion_tq_cache_scope"
DIFFUSION_TQ_DRIVER_REQUIRED = frozenset({"prompts", "uid", "rm_scores", "all_timesteps"})
DIFFUSION_TQ_DRIVER_FIELDS = tuple(sorted(DIFFUSION_TQ_DRIVER_REQUIRED | {"rollout_log_probs", "extra_fields"}))


@dataclass
class DiffusionModelAROptimizerConfig(BaseConfig):
    # Partial overlay on the DiT optimizer. None inherits that field from actor.optim.

    # Learning rate. None inherits actor.optim.lr.
    lr: Optional[float] = None

    # Weight decay. None inherits actor.optim.weight_decay.
    weight_decay: Optional[float] = None

    # Adam betas. None inherits actor.optim.betas.
    betas: Optional[tuple[float, float]] = None

    # Gradient clip norm. None inherits actor.optim.clip_grad.
    clip_grad: Optional[float] = None

    # Warmup steps ratio. None inherits actor.optim.lr_warmup_steps_ratio.
    lr_warmup_steps_ratio: Optional[float] = None

    # Warmup steps. None inherits actor.optim.lr_warmup_steps.
    lr_warmup_steps: Optional[int] = None

    # Scheduler type ("constant" or "cosine"). None inherits actor.optim.lr_scheduler_type.
    lr_scheduler_type: Optional[str] = None

    # Minimum LR ratio for cosine schedule. None inherits actor.optim.min_lr_ratio.
    min_lr_ratio: Optional[float] = None

    # Number of cosine cycles. None inherits actor.optim.num_cycles.
    num_cycles: Optional[float] = None

    # Extra kwargs forwarded to the optimizer constructor. None inherits actor.optim.override_optimizer_config.
    override_optimizer_config: Optional[dict] = None


@dataclass
class DiffusionModelARConfig(BaseConfig):
    # LoRA configs reuse diffusion model's.
    # Target modules default to the same list; set this when the text encoder's module names differ.

    # LoRA modules on the text encoder. None reuses DiffusionModelConfig.target_modules.
    target_modules: Optional[Any] = None

    override_config: dict[str, Any] = field(default_factory=dict)

    # Partial optimizer overlay. Unset fields inherit actor.optim.
    optim: DiffusionModelAROptimizerConfig = field(default_factory=DiffusionModelAROptimizerConfig)


@dataclass
class DiffusionTrajectoryFieldsConfig(BaseConfig):
    """Pipeline tensors read from TransferQueue by actor/ref workers in V1."""

    # Fields that must be present on every sampled row.
    required: list[str] = field(default_factory=list)

    # Additional fields read when present on all sampled rows.
    optional: list[str] = field(default_factory=list)

    def __post_init__(self):
        fields = self.required + self.optional
        if any(not name.strip() for name in fields) or len(set(fields)) != len(fields):
            raise ValueError("Trajectory fields must be distinct non-empty names across required and optional")
        if overlap := set(fields).intersection(
            (*DIFFUSION_TQ_DRIVER_FIELDS, DIFFUSION_TQ_KEYS, DIFFUSION_TQ_CACHE_SCOPE)
        ):
            raise ValueError(f"Trajectory fields cannot include driver-owned fields: {sorted(overlap)}")


def _validate_condition_row_fields(names: list[str]) -> None:
    """Reject names whose ``<x>_row_count`` and ``<x>_rows_mask`` partners cannot be derived."""
    well_formed = isinstance(names, list) and all(
        isinstance(name, str)
        and name.endswith("_rows")
        and name.count("_rows") == 1
        and bool(name.removesuffix("_rows").strip())
        for name in names
    )
    if not well_formed or len(set(names)) != len(names):
        raise ValueError(
            f"Invalid condition_row_fields: {names}. "
            "Entries must be distinct field names with a non-empty prefix before a single '_rows' suffix."
        )


@dataclass
class DiffusionModelConfig(BaseConfig):
    _mutable_fields = {
        "model_type",
        "algorithm",
        "mtp",
        "tokenizer_path",
        "tokenizer",
        "processor",
        "local_path",
        "local_tokenizer_path",
        "architecture",
        "transformer_config",
        "extra_tokenizer_map",
        "hf_config",
    }

    path: str = MISSING
    architecture: Optional[str] = None
    # diffusers ``transformer/config.json``; used by DiffusionFlopsCounter for MFU.
    transformer_config: Optional[dict[str, Any]] = None
    algorithm: str = MISSING
    local_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    local_tokenizer_path: Optional[str] = None
    hf_config: Any = None

    # model type, e.g., "diffusion_model"
    model_type: str = "diffusion_model"

    # whether to load tokenizer. This is useful when we only want to load model config
    load_tokenizer: bool = True
    tokenizer: Any = None
    processor: Any = None

    # Optional per-text-encoder tokenizers for models with multiple text encoders
    extra_tokenizers: Optional[dict[str, Any]] = None

    # Loaded tokenizers built from ``extra_tokenizers``:
    # ``{name: {"tokenizer": PreTrainedTokenizer, "max_length": int | None}}``.
    extra_tokenizer_map: Any = None

    # whether to use shared memory
    use_shm: bool = False
    trust_remote_code: bool = False

    # custom chat template for the model
    custom_chat_template: Optional[str] = None

    # AR use only
    use_remove_padding: bool = False

    external_lib: Optional[str] = None

    enable_gradient_checkpointing: bool = True
    attn_backend: str = "_flash_3_varlen_hub"

    # Compile repeated diffusion transformer blocks before FSDP2 sharding.
    use_regional_compile: bool = False
    regional_compile_options: dict[str, Any] = field(
        default_factory=lambda: {
            "backend": "inductor",
            "mode": "default",
            "fullgraph": False,
            "dynamic": True,
        }
    )

    lora_rank: int = 0
    lora_alpha: int = 64
    lora_init_weights: str = "gaussian"
    target_modules: Optional[Any] = "all-linear"  # allow both "all-linear" and ["q_proj","k_proj"]
    target_parameters: Optional[list[str]] = None  # for lora adapter on nn.Parameter

    exclude_modules: Optional[str] = None

    # megatron lora config
    lora: dict[str, Any] = field(default_factory=dict)

    # path to pre-trained LoRA adapter to load for continued training
    lora_adapter_path: Optional[str] = None

    # Named LoRA policy states required by the algorithm. "reference" uses disabled adapters.
    policy_state_adapters: tuple[str, ...] = ("default",)

    # dtype to convert LoRA parameters to (e.g., "fp32", "bf16"). Default None means no conversion.
    lora_dtype: Optional[str] = None

    mtp: Optional[MtpConfig] = field(default_factory=MtpConfig)

    pipeline: DiffusionPipelineConfig = field(default_factory=DiffusionPipelineConfig)

    # Worker-side V1 replay fields; set by the training recipe.
    trajectory_fields: DiffusionTrajectoryFieldsConfig = field(default_factory=DiffusionTrajectoryFieldsConfig)

    # Rollout fields holding ragged condition rows. Each "<x>_rows" pairs with an "<x>_row_count" per sample
    # and is padded to a shared length under an "<x>_rows_mask".
    condition_row_fields: list[str] = field(
        default_factory=lambda: ["condition_video_rows", "condition_audio_rows", "condition_image_rows"]
    )

    algo: Optional[DiffusionRolloutAlgoConfig] = field(default_factory=DiffusionRolloutAlgoConfig)

    fsdp_layer_prefixes: list[str] = field(default_factory=lambda: ["transformer_blocks."])

    # Optional model config path. If unset, the backend uses
    # ``<local_path>/<transformer_subfolder>``.
    config_path: Optional[str] = None

    # Subfolder containing the diffusion text encoder weights/config.
    text_encoder_subfolder: str = "text_encoder"

    # Subfolder containing the diffusion transformer weights/config.
    transformer_subfolder: str = "transformer"

    # Jointly train an AR text encoder with the DiT. Required when
    # algorithm.trainer_type is composite_policy_gradient.
    train_ar: bool = False

    # AR-only training on the composite path only (requires train_ar and
    # algorithm.trainer_type=composite_policy_gradient): skip DiT old_log_prob /
    # policy-gradient update, skip building the DiT training engine, and keep
    # the composite stage on AR. Weight sync then exports only text_encoder.*, so
    # rollout.load_format must be non-dummy and the rollout must load pretrained DiT weights.
    # Resume requires a matching checkpoint layout: AR-only saves write text_encoder/ only
    # (clearing a leftover transformer/ in the step folder). Switch modes with a new
    # trainer.default_local_dir rather than resume_mode=disable into a joint run's dir.
    freeze_diffusion: bool = False

    # Trainable AR config
    ar: DiffusionModelARConfig = field(default_factory=DiffusionModelARConfig)

    def __post_init__(self):
        # Same-object check, before checkpoint and tokenizer I/O.
        if self.freeze_diffusion and not self.train_ar:
            raise ValueError("actor_rollout_ref.model.freeze_diffusion requires actor_rollout_ref.model.train_ar=true.")

        import_external_libs(self.external_lib)
        _validate_condition_row_fields(self.condition_row_fields)

        valid_backends = {"native", "_native_cudnn", "_native_npu", "flash_varlen_hub", "_flash_3_varlen_hub"}
        if self.attn_backend not in valid_backends:
            raise ValueError(f"Invalid attn_backend: {self.attn_backend}. Must be one of {sorted(valid_backends)}")

        if self.attn_backend in ["flash_varlen_hub", "_flash_3_varlen_hub"]:
            try:
                import kernels  # noqa: F401
            except ImportError as e:
                raise ImportError(f"attn_backend '{self.attn_backend}' requires `kernels` package. ") from e

        self._resolve_local_model()
        self._load_tokenizers()
        self._validate_target_modules()
        self._validate_lora_config()

    def _resolve_local_model(self) -> None:
        self.local_path = resolve_model_local_dir(self.path, use_shm=self.use_shm)
        if self.tokenizer_path is None:
            tokenizer_path = os.path.join(self.local_path, "tokenizer")
            self.tokenizer_path = tokenizer_path if os.path.exists(tokenizer_path) else self.local_path

        if self.architecture is None:
            model_index_path = os.path.join(self.local_path, "model_index.json")
            with open(model_index_path) as f:
                self.architecture = json.load(f)["_class_name"]

        if self.transformer_config is None:
            config_path = os.path.join(self.local_path, "transformer", "config.json")
            if os.path.isfile(config_path):
                try:
                    with open(config_path) as f:
                        self.transformer_config = json.load(f)
                except (OSError, json.JSONDecodeError) as exc:
                    logger.warning("Diffusion MFU disabled: failed to read %s: %s", config_path, exc)
            else:
                logger.warning(
                    "Diffusion MFU disabled: transformer config not found at %s. "
                    "Expected the diffusers pipeline layout `<local_path>/transformer/config.json`.",
                    config_path,
                )

    def _load_tokenizers(self) -> None:
        if not self.load_tokenizer:
            return

        self.local_tokenizer_path = copy_to_local(self.tokenizer_path, use_shm=self.use_shm)
        self.tokenizer = hf_tokenizer(
            self.local_tokenizer_path, trust_remote_code=self.trust_remote_code, use_fast=True
        )
        processor_path = os.path.join(self.local_path, "processor")
        if os.path.exists(processor_path):
            self.processor = hf_processor(processor_path, trust_remote_code=self.trust_remote_code)
        else:
            self.processor = None

        self.extra_tokenizer_map = {}
        for name, spec in (self.extra_tokenizers or {}).items():
            path = spec.get("path") if hasattr(spec, "get") else None
            if not path:
                raise ValueError(f"extra_tokenizers[{name!r}] must define a 'path' entry.")
            if not os.path.isabs(path):
                path = os.path.join(self.local_path, path)
            local_path = copy_to_local(path, use_shm=self.use_shm)
            tokenizer = hf_tokenizer(local_path, trust_remote_code=self.trust_remote_code, use_fast=True)
            max_length = spec.get("max_length")
            self.extra_tokenizer_map[name] = {
                "tokenizer": tokenizer,
                "max_length": int(max_length) if max_length is not None else None,
            }

    def _validate_target_modules(self) -> None:
        # Ensure target_modules is a str or list[str] (only if not None)
        if self.target_modules is None:
            return
        if not isinstance(self.target_modules, (str | list)):
            raise TypeError(
                f"target_modules must be a string or a list of strings, but got {type(self.target_modules).__name__}"
            )
        if isinstance(self.target_modules, list):
            for x in self.target_modules:
                if not isinstance(x, str):
                    raise TypeError(
                        f"All elements in target_modules list must be strings, but found {type(x).__name__}"
                    )

    def _validate_lora_config(self) -> None:
        lora = resolve_lora_config(self)
        if not lora.enabled:
            return

        metadata_path = f"{lora.adapter_path.rstrip('/')}/adapter_config.json" if lora.adapter_path else None
        if not metadata_path or not exists(metadata_path):
            self._validate_model_lora_config()
            return

        with open(copy_to_local(metadata_path), encoding="utf-8") as adapter_file:
            metadata = json.load(adapter_file)
        if not isinstance(metadata, dict):
            raise ValueError(f"Expected a JSON object in {metadata_path}.")
        # PEFT and VeOmni default to rank 8 when the saved config omits it.
        self.validate_loaded_lora_config(metadata.get("r", 8), metadata.get("target_modules"))

    def validate_loaded_lora_config(self, rank: int, target_modules: str | list[str] | None) -> None:
        """Validate the saved layout without changing the launch config or rerunning model I/O."""
        if type(rank) is not int or rank <= 0:
            raise ValueError(f"Expected a positive LoRA rank 'r' in adapter_config.json for {self.lora_adapter_path}.")
        config = copy(self)
        object.__setattr__(config, "lora_rank", rank)
        object.__setattr__(config, "target_modules", target_modules)
        config._validate_target_modules()
        config._validate_model_lora_config()

    def _validate_model_lora_config(self) -> None:
        from verl_omni.pipelines.model_base import DiffusionModelBase

        adapter = DiffusionModelBase.peek_class(self.architecture, self.algorithm)
        if adapter is not None:
            adapter.validate_lora_config(self)

    def get_processor(self):
        return self.processor if self.processor is not None else self.tokenizer
