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
"""Configuration dataclass for omni (thinker/talker) model training."""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING
from transformers import AutoConfig
from verl.base_config import BaseConfig
from verl.utils.misc.fs import copy_to_local
from verl.utils.misc.import_utils import import_external_libs
from verl.workers.config.model import MtpConfig

from verl_omni.utils.fs import resolve_model_local_dir

__all__ = ["OmniModelConfig"]

logger = logging.getLogger(__name__)


@dataclass
class OmniModelConfig(BaseConfig):
    """Configuration for omni (thinker/talker) model training."""

    _mutable_fields = {
        "model_type",
        "architecture",
        "model_stage",
        "hf_config_path",
        "tokenizer_path",
        "tokenizer",
        "processor",
        "local_path",
        "local_tokenizer_path",
        "local_hf_config_path",
        "hf_config",
        "generation_config",
        "architectures",
        "share_embeddings_and_output_weights",
        "mtp",
    }

    # note that we separate path, hf_config_path and tokenizer_path in case they are different
    path: str = MISSING
    local_path: Optional[str] = None
    hf_config_path: Optional[str] = None
    local_hf_config_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    local_tokenizer_path: Optional[str] = None

    # model type
    model_type: str = "omni_model"

    # HF config architectures[0] (auto-detected from config.json if unset)
    architecture: Optional[str] = None
    architectures: Optional[list[str]] = None

    # which stage to train: "thinker", "talker", or "all"
    model_stage: str = "thinker"
    # sub-config key for the trainable component (e.g. "thinker_config", "talker_config")
    hf_config_name: Optional[str] = None

    hf_config: Any = None
    generation_config: Any = None
    tokenizer: Any = None
    processor: Any = None
    share_embeddings_and_output_weights: bool = False

    # whether to load tokenizer (set False when only model config is needed)
    load_tokenizer: bool = True

    # whether to use shared memory for model loading
    use_shm: bool = False
    trust_remote_code: bool = False

    # custom chat template for the model
    custom_chat_template: Optional[str] = None

    external_lib: Optional[str] = None

    override_config: dict = field(default_factory=dict)

    # training flags
    enable_gradient_checkpointing: bool = True
    enable_activation_offload: bool = False
    use_remove_padding: bool = True

    # bitwise-equal actor and rollout log-probs; see verl_omni.utils.config for the required settings
    true_on_policy: bool = False
    # tensor-parallel degree of the rollout; the true on-policy actor reproduces its row-parallel sums
    rollout_tensor_parallel_size: int = 1

    # fsdp / megatron lora related
    lora_rank: int = 0
    lora_alpha: int = 16
    lora_init_weights: str = "gaussian"
    target_modules: Optional[Any] = "all-linear"  # allow both "all-linear" and ["q_proj", "k_proj"]
    target_parameters: Optional[list[str]] = None  # for lora adapter on nn.Parameter
    exclude_modules: Optional[str] = None

    # optional dtype for LoRA parameters (e.g. "float32"); None = use model dtype
    lora_dtype: Optional[str] = None

    # megatron lora config
    lora: dict[str, Any] = field(default_factory=dict)

    # path to pre-trained LoRA adapter to load for continued training
    lora_adapter_path: Optional[str] = None

    # Named LoRA policy states required by the algorithm. "reference" uses disabled adapters.
    policy_state_adapters: tuple[str, ...] = ("default",)

    # FSDP layer name prefixes for LoRA parameter layered summon.
    fsdp_layer_prefixes: list[str] = field(default_factory=list)

    use_liger: bool = False

    use_fused_kernels: bool = False
    fused_kernel_options: dict = field(default_factory=dict)

    # TiledMLP configuration for memory-efficient MLP computation
    tiled_mlp: dict = field(default_factory=lambda: {"enabled": False, "num_shards": 4})

    # MTP (multi-token prediction / speculative decoding)
    mtp: MtpConfig = field(default_factory=MtpConfig)

    # multimodal token budgets
    max_image_tokens: Optional[int] = None
    max_audio_tokens: Optional[int] = None
    max_video_tokens: Optional[int] = None

    def __post_init__(self):
        import_external_libs(self.external_lib)

        if self.path == MISSING:
            raise ValueError("OmniModelConfig.path is required but was not set.")

        self.local_path = resolve_model_local_dir(self.path, use_shm=self.use_shm)

        if self.hf_config_path is None:
            self.hf_config_path = self.path

        if self.tokenizer_path is None:
            tokenizer_path = os.path.join(self.local_path, "tokenizer")
            self.tokenizer_path = tokenizer_path if os.path.exists(tokenizer_path) else self.local_path

        if not self.architecture:
            config_path = os.path.join(self.local_path, "config.json")
            try:
                with open(config_path) as f:
                    self.architecture = json.load(f)["architectures"][0]
            except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
                raise ValueError(
                    f"Failed to determine model architecture from {config_path}: {e}. "
                    f"Set 'architecture' explicitly in the model config."
                ) from e

        # Build hf_config so the FSDP engine can load and wrap the model.
        self.local_hf_config_path = copy_to_local(self.hf_config_path, use_shm=self.use_shm)
        implementations = {"attn_implementation": self.override_config.get("attn_implementation", "flash_attention_2")}
        from verl_omni.pipelines.model_base import OmniModelBase

        if self.load_tokenizer:
            adapter_cls = OmniModelBase.get_class_by_name(self.architecture, self.model_stage, self.external_lib)
        else:
            adapter_cls = OmniModelBase.peek_class(self.architecture, self.model_stage)
        if adapter_cls is not None:
            adapter_cls.register_auto_classes()
        if self.true_on_policy:
            implementations = adapter_cls.register_true_on_policy_implementations(self)
            for key, name in implementations.items():
                requested = self.override_config.get(key, name)
                if requested != name:
                    raise ValueError(f"true_on_policy requires {key}={name!r}, got {requested!r}.")
        self.hf_config = AutoConfig.from_pretrained(
            self.local_hf_config_path,
            trust_remote_code=self.trust_remote_code,
            **implementations,
        )

        self.share_embeddings_and_output_weights = getattr(self.hf_config, "tie_word_embeddings", False)
        self.architectures = getattr(self.hf_config, "architectures", None)

        if self.load_tokenizer:
            self.local_tokenizer_path = copy_to_local(self.tokenizer_path, use_shm=self.use_shm)
            self.tokenizer = adapter_cls.configure_tokenizer(self.local_tokenizer_path, self)
            self.processor = adapter_cls.configure_processor(self.local_path, self)

    def get_processor(self):
        """Return the processor, or fall back to the tokenizer."""
        return self.processor if self.processor is not None else self.tokenizer
