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

import math
from dataclasses import dataclass, field
from typing import Optional

from omegaconf import MISSING
from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.utils.profiler import ProfilerConfig
from verl.workers.config.engine import EngineConfig, FSDPEngineConfig
from verl.workers.config.optimizer import OptimizerConfig

from .model import DiffusionModelConfig

__all__ = [
    "DiffusionLossConfig",
    "VeOmniDiffusionEngineConfig",
    "VeOmniDiffusionOptimizerConfig",
    "DiffusionActorConfig",
    "DiffusionActorARConfig",
    "FSDPDiffusionActorConfig",
    "VeOmniDiffusionActorConfig",
]


@dataclass
class DiffusionLossConfig(BaseConfig):
    loss_mode: str = "flow_grpo"
    clip_ratio: float = 0.0001
    adv_clip_max: float = 5.0
    mix_beta: float = 0.5
    ref_kl_coef: float = 0.0
    adaptive_weight_min: float = 1e-5
    dpo_beta: float = 2000.0
    kl_mask_threshold: float = 1e-5
    add_kl_coefficient: bool = True
    # Scale of the CRD implicit reward (beta_old in the paper).
    crd_beta: float = 1.0
    # Minimum reward-adaptive coefficient for the pretrained-reference penalty.
    crd_kl_min: float = 0.0
    loss_weight_und: float = 1.0
    loss_weight_gen: float = 1.0
    # GEN regularizer: "latent_kl" or "velocity_mse".
    gen_regularizer: str = "latent_kl"
    dgpo_beta: float = 100.0
    dgpo_clip_range: float = 0.01
    awm_clip_range: float = 1e-4
    awm_kl_coef: float = 0.1
    art_guidance_gain: float = 1.0
    art_mask_threshold: float = 1e-5
    art_reference_noise_level: float = 0.8
    # OmniNFT-only modality weights and reference regularization coefficients.
    video_weight: float = 1.0
    audio_weight: float = 1.0
    video_ref_kl_coef: float = 0.0
    audio_ref_kl_coef: float = 0.0

    # GEN reference KL is independent of the UND actor's use_kl_loss.
    # Requires explicit per-transition reference reverse-SDE means.
    use_gen_kl_loss: bool = False

    def __post_init__(self):
        """Validate diffusion loss configuration."""
        if self.loss_weight_und < 0 or self.loss_weight_gen < 0:
            raise ValueError(
                "loss_weight_und/loss_weight_gen must be non-negative, got "
                f"{self.loss_weight_und}/{self.loss_weight_gen}"
            )
        if self.gen_regularizer not in ("latent_kl", "velocity_mse"):
            raise ValueError(f"gen_regularizer must be 'latent_kl' or 'velocity_mse', got {self.gen_regularizer!r}")
        valid_modes = [
            "flow_grpo",
            "flow_dppo",
            "grpo_guard",
            "diffusion_nft",
            "omni_nft",
            "dgpo",
            "crd",
            "awm",
            "diffusion_art",
            "dpo",
            "dmd2",
            "tdm",
            "dance_grpo",
            "dual_grpo",
            "distill_kl",
            "distill_fm_mse",
        ]
        if self.loss_mode not in valid_modes:
            raise ValueError(f"Invalid diffusion loss_mode: {self.loss_mode}. Must be one of {valid_modes}")
        if self.adv_clip_max <= 0:
            raise ValueError(f"Diffusion adv_clip_max must be positive, got {self.adv_clip_max}.")
        if self.mix_beta <= 0:
            raise ValueError(f"mix_beta must be positive, got {self.mix_beta}.")
        if self.adaptive_weight_min <= 0:
            raise ValueError(f"adaptive_weight_min must be positive, got {self.adaptive_weight_min}.")
        if self.kl_mask_threshold <= 0:
            raise ValueError(f"kl_mask_threshold must be positive, got {self.kl_mask_threshold}.")
        if self.loss_mode == "crd":
            if not math.isfinite(self.crd_beta) or self.crd_beta <= 0:
                raise ValueError("crd_beta must be finite and positive.")
            if not 0 <= self.crd_kl_min <= self.ref_kl_coef or not math.isfinite(self.ref_kl_coef):
                raise ValueError("CRD requires finite 0 <= crd_kl_min <= ref_kl_coef.")
        if self.dgpo_beta <= 0:
            raise ValueError(f"dgpo_beta must be positive, got {self.dgpo_beta}.")
        if self.dgpo_clip_range < 0:
            raise ValueError(f"dgpo_clip_range must be non-negative, got {self.dgpo_clip_range}.")
        if self.awm_clip_range < 0:
            raise ValueError(f"awm_clip_range must be non-negative, got {self.awm_clip_range}.")
        if self.awm_kl_coef < 0:
            raise ValueError(f"awm_kl_coef must be non-negative, got {self.awm_kl_coef}.")
        self._validate_art()

    def _validate_art(self) -> None:
        if self.art_guidance_gain <= 0:
            raise ValueError(f"art_guidance_gain must be positive, got {self.art_guidance_gain}.")
        if self.art_mask_threshold <= 0:
            raise ValueError(f"art_mask_threshold must be positive, got {self.art_mask_threshold}.")
        if self.art_reference_noise_level <= 0:
            raise ValueError(f"art_reference_noise_level must be positive, got {self.art_reference_noise_level}.")


@dataclass
class DiffusionActorARConfig(BaseConfig):
    # AR part actor config
    # use when training AR part

    calculate_entropy: bool = False
    entropy_coeff: float = 0


@dataclass
class VeOmniDiffusionEngineConfig(EngineConfig):
    _mutable_fields = EngineConfig._mutable_fields | {"ulysses_parallel_size"}

    # VeOmni diffusion backend only supports FSDP2.
    strategy: str = "veomni"
    fsdp_size: int = -1
    ulysses_parallel_size: int = 1
    expert_parallel_size: int = 1
    init_device: str = "meta"
    reshard_after_forward: bool = True
    forward_prefetch: bool = True
    model_dtype: str = "bfloat16"
    mixed_precision: bool = True
    mixed_precision_param_dtype: str = "bfloat16"
    mixed_precision_reduce_dtype: str = "float32"
    mixed_precision_output_dtype: Optional[str] = None
    mixed_precision_cast_forward_inputs: bool = True
    enable_reentrant: bool = False
    enable_activation_offload: bool = False
    activation_gpu_limit: float = 0.0
    attn_implementation: str = "eager"
    moe_implementation: str = "eager"
    cross_entropy_loss_implementation: str = "eager"
    rms_norm_implementation: str = "eager"
    gated_mlp_implementation: Optional[str] = None
    swiglu_mlp_implementation: Optional[str] = None
    rotary_pos_emb_implementation: str = "eager"
    load_balancing_loss_implementation: str = "eager"
    rms_norm_gated_implementation: str = "eager"
    causal_conv1d_implementation: str = "eager"
    chunk_gated_delta_rule_implementation: str = "eager"

    def __post_init__(self):
        super().__post_init__()
        if self.strategy != "veomni":
            raise ValueError(f"VeOmni diffusion engine requires strategy='veomni', got {self.strategy!r}")
        if self.ulysses_parallel_size != 1:
            raise NotImplementedError("VeOmni Qwen-Image diffusion backend does not support Ulysses SP yet.")


@dataclass
class VeOmniDiffusionOptimizerConfig(OptimizerConfig):
    optimizer: str = "adamw"
    lr_min: float = 0.0
    lr_start: float = 0.0
    lr_decay_ratio: float = 1.0
    lr_scheduler_type: str = "constant"
    # Preserve the diffusion engine's AdamW defaults when no recipe overrides them.
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    fused: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.lr_scheduler_type not in {"constant", "linear", "cosine"}:
            raise ValueError(
                f"Invalid VeOmni lr_scheduler_type={self.lr_scheduler_type!r}; "
                "expected one of ['constant', 'linear', 'cosine']."
            )


@dataclass
class DiffusionActorConfig(BaseConfig):
    _mutable_fields = BaseConfig._mutable_fields | {
        "ppo_mini_batch_size",
        "ppo_micro_batch_size_per_gpu",
        "engine",
        "model_config",
    }

    strategy: str = MISSING
    ppo_mini_batch_size: int = 256
    ppo_micro_batch_size_per_gpu: int = MISSING

    # Token-PPO clip for the AR branch of dual_grpo. DiT keeps diffusion_loss.clip_ratio.
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"

    diffusion_loss: DiffusionLossConfig = field(default_factory=DiffusionLossConfig)
    loss_scale_factor: Optional[float] = None
    use_kl_loss: bool = False
    kl_loss_coef: float = 0.001
    use_distill_loss: bool = False
    distill_loss_mode: str = "distill_kl"
    distill_loss_coef: float = 1.0
    ppo_epochs: int = 1
    shuffle: bool = False
    data_loader_seed: int = 42
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    engine: BaseConfig = field(default_factory=BaseConfig)
    rollout_n: int = MISSING  # must be override by sampling config
    model_config: DiffusionModelConfig = field(default_factory=BaseConfig)
    log_prob_micro_batch_size_per_gpu: Optional[int] = None
    profiler: Optional[ProfilerConfig] = None

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    # Rollout Correction config.
    # When bypass_mode=True, ``diffusion_loss`` computes per-step RS from here.
    rollout_correction: RolloutCorrectionConfig = field(default_factory=RolloutCorrectionConfig)

    # Trainale AR config
    ar: DiffusionActorARConfig = field(default_factory=DiffusionActorARConfig)

    def __post_init__(self):
        """Validate diffusion actor configuration parameters."""
        assert self.strategy != MISSING
        assert self.rollout_n != MISSING
        valid_loss_agg_modes = [
            "token-mean",
            "token-sum",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid loss_agg_mode: {self.loss_agg_mode}. Must be one of {valid_loss_agg_modes}")
        if self.clip_ratio_c <= 1.0:
            raise ValueError(f"clip_ratio_c must be greater than 1.0 for dual-clip token PPO, got {self.clip_ratio_c}.")
        valid_distill_modes = ["distill_kl", "distill_fm_mse"]
        if self.use_distill_loss and self.distill_loss_mode not in valid_distill_modes:
            raise ValueError(
                f"Invalid distill_loss_mode: {self.distill_loss_mode}. Must be one of {valid_distill_modes}"
            )


@dataclass
class FSDPDiffusionActorConfig(DiffusionActorConfig):
    # Training strategy: fsdp or fsdp2
    strategy: str = "fsdp"
    grad_clip: float = 1.0
    fsdp_config: FSDPEngineConfig = field(default_factory=FSDPEngineConfig)
    # Stage training inputs from CPU instead of transferring the full trajectory.
    enable_timestep_staging: bool = False
    # Maximum number of timesteps transferred together when staging is enabled.
    timestep_staging_chunk_size: int = 1
    # Defer FSDP reduce-scatter until the last (micro-batch, timestep) backward.
    # Off by default: unsharded grads sit on GPU until that last backward.
    use_no_sync_for_gradient_accumulation: bool = False

    def __post_init__(self):
        """Validate diffusion FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.fsdp_config
        # Sync strategy to engine config so engine_workers can pick the right FSDP version.
        # EngineConfig.strategy defaults to None, so without this, engine_workers.py always
        # falls back to FSDP1 even when actor.strategy="fsdp2".
        object.__setattr__(self.engine, "strategy", self.strategy)


@dataclass
class VeOmniDiffusionActorConfig(DiffusionActorConfig):
    strategy: str = "veomni"
    veomni_config: VeOmniDiffusionEngineConfig = field(default_factory=VeOmniDiffusionEngineConfig)
    optim: VeOmniDiffusionOptimizerConfig = field(default_factory=VeOmniDiffusionOptimizerConfig)

    def __post_init__(self):
        super().__post_init__()
        self.engine = self.veomni_config
