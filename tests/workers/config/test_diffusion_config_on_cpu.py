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
"""CPU tests for verl_omni worker config dataclasses."""

import pytest

from verl_omni.trainer.config.algorithm import DiffusionAlgoConfig
from verl_omni.workers.config.diffusion.actor import (
    DiffusionActorARConfig,
    DiffusionLossConfig,
    FSDPDiffusionActorConfig,
)
from verl_omni.workers.config.diffusion.model import (
    DiffusionModelARConfig,
    DiffusionModelAROptimizerConfig,
    DiffusionModelConfig,
)
from verl_omni.workers.config.diffusion.rollout import (
    DiffusionARConfig,
    DiffusionPipelineConfig,
    DiffusionRolloutAlgoConfig,
    DiffusionRolloutConfig,
    DiffusionSamplingConfig,
)

# ---------------------------------------------------------------------------
# DiffusionLossConfig
# ---------------------------------------------------------------------------


def test_requested_artifacts_are_available_in_rollout_validation_and_model_configs():
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    config_dir = str(Path(__file__).resolve().parents[3] / "verl_omni/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="diffusion_trainer",
            overrides=[
                "actor_rollout_ref.rollout.pipeline.requested_outputs=[image_preview]",
            ],
        )
    assert list(config.actor_rollout_ref.rollout.val_kwargs.pipeline.requested_outputs) == ["image_preview"]
    assert list(config.actor_rollout_ref.model.pipeline.requested_outputs) == ["image_preview"]
    pipeline = omega_conf_to_dataclass(config.actor_rollout_ref.rollout.pipeline)
    assert pipeline.requested_outputs == ["image_preview"]
    assert DiffusionPipelineConfig().requested_outputs is None


class TestDiffusionLossConfig:
    def test_defaults(self):
        cfg = DiffusionLossConfig()
        assert cfg.loss_mode == "flow_grpo"
        assert cfg.clip_ratio == pytest.approx(0.0001)
        assert cfg.adv_clip_max == pytest.approx(5.0)
        assert cfg.mix_beta == pytest.approx(0.5)
        assert cfg.ref_kl_coef == pytest.approx(0.0)
        assert cfg.adaptive_weight_min == pytest.approx(1e-5)
        assert cfg.kl_mask_threshold == pytest.approx(1e-5)
        assert cfg.add_kl_coefficient is True

    def test_custom_values(self):
        cfg = DiffusionLossConfig(
            loss_mode="flow_dppo",
            clip_ratio=0.01,
            adv_clip_max=10.0,
            mix_beta=0.25,
            ref_kl_coef=0.1,
            adaptive_weight_min=1e-4,
            kl_mask_threshold=1e-6,
            add_kl_coefficient=False,
        )
        assert cfg.loss_mode == "flow_dppo"
        assert cfg.clip_ratio == pytest.approx(0.01)
        assert cfg.adv_clip_max == pytest.approx(10.0)
        assert cfg.mix_beta == pytest.approx(0.25)
        assert cfg.ref_kl_coef == pytest.approx(0.1)
        assert cfg.adaptive_weight_min == pytest.approx(1e-4)
        assert cfg.kl_mask_threshold == pytest.approx(1e-6)
        assert cfg.add_kl_coefficient is False

    def test_invalid_loss_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid diffusion loss_mode"):
            DiffusionLossConfig(loss_mode="not_a_valid_mode")

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"adv_clip_max": 0.0}, "adv_clip_max.*positive"),
            ({"mix_beta": 0.0}, "mix_beta.*positive"),
            ({"adaptive_weight_min": 0.0}, "adaptive_weight_min.*positive"),
            ({"kl_mask_threshold": 0.0}, "kl_mask_threshold.*positive"),
        ],
    )
    def test_invalid_diffusion_nft_loss_values_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DiffusionLossConfig(**kwargs)

    @pytest.mark.parametrize("loss_mode", ["omni_nft", "magi2_diffusion_nft"])
    def test_joint_modality_loss_values(self, loss_mode):
        cfg = DiffusionLossConfig(
            loss_mode=loss_mode,
            video_weight=0.25,
            audio_weight=0.75,
            video_ref_kl_coef=1e-4,
            audio_ref_kl_coef=2e-4,
        )
        assert cfg.video_weight == pytest.approx(0.25)
        assert cfg.audio_weight == pytest.approx(0.75)

    @pytest.mark.parametrize("loss_mode", ["omni_nft", "magi2_diffusion_nft"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"video_weight": -1.0},
            {"audio_weight": float("nan")},
            {"video_weight": 0.0, "audio_weight": 0.0},
            {"video_ref_kl_coef": -1.0},
            {"audio_ref_kl_coef": float("inf")},
        ],
    )
    def test_invalid_joint_modality_values_raise(self, loss_mode, kwargs):
        with pytest.raises(ValueError):
            DiffusionLossConfig(loss_mode=loss_mode, **kwargs)

    def test_unused_modality_values_do_not_restrict_other_loss_modes(self):
        cfg = DiffusionLossConfig(
            loss_mode="flow_grpo",
            video_weight=-1.0,
            audio_weight=0.0,
            video_ref_kl_coef=-1.0,
        )
        assert cfg.loss_mode == "flow_grpo"

    def test_dance_grpo_loss_mode(self):
        cfg = DiffusionLossConfig(loss_mode="dance_grpo")
        assert cfg.loss_mode == "dance_grpo"

    def test_dual_grpo_loss_mode(self):
        cfg = DiffusionLossConfig(loss_mode="dual_grpo")
        assert cfg.loss_mode == "dual_grpo"


# DiffusionARConfig / DiffusionModelARConfig / DiffusionActorARConfig


class TestDiffusionARConfig:
    def test_defaults(self):
        cfg = DiffusionARConfig()
        assert cfg.temperature == pytest.approx(1.0)
        assert cfg.top_k == 0
        assert cfg.top_p == pytest.approx(1.0)
        assert cfg.repetition_penalty == pytest.approx(1.0)
        assert cfg.response_length == 1024

    def test_custom_values(self):
        cfg = DiffusionARConfig(
            temperature=0.7,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.05,
            response_length=256,
        )
        assert cfg.temperature == pytest.approx(0.7)
        assert cfg.top_k == 50
        assert cfg.top_p == pytest.approx(0.9)
        assert cfg.repetition_penalty == pytest.approx(1.05)
        assert cfg.response_length == 256


class TestDiffusionModelARConfig:
    def test_defaults(self):
        cfg = DiffusionModelARConfig()
        assert cfg.override_config == {}
        assert cfg.optim.lr is None
        assert cfg.optim.weight_decay is None
        assert cfg.optim.clip_grad is None

    def test_override_config(self):
        cfg = DiffusionModelARConfig(
            override_config={"attn_implementation": "flash_attention_2"},
        )
        assert cfg.override_config["attn_implementation"] == "flash_attention_2"

    def test_optimizer_overlay(self):
        cfg = DiffusionModelARConfig(optim=DiffusionModelAROptimizerConfig(lr=2e-6, weight_decay=0.0))
        assert cfg.optim.lr == pytest.approx(2e-6)
        assert cfg.optim.weight_decay == pytest.approx(0.0)
        assert cfg.optim.lr_scheduler_type is None


class TestDiffusionActorARConfig:
    def test_defaults(self):
        cfg = DiffusionActorARConfig()
        assert cfg.entropy_coeff == pytest.approx(0.0)
        assert cfg.calculate_entropy is False

    def test_custom_values(self):
        cfg = DiffusionActorARConfig(entropy_coeff=0.01, calculate_entropy=True)
        assert cfg.entropy_coeff == pytest.approx(0.01)
        assert cfg.calculate_entropy is True


# ---------------------------------------------------------------------------
# DiffusionAlgoConfig
# ---------------------------------------------------------------------------


class TestDiffusionAlgoConfig:
    def test_defaults(self):
        cfg = DiffusionAlgoConfig()
        assert cfg.adv_estimator == "flow_grpo"
        assert cfg.norm_adv_by_std_in_grpo is True
        assert cfg.global_std is True
        assert cfg.old_policy_decay_schedule == "copy"
        assert cfg.old_policy_decay is None
        assert cfg.old_policy_update_interval == 1
        assert cfg.timestep_fraction == pytest.approx(1.0)
        assert cfg.adv_mode == "continuous"

    def test_override(self):
        cfg = DiffusionAlgoConfig(
            norm_adv_by_std_in_grpo=False,
            global_std=False,
            old_policy_decay_schedule="delayed_linear_to_0_999",
            old_policy_decay=0.5,
            old_policy_update_interval=2,
            timestep_fraction=0.5,
            adv_mode="binary",
        )
        assert cfg.norm_adv_by_std_in_grpo is False
        assert cfg.global_std is False
        assert cfg.old_policy_decay_schedule == "delayed_linear_to_0_999"
        assert cfg.old_policy_decay == pytest.approx(0.5)
        assert cfg.old_policy_update_interval == 2
        assert cfg.timestep_fraction == pytest.approx(0.5)
        assert cfg.adv_mode == "binary"

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"adv_mode": "bogus"}, "Invalid adv_mode"),
            ({"old_policy_decay_schedule": "bogus"}, "Invalid old_policy_decay_schedule"),
            ({"old_policy_decay": 1.1}, "old_policy_decay.*\\[0, 1\\]"),
            ({"old_policy_update_interval": 0}, "old_policy_update_interval.*positive"),
            ({"timestep_fraction": 0.0}, "timestep_fraction.*\\(0, 1\\]"),
            ({"timestep_fraction": 1.1}, "timestep_fraction.*\\(0, 1\\]"),
        ],
    )
    def test_invalid_diffusion_nft_algo_values_raise(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            DiffusionAlgoConfig(**kwargs)


# ---------------------------------------------------------------------------
# DiffusionRolloutAlgoConfig / DiffusionSamplingConfig
# ---------------------------------------------------------------------------


class TestDiffusionRolloutAlgoConfig:
    def test_defaults(self):
        cfg = DiffusionRolloutAlgoConfig()
        assert cfg.noise_level == pytest.approx(1.0)
        assert cfg.sde_type == "sde"
        assert cfg.sde_window_size is None
        assert cfg.sde_window_range is None
        assert cfg.sde_contiguous is True

    def test_invalid_sample_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown sample_strategy"):
            DiffusionRolloutAlgoConfig(sample_strategy="bogus")

    def test_progressive_requires_positive_iters(self):
        with pytest.raises(ValueError, match="iters_per_group.*positive"):
            DiffusionRolloutAlgoConfig(sample_strategy="progressive", iters_per_group=0)


class TestDiffusionSamplingConfig:
    def test_defaults(self):
        cfg = DiffusionSamplingConfig()
        assert cfg.pipeline.num_inference_steps == 10
        assert cfg.seed == 42
        assert cfg.m == 1
        assert isinstance(cfg.algo, DiffusionRolloutAlgoConfig)
        assert isinstance(cfg.ar, DiffusionARConfig)
        assert cfg.ar.response_length == 1024


class TestDiffusionRolloutConfig:
    def test_ar_rollout_defaults(self):
        cfg = DiffusionRolloutConfig(name="vllm_omni")
        assert cfg.m == 1
        assert cfg.ar_calculate_log_probs is False
        assert isinstance(cfg.ar, DiffusionARConfig)
        assert isinstance(cfg.val_kwargs.ar, DiffusionARConfig)

    def test_ar_rollout_overrides(self):
        ar = DiffusionARConfig(temperature=0.5, response_length=128)
        cfg = DiffusionRolloutConfig(
            name="vllm_omni",
            m=2,
            ar_calculate_log_probs=True,
            ar=ar,
        )
        assert cfg.m == 2
        assert cfg.ar_calculate_log_probs is True
        assert cfg.ar.temperature == pytest.approx(0.5)
        assert cfg.ar.response_length == 128

    def test_prompt_embed_length_is_independent_from_encoder_length(self):
        pipeline = DiffusionPipelineConfig(max_sequence_length=256)
        cfg = DiffusionRolloutConfig(
            name="vllm_omni",
            pipeline=pipeline,
            max_prompt_embed_length=333,
        )

        assert cfg.pipeline.max_sequence_length == 256
        assert cfg.max_prompt_embed_length == 333

    @pytest.mark.parametrize("value", [0, -1])
    def test_prompt_embed_length_must_be_positive(self, value):
        with pytest.raises(ValueError, match="max_prompt_embed_length must be positive"):
            DiffusionRolloutConfig(name="vllm_omni", max_prompt_embed_length=value)

    def test_prompt_embed_cache_config(self):
        cfg = DiffusionRolloutConfig(
            name="vllm_omni",
            enable_prompt_embed_cache=True,
            prompt_embed_cache_size=64,
            enable_prompt_embed_cache_routing_affinity=True,
        )
        assert cfg.enable_prompt_embed_cache is True
        assert cfg.prompt_embed_cache_size == 64
        assert cfg.enable_prompt_embed_cache_routing_affinity is True

    def test_invalid_prompt_embed_cache_size_raises(self):
        with pytest.raises(ValueError, match="prompt_embed_cache_size must be positive"):
            DiffusionRolloutConfig(name="vllm_omni", prompt_embed_cache_size=0)

    def test_invalid_rollout_adapter_raises(self):
        with pytest.raises(ValueError, match="Invalid diffusion rollout rollout_adapter"):
            DiffusionRolloutConfig(name="vllm_omni", rollout_adapter="bogus")

    def test_text_encoder_tp_size_defaults_to_one(self):
        cfg = DiffusionRolloutConfig(name="vllm_omni")
        assert cfg.text_encoder_tp_size == 1

    def test_text_encoder_tp_size_equal_to_tp_is_allowed(self):
        cfg = DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=4, text_encoder_tp_size=4)
        assert cfg.text_encoder_tp_size == 4

    @pytest.mark.parametrize("etp", [2, 3])
    def test_intermediate_text_encoder_tp_size_is_rejected(self, etp):
        with pytest.raises(ValueError, match="must be either 1 or equal to the DiT group size"):
            DiffusionRolloutConfig(name="vllm_omni", tensor_model_parallel_size=4, text_encoder_tp_size=etp)

    def test_non_positive_text_encoder_tp_size_is_rejected(self):
        with pytest.raises(ValueError, match="text_encoder_tp_size must be >= 1"):
            DiffusionRolloutConfig(name="vllm_omni", text_encoder_tp_size=0)


class TestDiffusionModelConfigPolicyAdapters:
    def test_policy_state_adapters_via_hydra(self, tmp_path):
        import json
        import os
        from unittest.mock import patch

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        model_dir = tmp_path / "dummy-model"
        model_dir.mkdir()
        (model_dir / "model_index.json").write_text(json.dumps({"_class_name": "QwenImagePipeline"}))

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/model")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="diffusion_model",
                overrides=[
                    f"path={model_dir}",
                    f"tokenizer_path={model_dir}",
                    "+load_tokenizer=false",
                    "attn_backend=native",
                    'policy_state_adapters=["default","old"]',
                ],
            )
        with patch("verl_omni.workers.config.diffusion.model.resolve_model_local_dir", return_value=str(model_dir)):
            model_cfg: DiffusionModelConfig = omega_conf_to_dataclass(cfg)
        assert tuple(model_cfg.policy_state_adapters) == ("default", "old")

    def test_model_ar_config_via_hydra(self, tmp_path):
        import json
        import os
        from unittest.mock import patch

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        model_dir = tmp_path / "dummy-model"
        model_dir.mkdir()
        (model_dir / "model_index.json").write_text(json.dumps({"_class_name": "QwenImagePipeline"}))

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/model")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="diffusion_model",
                overrides=[
                    f"path={model_dir}",
                    f"tokenizer_path={model_dir}",
                    "+load_tokenizer=false",
                    "attn_backend=native",
                    "algorithm=dual_grpo",
                    "lora_rank=8",
                    "+ar.override_config.attn_implementation=flash_attention_2",
                ],
            )
        with patch("verl_omni.workers.config.diffusion.model.resolve_model_local_dir", return_value=str(model_dir)):
            model_cfg: DiffusionModelConfig = omega_conf_to_dataclass(cfg)
        assert isinstance(model_cfg.ar, DiffusionModelARConfig)
        assert model_cfg.ar.override_config["attn_implementation"] == "flash_attention_2"

    def test_h3_rejects_all_linear_lora_before_rollout_sync(self, tmp_path):
        import json
        import os
        from unittest.mock import patch

        from hydra import compose, initialize_config_dir
        from hydra.errors import InstantiationException
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        model_dir = tmp_path / "h3-model"
        model_dir.mkdir()
        (model_dir / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3Pipeline"}))

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/model")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="diffusion_model",
                overrides=[
                    f"path={model_dir}",
                    f"tokenizer_path={model_dir}",
                    "+load_tokenizer=false",
                    "attn_backend=native",
                    "algorithm=diffusion_nft",
                    "lora_rank=8",
                    "target_modules=all-linear",
                ],
            )
        with patch("verl_omni.workers.config.diffusion.model.resolve_model_local_dir", return_value=str(model_dir)):
            with pytest.raises(InstantiationException, match="all-linear.*not synced to rollout"):
                omega_conf_to_dataclass(cfg)


class TestDiffusionRolloutConfigHydra:
    def test_rollout_ar_fields_via_hydra(self):
        import os

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/rollout")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="diffusion_rollout",
                overrides=[
                    "name=vllm_omni",
                    "m=2",
                    "ar_calculate_log_probs=true",
                    "ar.temperature=0.7",
                    "ar.response_length=512",
                    "val_kwargs.ar.top_p=0.9",
                ],
            )
        rollout_cfg: DiffusionRolloutConfig = omega_conf_to_dataclass(cfg)
        assert rollout_cfg.m == 2
        assert rollout_cfg.ar_calculate_log_probs is True
        assert rollout_cfg.ar.temperature == pytest.approx(0.7)
        assert rollout_cfg.ar.response_length == 512
        assert rollout_cfg.val_kwargs.ar.top_p == pytest.approx(0.9)
        assert rollout_cfg.val_kwargs.m == 1


# ---------------------------------------------------------------------------
# FSDPDiffusionActorConfig (instantiation via Hydra / omega_conf)
# ---------------------------------------------------------------------------


class TestFSDPDiffusionActorConfig:
    def test_instantiate_via_hydra(self):
        import os

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/actor")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="dp_diffusion_actor",
                overrides=[
                    "strategy=fsdp",
                    "ppo_micro_batch_size_per_gpu=4",
                ],
            )
        actor_cfg: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)

        assert actor_cfg.strategy == "fsdp"
        assert actor_cfg.ppo_micro_batch_size_per_gpu == 4
        assert actor_cfg.use_no_sync_for_gradient_accumulation is False
        assert isinstance(actor_cfg.diffusion_loss, DiffusionLossConfig)
        assert isinstance(actor_cfg.ar, DiffusionActorARConfig)
        assert actor_cfg.ar.calculate_entropy is False

    def test_engine_strategy_synced(self):
        """After __post_init__, engine.strategy must mirror actor.strategy."""
        import os

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/actor")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="dp_diffusion_actor",
                overrides=[
                    "strategy=fsdp2",
                    "ppo_micro_batch_size_per_gpu=4",
                ],
            )
        actor_cfg: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)
        assert actor_cfg.engine.strategy == "fsdp2"

    def test_loss_config_clip_ratio_respected(self):
        import os

        from hydra import compose, initialize_config_dir
        from verl.utils.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/diffusion/actor")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="dp_diffusion_actor",
                overrides=[
                    "strategy=fsdp",
                    "ppo_micro_batch_size_per_gpu=4",
                    "diffusion_loss.clip_ratio=0.05",
                ],
            )
        actor_cfg: FSDPDiffusionActorConfig = omega_conf_to_dataclass(cfg)
        assert actor_cfg.diffusion_loss.clip_ratio == pytest.approx(0.05)
