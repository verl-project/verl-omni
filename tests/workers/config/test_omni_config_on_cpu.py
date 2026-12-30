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
"""CPU tests for omni trainer config dataclasses."""

import json
import os

import pytest
from verl.trainer.config.algorithm import AlgoConfig, FilterGroupsConfig
from verl.workers.config.model import MtpConfig

from verl_omni.trainer.config.algorithm import OmniAlgoConfig
from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.config.omni import OmniActorConfig, OmniLossConfig


class TestOmniAlgoConfig:
    def test_defaults(self):
        cfg = OmniAlgoConfig()
        assert cfg.trainer_type == "direct_preference"
        assert cfg.sample_source == "offline"
        assert cfg.paired_preference is True
        assert cfg.adv_estimator == "dpo"
        assert cfg.norm_adv_by_std_in_grpo is True
        assert cfg.global_std is True
        assert isinstance(cfg, AlgoConfig)
        assert cfg.use_kl_in_reward is False
        assert cfg.filter_groups is None
        assert cfg.kl_ctrl.type == "fixed"

    @pytest.mark.parametrize(
        "field_name, value",
        [
            ("trainer_type", "invalid"),
            ("sample_source", "invalid"),
        ],
    )
    def test_invalid_values_raise(self, field_name, value):
        with pytest.raises(ValueError):
            OmniAlgoConfig(**{field_name: value})

    def test_inherited_online_fields_survive_hydra_conversion(self):
        from hydra import compose, initialize_config_dir
        from verl.utils.misc.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="omni_trainer",
                overrides=[
                    "algorithm.filter_groups.enable=true",
                    "algorithm.filter_groups.metric=acc",
                    "algorithm.filter_groups.max_num_gen_batches=7",
                    "algorithm.use_kl_in_reward=true",
                    "algorithm.kl_penalty=low_var_kl",
                    "algorithm.kl_ctrl.type=adaptive",
                    "algorithm.kl_ctrl.kl_coef=0.02",
                    "algorithm.kl_ctrl.target_kl=0.03",
                    "algorithm.rollout_correction.rollout_is=token",
                    "algorithm.rollout_correction.rollout_is_threshold=3.0",
                ],
            )

        algorithm_cfg: OmniAlgoConfig = omega_conf_to_dataclass(cfg.algorithm)

        assert isinstance(algorithm_cfg, OmniAlgoConfig)
        assert isinstance(algorithm_cfg, AlgoConfig)
        assert isinstance(algorithm_cfg.filter_groups, FilterGroupsConfig)
        assert algorithm_cfg.filter_groups.enable is True
        assert algorithm_cfg.filter_groups.metric == "acc"
        assert algorithm_cfg.filter_groups.max_num_gen_batches == 7
        assert algorithm_cfg.use_kl_in_reward is True
        assert algorithm_cfg.kl_penalty == "low_var_kl"
        assert algorithm_cfg.kl_ctrl.type == "adaptive"
        assert algorithm_cfg.kl_ctrl.kl_coef == pytest.approx(0.02)
        assert algorithm_cfg.kl_ctrl.target_kl == pytest.approx(0.03)
        assert algorithm_cfg.rollout_correction is not None
        assert algorithm_cfg.rollout_correction.get("rollout_is") == "token"
        assert algorithm_cfg.rollout_correction.get("rollout_is_threshold") == pytest.approx(3.0)


class TestOmniLossConfig:
    def test_defaults(self):
        cfg = OmniLossConfig()
        assert cfg.loss_mode == "dpo"
        assert cfg.beta == pytest.approx(0.1)
        assert cfg.label_smoothing == pytest.approx(0.0)
        assert cfg.loss_type == "sigmoid"
        assert cfg.average_log_prob is False
        assert cfg.refer_model_precision == "bfloat16"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"loss_mode": "flow_grpo"},
            {"loss_type": "invalid"},
            {"beta": 0.0},
        ],
    )
    def test_invalid_values_raise(self, kwargs):
        with pytest.raises(ValueError):
            OmniLossConfig(**kwargs)


class TestOmniActorConfig:
    def test_includes_omni_loss(self):
        cfg = OmniActorConfig(
            strategy="fsdp",
            rollout_n=1,
            ppo_micro_batch_size_per_gpu=1,
        )
        assert isinstance(cfg.omni_loss, OmniLossConfig)
        assert cfg.omni_loss.loss_mode == "dpo"
        assert cfg.trainer_type == "direct_preference"

    def test_accepts_policy_gradient_trainer_type(self):
        cfg = OmniActorConfig(
            strategy="fsdp",
            rollout_n=1,
            ppo_micro_batch_size_per_gpu=1,
            trainer_type="policy_gradient",
        )
        assert cfg.trainer_type == "policy_gradient"


class TestOmniModelConfigLoraFields:
    def test_mtp_can_be_disabled_for_megatron_reference_model(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"architectures": ["BertForMaskedLM"], "model_type": "bert"}))
        cfg = OmniModelConfig(path=str(tmp_path), load_tokenizer=False)

        cfg.mtp = MtpConfig(enable=False)

        assert cfg.mtp.enable is False

    def test_lora_fields_via_hydra(self, tmp_path):
        from hydra import compose, initialize_config_dir
        from verl.utils.misc.config import omega_conf_to_dataclass

        import verl_omni

        model_dir = tmp_path / "dummy-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"architectures": ["Qwen3OmniMoeForConditionalGeneration"], "model_type": "qwen3_omni_moe"})
        )

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/omni/model")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="omni_model",
                overrides=[
                    f"path={model_dir}",
                    "+load_tokenizer=false",
                    "architecture=Qwen3OmniMoeForConditionalGeneration",
                    'policy_state_adapters=["default","old"]',
                    "lora_init_weights=gaussian",
                    "lora_dtype=fp32",
                ],
            )
        model_cfg: OmniModelConfig = omega_conf_to_dataclass(cfg)

        assert model_cfg.lora_init_weights == "gaussian"
        assert tuple(model_cfg.policy_state_adapters) == ("default", "old")
        assert model_cfg.lora_dtype == "fp32"
        assert model_cfg.target_parameters is None
        assert model_cfg.fsdp_layer_prefixes == []

        model_cfg.mtp = MtpConfig(enable=False)
        assert model_cfg.mtp.enable is False

    def test_instantiate_via_hydra(self):
        import os

        from hydra import compose, initialize_config_dir
        from verl.utils.misc.config import omega_conf_to_dataclass

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="omni_trainer",
                overrides=[
                    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                    "actor_rollout_ref.actor.omni_loss.beta=0.2",
                ],
            )
        actor_cfg: OmniActorConfig = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)

        assert isinstance(actor_cfg, OmniActorConfig)
        assert actor_cfg.omni_loss.__class__.__name__ == OmniLossConfig.__name__
        assert actor_cfg.omni_loss.loss_mode == "dpo"
        assert actor_cfg.omni_loss.beta == pytest.approx(0.2)


TRUE_ON_POLICY_IMPLEMENTATIONS = {"attn_implementation": "hub_fa3", "experts_implementation": "vllm_fused_moe"}


class TestOmniModelConfigTrueOnPolicy:
    @pytest.fixture
    def adapter(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from verl_omni.pipelines.model_base import OmniModelBase
        from verl_omni.workers.config.omni import model as model_config_module

        adapter = MagicMock()
        adapter.register_true_on_policy_implementations.return_value = dict(TRUE_ON_POLICY_IMPLEMENTATIONS)
        adapter.requested = []
        monkeypatch.setattr(OmniModelBase, "peek_class", lambda *_args: adapter)
        monkeypatch.setattr(model_config_module, "copy_to_local", lambda path, use_shm=False: str(tmp_path))

        def load_config(*_args, trust_remote_code, **implementations):
            adapter.requested.append(implementations)
            return SimpleNamespace(tie_word_embeddings=False, architectures=["arch"])

        monkeypatch.setattr(model_config_module.AutoConfig, "from_pretrained", load_config)
        return adapter

    def _config(self, tmp_path, **kwargs):
        return OmniModelConfig(path=str(tmp_path), architecture="arch", load_tokenizer=False, **kwargs)

    def test_default_off_keeps_flash_attention_2(self, adapter, tmp_path):
        cfg = self._config(tmp_path)

        assert cfg.true_on_policy is False
        assert adapter.requested == [{"attn_implementation": "flash_attention_2"}]
        adapter.register_true_on_policy_implementations.assert_not_called()

    @pytest.mark.parametrize(
        "override_config", [{}, {"attn_implementation": "hub_fa3"}, TRUE_ON_POLICY_IMPLEMENTATIONS]
    )
    def test_on_registers_and_selects_adapter_implementations(self, adapter, tmp_path, override_config):
        cfg = self._config(tmp_path, true_on_policy=True, override_config=override_config)

        assert cfg.rollout_tensor_parallel_size == 1
        adapter.register_true_on_policy_implementations.assert_called_once_with(cfg)
        assert adapter.requested == [TRUE_ON_POLICY_IMPLEMENTATIONS]

    @pytest.mark.parametrize(
        "override_config, message",
        [
            ({"attn_implementation": "sdpa"}, "attn_implementation='hub_fa3', got 'sdpa'"),
            ({"experts_implementation": "grouped_mm"}, "experts_implementation='vllm_fused_moe', got 'grouped_mm'"),
        ],
    )
    def test_on_rejects_other_implementation_override(self, adapter, tmp_path, override_config, message):
        with pytest.raises(ValueError, match=message):
            self._config(tmp_path, true_on_policy=True, override_config=override_config)

    def test_yaml_default_is_off(self):
        from hydra import compose, initialize_config_dir

        import verl_omni

        config_dir = os.path.join(os.path.dirname(verl_omni.__file__), "trainer/config/omni/model")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="omni_model", overrides=["path=unused"])

        assert cfg.true_on_policy is False
