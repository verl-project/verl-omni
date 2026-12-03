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
"""CPU tests for the LoRA config resolver (verl_omni.utils.config)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import verl_omni
from verl_omni.utils.config import MEGATRON_PINNED_LORA_KEYS, NESTED_LORA_READ_KEYS, LoRASettings, resolve_lora_config

_CONFIG_DIR = Path(verl_omni.__file__).parent / "trainer" / "config"


def _model_config(**overrides):
    base = {
        "lora_rank": 0,
        "lora_alpha": 16,
        "lora_adapter_path": None,
        "policy_state_adapters": ["default"],
        "lora": {"merge": False},
    }
    base.update(overrides)
    return OmegaConf.create(base)


def test_default_config_resolves_disabled():
    settings = resolve_lora_config(_model_config())
    assert settings == LoRASettings(
        rank=0, alpha=16, adapter_path=None, merge=False, adapters=("default",), enabled=False
    )


def test_flat_rank_enables_lora():
    settings = resolve_lora_config(_model_config(lora_rank=32))
    assert settings.rank == 32
    assert settings.enabled


def test_nested_only_rank_raises_set_the_flat_key():
    """Every engine gate reads the flat key, so a nested-only rank would let the
    trainer believe LoRA is enabled while the engine never wraps PEFT."""
    with pytest.raises(ValueError, match="set actor_rollout_ref.model.lora_rank"):
        resolve_lora_config(_model_config(lora={"rank": 32, "merge": False}))


def test_equal_rank_in_both_spellings_is_accepted():
    settings = resolve_lora_config(_model_config(lora_rank=32, lora={"rank": 32, "merge": False}))
    assert settings.rank == 32


def test_conflicting_rank_spellings_raise():
    with pytest.raises(ValueError, match="lora_rank=32"):
        resolve_lora_config(_model_config(lora_rank=32, lora={"rank": 16, "merge": False}))


def test_string_ranks_compare_as_ints():
    settings = resolve_lora_config(_model_config(lora_rank="32", lora={"rank": 32, "merge": False}))
    assert settings.rank == 32
    assert settings.enabled
    with pytest.raises(ValueError, match="lora_rank=8"):
        resolve_lora_config(_model_config(lora_rank="8", lora={"rank": "16", "merge": False}))


def test_merge_is_read_from_nested_block_only():
    assert resolve_lora_config(_model_config(lora={"merge": True})).merge
    assert not resolve_lora_config(_model_config()).merge


def test_engine_merge_spelling_normalizes_to_adapter_mode():
    """``"engine"`` selects engine-side merge: the actor streams adapter tensors
    (``merge=False``) and the rollout engine folds them into dense weights."""
    settings = resolve_lora_config(_model_config(lora_rank=32, lora={"merge": "engine"}))
    assert settings.merge is False
    assert settings.engine_merge is True
    assert settings == LoRASettings(
        rank=32, alpha=16, adapter_path=None, merge=False, adapters=("default",), enabled=True, engine_merge=True
    )


@pytest.mark.parametrize("spelling", ["Engine", "ENGINE", " engine "])
def test_engine_merge_spelling_is_case_insensitive(spelling):
    """The engine spelling resolves regardless of case or surrounding whitespace."""
    assert resolve_lora_config(_model_config(lora_rank=32, lora={"merge": spelling})).engine_merge


@pytest.mark.parametrize("spelling", [("true", True), ("True", True), (" TRUE ", True)])
def test_string_boolean_merge_spellings_coerce(spelling):
    """String ``"true"`` spellings resolve to actor-side merge, engine merge off."""
    value, expected = spelling
    settings = resolve_lora_config(_model_config(lora={"merge": value}))
    assert settings.merge is expected
    assert settings.engine_merge is False


@pytest.mark.parametrize("spelling", ["false", "False", " FALSE "])
def test_string_false_merge_spelling_raises(spelling):
    """String ``"false"`` is rejected because it stays truthy in the raw tree."""
    with pytest.raises(ValueError, match="use the boolean False"):
        resolve_lora_config(_model_config(lora={"merge": spelling}))


def test_unknown_merge_string_raises():
    """Any other string spelling fails closed with the valid spellings named."""
    with pytest.raises(ValueError, match="not a valid spelling"):
        resolve_lora_config(_model_config(lora_rank=32, lora={"merge": "turbo"}))


def test_engine_merge_refuses_named_policy_state_adapters():
    """Engine-side merge keeps one dense policy; named adapters are refused."""
    with pytest.raises(ValueError, match="named policy-state adapters"):
        resolve_lora_config(
            _model_config(lora_rank=32, lora={"merge": "engine"}, policy_state_adapters=["default", "old"])
        )


def test_engine_merge_refuses_spelling_without_lora_configured():
    """Engine-side merge with no LoRA configured fails closed."""
    with pytest.raises(ValueError, match="no LoRA is configured"):
        resolve_lora_config(_model_config(lora_rank=0, lora={"merge": "engine"}))


def test_engine_merge_refuses_rank_zero_even_with_adapter_path():
    """Rank-0 configs with ``lora_adapter_path`` do not wrap PEFT in the actor engine."""
    with pytest.raises(ValueError, match="lora_rank > 0"):
        resolve_lora_config(_model_config(lora_rank=0, lora_adapter_path="/tmp/adapter", lora={"merge": "engine"}))


def test_engine_merge_accepts_positive_rank_with_adapter_path():
    """Positive ``lora_rank`` with an optional ``lora_adapter_path`` resolves cleanly."""
    settings = resolve_lora_config(
        _model_config(lora_rank=32, lora_adapter_path="/tmp/adapter", lora={"merge": "engine"})
    )
    assert settings.rank == 32
    assert settings.adapter_path == "/tmp/adapter"
    assert settings.engine_merge is True
    assert settings.merge is False


def test_adapter_path_conflict_raises():
    with pytest.raises(ValueError, match="adapter_path"):
        resolve_lora_config(_model_config(lora_adapter_path="/a", lora={"merge": False, "adapter_path": "/b"}))


def test_nested_only_adapter_path_raises_set_the_flat_key():
    """Same rule as rank: the flat key is the one the engines gate on, so a
    nested-only adapter path must fail loudly instead of being silently dropped."""
    with pytest.raises(ValueError, match="set actor_rollout_ref.model.lora_adapter_path"):
        resolve_lora_config(_model_config(lora={"merge": False, "adapter_path": "/b"}))


def test_unknown_nested_key_raises():
    with pytest.raises(ValueError, match="does_not_exist"):
        resolve_lora_config(_model_config(lora={"merge": False, "does_not_exist": 1}))


def test_megatron_pinned_keys_are_tolerated():
    nested = {
        "type": "lora",
        "alpha": 32,
        "dropout": 0.0,
        "target_modules": ["linear_qkv"],
        "exclude_modules": [],
        "dropout_position": "pre",
        "lora_A_init_method": "xavier",
        "lora_B_init_method": "zero",
        "a2a_experimental": False,
        "dtype": None,
        "adapter_path": None,
        "freeze_vision_model": True,
        "freeze_vision_projection": True,
        "freeze_language_model": True,
    }
    settings = resolve_lora_config(_model_config(lora={"merge": False, **nested}))
    assert settings.merge is False


def test_policy_state_adapters_default_forced_first():
    assert resolve_lora_config(_model_config(policy_state_adapters=["old", "default"])).adapters == ("default", "old")
    assert resolve_lora_config(_model_config(policy_state_adapters=["old"])).adapters == ("default", "old")
    assert resolve_lora_config(_model_config(policy_state_adapters=["old", "old", "reference"])).adapters == (
        "default",
        "old",
        "reference",
    )


def test_unknown_policy_state_raises():
    with pytest.raises(ValueError, match="banana"):
        resolve_lora_config(_model_config(policy_state_adapters=["banana"]))


def test_resolver_accepts_dataclass_style_access():
    config = SimpleNamespace(
        lora_rank=8,
        lora_alpha=16,
        lora_adapter_path=None,
        policy_state_adapters=("default", "old"),
        lora={"merge": True},
    )
    settings = resolve_lora_config(config)
    assert settings.rank == 8
    assert settings.merge
    assert settings.adapters == ("default", "old")


def test_non_mapping_nested_lora_raises():
    with pytest.raises(ValueError, match="mapping"):
        resolve_lora_config(_model_config(lora=32))


@pytest.mark.parametrize("generated_yaml", ["_generated_omni_trainer.yaml", "_generated_omni_megatron_trainer.yaml"])
def test_generated_omni_configs_carry_exactly_the_pinned_megatron_keys(generated_yaml):
    """verl's defaults chain injects hf_model.yaml's Megatron lora block into every
    composed omni config. The nested key set is the resolver allowlist's contract:
    a compose that dropped a pinned key (or grew a new one) must fail here so the
    MEGATRON_PINNED_LORA_KEYS / NESTED_LORA_READ_KEYS lists get updated with it."""
    config = OmegaConf.load(_CONFIG_DIR / generated_yaml)
    model = config.actor_rollout_ref.model
    assert set(model.lora.keys()) == MEGATRON_PINNED_LORA_KEYS | NESTED_LORA_READ_KEYS
    settings = resolve_lora_config(model)
    assert settings.enabled is False
    assert settings.merge is False
    assert model.lora_rank == 0


@pytest.mark.parametrize(
    "generated_yaml", ["_generated_diffusion_trainer.yaml", "_generated_diffusion_veomni_trainer.yaml"]
)
def test_generated_diffusion_configs_carry_merge_only_lora_block(generated_yaml):
    """Diffusion trainer configs do not merge verl's hf_model.yaml, so their nested
    lora block stays at the single key verl-omni reads."""
    config = OmegaConf.load(_CONFIG_DIR / generated_yaml)
    model = config.actor_rollout_ref.model
    assert set(model.lora.keys()) == {"merge"}
    settings = resolve_lora_config(model)
    assert settings.enabled is False
    assert settings.merge is False
    assert model.lora_rank == 0
