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

import sys
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

from tests.utils.smoke_attention import resolve_smoke_attention_backends
from verl_omni.utils.diffusion_attention import validate_attention_consistency
from verl_omni.workers.config.diffusion import DiffusionRolloutConfig


def _fake_kernels(monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", ModuleType("kernels"))


def test_rollout_config_builds_structured_vllm_omni_attention_config():
    config = DiffusionRolloutConfig(name="vllm_omni", rollout_attn_backend="FLASH_ATTN")

    assert config.to_vllm_omni_attention_config() == {"default": {"backend": "FLASH_ATTN"}}


def _veomni_config(attn_implementation, rollout_attn_backend, model_attn_backend="_flash_3_varlen_hub"):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": model_attn_backend},
                "actor": {
                    "strategy": "veomni",
                    "veomni_config": {"attn_implementation": attn_implementation},
                },
                "rollout": {"rollout_attn_backend": rollout_attn_backend},
            }
        }
    )


@pytest.mark.parametrize(
    ("attn_implementation", "rollout_attn_backend"),
    [
        ("eager", "TORCH_SDPA"),
        ("veomni_eager", "TORCH_SDPA"),
        ("flash_attention_2", "FLASH_ATTN"),
        ("flash_attention_2_hub", "FLASH_ATTN_HUB"),
        ("flash_attention_3", "FLASH_ATTN_3_HUB"),
        ("flash_attention_3_hub", "FLASH_ATTN"),
    ],
)
def test_veomni_attention_mapping_allows_matching_rollout_backend(
    monkeypatch, attn_implementation, rollout_attn_backend
):
    if attn_implementation.endswith("_hub"):
        _fake_kernels(monkeypatch)
    validate_attention_consistency(_veomni_config(attn_implementation, rollout_attn_backend))


@pytest.mark.parametrize(
    ("attn_implementation", "rollout_attn_backend"),
    [
        ("eager", "FLASH_ATTN"),
        ("veomni_eager", "FLASH_ATTN_3_HUB"),
        ("flash_attention_2", "TORCH_SDPA"),
        ("flash_attention_3_hub", "TORCH_SDPA"),
    ],
)
def test_veomni_attention_mapping_rejects_mismatched_rollout_backend(
    monkeypatch, attn_implementation, rollout_attn_backend
):
    _fake_kernels(monkeypatch)
    with pytest.raises(ValueError, match="Attention backend mismatch"):
        validate_attention_consistency(_veomni_config(attn_implementation, rollout_attn_backend))


def test_veomni_attention_mapping_rejects_unknown_implementation():
    with pytest.raises(ValueError, match="Unknown veomni_config.attn_implementation"):
        validate_attention_consistency(_veomni_config("sdpa", "TORCH_SDPA"))


def test_veomni_actor_does_not_require_kernels_for_hub_model_default(monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", None)
    validate_attention_consistency(_veomni_config("eager", "TORCH_SDPA", model_attn_backend="_flash_3_varlen_hub"))


def test_veomni_hub_attention_requires_kernels(monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", None)
    with pytest.raises(ImportError, match="requires `kernels` package"):
        validate_attention_consistency(_veomni_config("flash_attention_2_hub", "FLASH_ATTN_HUB"))


def test_veomni_missing_attention_implementation_defaults_to_eager():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": "_flash_3_varlen_hub"},
                "actor": {"strategy": "veomni"},
                "rollout": {"rollout_attn_backend": "TORCH_SDPA"},
            }
        }
    )
    validate_attention_consistency(config)


def test_veomni_explicit_null_attention_implementation_is_rejected():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": "_flash_3_varlen_hub"},
                "actor": {"strategy": "veomni", "veomni_config": {"attn_implementation": None}},
                "rollout": {"rollout_attn_backend": "TORCH_SDPA"},
            }
        }
    )
    with pytest.raises(ValueError, match="attn_implementation must not be null"):
        validate_attention_consistency(config)


def test_veomni_attention_mapping_supports_attribute_configs():
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                strategy="veomni",
                veomni_config=SimpleNamespace(attn_implementation="veomni_eager"),
            ),
            model=SimpleNamespace(attn_backend="_flash_3_varlen_hub"),
            rollout=SimpleNamespace(rollout_attn_backend="TORCH_SDPA"),
        )
    )
    validate_attention_consistency(config)


def test_fa3_actor_allows_flash_attn_3_hub(monkeypatch):
    _fake_kernels(monkeypatch)
    validate_attention_consistency(
        OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "model": {"attn_backend": "_flash_3_varlen_hub"},
                    "actor": {"strategy": "fsdp2"},
                    "rollout": {"rollout_attn_backend": "FLASH_ATTN_3_HUB"},
                }
            }
        )
    )


def test_fa3_actor_allows_flash_attn(monkeypatch):
    _fake_kernels(monkeypatch)
    validate_attention_consistency(
        OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "model": {"attn_backend": "_flash_3_varlen_hub"},
                    "actor": {"strategy": "fsdp2"},
                    "rollout": {"rollout_attn_backend": "FLASH_ATTN"},
                }
            }
        )
    )


def test_native_actor_rejects_flash_attn_3_hub():
    try:
        validate_attention_consistency(
            OmegaConf.create(
                {
                    "actor_rollout_ref": {
                        "model": {"attn_backend": "native"},
                        "actor": {"strategy": "fsdp2"},
                        "rollout": {"rollout_attn_backend": "FLASH_ATTN_3_HUB"},
                    }
                }
            )
        )
    except ValueError as exc:
        assert "rollout_attn_backend='TORCH_SDPA'" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_native_actor_does_not_require_kernels(monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", None)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": "native"},
                "actor": {"strategy": "fsdp2"},
                "rollout": {"rollout_attn_backend": "TORCH_SDPA"},
            }
        }
    )
    validate_attention_consistency(config)


@pytest.mark.parametrize("attn_backend", ["flash_varlen_hub", "_flash_3_varlen_hub"])
def test_fa_actor_backend_without_kernels_raises(monkeypatch, attn_backend):
    monkeypatch.setitem(sys.modules, "kernels", None)
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": attn_backend},
                "actor": {"strategy": "fsdp2"},
                "rollout": {"rollout_attn_backend": "FLASH_ATTN"},
            }
        }
    )
    with pytest.raises(ImportError, match="requires `kernels` package"):
        validate_attention_consistency(config)


def test_fa2_actor_allows_flash_attn(monkeypatch):
    _fake_kernels(monkeypatch)
    validate_attention_consistency(
        OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "model": {"attn_backend": "flash_varlen_hub"},
                    "actor": {"strategy": "fsdp2"},
                    "rollout": {"rollout_attn_backend": "FLASH_ATTN"},
                }
            }
        )
    )


def test_resolve_smoke_attention_backends_prefers_local_fa(monkeypatch):
    monkeypatch.setattr("tests.utils.smoke_attention.fa_available", lambda: True)
    assert resolve_smoke_attention_backends() == ("_flash_3_varlen_hub", "FLASH_ATTN")


def test_resolve_smoke_attention_backends_falls_back_without_fa3(monkeypatch):
    monkeypatch.setattr("tests.utils.smoke_attention.fa_available", lambda: False)
    assert resolve_smoke_attention_backends() == ("native", "TORCH_SDPA")
