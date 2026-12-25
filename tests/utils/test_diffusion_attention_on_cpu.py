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
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tests.utils.smoke_attention import resolve_smoke_attention_backends
from verl_omni.trainer.utils.diffusion_attention import validate_attention_consistency
from verl_omni.workers.config.diffusion import DiffusionRolloutConfig
from verl_omni.workers.config.diffusion.actor import VeOmniDiffusionEngineConfig
from verl_omni.workers.config.diffusion.model import DiffusionModelConfig, actor_strategy_context


def _fake_kernels(monkeypatch):
    stub = ModuleType("kernels")
    stub.__spec__ = ModuleSpec("kernels", loader=None)
    monkeypatch.setitem(sys.modules, "kernels", stub)


def _attention_config(attn_backend, rollout_attn_backend):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": attn_backend},
                "actor": {"strategy": "fsdp2"},
                "rollout": {"rollout_attn_backend": rollout_attn_backend},
            }
        }
    )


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


def test_veomni_hub_attention_config_requires_kernels(monkeypatch):
    monkeypatch.setitem(sys.modules, "kernels", None)
    with pytest.raises(ImportError, match="requires `kernels` package"):
        VeOmniDiffusionEngineConfig(attn_implementation="flash_attention_2_hub")


@pytest.mark.parametrize("attn_implementation", ["sdpa", "flex_attention", None])
def test_veomni_attention_config_rejects_invalid_implementation(attn_implementation):
    with pytest.raises(ValueError, match="Invalid attn_implementation"):
        VeOmniDiffusionEngineConfig(attn_implementation=attn_implementation)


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
def test_fa_actor_backend_without_kernels_raises(monkeypatch, tmp_path, attn_backend):
    monkeypatch.setitem(sys.modules, "kernels", None)
    with pytest.raises(ImportError, match="requires `kernels` package"):
        DiffusionModelConfig(
            path=str(tmp_path),
            architecture="StableDiffusion3Pipeline",
            algorithm="flow_grpo",
            attn_backend=attn_backend,
            load_tokenizer=False,
            transformer_config={},
        )


def test_veomni_actor_strategy_skips_model_kernels_check(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "kernels", None)
    with actor_strategy_context("veomni"):
        model = DiffusionModelConfig(
            path=str(tmp_path),
            architecture="StableDiffusion3Pipeline",
            algorithm="flow_grpo",
            attn_backend="_flash_3_varlen_hub",
            load_tokenizer=False,
            transformer_config={},
        )
    assert model.attn_backend == "_flash_3_varlen_hub"


def test_attn_backend_explicit_null_is_rejected():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": None},
                "actor": {"strategy": "fsdp2"},
                "rollout": {"rollout_attn_backend": "TORCH_SDPA"},
            }
        }
    )
    with pytest.raises(ValueError, match="Unknown attn_backend=None"):
        validate_attention_consistency(config)


def _veomni_ref_config(actor_impl, ref_impl, rollout_backend, lora_rank=0):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"attn_backend": "_flash_3_varlen_hub", "lora_rank": lora_rank},
                "actor": {
                    "strategy": "veomni",
                    "use_kl_loss": True,
                    "veomni_config": {"attn_implementation": actor_impl},
                },
                "ref": {
                    "strategy": "veomni",
                    "veomni_config": {"attn_implementation": ref_impl},
                },
                "rollout": {"rollout_attn_backend": rollout_backend},
            }
        }
    )


def test_veomni_separate_ref_attention_must_match_rollout():
    with pytest.raises(ValueError, match="Attention backend mismatch"):
        validate_attention_consistency(_veomni_ref_config("eager", "flash_attention_3_hub", "TORCH_SDPA"))
    validate_attention_consistency(_veomni_ref_config("eager", "eager", "TORCH_SDPA"))


def test_veomni_lora_skips_separate_ref_attention_check():
    validate_attention_consistency(_veomni_ref_config("eager", "flash_attention_3_hub", "TORCH_SDPA", lora_rank=8))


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


def test_cudnn_actor_allows_cudnn_rollout():
    validate_attention_consistency(_attention_config("_native_cudnn", "CUDNN_ATTN"))


@pytest.mark.parametrize(
    ("attn_backend", "rollout_attn_backend", "expected"),
    [
        ("_native_cudnn", "TORCH_SDPA", "CUDNN_ATTN"),
        ("_native_cudnn", "FLASH_ATTN_3_HUB", "CUDNN_ATTN"),
        ("native", "CUDNN_ATTN", "TORCH_SDPA"),
        ("_flash_3_varlen_hub", "CUDNN_ATTN", "FLASH_ATTN_3_HUB"),
    ],
)
def test_cudnn_must_be_selected_on_both_sides(attn_backend, rollout_attn_backend, expected):
    with pytest.raises(ValueError, match=f"requires rollout_attn_backend=.*{expected}"):
        validate_attention_consistency(_attention_config(attn_backend, rollout_attn_backend))


def test_model_config_accepts_cudnn_backend(tmp_path):
    config = DiffusionModelConfig(
        path=str(tmp_path),
        architecture="StableDiffusion3Pipeline",
        algorithm="flow_grpo",
        attn_backend="_native_cudnn",
        load_tokenizer=False,
        transformer_config={},
    )
    assert config.attn_backend == "_native_cudnn"


def test_native_cudnn_backend_ignores_process_wide_switch(monkeypatch):
    """vLLM turns cuDNN SDPA off for the process on import; ``_native_cudnn`` must still select it."""
    from diffusers.models.attention_dispatch import AttentionBackendName, dispatch_attention_fn

    seen = []

    def record_flags(query, key, value, **kwargs):
        seen.append((torch.backends.cuda.cudnn_sdp_enabled(), torch.backends.cuda.flash_sdp_enabled()))
        return value

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record_flags)
    previous = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        x = torch.zeros(1, 4, 2, 8)
        dispatch_attention_fn(x, x, x, backend=AttentionBackendName("_native_cudnn"))
        assert seen == [(True, False)]
        assert not torch.backends.cuda.cudnn_sdp_enabled()
    finally:
        torch.backends.cuda.enable_cudnn_sdp(previous)


def test_resolve_smoke_attention_backends_prefers_local_fa(monkeypatch):
    monkeypatch.setattr("tests.utils.smoke_attention.fa_available", lambda: True)
    assert resolve_smoke_attention_backends() == ("_flash_3_varlen_hub", "FLASH_ATTN")


def test_resolve_smoke_attention_backends_falls_back_without_fa3(monkeypatch):
    monkeypatch.setattr("tests.utils.smoke_attention.fa_available", lambda: False)
    assert resolve_smoke_attention_backends() == ("native", "TORCH_SDPA")
