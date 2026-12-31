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

import logging
import sys

import pytest
import torch
from omegaconf import OmegaConf

from tests.utils.smoke_attention import resolve_smoke_attention_backends
from verl_omni.trainer.utils.diffusion_attention import validate_attention_consistency
from verl_omni.workers.config.diffusion import DiffusionModelConfig, DiffusionRolloutConfig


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


def test_veomni_strategy_skips_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="verl_omni.trainer.utils.diffusion_attention"):
        validate_attention_consistency(
            OmegaConf.create(
                {
                    "actor_rollout_ref": {
                        "model": {"attn_backend": "native"},
                        "actor": {"strategy": "veomni"},
                        "rollout": {"rollout_attn_backend": "FLASH_ATTN"},
                    }
                }
            )
        )
    assert "veomni" in caplog.text


def test_fa3_actor_allows_flash_attn_3_hub():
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


def test_fa3_actor_allows_flash_attn():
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


def test_fa2_actor_allows_flash_attn():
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
