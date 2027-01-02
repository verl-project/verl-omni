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
"""The streaming whisper patch against the checkpoint's real remote encoder, for the GPU component
lane (``run_gpu_smoke_core.sh``): the snapshot's code is fetched as code files only, never weights,
and the CPU job allows no skip for a missing snapshot.
"""

import runpy
import sys
from pathlib import Path

import pytest
import torch
from transformers.dynamic_module_utils import HF_MODULES_CACHE

from verl_omni.models.transformers import minicpm_o

_BUILDER_PATH = Path(__file__).resolve().parents[2] / "tests/special_e2e/build_minicpmo_tiny_random.py"


def _remote_code_dir() -> str:
    """The checkpoint's remote code: a local directory, the HF cache, or a code-only download."""
    builder = runpy.run_path(str(_BUILDER_PATH))
    return builder["_source_dir"](builder["DEFAULT_SOURCE_MODEL"], list(builder["_SOURCE_FILES"]))


@pytest.fixture(autouse=True)
def _release_hf_modules():
    """Release what the remote-code import binds (``transformers_modules``, its cache path) for later tests."""
    bound = {name for name in sys.modules if name.startswith("transformers_modules")}
    cache_on_path = HF_MODULES_CACHE in sys.path
    yield
    for name in [name for name in sys.modules if name.startswith("transformers_modules") and name not in bound]:
        del sys.modules[name]
    if not cache_on_path and HF_MODULES_CACHE in sys.path:
        sys.path.remove(HF_MODULES_CACHE)


def test_patched_audio_embedding_streams_units_through_the_real_remote_encoder():
    # The checkpoint's remote code on a tiny config: the streaming path runs
    # under the installed transformers, and units >= 1 (encoded with the KV
    # history the offline encoder lacks) come out different from offline.
    from transformers.models.auto.auto_factory import get_class_from_dynamic_module

    snapshot = _remote_code_dir()
    config_cls = get_class_from_dynamic_module(
        "configuration_minicpmo.MiniCPMOConfig", snapshot, trust_remote_code=True
    )
    model_cls = get_class_from_dynamic_module("modeling_minicpmo.MiniCPMO", snapshot, trust_remote_code=True)
    config = config_cls(
        init_vision=False,
        init_tts=False,
        init_audio=True,
        audio_config=dict(
            encoder_layers=2,
            d_model=32,
            encoder_ffn_dim=128,
            encoder_attention_heads=4,
            num_mel_bins=80,
            _attn_implementation="eager",
        ),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
        head_dim=8,
        use_cache=False,
        stream_input=False,
        _attn_implementation="eager",
    )
    torch.manual_seed(0)
    module = model_cls(config).eval()
    minicpm_o.patch_minicpm_whisper_self_attn(module)
    minicpm_o.patch_minicpm_get_audio_embedding(module)
    lengths = [102, 104, 104]
    features = torch.randn(3, 80, 104)
    data = {
        "audio_features": features,
        "audio_feature_lens": [torch.tensor(lengths)],
        "audio_clip_kinds": ["unit"] * 3,
    }

    with torch.no_grad():
        streamed = module.get_audio_embedding(data)[0]
        offline = module.get_audio_embedding({key: value for key, value in data.items() if key != "audio_clip_kinds"})[
            0
        ]

    assert [tuple(emb.shape) for emb in streamed] == [(10, 32)] * 3 == [tuple(emb.shape) for emb in offline]
    gaps = [(stream - encode).abs().max().item() for stream, encode in zip(streamed, offline, strict=True)]
    assert gaps[1] > 0 and gaps[2] > 0
    assert module.audio_past_key_values is None
