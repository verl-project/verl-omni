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

"""Exercise both Editing paths with a tiny two-block BF16 export."""

import json
import runpy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as native
from vllm_omni.diffusion.models.vidu_s3.kernels import rope
from vllm_omni.platforms.npu.models.vidu_s3 import apply_grouped_rotary

from verl_omni.pipelines.vidu_s3_diffusion_nft import editing_model
from verl_omni.pipelines.vidu_s3_diffusion_nft.editing_model import ViduS3EditingActor


def _video(grids, start, dim, device, *, mode, pinned=False):
    widths = (dim // 4, 3 * dim // 8, 3 * dim // 8)
    cos, sin = rope._video_rotary_torch(grids, start, widths, device, mode=mode, pinned=pinned)
    return rope.RotaryPhases(cos, sin, widths)


def _temporal(start, length, dim, device, *, mode, dtype):
    positions = torch.arange(start, start + length, device=device, dtype=torch.float32)
    angle = positions[:, None] * rope._rotary_frequency(dim, device, mode)[None, :]
    return rope.RotaryPhases(angle.cos().to(dtype), angle.sin().to(dtype), (dim,))


def _rotate(x, phases, *, norm_weight=None, apply_norm=False, low_precision=False):
    if apply_norm:
        x = rope._apply_rms_norm_torch(x, x.shape[-1], norm_weight, intermediate_cast=True, norm_bf16_gain=False)
    return apply_grouped_rotary(x, *phases, fused=False, low_precision=low_precision, dtype=x.dtype)


def _cpu_attention(num_heads, head_dim, *, role):
    # Vidu passes BSND tensors. PyTorch SDPA expects BNSD.
    def attend(q, k, v):
        output = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return output.transpose(1, 2)

    return attend


@pytest.fixture
def editing_snapshot(tmp_path, monkeypatch):
    directory = tmp_path / "editing-mini" / "backbone" / "bf16"
    directory.mkdir(parents=True)
    config = dict(
        hidden_size=64,
        num_attention_heads=1,
        num_layers=2,
        ffn_hidden_size=128,
        video_channels=16,
        text_dim=32,
        caption_length=8,
        task="editing",
        gemm_backend="bf16",
    )
    (directory / "config.json").write_text(json.dumps(config))
    manifest = dict(kind="mini", task="editing", gemm_backend="bf16", shards=["model.safetensors"])
    (directory / "export_manifest.json").write_text(json.dumps(manifest))
    # Run the torch RoPE reference on CPU. The production entry points require an accelerator.
    for module in (native, editing_model):
        monkeypatch.setattr(module, "video_rotary", _video)
        monkeypatch.setattr(module, "temporal_rotary", _temporal)
    monkeypatch.setattr(native, "apply_rotary", _rotate)
    monkeypatch.setattr(native, "build_vidu_attention", _cpu_attention)

    def write_weights(model, path, **kwargs):
        generator = torch.Generator().manual_seed(91)
        model.to_empty(device="cpu")
        for name, tensor in model.state_dict().items():
            if "norm" in name and name.endswith("weight"):
                tensor.fill_(1)
            else:
                tensor.normal_(std=0.05, generator=generator)
        save_file(model.state_dict(), path)

    with monkeypatch.context() as setup:
        setup.setattr(native, "load_weights", write_weights)
        native.ViduS3DenseBackbone(path=directory, task="editing", device="cpu", gemm_backend="bf16")
    return tmp_path


def test_editing_replays_euler_inputs_through_eviction(editing_snapshot):
    probe = Path(__file__).resolve().parents[2] / "tools/consistency_checking/vidu_s3_editing_parity.py"
    report = runpy.run_path(str(probe))["run_parity"](editing_snapshot, "cpu")
    assert report["source_cache_hits"] == report["chunks"] == 9
    assert {row["chunk"] for row in report["velocity"]} == {0, 1, 6, 7, 8}
    assert len(report["velocity"]) == 10
    assert all(row["max_abs"] == 0 for row in report["velocity"])
    assert len(report["lora_b_grad_max"]) == 3


def test_editing_rejects_inconsistent_bf16_manifest(editing_snapshot):
    path = editing_snapshot / "editing-mini" / "backbone" / "bf16" / "export_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["gemm_backend"] = "int8"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected editing mini bf16"):
        ViduS3EditingActor.from_pretrained(editing_snapshot)
