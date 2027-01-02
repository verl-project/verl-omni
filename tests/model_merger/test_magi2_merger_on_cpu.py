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

"""Native MAGI-2 publication from a two-adapter FSDP2 checkpoint."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from verl_omni.model_merger import ModelMergerConfig, merge_model, utils, validate_artifact
from verl_omni.model_merger.utils import fingerprint, read_json, write_json
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_checkpoint_identity, magi2_lora_targets
from verl_omni.models.magi2.transformer import Magi2ForTraining

_INDEX = "model.safetensors.index.json"
_RANK = "model_world_size_1_rank_0.pt"


@pytest.fixture(scope="module")
def weights():
    """Keep all 40 layers and their native dtypes, shrinking only the widths and expert banks."""
    arch = Magi2Architecture(
        hidden=16,
        head_dim=8,
        query_heads=2,
        kv_heads=1,
        streams=2,
        dense_intermediate=16,
        video_channels=4,
        audio_channels=8,
        text_channels=12,
        experts=Magi2Experts(
            heads=1, count=2, top_k=1, width=16, intermediate=8, shared_intermediate=8, modality_intermediate=8
        ),
    )
    with torch.device("meta"):
        spec = Magi2ForTraining(arch).state_dict()
    rng = torch.Generator().manual_seed(1244)
    base = {k: torch.randn(v.shape, generator=rng, dtype=v.dtype) for k, v in spec.items()}
    factors = {}
    for module in magi2_lora_targets():
        rows, cols = base[module + ".weight"].shape
        for name in ("old", "default"):
            factors[f"{module}.lora_A.{name}.weight"] = torch.randn(2, cols, generator=rng)
            factors[f"{module}.lora_B.{name}.weight"] = torch.randn(rows, 2, generator=rng)
    return arch, base, factors


@pytest.fixture
def case(tmp_path, weights):
    arch, base, factors = weights
    root = tmp_path / "model" / "base"
    root.mkdir(parents=True)
    write_json(
        root / "config.json",
        {
            "num_layers": 40,
            "hidden_size": 16,
            "head_dim": 8,
            "num_heads_q": 2,
            "num_heads_kv": 1,
            "video_in_channels": 4,
            "audio_in_channels": 8,
            "text_in_channels": 12,
            "intermediate_size": 16,
            "use_multimodal_rope": True,
            "mhc_config": {"num_stream": 2},
            "mm_layers": [0, 1, 38, 39],
            "moe_config": {
                "num_heads": 1,
                "num_experts": 2,
                "top_k": 1,
                "route_scale": 5.16,
                "moe_layers": list(range(2, 38)),
                "split_merge_intermediate_size": 16,
                "expert_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "modality_specific_expert_intermediate_size": 8,
            },
        },
    )
    mapping = {}
    for i in range(2):
        name = f"model-{i + 1:05d}-of-00002.safetensors"
        tensors = {key: base[key] for key in sorted(base)[i::2]}
        save_file(tensors, root / name)
        mapping.update(dict.fromkeys(tensors, name))
    write_json(root / _INDEX, {"weight_map": mapping})
    (root / "revision.txt").write_text("a" * 40)
    save_file({"mean": torch.zeros(8), "std": torch.ones(8)}, root / "audio_latent_stats.safetensors")
    actor = tmp_path / "actor"
    with torch.device("meta"):
        model = Magi2ForTraining(arch)
    model.config.base_identity = magi2_checkpoint_identity(root / _INDEX)
    model.config.save_pretrained(actor / "huggingface")
    write_json(actor / "fsdp_config.json", {"FSDP_version": 2, "world_size": 1})
    write_json(actor / "lora_train_meta.json", {"r": 2, "lora_alpha": 4, "task_type": "CAUSAL_LM"})
    torch.save(factors, actor / _RANK)
    return ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        base_model=str(root),
        local_dir=str(actor),
        target_dir=str(tmp_path / "teacher"),
        trust_checkpoint=True,
        fuse_lora=True,
        output_format="transformer",
        adapter_name="old",
    )


def _add_assets(root):
    for name in (
        "text_encoder/chat_template.jinja",
        "text_encoder/config.json",
        "text_encoder/preprocessor_config.json",
        "text_encoder/tokenizer.json",
        "text_encoder/tokenizer_config.json",
        "text_encoder/video_preprocessor_config.json",
        "turbo_vae/config.json",
        "vae/Wan2.2_VAE.pth",
        "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ):
        (root / name).parent.mkdir(exist_ok=True, parents=True)
        (root / name).write_bytes(b"{}")
    for component in ("text_encoder", "turbo_vae"):
        save_file({"weight": torch.ones(1)}, root / component / "model.safetensors")


@pytest.mark.parametrize("pipeline", [False, True])
def test_selected_adapter_round_trip(case, weights, pipeline):
    arch, base, factors = weights
    original = Path(case.base_model)
    if pipeline:
        _add_assets(original.parent)
        case = replace(
            case,
            base_model=str(original.parent),
            output_format="pipeline",
            adapter_name="default",
            max_shard_size=65536,
        )
    out = merge_model(case).output_dir
    manifest = read_json(out / "merge_manifest.json")
    fusion = manifest["lora_fusion"]
    assert fusion["base_identity"] == magi2_checkpoint_identity(original / _INDEX)
    assert fusion["adapter_name"] == case.adapter_name
    assert len(fusion["fused_modules"]) == 88
    root = out / "base" if pipeline else out
    assert not (root / "revision.txt").exists()
    if pipeline:
        for relative in (
            "base/audio_latent_stats.safetensors",
            "text_encoder/model.safetensors",
            "turbo_vae/model.safetensors",
            "ear_vae/pretrained_weight/ear_vae_44k.pyt",
        ):
            assert manifest["files"][relative] == manifest["base_files"][relative]
    else:
        assert not (root / "audio_latent_stats.safetensors").exists()
    index = read_json(root / _INDEX)
    assert index["metadata"]["total_size"] == sum(t.nbytes for t in base.values())
    shards = set(index["weight_map"].values())
    assert (len(shards) > 1) == pipeline
    actual = {k: v for name in shards for k, v in load_file(root / name).items()}
    with torch.device("meta"):
        teacher = Magi2ForTraining(arch)
    teacher.load_state_dict(actual, strict=True, assign=True)
    changed = {
        key
        for key, tensor in base.items()
        if not torch.equal(actual[key].reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8))
    }
    assert changed == {module + ".weight" for module in magi2_lora_targets()}
    for module in magi2_lora_targets():
        a, b = (factors[f"{module}.lora_{side}.{case.adapter_name}.weight"] for side in ("A", "B"))
        key = module + ".weight"
        expected = torch.add(base[key], b @ a, alpha=2).bfloat16()
        assert torch.equal(actual[key].view(torch.uint8), expected.view(torch.uint8))
    if pipeline:
        inventory = manifest["base_files"]
        inventory[_INDEX] = inventory.pop(f"base/{_INDEX}")
        manifest["base_fingerprint"] = fingerprint(inventory)
        write_json(out / "merge_manifest.json", manifest)
        with pytest.raises(ValueError, match="base identity"):
            validate_artifact(out)


def test_incomplete_or_wrong_base_rejected(case):
    root = Path(case.base_model)
    (root / "revision.txt").write_text("b" * 40)
    with pytest.raises(ValueError, match="base revision"):
        merge_model(case)
    (root / "revision.txt").write_text("a" * 40)
    (root / _INDEX).write_text((root / _INDEX).read_text() + "\n")
    with pytest.raises(ValueError, match="index digest"):
        merge_model(case)
    assert not Path(case.target_dir).exists()


def test_missing_whole_projection_pair_rejected(case, weights):
    _, _, factors = weights
    module = magi2_lora_targets()[0]
    stripped = {k: v for k, v in factors.items() if not (k.startswith(module + ".") and ".old." in k)}
    torch.save(stripped, Path(case.local_dir) / _RANK)
    with pytest.raises(ValueError, match="all 88"):
        merge_model(case)
    assert not Path(case.target_dir).exists()


def test_frozen_expert_dtype_must_match_native(case):
    root = Path(case.base_model)
    key = "block.layers.2.mlp.moe_mlp.W_down"
    path = root / read_json(root / _INDEX)["weight_map"][key]
    tensors = load_file(path)
    tensors[key] = tensors[key].float()
    path.unlink()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="shape or dtype"):
        merge_model(case)
    with pytest.raises(ValueError, match="preserve"):
        merge_model(replace(case, dtype="bfloat16"))


def test_pipeline_requires_media_assets(case):
    root = Path(case.base_model).parent
    _add_assets(root)
    (root / "text_encoder/chat_template.jinja").unlink()
    config = replace(case, base_model=str(root), output_format="pipeline")
    with pytest.raises(ValueError, match=r"text_encoder/chat_template\.jinja"):
        merge_model(config)


def test_failed_second_shard_never_publishes_and_can_retry(case, monkeypatch):
    case = replace(case, max_shard_size=65536)
    target = Path(case.target_dir)

    def fail_on_second(tensors, path, **kwargs):
        if Path(path).name == "part-00002.safetensors":
            raise OSError("out of space")
        save_file(tensors, path, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(utils, "save_file", fail_on_second)
        with pytest.raises(OSError, match="out of space"):
            merge_model(case)
    assert not target.exists() and not list(target.parent.glob(".teacher.merge*"))
    assert merge_model(replace(case, max_shard_size=2**20)).output_dir == target


def test_manifest_must_bind_the_source_index(case):
    out = merge_model(case).output_dir
    path = out / "merge_manifest.json"
    manifest = read_json(path)
    manifest["lora_fusion"]["base_identity"]["index_sha256"] = "0" * 64
    write_json(path, manifest)
    with pytest.raises(ValueError, match="base identity"):
        validate_artifact(out)
    manifest["source_files"][_RANK] = "0" * 64
    write_json(path, manifest)
    with pytest.raises(ValueError, match="fingerprint"):
        validate_artifact(out)
