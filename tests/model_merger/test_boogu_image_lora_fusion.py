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
"""Boogu-Image LoRA-fusion round trips; requires the boogu-image package (GPU smoke lane)."""

import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from model_fixtures import run_forward, tiny_transformer
from peft.tuners.tuners_utils import BaseTunerLayer
from test_architectures_on_cpu import _case, _tensor_outputs
from test_lora_fusion_on_cpu import ALPHA, RANK, _lora_case, _peft_merged_state, _published_state

from verl_omni.model_merger import merge_model, validate_artifact
from verl_omni.model_merger.fsdp_model_merger import _pipeline_class
from verl_omni.model_merger.utils import inventory, tree_files, write_json


@pytest.fixture(scope="module")
def lora_dtensor_cases(tmp_path_factory):
    """Two-rank dtensor layouts of the tiny Boogu LoRA actor, via the shared converter helper."""
    root = tmp_path_factory.mktemp("boogu-lora-dtensors")
    cases = {}
    for lora_only in (False, True):
        config, actor = _lora_case(root / str(lora_only), "BooguImagePipeline", lora_only=lora_only)
        source = Path(config.local_dir)
        (source / "model_world_size_1_rank_0.pt").rename(source / "full.pt")
        write_json(source / "fsdp_config.json", {"world_size": 2, "FSDP_version": 2})
        cases[lora_only] = (config, actor)
    run = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("dtensor_checkpoint.py")),
            *(config.local_dir for config, _ in cases.values()),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    for config, _ in cases.values():
        (Path(config.local_dir) / "full.pt").unlink()
    return cases


@pytest.mark.parametrize("lora_only", [False, True], ids=["full_state", "lora_only"])
@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_lora_component_matches_peft_merge_and_actor_forward(tmp_path, architecture, lora_only):
    config, actor = _lora_case(tmp_path, architecture, lora_only=lora_only)
    expected = run_forward(actor, architecture)
    result = merge_model(config)
    manifest = validate_artifact(result.output_dir)
    fusion = manifest["lora_fusion"]
    assert fusion["adapter_name"] == "default" and fusion["excluded_adapters"] == ["old"]
    assert fusion["r"] == RANK and fusion["lora_alpha"] == ALPHA and fusion["scaling"] == ALPHA / RANK
    assert fusion["base_weights"] == ("base_model" if lora_only else "checkpoint")
    assert fusion["fused_modules"] == sorted(
        name for name, module in actor.named_modules() if isinstance(module, BaseTunerLayer)
    )
    assert "lora_train_meta.json" in manifest["source_files"]

    torch.testing.assert_close(_published_state(result.output_dir), _peft_merged_state(actor), rtol=0, atol=0)
    loaded = type(actor).from_pretrained(result.output_dir, local_files_only=True)
    assert not any(isinstance(module, BaseTunerLayer) for module in loaded.modules())
    torch.testing.assert_close(run_forward(loaded, architecture), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("lora_only", [False, True], ids=["full_state", "lora_only"])
@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_lora_two_rank_dtensor_checkpoints(architecture, lora_only, request):
    config, actor = request.getfixturevalue("lora_dtensor_cases")[lora_only]
    result = merge_model(config)
    torch.testing.assert_close(_published_state(result.output_dir), _peft_merged_state(actor), rtol=0, atol=0)
    loaded = type(actor).from_pretrained(result.output_dir, local_files_only=True)
    torch.testing.assert_close(
        run_forward(loaded, architecture), run_forward(actor, architecture), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("lora_only", [False, True], ids=["full_state", "lora_only"])
@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_lora_pipeline_reloads_with_unchanged_frozen_components(tmp_path, architecture, lora_only):
    config, actor = _lora_case(tmp_path, architecture, pipeline=True, lora_only=lora_only)
    before = inventory(Path(config.base_model), tree_files(Path(config.base_model)))
    result = merge_model(config)
    loaded = _pipeline_class(architecture).from_pretrained(result.output_dir, local_files_only=True)
    assert not any(isinstance(module, BaseTunerLayer) for module in loaded.transformer.modules())
    torch.testing.assert_close(loaded.transformer.state_dict(), _peft_merged_state(actor), rtol=0, atol=0)
    torch.testing.assert_close(
        run_forward(loaded.transformer, architecture),
        run_forward(actor, architecture),
        rtol=1e-5,
        atol=1e-5,
    )
    after = inventory(result.output_dir, tree_files(result.output_dir))
    for name, digest in before.items():
        if not name.startswith("transformer/"):
            assert after[name] == digest, name
    assert validate_artifact(result.output_dir)["lora_fusion"]["base_weights"] == (
        "base_model" if lora_only else "checkpoint"
    )


@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
@pytest.mark.parametrize("lora_only", [False, True], ids=["full_state", "lora_only"])
def test_lora_dtype_policy_and_fp32_islands(tmp_path, architecture, lora_only):
    config, actor = _lora_case(tmp_path, architecture, lora_only=lora_only)
    result = merge_model(replace(config, dtype="bfloat16"))
    expected = _peft_merged_state(actor)
    islands = tuple(getattr(actor, "_keep_in_fp32_modules", None) or ())
    for name, value in expected.items():
        if value.is_floating_point():
            dtype = torch.float32 if any(part in name.split(".") for part in islands) else torch.bfloat16
            expected[name] = value.to(dtype)
    torch.testing.assert_close(_published_state(result.output_dir), expected, rtol=0, atol=0)


@pytest.fixture(scope="module")
def fsdp2_lora_cases(tmp_path_factory):
    """FSDP2 LoRA training evidence for the tiny Boogu pipeline, via the shared trainer helper."""
    tmp_path = tmp_path_factory.mktemp("boogu-fsdp2-lora-training")
    config, _ = _case(tmp_path / "BooguImagePipeline", "BooguImagePipeline", pipeline=True)
    shutil.rmtree(config.local_dir)
    cases = {"BooguImagePipeline": replace(config, fuse_lora=True)}

    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(Path.cwd()), env.get("PYTHONPATH")))),
        TORCH_COMPILE_DISABLE="1",
        TORCHINDUCTOR_DISABLE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).with_name("fsdp2_tiny_train_checkpoint.py")),
            str(tmp_path),
            "BooguImagePipeline",
            "--lora",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stdout + run.stderr

    return cases


@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_fsdp2_lora_training_checkpoints_fuse_to_the_trained_actor(architecture, request):
    config = request.getfixturevalue("fsdp2_lora_cases")[architecture]
    root = Path(config.local_dir).parent
    evidence = torch.load(root / "expected.pt", weights_only=True)
    assert torch.isfinite(torch.tensor(evidence["loss"]))
    expected = evidence["after"]
    assert any(not torch.equal(before, after) for before, after in zip(evidence["before"], expected, strict=True))
    # The LoRA-only checkpoint takes frozen weights from a Diffusers transformer base.
    component = merge_model(
        replace(
            config,
            local_dir=str(root / "actor_lora_only"),
            hf_model_config_path=str(root / "actor_lora_only/huggingface"),
            target_dir=str(root / "component-output"),
            base_model=str(Path(config.base_model)),
            output_format="transformer",
        )
    )
    assert validate_artifact(component.output_dir)["lora_fusion"]["excluded_adapters"] == ["old"]
    loaded = type(tiny_transformer(architecture)).from_pretrained(component.output_dir, local_files_only=True)
    assert not any(isinstance(module, BaseTunerLayer) for module in loaded.modules())
    torch.testing.assert_close(_tensor_outputs(run_forward(loaded, architecture)), expected, rtol=1e-5, atol=1e-6)

    result = merge_model(config)
    assert validate_artifact(result.output_dir)["lora_fusion"]["base_weights"] == "checkpoint"
    pipeline = _pipeline_class(architecture).from_pretrained(result.output_dir, local_files_only=True)
    assert not any(isinstance(module, BaseTunerLayer) for module in pipeline.transformer.modules())
    torch.testing.assert_close(
        _tensor_outputs(run_forward(pipeline.transformer, architecture)), expected, rtol=1e-5, atol=1e-6
    )
