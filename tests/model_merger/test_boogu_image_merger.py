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
"""Boogu-Image merge round trips; requires the boogu-image package (GPU smoke lane)."""

import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from model_fixtures import run_forward
from test_architectures_on_cpu import _case, _tensor_outputs

from verl_omni.model_merger import merge_model, validate_artifact
from verl_omni.model_merger.fsdp_model_merger import _pipeline_class
from verl_omni.model_merger.utils import inventory, read_json, tree_files, weight_files, write_json


@pytest.fixture(scope="module")
def dtensor_source(tmp_path_factory):
    """Two-rank dtensor layout of the tiny Boogu actor, via the shared converter helper."""
    root = tmp_path_factory.mktemp("boogu-dtensor")
    config, _ = _case(root / "BooguImagePipeline", "BooguImagePipeline")
    source = Path(config.local_dir)
    (source / "model_world_size_1_rank_0.pt").rename(source / "full.pt")
    write_json(source / "fsdp_config.json", {"world_size": 2, "FSDP_version": 2})
    run = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("dtensor_checkpoint.py")), str(source)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return source


@pytest.mark.parametrize("layout", ["single", "dtensor"])
def test_all_components_reload_and_forward(tmp_path, layout, request):
    config, model = _case(tmp_path, "BooguImagePipeline")
    if layout == "dtensor":
        source = request.getfixturevalue("dtensor_source")
        model.load_state_dict(torch.load(source / "full.pt", weights_only=True))
        config = replace(config, local_dir=str(source))
    expected = run_forward(model, "BooguImagePipeline")
    result = merge_model(config)
    manifest = validate_artifact(result.output_dir)
    assert manifest["artifact_type"] == "diffusers_transformer"
    assert manifest["tensor_directory"] == "."
    loaded = type(model).from_pretrained(result.output_dir, local_files_only=True)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(run_forward(loaded, "BooguImagePipeline"), expected, rtol=1e-6, atol=1e-6)
    assert not (result.output_dir / "model_index.json").exists()


def test_all_pipelines_reload_and_forward(tmp_path):
    config, model = _case(tmp_path, "BooguImagePipeline", pipeline=True)
    before = inventory(Path(config.base_model), tree_files(Path(config.base_model)))
    result = merge_model(config)
    loaded = _pipeline_class("BooguImagePipeline").from_pretrained(result.output_dir, local_files_only=True)
    torch.testing.assert_close(loaded.transformer.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        run_forward(loaded.transformer, "BooguImagePipeline"),
        run_forward(model, "BooguImagePipeline"),
        rtol=1e-6,
        atol=1e-6,
    )
    after = inventory(result.output_dir, tree_files(result.output_dir))
    for name, digest in before.items():
        if not name.startswith("transformer/"):
            assert after[name] == digest, name
    assert validate_artifact(result.output_dir)["trained_components"] == ["transformer"]


def test_boogu_local_module_aliases_require_trust_and_remain_portable(tmp_path):
    config, _ = _case(tmp_path, "BooguImagePipeline", pipeline=True)
    root = Path(config.base_model)
    index = read_json(root / "model_index.json")
    index["transformer"][0] = "transformer_boogu"
    index["scheduler"][0] = "scheduling_flow_match_euler_discrete_time_shifting"
    write_json(root / "model_index.json", index)
    (root / "transformer/transformer_boogu.py").write_text(
        "from boogu.models.transformers.transformer_boogu import BooguImageTransformer2DModel\n"
    )
    (root / "scheduler/scheduling_flow_match_euler_discrete_time_shifting.py").write_text(
        "from boogu.schedulers.scheduling_flow_match_euler_discrete_time_shifting "
        "import FlowMatchEulerDiscreteScheduler\n"
    )
    with pytest.raises(ValueError, match="trust-remote-code"):
        merge_model(config)
    trusted = replace(config, target_dir=str(tmp_path / "trusted-output"), trust_remote_code=True)
    result = merge_model(trusted)
    assert validate_artifact(result.output_dir)["architecture"] == "BooguImagePipeline"
    assert (result.output_dir / "transformer/transformer_boogu.py").is_file()
    loaded = _pipeline_class("BooguImagePipeline").from_pretrained(
        result.output_dir,
        local_files_only=True,
        trust_remote_code=True,
    )
    assert type(loaded.transformer).__name__ == "BooguImageTransformer2DModel"


@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_every_architecture_rejects_partial_checkpoint(tmp_path, architecture):
    config, model = _case(tmp_path, architecture)
    state = dict(model.state_dict())
    state.pop(next(iter(state)))
    torch.save(state, Path(config.local_dir) / "model_world_size_1_rank_0.pt")
    with pytest.raises(ValueError, match="Incomplete transformer state"):
        merge_model(config)
    assert not Path(config.target_dir).exists()


@pytest.mark.parametrize("architecture", ["BooguImagePipeline"])
def test_every_architecture_dtype_policy_and_fp32_islands(tmp_path, architecture):
    from safetensors.torch import load_file

    config, model = _case(tmp_path, architecture)
    result = merge_model(replace(config, dtype="bfloat16"))
    values = {}
    for path in set(weight_files(result.output_dir).values()):
        values.update(load_file(path))
    islands = tuple(getattr(model, "_keep_in_fp32_modules", None) or ())
    for key, value in model.state_dict().items():
        expected = value
        if value.is_floating_point():
            dtype = torch.float32 if any(part in key.split(".") for part in islands) else torch.bfloat16
            expected = value.to(dtype)
        torch.testing.assert_close(values[key], expected, rtol=0, atol=0)


def test_boogu_trains_one_step_saves_with_fsdp2_and_merges(tmp_path):
    """Full-parameter round trip: a two-rank FSDP2 step, its checkpoint, a merge, and forward equality."""
    root = tmp_path / "BooguImagePipeline"
    root.mkdir()
    config, _ = _case(root, "BooguImagePipeline", pipeline=True)
    shutil.rmtree(config.local_dir)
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
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    evidence = torch.load(root / "expected.pt", weights_only=True)
    assert torch.isfinite(torch.tensor(evidence["loss"]))
    result = merge_model(config)
    pipeline = _pipeline_class("BooguImagePipeline").from_pretrained(result.output_dir, local_files_only=True)
    torch.testing.assert_close(
        _tensor_outputs(run_forward(pipeline.transformer, "BooguImagePipeline")),
        evidence["after"],
        rtol=1e-5,
        atol=1e-6,
    )
