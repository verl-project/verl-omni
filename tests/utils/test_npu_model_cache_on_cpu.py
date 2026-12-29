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
"""Exercise the NPU job's cache setup with preloaded models and no network."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def prepare_home(tmp_path: Path):
    repo = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((repo / ".github/workflows/npu_smoke.yml").read_text())
    steps = workflow["jobs"]["npu_smoke"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == "Give the job a writable home cache")
    home = tmp_path / "image home"
    home.mkdir()
    runner = tmp_path / "runner temp"
    runner.mkdir()
    jobs = []

    def prepare(**overrides):
        env_file = runner / "github_env"
        env_file.write_text("")
        env = {
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "HOME": str(home),
            "GITHUB_ENV": str(env_file),
            "RUNNER_TEMP": str(runner),
            **overrides,
        }
        subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=repo, env=env, check=True, timeout=15)
        values = dict(line.split("=", 1) for line in env_file.read_text().splitlines())
        job = Path(values["HOME"])
        assert job.parent == Path("/tmp") and job.name.startswith("verl-omni-home.")
        jobs.append(job)
        assert not any(path.is_symlink() for path in runner.rglob("*"))
        return job, values

    yield home, prepare
    for job in jobs:
        shutil.rmtree(job)


def test_modelscope_preloads_and_checkpoint_writes(prepare_home):
    home, prepare = prepare_home
    models = Path(".cache/modelscope/hub/models")
    checkpoint = models / "tiny-random/Qwen-Image"
    (home / checkpoint).mkdir(parents=True)
    weights = home / checkpoint / "model.safetensors"
    weights.write_bytes(b"preloaded")
    (home / checkpoint / ".mv").write_text("old")
    job, env = prepare()
    local = job / checkpoint
    assert (local / weights.name).samefile(weights)
    assert Path(env["MODELSCOPE_CACHE"]) == job / models.parent
    (local / ".mv").write_text("new")
    staging = local.parent / "staged"
    staging.write_bytes(b"rebuilt")
    staging.replace(local / weights.name)
    assert weights.read_bytes() == b"preloaded"
    assert (home / checkpoint / ".mv").read_text() == "old"


@pytest.mark.parametrize("configured", [False, True])
def test_modelscope_snapshot_and_legacy_alias_share_private_directory(prepare_home, configured):
    home, prepare = prepare_home
    source = home / ("mounted models" if configured else ".cache/modelscope")
    snapshot = Path("models/org--model/snapshots/v1")
    alias = Path("models/org/model")
    (source / snapshot).mkdir(parents=True)
    (source / snapshot / "config.json").write_text("{}")
    legacy = source if configured else source / "hub"
    (legacy / alias).parent.mkdir(parents=True)
    (legacy / alias).symlink_to(source / snapshot, target_is_directory=True)

    job, env = prepare(**({"MODELSCOPE_CACHE": str(source)} if configured else {}))
    cache = Path(env["MODELSCOPE_CACHE"])
    assert (job / ".cache/modelscope" / snapshot / "config.json").read_text() == "{}"
    assert (cache / alias).samefile(cache / snapshot)
    (cache / alias / "extra").touch()
    assert not (source / snapshot / "extra").exists()


@pytest.mark.parametrize("configured", [False, True])
def test_hub_adds_revisions_and_repairs_partial_snapshots(prepare_home, configured):
    home, prepare = prepare_home
    hub = Path(".cache/huggingface/hub")
    source = home / ("mounted hub" if configured else hub)
    repo = "models--org--model"
    cached = source / repo
    for subdir in ("blobs", "refs", "trees", "snapshots/old"):
        (cached / subdir).mkdir(parents=True)
    (cached / "blobs/data").write_bytes(b"cached")
    (cached / "blobs/new.incomplete").touch()
    (cached / "refs/main").write_text("old")
    (cached / "trees/old.json").write_text("{}")
    (cached / "snapshots/old/config.json").symlink_to("../../blobs/data")
    (cached / "snapshots/old/missing.json").symlink_to("../../blobs/missing")
    job, env = prepare(**({"HF_HUB_CACHE": str(source)} if configured else {}))
    local = job / hub / repo
    assert (local / "snapshots/old/config.json").read_bytes() == b"cached"
    assert not (local / "blobs/new.incomplete").exists()
    assert not (local / "snapshots/old/missing.json").is_symlink()
    assert Path(env["HF_HUB_CACHE"]) == local.parent
    (local / "snapshots/old/missing.json").write_text("repaired")
    (local / "snapshots/new").mkdir()
    (local / "blobs/new").write_bytes(b"download")
    (local / "refs/main").write_text("new")
    (local / "trees/old.json").write_text("updated")
    assert (cached / "trees/old.json").read_text() == "{}"
    assert (cached / "refs/main").read_text() == "old"
    assert not (cached / "snapshots/new").exists()
    assert not (cached / "blobs/new").exists()
    assert not (cached / "blobs/missing").exists()
