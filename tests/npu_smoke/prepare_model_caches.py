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
"""Reuse read-only model files while keeping download and checkpoint writes local to the job."""

import os
import shutil
import sys
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE


def _seed_model(source: Path, target: Path) -> None:
    if not source.is_dir():
        return
    for root, dirs, files in os.walk(source):
        dirs[:] = [name for name in dirs if name not in {".locks", ".no_exist"}]
        relative = Path(root).relative_to(source)
        local = target / relative
        local.mkdir(parents=True, exist_ok=True)
        metadata = relative.parts and relative.parts[0] in {"refs", "trees"}
        for name in files:
            entry = Path(root) / name
            dest = local / name
            if name.endswith((".incomplete", ".lock", ".tmp")) or not entry.is_file() or dest.exists():
                continue
            # The clients update revision metadata in place.
            if metadata or name in {".msc", ".mdl", ".mv"}:
                shutil.copyfile(entry, dest)
            else:
                dest.symlink_to(entry)


def _seed_modelscope(original: Path, cache: Path) -> None:
    models = cache / "models"
    models.mkdir(parents=True)
    (cache.parent / "models").symlink_to(models, target_is_directory=True)
    configured = os.getenv("MODELSCOPE_CACHE") or os.getenv("MS_CACHE_HOME") or original
    roots = dict.fromkeys((Path(configured).expanduser().absolute(), original, original / "hub"))
    # New SDKs use owner--name/snapshots. The smoke launchers also use hub/models/owner/name.
    for root in roots:
        for repo in (root / "models").glob("*--*"):
            _seed_model(repo, models / repo.name)
    for root in roots:
        for repo in (root / "models").glob("*/*"):
            if "--" in repo.parent.name:
                continue
            local = models / repo.parent.name / repo.name
            if repo.is_symlink() and not local.exists():
                snapshot = repo.resolve()
                staged = models / f"{repo.parent.name}--{repo.name}" / "snapshots" / snapshot.name
                if snapshot.parent.name == "snapshots" and staged.is_dir():
                    local.parent.mkdir(exist_ok=True)
                    local.symlink_to(staged, target_is_directory=True)
                    continue
            _seed_model(repo, local)


def _prepare_caches(job_home: Path) -> None:
    original = Path.home() / ".cache"
    hub = job_home / ".cache/huggingface/hub"
    modelscope = job_home / ".cache/modelscope/hub"
    hub.mkdir(parents=True)

    # The offline reward launcher also looks up its snapshot under HOME directly.
    for root in dict.fromkeys((Path(HF_HUB_CACHE).absolute(), original / "huggingface/hub")):
        for repo in root.glob("models--*"):
            _seed_model(repo, hub / repo.name)

    _seed_modelscope(original / "modelscope", modelscope)

    with Path(os.environ["GITHUB_ENV"]).open("a") as env:
        print(f"HF_HOME={hub.parent}", file=env)
        print(f"HF_HUB_CACHE={hub}", file=env)
        print(f"HUGGINGFACE_HUB_CACHE={hub}", file=env)
        print(f"MODELSCOPE_CACHE={modelscope}", file=env)


if __name__ == "__main__":
    _prepare_caches(Path(sys.argv[1]))
