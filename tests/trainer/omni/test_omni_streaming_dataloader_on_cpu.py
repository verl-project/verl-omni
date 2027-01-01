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
"""CPU tests for the omni V1 data actors: base-mode resolution and the pickled-processor runtime env."""

import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import transfer_queue as tq
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transformers import AutoProcessor, dynamic_module_utils
from verl.trainer.ppo.v1.streaming_dataloader import (
    StreamingDataloader,
    StreamingDataloaderAsync,
    resolve_gen_batch_size,
)
from verl.trainer.utils.skip import SkipManager

import verl_omni.trainer.data_actor_runtime_env as runtime_env_module
from verl_omni.trainer.data_actor_runtime_env import data_actor_runtime_env
from verl_omni.trainer.main_omni import OmniTaskRunnerV1
from verl_omni.trainer.omni.streaming_dataloader import (
    OmniStreamingDataloaderActor,
    OmniStreamingDataloaderAsyncActor,
    create_omni_streaming_dataloader_actor_cls,
    resolve_base_trainer_mode,
)

_CONFIG_DIR = str((Path(__file__).parents[3] / "verl_omni" / "trainer" / "config").resolve())
_BASE_OVERRIDES = ["actor_rollout_ref.model.path=/dummy/model", "data.train_batch_size=8"]
_OMNI_MODES = {
    "omni_sync": StreamingDataloader,
    "omni_colocate_async": StreamingDataloaderAsync,
    "omni_separate_async": StreamingDataloaderAsync,
}


def _compose_config(*overrides):
    with initialize_config_dir(version_base=None, config_dir=_CONFIG_DIR):
        return compose(config_name="omni_trainer", overrides=[*_BASE_OVERRIDES, *overrides])


def build_omni_data_actor(monkeypatch, config):
    """Run the omni data actor's real constructor; dataset construction and TransferQueue are stubbed."""
    monkeypatch.setattr(tq, "init", lambda *args, **kwargs: None)
    monkeypatch.setattr(SkipManager, "init", classmethod(lambda cls, cfg: None))
    actor_cls = create_omni_streaming_dataloader_actor_cls(config).__ray_metadata__.modified_class

    def resolve_batch_size_only(self, tokenizer, processor):
        # The non-custom branch of verl's _build_train_dataloader, without the dataset.
        self.gen_batch_size = resolve_gen_batch_size(self.config)

    # Ray's actor wrapper copies inherited methods onto the actor class; patch the copy it calls.
    monkeypatch.setattr(actor_cls, "_build_train_dataloader", resolve_batch_size_only)
    return actor_cls(config=config, tokenizer=None, processor=None)


@pytest.mark.parametrize(("trainer_mode", "verl_cls"), list(_OMNI_MODES.items()))
def test_factory_selects_the_base_mode_actor(trainer_mode, verl_cls):
    config = OmegaConf.create({"trainer": {"v1": {"trainer_mode": trainer_mode}}})
    actor_cls = create_omni_streaming_dataloader_actor_cls(config)
    expected = OmniStreamingDataloaderActor if trainer_mode == "omni_sync" else OmniStreamingDataloaderAsyncActor
    assert actor_cls is expected
    assert issubclass(actor_cls.__ray_metadata__.modified_class, verl_cls)


def test_unknown_omni_mode_is_rejected():
    with pytest.raises(ValueError, match="omni_sync, omni_colocate_async, omni_separate_async"):
        resolve_base_trainer_mode("omni_async")


def test_factory_rejects_a_custom_sampler():
    config = OmegaConf.create(
        {"trainer": {"v1": {"trainer_mode": "omni_sync", "sampler": {"custom_sampler": {"path": "m.py", "name": "C"}}}}}
    )
    with pytest.raises(NotImplementedError, match="custom_sampler"):
        create_omni_streaming_dataloader_actor_cls(config)


@pytest.mark.parametrize(
    ("gen_batch_size", "expected"),
    [(None, 8), ("+data.gen_batch_size=1", 1)],
    ids=["defaults-to-train-batch", "explicit-one"],
)
def test_omni_sync_takes_the_sync_actor_and_honours_gen_batch_size(monkeypatch, gen_batch_size, expected):
    overrides = ["trainer.v1.trainer_mode=omni_sync"] + ([gen_batch_size] if gen_batch_size else [])
    config = _compose_config(*overrides)
    # verl's own resolution on the omni name forces one prompt per generation batch.
    assert resolve_gen_batch_size(config) == 1

    actor = build_omni_data_actor(monkeypatch, config)

    assert isinstance(actor, StreamingDataloader) and not isinstance(actor, StreamingDataloaderAsync)
    assert actor.trainer_mode == "sync"
    assert actor.config.trainer.v1.trainer_mode == "sync"
    assert actor.gen_batch_size == expected


@pytest.mark.parametrize(
    ("trainer_mode", "mode_block", "max_outstanding_batches", "expected_outstanding_groups"),
    [("omni_colocate_async", "colocate_async", None, None), ("omni_separate_async", "separate_async", 5, 40)],
)
def test_async_omni_modes_read_the_watermark_from_the_base_block(
    monkeypatch, trainer_mode, mode_block, max_outstanding_batches, expected_outstanding_groups
):
    overrides = [
        f"trainer.v1.trainer_mode={trainer_mode}",
        "actor_rollout_ref.rollout.n=2",
        f"trainer.v1.{mode_block}.watermark_batches=3",
    ]
    if max_outstanding_batches is not None:
        overrides.append(f"trainer.v1.{mode_block}.max_outstanding_batches={max_outstanding_batches}")
    config = _compose_config(*overrides)

    actor = build_omni_data_actor(monkeypatch, config)

    assert isinstance(actor, StreamingDataloaderAsync)
    assert actor.trainer_mode == mode_block
    assert actor.config.trainer.v1.trainer_mode == mode_block
    assert actor.gen_batch_size == 1
    assert actor.watermark_sessions == 3 * 8 * 2
    assert actor.max_outstanding_groups == expected_outstanding_groups


def test_omni_runner_spawns_the_actor_with_the_runtime_env(monkeypatch):
    seen = {}
    node = SimpleNamespace(get_node_id=lambda: "a1" * 28)

    class _FakeActor:
        @staticmethod
        def options(**kwargs):
            seen["options"] = kwargs
            return _FakeActor

        @staticmethod
        def remote(**kwargs):
            seen["remote"] = kwargs
            return "actor"

    runner_cls = OmniTaskRunnerV1.__ray_metadata__.modified_class
    runner = runner_cls.__new__(runner_cls)
    runner.config = OmegaConf.create({"trainer": {"v1": {"trainer_mode": "omni_sync"}}})
    runner.trainer = SimpleNamespace(tokenizer=None, processor=None, filter_groups_metric=None)
    monkeypatch.setattr("verl_omni.trainer.main_omni.ray.get_runtime_context", lambda: node)
    monkeypatch.setattr(
        "verl_omni.trainer.omni.streaming_dataloader.create_omni_streaming_dataloader_actor_cls",
        lambda config: _FakeActor,
    )
    monkeypatch.setenv("PYTHONPATH", "/ahead")
    monkeypatch.setattr(runtime_env_module, "HF_MODULES_CACHE", "/modules_root")

    runner.init_streaming_dataloader()

    assert runner.streaming_dataloader == "actor"
    assert seen["options"]["runtime_env"] == {"env_vars": {"PYTHONPATH": f"/ahead{os.pathsep}/modules_root"}}
    assert seen["remote"]["config"] is runner.config


def test_runtime_env_carries_pythonpath_and_adds_the_modules_root(monkeypatch, tmp_path):
    modules_root = str(tmp_path / "modules")
    monkeypatch.setattr(runtime_env_module, "HF_MODULES_CACHE", modules_root)

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/a", "/b"]))
    assert data_actor_runtime_env() == {"env_vars": {"PYTHONPATH": f"/a{os.pathsep}/b{os.pathsep}{modules_root}"}}

    monkeypatch.delenv("PYTHONPATH")
    assert data_actor_runtime_env() == {"env_vars": {"PYTHONPATH": modules_root}}

    monkeypatch.setenv("PYTHONPATH", modules_root)
    assert data_actor_runtime_env() == {"env_vars": {"PYTHONPATH": modules_root}}


def test_pickled_remote_code_class_imports_in_the_actor_only_with_the_runtime_env(monkeypatch, tmp_path):
    """A fresh actor could not import transformers_modules to unpickle its processor."""
    repo = tmp_path / "fixture_repo"
    repo.mkdir()
    (repo / "processor_config.json").write_text(
        '{"processor_class":"RemoteProcessor","auto_map":{"AutoProcessor":"processing.RemoteProcessor"}}'
    )
    (repo / "processing.py").write_text(
        """class RemoteProcessor:
    @classmethod
    def register_for_auto_class(cls):
        pass

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def __call__(self, value):
        print(f'tok({value})')
"""
    )
    modules_root = str(tmp_path / "modules")
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", modules_root)
    monkeypatch.setattr(runtime_env_module, "HF_MODULES_CACHE", modules_root)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.delenv("PYTHONPATH", raising=False)

    # A cached parent package would keep looking in a previous processor's module directory.
    def remote_module_names():
        return [name for name in tuple(sys.modules) if name.partition(".")[0] == "transformers_modules"]

    previous = {name: sys.modules.pop(name) for name in remote_module_names()}
    try:
        processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True, local_files_only=True)
        payload = pickle.dumps(processor)
    finally:
        for name in remote_module_names():
            sys.modules.pop(name)
        sys.modules.update(previous)

    # spawn copies the parent's sys.path. Start from a clean interpreter so only the actor's
    # PYTHONPATH can expose the cache that init_hf_modules added to the driver.
    script = """
import multiprocessing, pickle, sys
processor = pickle.loads(sys.stdin.buffer.read())
actor = multiprocessing.get_context("spawn").Process(target=processor, args=("x",))
actor.start()
actor.join()
sys.exit(actor.exitcode)
"""

    def unpickle(env_vars):
        return subprocess.run(
            [sys.executable, "-c", script],
            input=payload,
            env={**os.environ, **env_vars},
            capture_output=True,
            timeout=10,
            cwd=tmp_path,
        )

    denied = unpickle({})
    assert denied.returncode != 0
    assert b"No module named 'transformers_modules'" in denied.stderr
    granted = unpickle(data_actor_runtime_env()["env_vars"])
    assert granted.returncode == 0, granted.stderr
    assert granted.stdout.strip() == b"tok(x)"
