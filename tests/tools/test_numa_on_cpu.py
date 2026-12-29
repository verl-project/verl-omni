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

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "verl_omni" / "tools" / "numa.py"
_spec = importlib.util.spec_from_file_location("numa_under_test", _SOURCE)
numa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(numa)


@pytest.fixture
def placement(monkeypatch, tmp_path):
    config = SimpleNamespace(
        model_type="omni_model",
        engine_config=SimpleNamespace(strategy="megatron"),
        optimizer_config=SimpleNamespace(override_optimizer_config={"optimizer_cpu_offload": True}),
    )
    registry = Mock()
    registry.get_engine_cls.return_value = SimpleNamespace(supports_cpu_optimizer_affinity=True)
    for i, cpus in enumerate(("0-7,16-23", "8-15,24-31")):
        node = tmp_path / f"node{i}"
        node.mkdir()
        (node / "cpulist").write_text(cpus + "\n")

    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("VERL_OMNI_SPREAD_CPU_OPTIMIZER", "1")
    monkeypatch.setattr(numa, "Path", lambda _: tmp_path)
    monkeypatch.setattr(numa.os, "sched_getaffinity", lambda _: set(range(4, 28)), raising=False)
    bind = Mock()
    monkeypatch.setattr(numa.os, "sched_setaffinity", bind, raising=False)
    return config, registry, bind


def test_shared_domains_preserve_worker_mask(placement):
    config, registry, bind = placement
    for rank in range(8):
        assert numa.spread_optimizer_workers(config, registry, rank, 4)
        registry.get_engine_cls.assert_called_with("omni_model", "megatron")
        expected = {cpu for cpu in range(4, 28) if cpu // 8 % 2 == rank % 2}
        bind.assert_called_with(0, expected)


@pytest.mark.parametrize(
    "case", ["default", "no_optimizer", "offload_disabled", "auto_engine", "unsupported", "no_api"]
)
def test_default_affinity(placement, monkeypatch, case):
    config, registry, bind = placement
    if case == "default":
        monkeypatch.delenv("VERL_OMNI_SPREAD_CPU_OPTIMIZER")
    elif case == "no_optimizer":
        config.optimizer_config = None
    elif case == "offload_disabled":
        config.optimizer_config.override_optimizer_config["optimizer_cpu_offload"] = False
    elif case == "auto_engine":
        config.engine_config = None
    elif case == "unsupported":
        registry.get_engine_cls.return_value = object()
    else:
        monkeypatch.delattr(numa.os, "sched_setaffinity")
    assert not numa.spread_optimizer_workers(config, registry, 0, 4)
    bind.assert_not_called()
    if case != "unsupported":
        registry.get_engine_cls.assert_not_called()


@pytest.mark.parametrize("workers", ["", "0", "1", "3", "8"])
def test_missing_unbalanced_or_oversubscribed_group(placement, monkeypatch, workers):
    config, registry, bind = placement
    monkeypatch.setenv("RAY_LOCAL_WORLD_SIZE", workers)
    assert not numa.spread_optimizer_workers(config, registry, 1, 4)
    bind.assert_not_called()


def test_single_allowed_domain(placement, monkeypatch):
    config, registry, bind = placement
    monkeypatch.setattr(numa.os, "sched_getaffinity", lambda _: set(range(8)))
    assert not numa.spread_optimizer_workers(config, registry, 1, 4)
    bind.assert_not_called()


def test_unreadable_topology(placement, tmp_path):
    config, registry, bind = placement
    (tmp_path / "node1" / "cpulist").write_text("invalid")
    assert not numa.spread_optimizer_workers(config, registry, 1, 4)
    bind.assert_not_called()


def test_bind_denied(placement, caplog):
    config, registry, bind = placement
    bind.side_effect = PermissionError("denied")
    assert not numa.spread_optimizer_workers(config, registry, 1, 4)
    assert "denied" in caplog.text
