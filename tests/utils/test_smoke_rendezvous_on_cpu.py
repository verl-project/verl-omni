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
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tests import smoke_rendezvous
from tests.smoke_rendezvous import configure_gloo_file_store, resolve_ray_master_port_range

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def isolated_rendezvous_environment():
    with patch.dict(os.environ):
        os.environ.pop("DIST_INIT_METHOD", None)
        os.environ.pop("RAY_MASTER_PORT_RANGE", None)
        yield


@pytest.mark.parametrize("group", ["rollout_standalone_0", "rollout_standalone_1", "rollout_reward_standalone_0"])
def test_standalone_group_uses_its_own_store(monkeypatch, tmp_path, group):
    monkeypatch.setenv("VERL_SMOKE_FILESTORE_DIR", str(tmp_path))
    monkeypatch.setenv("WG_PREFIX", group)

    configure_gloo_file_store()

    assert os.environ["DIST_INIT_METHOD"] == f"file://{tmp_path}/{group}"


@pytest.mark.parametrize("group", ["", "actor", "rollout_reward_colocate_0"])
def test_other_workers_keep_default_rendezvous(monkeypatch, group):
    monkeypatch.delenv("VERL_SMOKE_FILESTORE_DIR", raising=False)
    monkeypatch.setenv("WG_PREFIX", group)

    configure_gloo_file_store()

    assert "DIST_INIT_METHOD" not in os.environ


def test_explicit_rendezvous_is_preserved(monkeypatch, tmp_path):
    monkeypatch.setenv("VERL_SMOKE_FILESTORE_DIR", str(tmp_path))
    monkeypatch.setenv("WG_PREFIX", "rollout_standalone_0")
    monkeypatch.setenv("DIST_INIT_METHOD", "env://")

    configure_gloo_file_store()

    assert os.environ["DIST_INIT_METHOD"] == "env://"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("10000,20000", [10000, 20000]),
        (" 20000 , 21000 ", [20000, 21000]),
        ("1024,65536", [1024, 65536]),
    ],
)
def test_resolve_ray_master_port_range_parses_env(monkeypatch, raw, expected):
    monkeypatch.setenv("RAY_MASTER_PORT_RANGE", raw)

    assert resolve_ray_master_port_range() == expected


@pytest.mark.parametrize("raw", ["abc", "10000", "20000,10000", "10000,10000", "1023,2000", "2000,65537", "-1,2000"])
def test_resolve_ray_master_port_range_rejects_invalid_env(monkeypatch, raw):
    monkeypatch.setenv("RAY_MASTER_PORT_RANGE", raw)

    with pytest.raises(ValueError, match="Invalid RAY_MASTER_PORT_RANGE"):
        resolve_ray_master_port_range()


def test_resolve_ray_master_port_range_fallback_stays_non_ephemeral(monkeypatch):
    monkeypatch.delenv("RAY_MASTER_PORT_RANGE", raising=False)
    monkeypatch.setattr(smoke_rendezvous, "_ephemeral_port_start", lambda: 32768)

    for _ in range(32):
        lo, hi = resolve_ray_master_port_range()
        assert hi - lo == 64
        assert 8317 <= lo < hi <= 32768


def test_resolve_ray_master_port_range_fails_when_ephemeral_leaves_no_window(monkeypatch):
    monkeypatch.delenv("RAY_MASTER_PORT_RANGE", raising=False)
    monkeypatch.setattr(smoke_rendezvous, "_ephemeral_port_start", lambda: 8350)

    with pytest.raises(RuntimeError, match="Ephemeral port range starts at 8350"):
        resolve_ray_master_port_range()


def test_smoke_rendezvous_stays_stdlib_only_in_fresh_process(tmp_path):
    """Importing tests.smoke_rendezvous inside Ray's setup hook must not pull in verl_omni or torch."""
    env = {
        **os.environ,
        "VERL_SMOKE_FILESTORE_DIR": str(tmp_path),
        "WG_PREFIX": "rollout_standalone_0",
    }
    env.pop("RAY_MASTER_PORT_RANGE", None)
    code = (
        "import sys; "
        "from tests.smoke_rendezvous import configure_gloo_file_store, resolve_ray_master_port_range; "
        "configure_gloo_file_store(); "
        "lo, hi = resolve_ray_master_port_range(); "
        "assert hi - lo == 64; "
        "assert 'verl_omni' not in sys.modules and 'torch' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
