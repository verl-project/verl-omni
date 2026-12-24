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
"""CPU checks for the 2-node NPU smoke launcher, its preflight, placement probe and device-check knob."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / "tests/special_e2e/run_npu_multinode_smoke.sh"
LIB = REPO / "tests/special_e2e/lib_npu_e2e.sh"
CHECKER = REPO / "tests/gpu_smoke/check_gpu_smoke_log.py"
PREFLIGHT = REPO / "tests/npu_smoke/multinode/preflight_npu_multinode.py"
PROBE = REPO / "tests/npu_smoke/multinode/actor_placement_probe.py"

CAPTURED_ENV = (
    "DATA_DIR",
    "MODEL_PATH",
    "NNODES",
    "NPUS_PER_NODE",
    "NUM_NPUS",
    "RAY_ADDRESS",
    "TOTAL_TRAIN_STEPS",
    "NPU_E2E_SKIP_DEVICE_COUNT_CHECK",
    "HCCL_INTER_HCCS_DISABLE",
    "HCCL_HOST_SOCKET_PORT_RANGE",
    "HCCL_NPU_SOCKET_PORT_RANGE",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_EXEC_TIMEOUT",
    "XDG_CACHE_HOME",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "ASCEND_CACHE_PATH",
    "ACL_OP_COMPILER_CACHE_DIR",
    "HF_HOME",
    "RAY_DEDUP_LOGS",
    "PYTHONUNBUFFERED",
)

# Pairs the workflow adds to the RayJob container env and the launcher asserts on every worker node.
WORKER_ENV_PAIRS = {
    "HCCL_INTER_HCCS_DISABLE=TRUE",
    "HCCL_HOST_SOCKET_PORT_RANGE=30000-30999",
    "HCCL_NPU_SOCKET_PORT_RANGE=31000-31999",
    "HCCL_CONNECT_TIMEOUT=1500",
    "HCCL_EXEC_TIMEOUT=17340",
    "XDG_CACHE_HOME=/tmp/verl_omni_ci_cache",
    "TRITON_CACHE_DIR=/tmp/verl_omni_ci_cache/triton",
    "TORCH_EXTENSIONS_DIR=/tmp/verl_omni_ci_cache/torch_extensions",
    "ASCEND_CACHE_PATH=/tmp/verl_omni_ci_cache/ascend",
    "ACL_OP_COMPILER_CACHE_DIR=/tmp/verl_omni_ci_cache/acl",
    "HF_HOME=/tmp/verl_omni_ci_cache/huggingface",
    "RAY_DEDUP_LOGS=0",
    "PYTHONUNBUFFERED=1",
}


def _write_python_target(path: Path, capture_name: str, exit_env: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "import json, os, pathlib, sys\n"
        f"keys = {CAPTURED_ENV!r}\n"
        "data = {'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}\n"
        f"(pathlib.Path(os.environ['CAPTURE_DIR']) / {capture_name!r}).write_text(json.dumps(data))\n"
        f"raise SystemExit(int(os.environ.get({exit_env!r}, '0')))\n"
    )


def _write_bash_target(path: Path, capture_name: str, exit_env: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env bash\n"
        f'exec "{sys.executable}" - "$@" <<\'PY\'\n'
        "import json, os, pathlib, sys\n"
        f"keys = {CAPTURED_ENV!r}\n"
        "data = {'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}\n"
        f"(pathlib.Path(os.environ['CAPTURE_DIR']) / {capture_name!r}).write_text(json.dumps(data))\n"
        f"raise SystemExit(int(os.environ.get({exit_env!r}, '0')))\nPY\n"
    )


def _flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[index + 1] for index, item in enumerate(argv) if item == flag]


@pytest.fixture
def run_launcher(tmp_path):
    """Run the real launcher against a fake repo tree whose python and shell targets only capture their inputs."""
    tree = tmp_path / "tree"
    for relative in (LAUNCHER, CHECKER):
        target = tree / relative.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(relative, target)
    capture_dir = tmp_path / "capture"
    capture_dir.mkdir()
    _write_python_target(
        tree / "tests/npu_smoke/multinode/preflight_npu_multinode.py", "preflight.json", "FAKE_PREFLIGHT_EXIT"
    )
    _write_python_target(tree / "tests/npu_smoke/multinode/actor_placement_probe.py", "probe.json", "FAKE_PROBE_EXIT")
    _write_python_target(tree / "tests/special_e2e/build_qwen_image_tiny_random.py", "build.json", "FAKE_BUILD_EXIT")
    _write_bash_target(
        tree / "tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh", "omni.json", "FAKE_OMNI_EXIT"
    )
    _write_bash_target(
        tree / "tests/special_e2e/run_flowgrpo_qwen_image_v1_npu.sh", "flowgrpo.json", "FAKE_FLOWGRPO_EXIT"
    )

    def run(**settings):
        for stale in capture_dir.glob("*.json"):
            stale.unlink()
        run_root = tmp_path / "shared" / "run-1"
        env = {
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "CAPTURE_DIR": str(capture_dir),
            "SHARED_CACHE_ROOT": str(tmp_path / "shared"),
            "RUN_ROOT": str(run_root),
            **settings,
        }
        result = subprocess.run(
            ["bash", str(tree / "tests/special_e2e/run_npu_multinode_smoke.sh")],
            env=env,
            cwd=str(tree),
            capture_output=True,
            text=True,
            timeout=60,
        )
        captures = {path.name: json.loads(path.read_text()) for path in sorted(capture_dir.glob("*.json"))}
        return result, captures, run_root, tree

    return run


def test_launcher_passes_multinode_overrides_and_worker_env(run_launcher):
    result, captures, run_root, tree = run_launcher()
    assert result.returncode == 0, result.stdout + result.stderr

    omni = captures["omni.json"]
    assert omni["argv"] == [
        "++trainer.nnodes=2",
        "++actor_rollout_ref.actor.fsdp_config.fsdp_size=16",
    ]
    assert omni["env"]["DATA_DIR"] == f"{run_root}/data/omni"
    assert omni["env"]["MODEL_PATH"] is None
    assert omni["env"]["NPU_E2E_SKIP_DEVICE_COUNT_CHECK"] == "1"
    assert omni["env"]["NNODES"] == "2"
    assert omni["env"]["NPUS_PER_NODE"] == "16"
    assert omni["env"]["NUM_NPUS"] == "16"
    assert omni["env"]["RAY_ADDRESS"] == "auto"
    assert omni["env"]["TOTAL_TRAIN_STEPS"] == "2"
    assert {
        f"{key}={omni['env'][key]}"
        for key in (
            "HCCL_INTER_HCCS_DISABLE",
            "HCCL_HOST_SOCKET_PORT_RANGE",
            "HCCL_NPU_SOCKET_PORT_RANGE",
            "HCCL_CONNECT_TIMEOUT",
            "HCCL_EXEC_TIMEOUT",
            "XDG_CACHE_HOME",
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "ASCEND_CACHE_PATH",
            "ACL_OP_COMPILER_CACHE_DIR",
            "HF_HOME",
            "RAY_DEDUP_LOGS",
            "PYTHONUNBUFFERED",
        )
    } == WORKER_ENV_PAIRS

    flowgrpo = captures["flowgrpo.json"]
    assert flowgrpo["argv"] == [
        "++trainer.nnodes=2",
        "++reward.reward_model.nnodes=2",
        "++reward.models.ocr.nnodes=2",
        "reward.num_workers=2",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        "++actor_rollout_ref.actor.fsdp_config.fsdp_size=8",
    ]
    assert flowgrpo["env"]["DATA_DIR"] == f"{run_root}/data/flowgrpo"
    assert flowgrpo["env"]["MODEL_PATH"] == str(run_root / "models/Qwen-Image")
    for target in (omni, flowgrpo):
        assert not any("address=local" in argument for argument in target["argv"])

    preflight = captures["preflight.json"]
    assert _flag_values(preflight["argv"], "--nodes") == ["2"]
    assert _flag_values(preflight["argv"], "--npus-per-node") == ["16"]
    assert _flag_values(preflight["argv"], "--run-root") == [str(run_root)]
    assert _flag_values(preflight["argv"], "--work-repo") == [str(tree)]
    assert WORKER_ENV_PAIRS <= set(_flag_values(preflight["argv"], "--expect-env"))

    probe = captures["probe.json"]
    assert _flag_values(probe["argv"], "--actor-class") == ["WorkerDict"]
    assert _flag_values(probe["argv"], "--min-nodes") == ["2"]
    assert _flag_values(probe["argv"], "--stop-file") == [str(run_root / "probe_2.stop")]

    build = captures["build.json"]
    assert _flag_values(build["argv"], "--output-dir") == [str(run_root / "models/Qwen-Image")]


@pytest.mark.parametrize(
    ("exit_env", "case_id", "status"), [("FAKE_OMNI_EXIT", "1", "3"), ("FAKE_FLOWGRPO_EXIT", "2", "7")]
)
def test_target_failure_fails_launcher(run_launcher, exit_env, case_id, status):
    result, captures, run_root, _ = run_launcher(**{exit_env: status})
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"[FAIL] [{case_id}]" in result.stdout
    assert f"exit={status}" in result.stdout
    assert (run_root / f"logs/test_{case_id}.log").exists()
    other = "2" if case_id == "1" else "1"
    assert f"[PASS] [{other}]" in result.stdout


def test_probe_shortfall_fails_run(run_launcher):
    result, _, _, _ = run_launcher(FAKE_PROBE_EXIT="1")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[FAIL] [1]" in result.stdout
    assert "probe=1" in result.stdout


def test_preflight_failure_stops_before_cases(run_launcher):
    result, captures, _, _ = run_launcher(FAKE_PREFLIGHT_EXIT="4")
    assert result.returncode == 4, result.stdout + result.stderr
    assert set(captures) == {"preflight.json"}


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"RUN_ROOT": "/tmp/outside-shared/run"}, "must be a subdirectory of SHARED_CACHE_ROOT"),
        ({"NPUS_PER_NODE": "0"}, "must be positive integers"),
    ],
)
def test_invalid_topology_fails_before_any_target(run_launcher, settings, error):
    result, captures, _, _ = run_launcher(**settings)
    assert result.returncode == 2
    assert error in result.stderr
    assert captures == {}


LIB_PREAMBLE = (
    'source() { case "$1" in */set_env.sh) return 0;; *) builtin source "$@";; esac; }; '
    'export -f source; exec bash "$@"'
)


@pytest.fixture
def run_lib(tmp_path):
    """Source the real lib_npu_e2e.sh with stubbed torch/torch_npu modules."""
    scripts = tmp_path / "lib repo/tests/special_e2e"
    scripts.mkdir(parents=True)
    shutil.copy2(LIB, scripts / "lib_npu_e2e.sh")
    probe = scripts / "probe.sh"
    probe.write_text(
        'set -euo pipefail\nsource "$(dirname "${BASH_SOURCE[0]}")/lib_npu_e2e.sh"\n'
        'echo "RUNTIME_ARGS=${NPU_RUNTIME_ARGS[*]:-}"\n'
    )
    (tmp_path / "torch.py").write_text(
        "import os, types\n"
        "if os.environ.get('STUB_TORCH_MODE') == 'raise':\n"
        "    raise ImportError('no torch on the head pod')\n"
        "__version__ = 'stub'\n"
        "npu = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: int(os.environ['NUM_NPUS']))\n"
    )
    (tmp_path / "torch_npu.py").write_text(
        "import os\n"
        "if os.environ.get('STUB_TORCH_MODE') == 'raise':\n"
        "    raise ImportError('no torch_npu on the head pod')\n"
        "__version__ = 'stub'\n"
    )

    def run(**settings):
        env = {
            "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            "PYTHONPATH": str(tmp_path),
            "NUM_NPUS": "4",
            "STUB_TORCH_MODE": "ok",
            **settings,
        }
        return subprocess.run(
            ["bash", "-c", LIB_PREAMBLE, "fixture", str(probe)], env=env, capture_output=True, text=True, timeout=30
        )

    return run


def test_lib_skips_device_check_for_rayjob_driver(run_lib):
    result = run_lib(NPU_E2E_SKIP_DEVICE_COUNT_CHECK="1", STUB_TORCH_MODE="raise", NUM_NPUS="16")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "device-count check skipped; expecting 16 NPUs per node" in result.stdout
    assert "RUNTIME_ARGS=" in result.stdout


def test_lib_without_knob_requires_torch(run_lib):
    result = run_lib(STUB_TORCH_MODE="raise")
    assert result.returncode != 0
    assert "no torch" in result.stderr or "no torch_npu" in result.stderr


def test_lib_knob_keeps_device_mask_validation(run_lib):
    result = run_lib(
        NPU_E2E_SKIP_DEVICE_COUNT_CHECK="1",
        STUB_TORCH_MODE="raise",
        NUM_NPUS="16",
        ASCEND_RT_VISIBLE_DEVICES="0,1",
    )
    assert result.returncode != 0
    assert "ASCEND_RT_VISIBLE_DEVICES must list" in result.stderr


def test_lib_device_check_passes_on_npu_host(run_lib):
    result = run_lib(NUM_NPUS="4")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NPU e2e: 4 devices" in result.stdout


def _load_module(monkeypatch, path: Path, fake_ray: types.ModuleType, name: str):
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _probe_module(monkeypatch):
    fake_ray = types.ModuleType("ray")
    state = types.SimpleNamespace(actors=lambda: [])
    fake_ray.init = lambda address=None: None
    fake_ray._private = types.SimpleNamespace(state=state)
    module = _load_module(monkeypatch, PROBE, fake_ray, "actor_placement_probe_under_test")
    return module, state


WORKER_DICT_CLASS = "create_colocated_worker_cls.<locals>.WorkerDict"


def _actor_table(*entries: tuple[str, str, int, str]) -> dict[str, dict]:
    """Ray's actors() maps actor-id hex to an info dict; entries are (class_name, state, start_ms, node_id)."""
    return {
        f"actor{index:03d}": {
            "ActorClassName": class_name,
            "State": state,
            "StartTime": start_ms,
            "Address": {"NodeID": node_id},
        }
        for index, (class_name, state, start_ms, node_id) in enumerate(entries)
    }


def test_probe_counts_only_alive_recent_matching_actors(monkeypatch):
    module, state = _probe_module(monkeypatch)
    now_ms = int(time.time() * 1000)
    state.actors = lambda: _actor_table(
        (WORKER_DICT_CLASS, "ALIVE", now_ms, "aa"),
        (WORKER_DICT_CLASS, "ALIVE", now_ms, "bb"),
        (WORKER_DICT_CLASS, "DEAD", now_ms, "cc"),
        (WORKER_DICT_CLASS, "ALIVE", now_ms - 3_600_000, "dd"),
        ("OmniRewardLoopWorker", "ALIVE", now_ms, "ee"),
    )
    assert module.alive_actor_nodes("WorkerDict", time.time() - 60) == {"aa", "bb"}
    assert module.alive_actor_nodes(WORKER_DICT_CLASS, time.time() - 60) == {"aa", "bb"}


@pytest.mark.parametrize(
    ("node_ids", "min_nodes", "expected_rc"),
    [(["aa", "bb"], 2, 0), (["aa"], 2, 1), (["aa", "bb", "bb"], 2, 0), ([], 2, 1)],
)
def test_probe_main_reports_distinct_nodes_and_exit_code(
    monkeypatch, tmp_path, capsys, node_ids, min_nodes, expected_rc
):
    module, state = _probe_module(monkeypatch)
    now_ms = int(time.time() * 1000)
    state.actors = lambda: _actor_table(*((WORKER_DICT_CLASS, "ALIVE", now_ms, node) for node in node_ids))
    stop_file = tmp_path / "stop"
    stop_file.write_text("")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "actor_placement_probe.py",
            "--actor-class",
            "WorkerDict",
            "--min-nodes",
            str(min_nodes),
            "--stop-file",
            str(stop_file),
            "--interval",
            "0.01",
        ],
    )
    assert module.main() == expected_rc
    report = json.loads(capsys.readouterr().out)
    assert report["distinct_nodes"] == len(set(node_ids))
    assert report["node_ids"] == sorted(set(node_ids))


def _preflight_module(monkeypatch, nodes, free):
    fake_ray = types.ModuleType("ray")
    fake_ray.nodes = lambda: nodes
    fake_ray.get = lambda tasks, timeout=None: []
    fake_ray.remote = lambda **kwargs: lambda function: function
    fake_ray._private = types.SimpleNamespace(state=types.SimpleNamespace(available_resources_per_node=lambda: free))
    strategies = types.ModuleType("ray.util.scheduling_strategies")
    strategies.NodeAffinitySchedulingStrategy = object
    ray_util = types.ModuleType("ray.util")
    ray_util.scheduling_strategies = strategies
    monkeypatch.setitem(sys.modules, "ray.util", ray_util)
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies)
    return _load_module(monkeypatch, PREFLIGHT, fake_ray, "preflight_npu_multinode_under_test")


def _node(node_id: str, address: str, cpu: float, npu: float, alive: bool = True) -> dict:
    return {
        "NodeID": node_id,
        "NodeManagerAddress": address,
        "Alive": alive,
        "Resources": {"CPU": cpu, "NPU": npu},
    }


def test_preflight_selects_cpu_workers_with_expected_npus(monkeypatch):
    module = _preflight_module(monkeypatch, [], {})
    nodes = [
        _node("head", "10.0.0.1", 0, 0),
        _node("w1", "10.0.0.2", 64, 16),
        _node("w2", "10.0.0.3", 64, 16),
        _node("dead", "10.0.0.4", 64, 16, alive=False),
    ]
    free = {"head": {"NPU": 0}, "w1": {"NPU": 16}, "w2": {"NPU": 16}, "dead": {"NPU": 16}}
    module.ray.nodes = lambda: nodes
    module.ray._private.state.available_resources_per_node = lambda: free
    assert [node["NodeID"] for node in module.select_worker_nodes(2, 16)] == ["w1", "w2"]


@pytest.mark.parametrize(
    ("nodes", "free", "error"),
    [
        ([_node("w1", "10.0.0.2", 64, 16)], {"w1": {"NPU": 16}}, "expected 2 Ray worker nodes"),
        (
            [_node("w1", "10.0.0.2", 64, 16), _node("w2", "10.0.0.3", 64, 8)],
            {"w1": {"NPU": 16}, "w2": {"NPU": 8}},
            "NPU total=8 free=8, expected 16",
        ),
        (
            [_node("w1", "10.0.0.2", 64, 16), _node("w2", "10.0.0.3", 64, 16)],
            {"w1": {"NPU": 16}, "w2": {"NPU": 15}},
            "NPU total=16 free=15, expected 16",
        ),
    ],
)
def test_preflight_rejects_wrong_topology(monkeypatch, nodes, free, error):
    module = _preflight_module(monkeypatch, nodes, free)
    with pytest.raises(SystemExit) as raised:
        module.select_worker_nodes(2, 16)
    assert error in str(raised.value)


def test_preflight_parses_expect_env(monkeypatch):
    module = _preflight_module(monkeypatch, [], {})
    assert module.parse_expect_env_pair("A=1") == ("A", "1")
    assert module.parse_expect_env_pair("B=x=y") == ("B", "x=y")
    with pytest.raises(argparse.ArgumentTypeError):
        module.parse_expect_env_pair("MISSING_EQUALS")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preflight_npu_multinode.py",
            "--nodes",
            "2",
            "--npus-per-node",
            "16",
            "--run-root",
            "/tmp/run",
            "--work-repo",
            "/verl-omni",
            "--expect-env",
            "MISSING_EQUALS",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        module.main()
    assert raised.value.code == 2
