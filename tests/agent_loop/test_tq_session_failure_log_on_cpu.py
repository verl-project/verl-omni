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
"""A TransferQueue agent loop that absorbs a session error logs a line the GPU smoke guard recognizes."""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ

from tests.utils.fake_transfer_queue import FakeTQClient
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ

_CHECKER = Path(__file__).resolve().parents[1] / "gpu_smoke" / "check_gpu_smoke_log.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("gpu_smoke_log_checker_under_test", _CHECKER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _failing_session(error: BaseException) -> Callable:
    """Raise inside the session task, the path a rollout TimeoutError takes."""

    async def _run_agent_loop(*args, **kwargs):
        raise error

    return _run_agent_loop


def _failing_before_task(error: BaseException) -> Callable:
    """Raise while the session coroutine is built, which reaches the outer handler."""

    def _run_agent_loop(*args, **kwargs):
        raise error

    return _run_agent_loop


def _diffusion_worker(run_agent_loop: Callable):
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.background_tasks = set()
    worker._closing = False
    worker._unresolved_publications = {}
    worker._orphaned_rows = set()
    worker.config = OmegaConf.create({"trainer": {"v1": {"trainer_mode": "colocate_async", "sampler": {}}}})
    worker.rollout_config = SimpleNamespace(n=1, val_kwargs=SimpleNamespace(n=1))
    worker.async_reward_client = None
    worker._run_agent_loop = run_agent_loop
    return worker


def _omni_worker(run_agent_loop: Callable):
    worker = object.__new__(AgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(n=1, val_kwargs=SimpleNamespace(n=1)))
    )
    worker._run_agent_loop = run_agent_loop
    return worker


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["session", "outer"])
@pytest.mark.parametrize("loop", ["diffusion", "omni"])
async def test_absorbed_session_error_is_logged_with_a_guard_signature(monkeypatch, caplog, loop, failure):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("u1")
    error = TimeoutError("rollout request timed out")
    run_agent_loop = _failing_session(error) if failure == "session" else _failing_before_task(error)
    prompt = {"uid": "u1", "agent_name": "agent"}
    trajectory = {"validate": False}
    if loop == "diffusion":
        await _diffusion_worker(run_agent_loop)._run_prompt(prompt, {}, trajectory, prompt_index=0)
    else:
        await _omni_worker(run_agent_loop)._run_prompt(prompt, {}, trajectory, trace=False)

    assert fake_tq.tags()["u1"]["status"] == "failure"
    assert _load_checker().find_swallowed_errors(caplog.text.splitlines())


def test_wait_for_agent_rpcs_honours_its_timeout():
    import time

    import ray

    from verl_omni.agent_loop.diffusion_agent_loop_tq import wait_for_agent_rpcs

    own_cluster = not ray.is_initialized()
    if own_cluster:
        ray.init(num_cpus=1, include_dashboard=False, logging_level="error")
    try:

        @ray.remote
        def pause(seconds):
            time.sleep(seconds)

        with pytest.raises(ray.exceptions.GetTimeoutError):
            wait_for_agent_rpcs([pause.remote(5)], timeout=0.2)
        wait_for_agent_rpcs([pause.remote(0)], timeout=5)
    finally:
        if own_cluster:
            ray.shutdown()
