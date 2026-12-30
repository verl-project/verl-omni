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
"""Real-Ray integration checks for CPU-native reward workers.

The only L1 file that uses Ray: it runs as a dedicated sequential pytest
invocation in ``cpu_unit_tests`` (fresh process — Ray state is process-global
and cannot share a pytest process with other files).
"""

import asyncio
import dataclasses
import os
import time
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray
import torch
import transfer_queue as tq
from hydra import compose, initialize_config_dir
from ray.util.placement_group import placement_group
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu

from tests.reward_loop.test_native_fsdp_integration_on_cpu import config as fsdp_config
from verl_omni.reward_loop import native_fsdp, reward_loop
from verl_omni.reward_loop.reward_loop import OmniRewardLoopManager, OmniRewardLoopWorker
from verl_omni.reward_loop.reward_model import MultiRewardModelManager
from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor
from verl_omni.trainer.diffusion.diffusion_metric_utils import compute_reward_extra_metrics_diffusion
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.workers.config.reward import RewardModelSpec, parse_reward_model_config


class _StatsScorer(RewardScorer):
    max_batch_size = 4

    def load(self, device):
        self.device = device

    def score_batch(self, batch):
        return [{"score": request["i"]} for request in batch]


async def reward_stats_cpu(reward_model, solution_image, **kwargs):
    return await reward_model.score({"i": int(solution_image.flatten()[0])})


@pytest.fixture(autouse=True)
def _clean_ray_state():
    """Guarantee a fresh Ray runtime around every test.

    A cluster left initialized by an earlier test turns the next ``ray.init``
    into "Maybe you called ray.init twice"; CI avoids the sharing entirely by
    giving this file its own pytest process, and this fixture is the backstop.
    """
    if ray.is_initialized():
        ray.shutdown()
    yield
    if ray.is_initialized():
        ray.shutdown()


def test_reward_extra_info_survives_tq_metric_read():
    """Persist sparse reward columns and recover them in trajectory order on CPU."""
    scores = [0.10880385339260101, 0.44096022844314575]
    keys = ["reward/imagebind", "reward/clap/errors"]
    data = DataProto.from_dict(
        tensors={"sample_level_scores": torch.tensor(scores)},
        non_tensors={keys[0]: scores, keys[1]: [None, 1]},
        meta_info={"reward_extra_keys": keys},
    )
    ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False)
    try:
        tq.init()
        meta = tq.kv_batch_put(
            keys=["b_0_0", "a_0_0"],
            partition_id="reward-diagnostics",
            fields=tu.get_tensordict({"uid": ["b", "a"]}),
            tags=[{"gen_batch_seq": 0, "prompt_index": 1}, {"gen_batch_seq": 0, "prompt_index": 0}],
        )
        tq_utils.put_dataproto_fields_to_tq(meta, data, tq_utils.diffusion_persisted_tq_fields("policy_gradient"))
        for algorithm in ("policy_gradient", "direct_preference"):
            result = tq_utils.diffusion_tq_batch_to_dataproto(meta, 0, tq_utils.diffusion_metric_tq_fields(algorithm))
            assert result.non_tensor_batch["uid"].tolist() == ["a", "b"]
            rows = result.non_tensor_batch["reward_extra_info"].tolist()
            assert rows == [
                {"reward/imagebind": scores[0], "reward/clap/errors": None},
                {"reward/imagebind": scores[1], "reward/clap/errors": 1},
            ]
            metrics = compute_reward_extra_metrics_diffusion({key: [row[key] for row in rows] for key in keys})
            assert metrics["critic/reward/clap/errors/count"] == 1
            assert metrics["critic/reward/clap/errors/mean"] == 0.5
    finally:
        tq.close()


class _CpuModel:
    def __init__(self, model_path, device):
        self.model_path = model_path
        self.device = device
        self.closed = False

    def infer(self, value):
        return value + 1

    def close(self):
        self.closed = True


class _TorchCpuModel:
    def __init__(self, device):
        self.weight = torch.tensor(1.0, device=device)
        self.instance_id = str(uuid4())

    def infer(self, image):
        return {
            "value": float(image.flatten()[0].to(self.weight.device) + self.weight),
            "device": str(self.weight.device),
            "instance_id": self.instance_id,
        }


class _BlockingCpuModel(_CpuModel):
    def __init__(self, device):
        super().__init__("controlled", device)
        self.entered, self.release, self.finished = (Event() for _ in range(3))

    def infer(self, value):
        self.entered.set()
        try:
            if not self.release.wait(30):
                raise TimeoutError("Controlled inference was not released")
            return super().infer(value)
        finally:
            self.finished.set()

    def close(self):
        assert self.finished.is_set()
        super().close()


@ray.remote
class _CancellableCpuWorker:
    def __init__(self):
        self.executor = NativeRewardExecutor(
            RewardModelSpec(
                name="quality",
                backend="native",
                device_type="cpu",
                executor_config={"model": f"{_BlockingCpuModel.__module__}:_BlockingCpuModel"},
            )
        )
        self.model = None

    async def infer(self):
        await self.executor.wake_up()
        self.model = self.executor._model
        return await self.executor.infer(41)

    async def wait_until_entered(self):
        async with asyncio.timeout(10):
            while self.model is None or not self.model.entered.is_set():
                await asyncio.sleep(0.001)

    def state(self):
        return self.executor._inflight, self.model.finished.is_set(), self.model.closed

    def release(self):
        if self.model is not None:
            self.model.release.set()

    async def sleep(self):
        await self.executor.sleep()
        return self.executor._inflight, self.model.finished.is_set(), self.model.closed


def test_real_ray_cancellation_retains_cpu_model_until_inference_thread_exits():
    ray.init(num_cpus=2, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    worker = None
    try:
        worker = _CancellableCpuWorker.options(num_cpus=1, num_gpus=0).remote()
        ray.get(worker.__ray_ready__.remote(), timeout=60)
        inference = worker.infer.remote()
        ray.get(worker.wait_until_entered.remote(), timeout=30)
        ray.cancel(inference)
        assert not ray.wait([inference], timeout=0.1)[0]
        assert ray.get(worker.state.remote(), timeout=5) == (1, False, False)
        sleeping = worker.sleep.remote()
        assert not ray.wait([sleeping], timeout=0.1)[0]
        assert ray.get(worker.state.remote(), timeout=5) == (1, False, False)
        ray.get(worker.release.remote(), timeout=5)
        assert ray.get(sleeping, timeout=5) == (0, True, True)
        with pytest.raises(ray.exceptions.TaskCancelledError):
            ray.get(inference, timeout=5)
    finally:
        try:
            if worker is not None:
                ray.get(worker.release.remote(), timeout=5)
        finally:
            ray.shutdown()


async def reward_torch_cpu(reward_model, solution_image, ground_truth):
    if ground_truth in {"fail", "controlled-fail"}:
        raise ValueError("intentional scoring failure")
    return {
        "score": (output := await reward_model.infer(solution_image))["value"],
        "device": output["device"],
        "instance_id": output["instance_id"],
        "pid": os.getpid(),
        "cpus": ray.get_runtime_context().get_assigned_resources().get("CPU", 0),
        "gpus": ray.get_runtime_context().get_assigned_resources().get("GPU", 0),
    }


def reward_rule(**kwargs):
    return 0.25


class _RestartableRewardWorker(OmniRewardLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._delayed_started = asyncio.Event()
        self._delayed_finished = asyncio.Event()
        self._release_delay = asyncio.Event()
        self._release_failure = asyncio.Event()
        self._failure_seen = asyncio.Event()
        self._delayed_succeeded = False

    def worker_pid(self):
        return os.getpid()

    async def compute_score(self, data):
        ground_truth = data.non_tensor_batch["reward_model"][0]["ground_truth"]
        if ground_truth == "controlled-fail":
            await self._release_failure.wait()
        if ground_truth == "delay":
            self._delayed_started.set()
            await self._release_delay.wait()
        try:
            result = await super().compute_score(data)
            if ground_truth == "delay":
                self._delayed_succeeded = True
            return result
        except Exception:
            self._failure_seen.set()
            raise
        finally:
            if ground_truth == "delay":
                self._delayed_finished.set()

    async def wait_for_delayed_sample(self):
        await self._delayed_started.wait()

    async def wait_for_failure(self):
        await self._failure_seen.wait()

    def release_failure(self):
        self._release_failure.set()

    def release_delay(self):
        self._release_delay.set()

    async def delayed_sample_state(self):
        await self._delayed_finished.wait()
        executor = self.native_reward_executors["quality"]
        return self._delayed_succeeded, executor._model is None, executor._inflight


_CREATE_NATIVE_WORKERS = OmniRewardLoopManager._create_native_workers


def _native_workers_for_test(manager, config, specs, model_name, name_prefix, max_restarts):
    original_class = manager.reward_loop_workers_class
    manager.reward_loop_workers_class = ray.remote(max_restarts=max_restarts)(_RestartableRewardWorker)
    try:
        return _CREATE_NATIVE_WORKERS(manager, config, specs, model_name, name_prefix)
    finally:
        manager.reward_loop_workers_class = original_class


def _controlled_native_workers(manager, config, specs, model_name, name_prefix):
    return _native_workers_for_test(manager, config, specs, model_name, name_prefix, max_restarts=0)


def _restartable_native_workers(manager, config, specs, model_name, name_prefix):
    return _native_workers_for_test(manager, config, specs, model_name, name_prefix, max_restarts=1)


async def wait_for_restarted_worker(worker, previous_pid, timeout=120):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            pid = await asyncio.wait_for(worker.worker_pid.remote(), timeout=remaining)
            if pid != previous_pid:
                return pid
        except ray.exceptions.ActorUnavailableError:
            pass
        await asyncio.sleep(0.1)
    raise TimeoutError("CPU reward actor did not restart")


def _full_config(tmp_path, offload):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(tmp_path)
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer")
    config.actor_rollout_ref.model.tokenizer_path = str(tmp_path)
    config.reward.reward_model.enable = False
    config.reward.reward_manager.name = "MultiVisualRewardManager"
    config.reward.num_workers = 1
    config.reward.models = {
        "quality": {
            "backend": "native",
            "offload": offload,
            "placement": {"resource": "cpu", "num_replicas": 2, "cpus_per_worker": 1},
            "executor": {"model": f"{__name__}:_TorchCpuModel"},
        }
    }
    config.reward.reward_functions = {
        "quality": {
            "path": __file__,
            "name": "reward_torch_cpu",
            "weight": 0.5,
            "required": True,
        },
        "rule": {"path": __file__, "name": "reward_rule"},
    }
    return config


def _full_data():
    return DataProto.from_dict(
        tensors={"responses": torch.arange(1, 4, dtype=torch.uint8)[:, None, None, None].expand(-1, 3, 8, 8)},
        non_tensors={
            "data_source": ["test"] * 3,
            "reward_model": [{"ground_truth": "ok"}] * 3,
            "extra_info": [{}] * 3,
        },
    )


def test_real_ray_native_scorer_stats_follow_reward_without_mixing_workers(tmp_path):
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        config = _full_config(tmp_path, offload=True)
        config.reward.models["quality"]["executor"]["model"] = f"{__name__}:_StatsScorer"
        config.reward.reward_functions["quality"]["name"] = "reward_stats_cpu"
        manager = OmniRewardLoopManager(config)
        before = manager.get_native_scorer_stats()
        assert before["quality"] == [{}, {}], "stats reads must not load a scorer before its first wake"

        result = manager.compute_rm_score(_full_data())
        torch.testing.assert_close(result.batch["rm_scores"], torch.tensor([[0.75], [1.25], [1.75]]))
        after = manager.get_native_scorer_stats()
        snapshots = after["quality"]
        assert len(snapshots) == 2
        assert all(set(snapshot) == {"quality"} for snapshot in snapshots)
        # Static dispatch pads three input rows to four scorer requests across
        # two replicas; counters measure actual work, while outputs stay unpadded.
        counters = ("enqueued_requests", "accepted_requests", "batch_requests")
        for counter in counters:
            assert [snapshot["quality"][counter] for snapshot in snapshots] == [2, 2]
        assert all(snapshot["quality"]["failed_requests"] == 0 for snapshot in snapshots)
        assert "reward/quality/enqueued_requests" not in result.non_tensor_batch

        # offload=True sleeps the scorers after each call. The next phase wakes
        # them on the same manager while retaining each executor's counters.
        second_result = manager.compute_rm_score(_full_data())
        torch.testing.assert_close(second_result.batch["rm_scores"], result.batch["rm_scores"])
        second_snapshots = manager.get_native_scorer_stats()["quality"]
        assert len(second_snapshots) == 2
        assert all(set(snapshot) == {"quality"} for snapshot in second_snapshots)
        for counter in counters:
            assert [snapshot["quality"][counter] for snapshot in second_snapshots] == [4, 4]
            assert [
                current["quality"][counter] - previous["quality"][counter]
                for previous, current in zip(snapshots, second_snapshots, strict=True)
            ] == [2, 2]
        assert all(snapshot["quality"]["failed_requests"] == 0 for snapshot in second_snapshots)
        assert "reward/quality/enqueued_requests" not in second_result.non_tensor_batch
    finally:
        ray.shutdown()


@ray.remote
class _RealRayCpuWorker:
    def __init__(self, config, router_address, specs):
        self.config = config
        self.router_address = router_address
        self.specs = specs

    def placement(self):
        resources = ray.get_runtime_context().get_assigned_resources()
        return self.router_address is None, set(self.specs), resources.get("CPU", 0), resources.get("GPU", 0)

    def run_native_lifecycle(self):
        executor = NativeRewardExecutor(self.specs["quality"])

        async def run():
            await executor.wake_up()
            model = executor._model
            result = await executor.infer(41)
            await executor.sleep()
            return str(model.device), result, model.closed, executor._model is None

        return asyncio.run(run())


def test_cpu_native_workers_run_with_real_ray_cpu_resources():
    started_ray = not ray.is_initialized()
    if started_ray:
        ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        config = SimpleNamespace(reward=SimpleNamespace(num_workers=2))
        spec = RewardModelSpec(
            name="quality",
            backend="native",
            model_path="cpu-test",
            executor_config={"model": f"{_CpuModel.__module__}:_CpuModel"},
            device_type="cpu",
        )
        placement = parse_reward_model_config(
            "quality",
            {
                "backend": "native",
                "placement": {"resource": "cpu", "num_replicas": 2, "cpus_per_worker": 2},
                "executor": {"model": f"{_CpuModel.__module__}:_CpuModel"},
            },
        ).placement
        manager = object.__new__(OmniRewardLoopManager)
        manager.multi_reward_model_manager = SimpleNamespace(
            models={"quality": SimpleNamespace(placement=placement)},
            native_resource_pools={},
        )
        manager.reward_loop_workers_class = _RealRayCpuWorker
        workers = manager._create_native_workers(config, {"quality": spec}, "quality", "cpu_native_real_ray_test")
        assert ray.get([worker.placement.remote() for worker in workers]) == [
            (True, {"quality"}, 2, 0),
            (True, {"quality"}, 2, 0),
        ]
        assert ray.get([worker.run_native_lifecycle.remote() for worker in workers]) == [
            ("cpu", 42, True, True),
            ("cpu", 42, True, True),
        ]
    finally:
        if started_ray:
            ray.shutdown()


@pytest.mark.parametrize("offload", [True, False])
def test_full_cpu_reward_manager_scoring_and_real_actor_restart(tmp_path, monkeypatch, offload):
    monkeypatch.setattr(OmniRewardLoopManager, "_create_native_workers", _restartable_native_workers)
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        manager = OmniRewardLoopManager(_full_config(tmp_path, offload))
        data = _full_data()
        first = manager.compute_rm_score(data)
        second = manager.compute_rm_score(data)
        for result in [first, second]:
            torch.testing.assert_close(result.batch["rm_scores"], torch.tensor([[1.25], [1.75], [2.25]]))
            assert result.non_tensor_batch["reward/quality/device"].tolist() == ["cpu"] * 3
            assert result.non_tensor_batch["reward/quality/cpus"].tolist() == [1] * 3
            assert result.non_tensor_batch["reward/quality/gpus"].tolist() == [0] * 3
            assert "reward/quality/errors" not in result.non_tensor_batch
        first_ids = first.non_tensor_batch["reward/quality/instance_id"]
        second_ids = second.non_tensor_batch["reward/quality/instance_id"]
        assert (first_ids != second_ids).all() if offload else (first_ids == second_ids).all()

        worker = manager._reward_worker_groups["quality"][0]
        ray.kill(worker, no_restart=False)
        asyncio.run(wait_for_restarted_worker(worker, first.non_tensor_batch["reward/quality/pid"][0]))
        restarted = manager.compute_rm_score(data)
        torch.testing.assert_close(restarted.batch["rm_scores"], first.batch["rm_scores"])
        assert restarted.non_tensor_batch["reward/quality/pid"][0] != first.non_tensor_batch["reward/quality/pid"][0]

        failed_data = _full_data()
        failed_data.non_tensor_batch["reward_model"][0] = {"ground_truth": "fail"}
        with pytest.raises(ray.exceptions.RayTaskError, match="intentional scoring failure"):
            manager.compute_rm_score(failed_data)
        recovered = manager.compute_rm_score(data)
        torch.testing.assert_close(recovered.batch["rm_scores"], first.batch["rm_scores"])
    finally:
        ray.shutdown()


@pytest.mark.parametrize("separate_replica", [False, True])
def test_cpu_phase_failure_drains_accepted_samples_before_sleep(tmp_path, monkeypatch, separate_replica):
    monkeypatch.setattr(OmniRewardLoopManager, "_create_native_workers", _controlled_native_workers)
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        manager = OmniRewardLoopManager(_full_config(tmp_path, True))
        # Match the actor-restart startup budget before timing scoring-control signals.
        ray.get(
            [worker.__ray_ready__.remote() for workers in manager._reward_worker_groups.values() for worker in workers],
            timeout=120,
        )
        data = DataProto.concat([_full_data(), _full_data()[2:]])
        data.non_tensor_batch["reward_model"][0] = {"ground_truth": "controlled-fail"}
        data.non_tensor_batch["reward_model"][2 if separate_replica else 1] = {"ground_truth": "delay"}
        failing_worker, peer = manager._reward_worker_groups["quality"]
        delayed_worker = peer if separate_replica else failing_worker

        async def run():
            scoring = asyncio.create_task(manager.async_compute_rm_score(data))
            try:
                await asyncio.wait_for(delayed_worker.wait_for_delayed_sample.remote(), timeout=30)
                await failing_worker.release_failure.remote()
                await asyncio.wait_for(failing_worker.wait_for_failure.remote(), timeout=30)
                completed, _ = await asyncio.wait({scoring}, timeout=0.2)
            finally:
                releases = await asyncio.gather(
                    failing_worker.release_failure.remote(),
                    delayed_worker.release_delay.remote(),
                    return_exceptions=True,
                )
                result = (await asyncio.gather(scoring, return_exceptions=True))[0]
            for release in releases:
                if isinstance(release, BaseException):
                    raise release
            state = await delayed_worker.delayed_sample_state.remote()
            assert not completed, "The phase returned while an accepted sample was still waiting to infer"
            assert isinstance(result, ray.exceptions.RayTaskError)
            assert "intentional scoring failure" in str(result)
            assert state == (True, True, 0), "Accepted inference must finish successfully before model unloading"

        asyncio.run(run())
        recovered = manager.compute_rm_score(_full_data())
        torch.testing.assert_close(recovered.batch["rm_scores"], torch.tensor([[1.25], [1.75], [2.25]]))
    finally:
        ray.shutdown()


@pytest.mark.parametrize("confirm_release", [False, True], ids=["False", "release-aware-scoring-error"])
def test_cpu_phase_cancellation_drains_accepted_samples_before_sleep(tmp_path, monkeypatch, confirm_release):
    monkeypatch.setattr(OmniRewardLoopManager, "_create_native_workers", _controlled_native_workers)
    ray.init(num_cpus=4, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        manager = OmniRewardLoopManager(_full_config(tmp_path, True))
        # Match the actor-restart startup budget before timing scoring-control signals.
        ray.get(
            [worker.__ray_ready__.remote() for workers in manager._reward_worker_groups.values() for worker in workers],
            timeout=120,
        )
        data = _full_data()
        failing_worker, peer = manager._reward_worker_groups["quality"]
        if confirm_release:
            data = DataProto.concat([data, data[2:]])
            data.non_tensor_batch["reward_model"][0] = {"ground_truth": "controlled-fail"}
        data.non_tensor_batch["reward_model"][2 if confirm_release else 1] = {"ground_truth": "delay"}
        delayed_worker = peer if confirm_release else failing_worker

        async def run():
            releases = []
            options = {"on_release": lambda: releases.append("released")} if confirm_release else {}
            scoring = asyncio.create_task(manager.async_compute_rm_score(data, **options))
            try:
                await asyncio.wait_for(delayed_worker.wait_for_delayed_sample.remote(), timeout=30)
                if confirm_release:
                    await failing_worker.release_failure.remote()
                    await asyncio.wait_for(failing_worker.wait_for_failure.remote(), timeout=30)
                for _ in range(2):
                    scoring.cancel("caller cancelled")
                    checkpoint = asyncio.Event()
                    asyncio.get_running_loop().call_soon(checkpoint.set)
                    await checkpoint.wait()
                    assert not scoring.done(), "Cancellation returned before accepted RPCs completed"
                    assert not releases, "Release was acknowledged while an accepted RPC was still running"
            finally:
                if confirm_release:
                    await failing_worker.release_failure.remote()
                await delayed_worker.release_delay.remote()
                result = (await asyncio.gather(scoring, return_exceptions=True))[0]
            state = await delayed_worker.delayed_sample_state.remote()
            assert state == (True, True, 0)
            assert releases == (["released"] if confirm_release else [])
            if confirm_release:
                assert isinstance(result, BaseExceptionGroup)
                score_error, cancellation = result.exceptions
                assert isinstance(score_error, ray.exceptions.RayTaskError)
                assert "intentional scoring failure" in str(score_error)
                assert isinstance(cancellation, asyncio.CancelledError)
                assert cancellation.args == ("caller cancelled",)
            else:
                assert isinstance(result, asyncio.CancelledError)

        asyncio.run(run())
        recovered = manager.compute_rm_score(_full_data())
        torch.testing.assert_close(recovered.batch["rm_scores"], torch.tensor([[1.25], [1.75], [2.25]]))
    finally:
        ray.shutdown()


def test_cpu_rank_startup_rollback_and_replica_budget(monkeypatch):
    class Worker:
        def __init__(self, *args):
            if args[0] == "broken" and os.environ.get("RANK") == "1":
                raise RuntimeError("rank initialization failed")

        def status(self):
            return ray.get_runtime_context().get_assigned_resources()["CPU"]

        def ready(self):
            return self.status()

    monkeypatch.setattr(native_fsdp, "PickScoreFSDPRank", Worker)
    monkeypatch.setattr(reward_loop, "OmniFSDPRewardLoopWorker", Worker)
    cfg = fsdp_config()
    cfg.reward.reward_model.enable_resource_pool = False
    cfg.reward.models.pickscore.placement = {
        "resource": "cpu",
        "replica_groups": [[3, 1], [0, 2]],
        "cpus_per_worker": 2,
    }

    def make_manager():
        manager = object.__new__(reward_loop.OmniRewardLoopManager)
        manager.multi_reward_model_manager = MultiRewardModelManager(cfg)
        return manager

    manager = make_manager()
    model = parse_reward_model_config("pickscore", cfg.reward.models.pickscore)
    spec = manager.multi_reward_model_manager.reward_model_specs["pickscore"]

    @ray.remote(num_cpus=1)
    class Controller:
        def check_capacity(self):
            blocked = make_manager()
            with pytest.raises(ValueError, match="requires 10 CPUs.*only 9 CPUs are currently available"):
                blocked._create_fsdp_workers(cfg, spec, model)
            assert not blocked.multi_reward_model_manager.models["pickscore"].rank_workers

    def wait_for_cpus(expected):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if ray.available_resources().get("CPU", 0) == expected:
                return
            time.sleep(0.1)
        pytest.fail(f"Expected {expected} available CPUs, got {ray.available_resources()}")

    ray.init(address="local", num_cpus=11, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    try:
        broken = make_manager()
        with pytest.raises(ExceptionGroup) as failure:
            broken._create_fsdp_workers(cfg, spec, dataclasses.replace(model, model_path="broken"))
        assert isinstance(failure.value.exceptions[0], ray.exceptions.RayActorError)
        assert "rank initialization failed" in str(failure.value.exceptions[0])
        failed_ranks = broken.multi_reward_model_manager.models["pickscore"].rank_workers
        assert len(failed_ranks) == 2
        for rank in failed_ranks:
            with pytest.raises(ray.exceptions.ActorDiedError):
                ray.get(rank.__ray_ready__.remote(), timeout=10)
        group = placement_group([{"CPU": 1}])
        ray.get(group.ready(), timeout=30)
        controller = Controller.remote()
        ray.get(controller.__ray_ready__.remote(), timeout=30)
        wait_for_cpus(9)
        ray.get(controller.check_capacity.remote(), timeout=model.fsdp.timeout)
        ray.kill(controller)
        wait_for_cpus(10)
        facades = manager._create_fsdp_workers(cfg, spec, model)
        ranks = manager.multi_reward_model_manager.models["pickscore"].rank_workers
        assert ray.get([actor.status.remote() for actor in ranks], timeout=10) == [2, 2, 2, 2]
        assert ray.get([actor.ready.remote() for actor in facades], timeout=10) == [1, 1]
    finally:
        ray.shutdown()


def test_mixed_cpu_fsdp_rejects_before_starting_shared_workers(monkeypatch):
    cfg = fsdp_config()
    cfg.reward.reward_model.enable_resource_pool = False
    cfg.reward.models.pickscore.placement.resource = "cpu"
    cfg.reward.reward_functions.rule = {"path": "rule", "name": "score"}
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = cfg
    manager.multi_reward_model_manager = MultiRewardModelManager(cfg)

    def unexpected(*args):
        pytest.fail("Shared reward workers were submitted before checking CPU capacity")

    monkeypatch.setattr(manager, "_create_node_affinity_workers", unexpected)
    ray.init(address="local", num_cpus=3, num_gpus=0, include_dashboard=False, object_store_memory=128 * 1024**2)
    group = placement_group([{"CPU": 3}])
    ray.get(group.ready(), timeout=30)

    with pytest.raises(ValueError, match="requires 3 CPUs.*only 0 CPUs are currently available"):
        manager._init_reward_loop_workers()
