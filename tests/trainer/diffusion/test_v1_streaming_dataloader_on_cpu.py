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

import asyncio
import os
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf, open_dict
from verl.trainer.ppo.v1.streaming_dataloader import StreamingDataloader, StreamingDataloaderAsync
from verl.utils.tensor import tensordict_utils as tu

import verl_omni.trainer.data_actor_runtime_env as runtime_env_module
import verl_omni.trainer.diffusion.v1.streaming_dataloader as sd
from tests.utils.fake_transfer_queue import FakeTQClient
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.trainer.diffusion.v1.streaming_dataloader import (
    DiffusionStreamingDataloader,
    DiffusionStreamingDataloaderActor,
    DiffusionStreamingDataloaderAsync,
    DiffusionStreamingDataloaderAsyncActor,
    create_diffusion_streaming_dataloader_actor_cls,
    resolve_poll_interval,
)
from verl_omni.trainer.main_diffusion_v1 import DiffusionTaskRunnerV1


class _FakeTransferQueue:
    def __init__(self, items):
        self.items = {"train": items, "val": {}}
        self._next_prompt_index = 0

    def kv_list(self):
        return deepcopy(self.items)

    def kv_clear(self, *, partition_id, keys):
        for key in keys:
            self.items.setdefault(partition_id, {}).pop(key, None)

    def add_group(
        self,
        uid: str,
        *,
        status: str,
        trajectories: int,
        global_steps: int = 1,
    ):
        prompt_index = self._next_prompt_index
        self._next_prompt_index += 1
        self.items["train"][uid] = {"is_prompt": True, "status": status, "global_steps": global_steps}
        for session_id in range(trajectories):
            self.items["train"][f"{uid}_{session_id}_0"] = {
                "is_prompt": False,
                "global_steps": global_steps,
                "seq_len": 1,
                "gen_batch_seq": 0,
                "prompt_index": prompt_index,
            }


def _make_config(
    *,
    drop_incomplete_groups: bool,
    trainer_mode: str = "sync",
    max_refill_rounds: int = 3,
    train_batch_size: int = 3,
    request_timeout_s: float | None = None,
    sync_refill_failed_groups: bool = False,
):
    mode_config = {"parameter_sync_step": 1}
    if request_timeout_s is not None:
        mode_config["request_timeout_s"] = request_timeout_s
    return OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "reward": {},
            "algorithm": {},
            "trainer": {
                "v1": {
                    "trainer_mode": trainer_mode,
                    trainer_mode: mode_config,
                    "sampler": {
                        "max_off_policy_threshold": 8,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                        "drop_incomplete_groups": drop_incomplete_groups,
                        "sync_refill_failed_groups": sync_refill_failed_groups,
                        "max_incomplete_group_refill_rounds": max_refill_rounds,
                    },
                }
            },
        }
    )


def _streaming_config():
    return OmegaConf.create(
        {
            "transfer_queue": {"enable": True},
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "reward": {
                "streaming": {"enabled": True},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )


def _make_actor(
    *,
    refill=None,
    drop_incomplete_groups: bool = True,
    max_refill_rounds: int = 3,
    train_batch_size: int = 3,
    trainer_mode: str = "sync",
    request_timeout_s: float | None = None,
    sync_refill_failed_groups: bool = False,
):
    """Build a diffusion data actor without a dataset; the test's ``refill`` replaces prompt dispatch."""
    cls = DiffusionStreamingDataloader if trainer_mode == "sync" else DiffusionStreamingDataloaderAsync
    actor = cls.__new__(cls)
    actor.config = _make_config(
        drop_incomplete_groups=drop_incomplete_groups,
        trainer_mode=trainer_mode,
        max_refill_rounds=max_refill_rounds,
        train_batch_size=train_batch_size,
        request_timeout_s=request_timeout_s,
        sync_refill_failed_groups=sync_refill_failed_groups,
    )
    actor.trainer_mode = trainer_mode
    actor.global_steps = 1
    actor.train_batch_size = train_batch_size
    actor.gen_batch_size = 1
    if trainer_mode != "sync":
        actor.config.actor_rollout_ref = {"rollout": {"n": 2}}
    actor._sample_refill_deadline = None
    actor._init_replay_state(
        max_off_policy_threshold=8,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=1e-6,
    )
    actor._init_refill_policy()
    if refill is not None:
        actor._refill_exact = refill
    return actor


def _patch_transfer_queue(monkeypatch, fake_tq):
    monkeypatch.setattr(tq, "kv_list", fake_tq.kv_list)
    monkeypatch.setattr(tq, "kv_clear", fake_tq.kv_clear)


def _sample(actor, batch_size, partition_id="train"):
    return asyncio.run(actor._execute_sample(1, batch_size, partition_id, None))


def _uids(batch):
    return {key.rsplit("_", 2)[0] for key in batch.keys}


def test_sample_evicts_partial_failure_and_refills_exact_prompt_count(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("finished", status="finished", trajectories=2)
    fake_tq.add_group("partial", status="failure", trajectories=1)
    _patch_transfer_queue(monkeypatch, fake_tq)

    # Without the policy the upstream sync loop samples the partial group as-is.
    batch, metrics, _ = _sample(_make_actor(drop_incomplete_groups=False, refill=lambda n: n), batch_size=2)
    assert _uids(batch) == {"finished", "partial"}
    assert len(batch.keys) == 3
    assert metrics == {}

    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("finished", status="finished", trajectories=2)
    fake_tq.add_group("partial", status="failure", trajectories=1)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        fake_tq.add_group("replacement", status="finished", trajectories=2)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    batch, metrics, _ = _sample(_make_actor(refill=refill, train_batch_size=2), batch_size=2)

    assert refill_calls == [2, 1]
    assert _uids(batch) == {"finished", "replacement"}
    assert "partial" not in fake_tq.items["train"]
    assert "partial_0_0" not in fake_tq.items["train"]
    assert metrics == {
        "training/rollout_failure/evicted_samples": 1,
        "training/rollout_failure/evicted_groups": 1,
        "training/rollout_failure/evicted_trajectories": 1,
        "training/rollout_failure/refilled_prompts": 1,
        "training/rollout_failure/refill_rounds": 1,
    }


def test_sample_refills_multiple_failed_groups_in_one_exact_call(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("finished", status="finished", trajectories=1)
    fake_tq.add_group("failed-a", status="failure", trajectories=0)
    fake_tq.add_group("failed-b", status="failure", trajectories=1)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        for index in range(num_prompts):
            fake_tq.add_group(f"replacement-{index}", status="finished", trajectories=1)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    batch, metrics, _ = _sample(_make_actor(refill=refill, train_batch_size=3), batch_size=3)

    assert refill_calls == [3, 2]
    assert len(_uids(batch)) == 3
    assert metrics["training/rollout_failure/evicted_groups"] == 2
    assert metrics["training/rollout_failure/refilled_prompts"] == 2


def test_sample_stops_after_bounded_failed_refill_rounds(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed-initial", status="failure", trajectories=0)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        if len(refill_calls) == 1:
            return num_prompts  # the sample's own on-demand dispatch finds the failed group already queued
        fake_tq.add_group(f"failed-refill-{len(refill_calls)}", status="failure", trajectories=0)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    actor = _make_actor(refill=refill, max_refill_rounds=2, train_batch_size=1)

    with pytest.raises(RuntimeError, match="Exceeded max_incomplete_group_refill_rounds=2"):
        _sample(actor, batch_size=1)

    assert refill_calls == [1, 1, 1]


def test_sample_replaces_every_failed_group_before_selection(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("old-finished", status="finished", trajectories=1, global_steps=0)
    fake_tq.add_group("new-failed", status="failure", trajectories=0, global_steps=1)
    refill_calls = []
    _patch_transfer_queue(monkeypatch, fake_tq)

    batch, metrics, _ = _sample(_make_actor(refill=lambda n: refill_calls.append(n), train_batch_size=1), batch_size=1)

    assert batch.keys == ["old-finished_0_0"]
    # The sync loop evicts failed groups before selection and replaces each one, selected or not.
    assert metrics["training/rollout_failure/evicted_groups"] == 1
    assert refill_calls == [1, 1]
    assert "new-failed" not in fake_tq.items["train"]


def test_validation_preserves_upstream_failure_sampling(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed", status="failure", trajectories=1)
    fake_tq.items["val"] = fake_tq.items.pop("train")
    _patch_transfer_queue(monkeypatch, fake_tq)
    refill_calls = []

    batch, metrics, _ = _sample(
        _make_actor(refill=lambda n: refill_calls.append(n), train_batch_size=1), batch_size=1, partition_id="val"
    )

    assert _uids(batch) == {"failed"}
    assert metrics == {}
    assert refill_calls == []


@pytest.mark.parametrize("late_failure", [False, True])
def test_reclaim_samples_the_post_eviction_inventory(monkeypatch, late_failure):
    queue = _FakeTransferQueue({})
    queue.add_group("ready", status="finished", trajectories=2, global_steps=2)
    if late_failure:
        queue.add_group("failed", status="failure", trajectories=1)
        queue.add_group("older", status="running", trajectories=2, global_steps=1)
    _patch_transfer_queue(monkeypatch, queue)
    snapshots = []

    def list_groups():
        if late_failure and len(snapshots) == 1:
            queue.items["train"]["older"]["status"] = "finished"
        snapshots.append(set(queue.items["train"]))
        return queue.kv_list()

    monkeypatch.setattr(tq, "kv_list", list_groups)
    actor = _make_actor(trainer_mode="separate_async", drop_incomplete_groups=False)
    batch, metrics, _ = asyncio.run(actor.sample_after_reclaim(2, 1))
    assert _uids(batch) == {"older" if late_failure else "ready"}
    assert len(snapshots) == (2 if late_failure else 1)
    assert "failed" not in snapshots[-1]
    assert metrics.get("training/rollout_failure/evicted_samples", 0) == int(late_failure)


def test_colocate_refill_deadline_bounds_persistent_refill(monkeypatch):
    actor = _make_actor(trainer_mode="colocate_async", drop_incomplete_groups=False, request_timeout_s=1)
    actor.config.actor_rollout_ref = {"rollout": {"n": 2}}
    submitted = []

    def dispatch(batch, partition_id):
        submitted.append(len(batch))
        return len(batch)

    actor._next_train_batch = lambda num_prompts: [0] * num_prompts
    actor._submit_batch_to_rollout = dispatch
    assert actor.config.trainer.v1.colocate_async.request_timeout_s == 1
    actor._sample_refill_deadline = 0.0
    with pytest.raises(TimeoutError, match="refill deadline"):
        DiffusionStreamingDataloaderAsync._refill_exact(actor, 1)
    assert submitted == []

    actor._sample_refill_deadline = None
    assert DiffusionStreamingDataloaderAsync._refill_exact(actor, 1) == 1
    assert submitted == [1]


@pytest.mark.parametrize(
    ("trainer_mode", "expected_cls", "verl_cls"),
    [
        ("sync", DiffusionStreamingDataloaderActor, StreamingDataloader),
        ("separate_async", DiffusionStreamingDataloaderAsyncActor, StreamingDataloaderAsync),
        ("colocate_async", DiffusionStreamingDataloaderAsyncActor, StreamingDataloaderAsync),
    ],
)
def test_actor_factory_selects_mode_class(trainer_mode, expected_cls, verl_cls):
    config = _make_config(drop_incomplete_groups=False, trainer_mode=trainer_mode)
    actor_cls = create_diffusion_streaming_dataloader_actor_cls(config)
    assert actor_cls is expected_cls
    modified = actor_cls.__ray_metadata__.modified_class
    assert issubclass(modified, verl_cls)
    assert issubclass(modified, DiffusionStreamingDataloader | DiffusionStreamingDataloaderAsync)


def test_actor_factory_selects_by_mode_only():
    config = _make_config(drop_incomplete_groups=True)
    config.trainer.v1.trainer_mode = "sync"
    assert create_diffusion_streaming_dataloader_actor_cls(config) is DiffusionStreamingDataloaderActor
    config.trainer.v1.trainer_mode = "colocate_async"
    assert create_diffusion_streaming_dataloader_actor_cls(config) is DiffusionStreamingDataloaderAsyncActor


@pytest.mark.parametrize(
    ("trainer_mode", "expected_poll_interval"),
    [("sync", 0.05), ("colocate_async", 0.05), ("separate_async", 2.0)],
)
def test_poll_interval_defaults_by_mode(trainer_mode, expected_poll_interval):
    assert resolve_poll_interval(trainer_mode, None) == expected_poll_interval


def test_poll_interval_respects_explicit_value():
    assert resolve_poll_interval("sync", 0.5) == 0.5
    assert resolve_poll_interval("separate_async", 0.1) == 0.1


def test_factory_rejects_non_sync_policy_and_invalid_round_limit():
    with pytest.raises(ValueError, match="only supported with trainer_mode='sync'"):
        _make_actor(trainer_mode="separate_async")
    with pytest.raises(ValueError, match="must be a positive integer"):
        _make_actor(max_refill_rounds=0)


def _streaming_config():
    return OmegaConf.create(
        {
            "transfer_queue": {"enable": True},
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "reward": {
                "streaming": {"enabled": True},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )


@pytest.mark.parametrize("partition_id", ["train", "val"])
@pytest.mark.parametrize("empty", [False, True])
def test_streaming_contract_failure_overrides_sample_or_empty_error(monkeypatch, partition_id, empty):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed", status="failure", trajectories=1 if not empty else 0)
    if partition_id == "val":
        fake_tq.items["val"] = fake_tq.items.pop("train")
    _patch_transfer_queue(monkeypatch, fake_tq)
    actor = _make_actor(refill=lambda n: n, drop_incomplete_groups=False, train_batch_size=1)
    actor.config.reward = _streaming_config().reward
    actor.config.trainer.use_v1 = True

    def check():
        raise ArtifactContractError("preview artifact is absent")

    actor.agent_loop_manager = SimpleNamespace(raise_if_reward_failed=check)
    with pytest.raises(ArtifactContractError, match="preview artifact is absent"):
        asyncio.run(actor.sample(1, 1, partition_id))


def test_runner_spawns_the_data_actor_with_the_runtime_env(monkeypatch):
    seen = {}
    node = SimpleNamespace(get_node_id=lambda: "a1" * 28)  # ray.NodeID.from_hex validates the hex length

    class _FakeActor:
        @staticmethod
        def options(**kwargs):
            seen["options"] = kwargs
            return _FakeActor

        @staticmethod
        def remote(**kwargs):
            seen["remote"] = kwargs
            return "actor"

    runner_cls = DiffusionTaskRunnerV1.__ray_metadata__.modified_class
    runner = runner_cls.__new__(runner_cls)
    runner.config = _make_config(drop_incomplete_groups=False)
    runner.trainer = SimpleNamespace(tokenizer="tok", processor=None)
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.ray.get_runtime_context", lambda: node)
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.streaming_dataloader.create_diffusion_streaming_dataloader_actor_cls",
        lambda config: _FakeActor,
    )
    monkeypatch.setenv("PYTHONPATH", "/ahead")
    monkeypatch.setattr(runtime_env_module, "HF_MODULES_CACHE", "/modules_root")

    runner.init_streaming_dataloader()

    # The pickled tokenizer/processor must stay importable in the fresh actor.
    assert runner.streaming_dataloader == "actor"
    assert seen["options"]["runtime_env"] == {"env_vars": {"PYTHONPATH": f"/ahead{os.pathsep}/modules_root"}}
    assert seen["remote"] == {"config": runner.config, "tokenizer": "tok", "processor": None}


@pytest.mark.parametrize("failure", [None, "init", "fit", "shutdown"])
def test_runner_failure_orders_streaming_shutdown(monkeypatch, failure):
    events = []

    def phase(name):
        events.append(name)
        if failure == name:
            raise ValueError(name)

    async def close_models():
        phase("models")

    trainer = SimpleNamespace(
        init_tokenizer=lambda: None,
        init=lambda **kwargs: phase("init"),
        fit=lambda **kwargs: phase("fit"),
        reward_loop_manager=SimpleNamespace(
            multi_reward_model_manager=SimpleNamespace(close_native_models=close_models)
        ),
        tokenizer=None,
        processor=None,
    )
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.available_physical_cores", lambda: 2)
    runner = DiffusionTaskRunnerV1.__ray_metadata__.modified_class()
    runner.streaming_dataloader = SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: "shutdown"))
    monkeypatch.setattr(runner, "init_streaming_dataloader", lambda: None)
    monkeypatch.setattr("verl_omni.trainer.diffusion.v1.get_diffusion_trainer_cls", lambda mode: lambda config: trainer)
    # A failing shutdown RPC is logged by the runner, never raised; the actor is still killed.
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.ray.get", lambda refs, **kwargs: phase("shutdown"))
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.ray.kill", lambda handle: phase("kill"))
    monkeypatch.setattr(tq, "init", lambda _: phase("tq_init"))
    monkeypatch.setattr(tq, "close", lambda: phase("tq_close"))

    if failure in {"init", "fit"}:
        with pytest.raises(ValueError, match=failure):
            runner.run(_streaming_config())
    else:
        runner.run(_streaming_config())
    expected = ["tq_init", "init"]
    if failure != "init":
        expected.append("fit")
    expected += ["shutdown", "kill", "models", "tq_close"]
    assert events == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("media_failure", [False, True])
async def test_required_engine_failure_prevents_prompt_replacement(monkeypatch, media_failure):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("broken", step=1)
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.background_tasks = set()
    worker._closing = False
    worker._fatal_reward_error = None
    worker._unresolved_publications = {}
    worker._orphaned_rows = set()
    worker.rollout_config = SimpleNamespace(n=2)
    worker.config = OmegaConf.create(
        {
            "algorithm": {},
            "trainer": {"v1": {"trainer_mode": "sync", "sampler": {"drop_incomplete_groups": True}}},
        }
    )
    worker.async_reward_client = SimpleNamespace(
        requires_drain=True, compute_score=AsyncMock(side_effect=RuntimeError("Required sub-reward 'ocr' failed"))
    )

    async def run(params, *, session_id, **kwargs):
        if session_id == 1:
            if media_failure:
                raise ArtifactContractError("missing preview")
            return SimpleNamespace(reward_score=1.0)
        output = SimpleNamespace(reward_score=None, num_turns=1, extra_fields={})
        await worker._compute_score(output, torch.ones(1, 2), torch.zeros(1, 3, 2, 2), {})

    worker._run_agent_loop = run
    worker._write_trajectories_to_tq = AsyncMock()
    await worker._run_prompt({"uid": "broken"}, {}, {"validate": False}, 0)
    assert fake_tq.tags()["broken"]["status"] == "failure"

    # The data actor refuses to replace the failed group while the fatal error is pending.
    actor = _make_actor(train_batch_size=1)
    actor.config.trainer.use_v1 = True
    actor.config.reward = _streaming_config().reward
    actor.config.reward.models = {"ocr": {"backend": "engine", "offload": False, "rollout": {"name": "vllm"}}}
    actor.agent_loop_manager = worker
    monkeypatch.setattr(
        StreamingDataloader, "_refill_exact", lambda self, num_prompts: pytest.fail("unexpected replacement")
    )
    error, message = (ArtifactContractError, "missing preview") if media_failure else (RuntimeError, "ocr")
    with pytest.raises(error, match=message):
        await actor._execute_sample(1, 1, "train", None)
    worker._write_trajectories_to_tq.assert_not_awaited()
    assert list(fake_tq.tags()) == ["broken"]


def test_upstream_skip_config_strips_the_v0_rollout_keys():
    from omegaconf.errors import ConfigKeyError
    from verl.trainer.utils.skip import SkipManager

    from verl_omni.trainer.utils.skip.manager import upstream_skip_config

    cfg = _make_config(drop_incomplete_groups=False)
    cfg.trainer.use_v1 = True
    cfg.skip = {
        "rollout": {"enable": False, "steps": []},
        "rollout_tq": {"enable": False},
        "async_rollout": {"enable": False},
    }
    # verl's strict schema rejects the V0 keys the diffusion config still carries.
    with pytest.raises(ConfigKeyError, match="rollout"):
        SkipManager.init(cfg)
    SkipManager.init(upstream_skip_config(cfg))
    assert SkipManager.config.rollout_tq is not None
    assert not hasattr(SkipManager.config, "rollout")
    # The actor keeps the full config for its own readers; only the copy handed to verl loses the keys.
    assert "rollout" in cfg.skip and "async_rollout" in cfg.skip
    assert cfg.skip.rollout_tq.enable is False


@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async"])
def test_data_actors_hand_verl_the_skip_block_without_the_v0_rollout_keys(monkeypatch, trainer_mode):
    cls = DiffusionStreamingDataloader if trainer_mode == "sync" else DiffusionStreamingDataloaderAsync
    received = {}

    class _Stop(BaseException):
        pass

    def verl_init(self, *, config, **kwargs):
        received["config"] = config
        raise _Stop

    monkeypatch.setattr(StreamingDataloader, "__init__", verl_init)
    monkeypatch.setattr(StreamingDataloaderAsync, "__init__", verl_init)
    config = _make_config(drop_incomplete_groups=False, trainer_mode=trainer_mode)
    with open_dict(config):
        config.skip = {"rollout": {"enable": False}, "rollout_tq": {"enable": False}}
    with pytest.raises(_Stop):
        cls(config=config, tokenizer=None, processor=None)
    assert "rollout" not in received["config"].skip
    assert "rollout_tq" in received["config"].skip


@pytest.mark.parametrize("sync_refill_failed_groups", [True, False], ids=["per-group", "whole-batch"])
def test_sync_refill_of_failed_groups_dispatches_single_prompt_generation_batches(sync_refill_failed_groups):
    """``sync_refill_failed_groups`` replaces single failed groups, so one generation batch holds one prompt."""
    actor = _make_actor(
        sync_refill_failed_groups=sync_refill_failed_groups, drop_incomplete_groups=False, train_batch_size=4
    )
    actor.config.actor_rollout_ref = {"rollout": {}}
    actor.gen_batch_size = actor._generation_batch_size()
    actor._fetch_one_gen_batch = lambda: tu.get_tensordict({"raw_prompt": torch.zeros(1, 1)})
    dispatched = []
    actor._submit_batch_to_rollout = lambda batch, partition_id: dispatched.append(len(batch)) or len(batch)

    assert actor.gen_batch_size == (1 if sync_refill_failed_groups else 4)
    if sync_refill_failed_groups:
        assert actor._refill_exact(1) == 1  # one failed group out of a four-prompt batch
        assert dispatched == [1]
    else:
        with pytest.raises(ValueError, match="must be a positive multiple of gen_batch_size"):
            actor._refill_exact(1)
        assert dispatched == []


def _shutdown_actor(monkeypatch, *, manager_fqn, worker_cls, streaming):
    actor = DiffusionStreamingDataloader.__new__(DiffusionStreamingDataloader)
    actor.config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"agent": {"agent_loop_manager_class": manager_fqn}}}}
    )
    closed = []
    worker = SimpleNamespace(close=SimpleNamespace(remote=lambda: closed.append("close") or "close-ref"))
    worker.close_reward_streaming = SimpleNamespace(remote=lambda: closed.append("reward") or "reward-ref")
    actor.agent_loop_manager = SimpleNamespace(agent_loop_workers=[worker], agent_loop_workers_class=worker_cls)
    waited = []
    monkeypatch.setattr(sd, "named_streaming_enabled", lambda _config: streaming)
    monkeypatch.setattr(
        sd, "wait_for_agent_rpcs", lambda requests, timeout=None: waited.append((list(requests), timeout))
    )
    monkeypatch.setattr(sd.StreamingDataloader, "shutdown", lambda self: closed.append("base"))
    actor.shutdown()
    return closed, waited


@pytest.mark.parametrize(
    ("manager_fqn", "worker_cls", "expected"),
    [
        (None, SimpleNamespace(), "close-ref"),
        ("custom.Manager", SimpleNamespace(close=lambda self: None), "close-ref"),
        ("custom.Manager", SimpleNamespace(), None),
    ],
    ids=["default-manager", "custom-with-close", "custom-without-close"],
)
def test_shutdown_closes_agent_loop_workers_only_when_they_define_close(monkeypatch, manager_fqn, worker_cls, expected):
    closed, waited = _shutdown_actor(monkeypatch, manager_fqn=manager_fqn, worker_cls=worker_cls, streaming=False)

    assert closed == (["close", "base"] if expected else ["base"])
    assert waited == ([(["close-ref"], 30)] if expected else [])


def test_shutdown_closes_reward_streaming_instead_under_named_streaming(monkeypatch):
    closed, waited = _shutdown_actor(monkeypatch, manager_fqn=None, worker_cls=SimpleNamespace(), streaming=True)

    assert closed == ["reward", "base"]
    assert waited == [(["reward-ref"], None)]
