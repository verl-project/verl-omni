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
"""Real TransferQueue recovery and named-media integration checks for L2 smoke."""

import asyncio
import json
import os
import uuid
from types import SimpleNamespace

import pytest
import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl.utils import tensordict_utils as tu

from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import MediaArtifact, MediaSpec, artifact_fields
from verl_omni.reward_loop.reward_manager.visual import _reward_extra_info
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync


@pytest.fixture(scope="module")
def initialized_tq():
    """Own a bounded GPU-free Ray cluster and close its queue after the module."""
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(
            address="local",
            num_gpus=0,
            num_cpus=4,
            object_store_memory=128 * 1024**2,
            include_dashboard=False,
            runtime_env={"env_vars": {"PYTHONHASHSEED": "0"}},
        )
    tq.init(OmegaConf.create({"backend": {"SimpleStorage": {"num_data_storage_units": 2}}}))
    try:
        yield
    finally:
        tq.close()
        if owns_ray:
            ray.shutdown()


def test_typed_empty_pool_survives_ray_and_recovers(initialized_tq):
    from verl_omni.workers.rollout.diffusion_llm_server import (
        DiffusionWholeSampleRetryLLMServerClient,
        PausableRequestLoadBalancer,
        RolloutPoolUnavailable,
    )
    from verl_omni.workers.rollout.replica import DiffusionLLMServerManager

    manager = object.__new__(DiffusionLLMServerManager)
    manager._load_balancer_cls = PausableRequestLoadBalancer
    manager.rollout_config = OmegaConf.create({"full_determinism": True})
    manager.server_addresses = manager.server_handles = []
    asyncio.run(manager._init_global_load_balancer())
    router = manager.global_load_balancer

    async def run():
        with pytest.raises(RolloutPoolUnavailable):
            await router.acquire_server.remote("request")
        client = DiffusionWholeSampleRetryLLMServerClient(
            OmegaConf.create({}), router, only_hybrid=True, retry_wait_s=0.01, request_timeout_s=0.1
        )
        await router.add_servers.remote({"server": "handle"})
        assert await client._acquire_server("request") == ("server", "handle")
        await router.remove_servers.remote(["server"])
        with pytest.raises(TimeoutError):
            await client.generate("request", prompt_ids=[1], sampling_params={})

    try:
        asyncio.run(run())
    finally:
        ray.kill(router)


def test_preinitialized_ray_forwards_transfer_queue_environment(initialized_tq, tmp_path, monkeypatch):
    """An existing Ray job passes the required TransferQueue flag to runner descendants."""
    from verl_omni.trainer.main_diffusion_v1 import run_diffusion_v1

    keys = ("TRANSFER_QUEUE_ENABLE", "OMP_NUM_THREADS")
    monkeypatch.setenv("TRANSFER_QUEUE_ENABLE", "0")

    @ray.remote(num_cpus=0)
    class EnvironmentRunner:
        def run(self, config):
            @ray.remote(num_cpus=0)
            def environment():
                return {key: os.environ.get(key) for key in keys}

            result = {
                "runner": {key: os.environ.get(key) for key in keys},
                "child": ray.get(environment.remote()),
            }
            (tmp_path / "environment.json").write_text(json.dumps(result))

    config = OmegaConf.create(
        {
            "trainer": {"logger": []},
            "transfer_queue": {"enable": False},
            "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"OMP_NUM_THREADS": "2"}}}},
        }
    )
    run_diffusion_v1(config, task_runner_class=EnvironmentRunner)
    expected = {"TRANSFER_QUEUE_ENABLE": "1", "OMP_NUM_THREADS": "2"}
    assert json.loads((tmp_path / "environment.json").read_text()) == {"runner": expected, "child": expected}


def test_transfer_queue_checkpoint_roundtrip_and_reissue(initialized_tq, tmp_path, monkeypatch):
    """Round-trip rows through a real TQ checkpoint, then verify reissue cleanup and restored metadata."""
    partition_id = f"test-{uuid.uuid4().hex}"
    pending, finished = uuid.uuid4().hex, uuid.uuid4().hex
    prompt_batch = tu.get_tensordict(
        {
            "uid": [pending, finished],
            "raw_prompt": ["pending prompt", "finished prompt"],
            "index": torch.tensor([0, 0]),
            "gen_batch_seq": torch.tensor([0, 1]),
            "rollout_seed_index": torch.tensor([4, 5]),
        }
    )
    tq.kv_batch_put(
        keys=[pending, finished],
        partition_id=partition_id,
        fields=prompt_batch,
        tags=[
            {"is_prompt": True, "status": "running", "global_steps": 3},
            {"is_prompt": True, "status": "finished", "global_steps": 3},
        ],
    )
    pending_trajectory = f"{pending}_0_0"
    finished_trajectory = f"{finished}_0_0"
    consumed_trajectory = f"{uuid.uuid4().hex}_0_0"
    for key in (pending_trajectory, consumed_trajectory):
        tq.kv_put(
            key=key,
            partition_id=partition_id,
            fields={"input_ids": torch.tensor([1, 2, 3])},
            tag={"is_prompt": False, "global_steps": 3},
        )

    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    outputs = []
    for session, value in enumerate((41, 179)):
        latent = MediaArtifact(
            MediaSpec("image", "latent", "CHW"),
            torch.full((16, 2, 2), float(value)),
            context=f"request={finished}, session={session}",
        )
        fields = artifact_fields({"image_latent": latent}, "image_latent", None)
        fields.update(
            global_steps=3 + session,
            reward_extra_info={"ocr": value / 255},
            rollout_retries=session,
            rollout_retry_wait_s=session * 0.25,
        )
        outputs.append(
            (
                session,
                SimpleNamespace(
                    prompt_ids=torch.tensor([[value]]),
                    response_diffusion_output=latent.data.unsqueeze(0),
                    response_logprobs=None,
                    reward_score=float(value),
                    num_turns=1,
                    extra_fields={k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in fields.items()},
                ),
            )
        )
    real_async_put = tq.async_kv_batch_put

    async def put_in_partition(**kwargs):
        await real_async_put(**{**kwargs, "partition_id": partition_id})

    with monkeypatch.context() as patch:
        patch.setattr(tq, "async_kv_batch_put", put_in_partition)
        asyncio.run(
            worker._write_trajectories_to_tq(
                outputs,
                uid=finished,
                trajectory={"step": 3},
                validate=False,
                index=int(prompt_batch["index"][1]),
                gen_batch_seq=int(prompt_batch["gen_batch_seq"][1]),
            )
        )

    checkpoint_dir = tmp_path / "transfer_queue"
    tq.save_checkpoint(checkpoint_dir, metadata={"global_steps": 3})
    tq.kv_clear(keys=list(tq.kv_list(partition_id)[partition_id]), partition_id=partition_id)
    tq.load_checkpoint(checkpoint_dir)
    restored = tq.kv_list(partition_id)[partition_id]
    for session in range(2):
        assert restored[f"{finished}_{session}_0"]["rollout_retries"] == session
        assert restored[f"{finished}_{session}_0"]["rollout_retry_wait_s"] == session * 0.25

    submitted = []
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1ColocateAsync)
    trainer.trainer_mode = "colocate_async"
    trainer.global_steps = 4
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"seed": 7}}, "trainer": {}})
    trainer._rollout_seed_step = None
    trainer._rollout_seed_next_index = 0
    trainer.agent_loop_manager = SimpleNamespace(generate_sequences=submitted.append)
    try:
        assert trainer._reissue_inflight_prompts(partition_id) == 1
        items = tq.kv_list(partition_id)[partition_id]
        assert items[pending]["status"] == "pending" and items[finished]["status"] == "finished"
        assert pending_trajectory not in items and consumed_trajectory not in items
        assert finished_trajectory in items
        persisted = tq.kv_batch_get(keys=[pending], partition_id=partition_id)
        for batch in (submitted[0], persisted):
            assert list(batch["uid"]) == [pending] and list(batch["raw_prompt"]) == ["pending prompt"]
            assert int(batch["rollout_seed_index"][0]) == 0
        assert submitted[0]["rollout_seed"] == 7 + 4 - 1
        assert "rollout_seed" not in persisted.keys()
        assert int(submitted[0]["global_steps"]) == 4

        # Read in reverse session order; tensors, declarations and row metadata stay aligned.
        keys = [f"{finished}_1_0", finished_trajectory]
        meta = KVBatchMeta(partition_id=partition_id, keys=keys, tags=[items[k] for k in keys])
        data = tq_utils.diffusion_tq_batch_to_dataproto(meta)
        assert data.non_tensor_batch["preview_artifact"].tolist() == [None, None]
        assert data.non_tensor_batch["min_global_steps"].tolist() == [3, 4]
        assert data.non_tensor_batch["max_global_steps"].tolist() == [3, 4]
        for row, value, session in zip(data, (41, 179), (0, 1), strict=True):
            extra = _reward_extra_info(row)
            assert extra["media_artifact_context"] == f"request={finished}, session={session}"
            assert row.non_tensor_batch["reward_extra_info"]["ocr"] == pytest.approx(value / 255)
            assert "preview_artifact" in extra and extra["preview_artifact"] is None
            assert torch.all(extra["media_artifacts"]["image_latent"].data == value)
            assert torch.all(row.batch["responses"] == value)
    finally:
        tq.kv_clear(keys=list(tq.kv_list(partition_id)[partition_id]), partition_id=partition_id)


def test_sealed_publication_cross_worker_retry_and_empty_val_on_real_tq(initialized_tq):
    from types import MethodType

    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics

    from verl_omni.agent_loop.diffusion_agent_loop import _InternalDiffusionAgentLoopOutput
    from verl_omni.utils.tq_publication import SealedReplayBufferAsync

    empty = tq_utils.diffusion_tq_batch_to_dataproto(KVBatchMeta(partition_id="val", keys=[], tags=[]))
    assert len(empty) == 0

    uid = uuid.uuid4().hex
    worker_cls = DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class

    def build_worker(mode: str, fn, *, named: bool = False):
        w = object.__new__(worker_cls)
        w.background_tasks = set()
        w._fatal_reward_error = None
        w._attempted_prompts = None
        w.rollout_config = SimpleNamespace(n=2, val_kwargs=SimpleNamespace(n=2, seed=0))
        w.async_reward_client = SimpleNamespace(requires_drain=True) if named else None
        w.config = OmegaConf.create(
            {"trainer": {"v1": {"trainer_mode": mode, "sampler": {"drop_incomplete_groups": False}}}}
        )
        w._run_agent_loop = MethodType(fn, w)
        return w

    async def partial_with_reward(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        if session_id == 1:
            raise RuntimeError("transient session failure")
        return _InternalDiffusionAgentLoopOutput(
            prompt_ids=torch.tensor([[1, 2]], dtype=torch.long),
            response_diffusion_output=torch.ones(1, 2, 2),
            reward_score=5.0,
            num_turns=1,
            metrics=AgentLoopMetrics(),
            extra_fields={"global_steps": 1, "min_global_steps": 1, "max_global_steps": 1},
        )

    async def full_without_reward(self, sampling_params, *, session_id, **kwargs):
        del self, sampling_params, kwargs
        return _InternalDiffusionAgentLoopOutput(
            prompt_ids=torch.tensor([[1, 2]], dtype=torch.long),
            response_diffusion_output=torch.full((1, 2, 2), float(session_id + 10)),
            reward_score=None,
            num_turns=1,
            metrics=AgentLoopMetrics(),
            extra_fields={"global_steps": 2, "min_global_steps": 2, "max_global_steps": 2},
        )

    tq.kv_batch_put(
        keys=[uid], partition_id="train", tags=[{"is_prompt": True, "status": "pending", "global_steps": 1}]
    )
    try:
        asyncio.run(
            build_worker("sync", partial_with_reward)._run_prompt(
                prompt={"uid": uid, "agent_name": "a", "index": 0, "gen_batch_seq": 0},
                sampling_params={},
                trajectory={"step": 1, "validate": False},
                prompt_index=0,
            )
        )
        replay = SealedReplayBufferAsync(
            trainer_mode="colocate_async",
            trainer_config={},
            max_off_policy_threshold=8,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            poll_interval=0,
        )
        assert replay.get_sampleable_count(global_steps=2, partition_id="train") == 0

        asyncio.run(
            build_worker("colocate_async", full_without_reward)._run_prompt(
                prompt={"uid": uid, "agent_name": "a", "index": 0, "gen_batch_seq": 0},
                sampling_params={},
                trajectory={"step": 2, "validate": False},
                prompt_index=0,
            )
        )
        assert replay.get_sampleable_count(global_steps=3, partition_id="train") == 1
        batch_meta, _ = replay.sample(global_steps=3, partition_id="train", batch_size=1)
        data = tq_utils.diffusion_tq_batch_to_dataproto(batch_meta)
        assert len(data) == 2
        assert "rm_scores" not in data.batch.keys()

        from verl_omni.agent_loop import diffusion_agent_loop_tq
        from verl_omni.pipelines.rollout_media import ArtifactContractError

        overlap_uid = uuid.uuid4().hex
        tq.kv_batch_put(
            keys=[overlap_uid], partition_id="train", tags=[{"is_prompt": True, "status": "pending", "global_steps": 1}]
        )
        real_kv_put = diffusion_agent_loop_tq.tq.async_kv_put

        async def passthrough_put(*args, **kwargs):
            return await real_kv_put(*args, **kwargs)

        async def run_overlap() -> None:
            started, release_old = asyncio.Event(), asyncio.Event()

            async def old_aborting_attempt(self, sampling_params, *, session_id, **kwargs):
                del self, sampling_params, session_id, kwargs
                started.set()
                await release_old.wait()
                raise ArtifactContractError("superseded attempt entered abort")

            old_worker = build_worker("colocate_async", old_aborting_attempt, named=True)
            old_task = asyncio.create_task(
                old_worker._run_prompt(
                    prompt={"uid": overlap_uid, "agent_name": "a", "index": 0, "gen_batch_seq": 0},
                    sampling_params={},
                    trajectory={"step": 1, "validate": False},
                    prompt_index=0,
                )
            )
            await started.wait()
            await build_worker("colocate_async", full_without_reward)._run_prompt(
                prompt={"uid": overlap_uid, "agent_name": "a", "index": 0, "gen_batch_seq": 0},
                sampling_params={},
                trajectory={"step": 2, "validate": False},
                prompt_index=0,
            )
            release_old.set()
            await old_task
            assert old_worker._fatal_reward_error == "superseded attempt entered abort"

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(diffusion_agent_loop_tq.tq, "async_kv_put", passthrough_put)
            asyncio.run(run_overlap())
        assert replay.get_sampleable_count(global_steps=3, partition_id="train") == 1
        overlap_meta, _ = replay.sample(global_steps=3, partition_id="train", batch_size=1)
        assert len(tq_utils.diffusion_tq_batch_to_dataproto(overlap_meta)) == 2
    finally:
        existing = list(tq.kv_list("train").get("train", {}))
        if existing:
            tq.kv_clear(keys=existing, partition_id="train")
