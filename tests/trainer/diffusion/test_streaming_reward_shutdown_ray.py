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
import tempfile
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import ray
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import NonTensorData, TensorDict
from verl.protocol import DataProto

from tests.trainer.diffusion.test_v1_streaming_dataloader_on_cpu import _streaming_config
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopManagerTQ, DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields
from verl_omni.reward_loop.reward_loop import OmniRewardLoopWorker
from verl_omni.reward_loop.streaming import create_async_reward_client
from verl_omni.trainer.diffusion.v1.streaming_dataloader import DiffusionStreamingDataloader
from verl_omni.trainer.main_diffusion_v1 import finish_training_resources
from verl_omni.utils.reward_score.reward_utils import visual_reward_frames
from verl_omni.workers.config.reward import StreamingRewardConfig

# Same tiny rollout checkpoint the reward-loop smoke lanes use; it ships the tokenizer.
ROLLOUT_MODEL_PATH = os.path.expanduser("~/models/tiny-random/Qwen-Image")


@ray.remote(num_cpus=0)
class GatedAgent(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class):
    def __init__(self, peer=None):
        self.peer = peer
        self.rollout_config = OmegaConf.create(
            {"pipeline": {}, "algo": {}, "calculate_log_probs": False, "agent": {"default_agent_loop": "test"}}
        )
        self.async_reward_client = create_async_reward_client({}, StreamingRewardConfig())
        self.background_tasks = set()
        self._closing = False
        self._fatal_reward_error = None
        self._unresolved_publications = {}
        self._orphaned_rows = set()
        self.gate, self.prompt_gate = asyncio.Event(), asyncio.Event()
        self.blocked = self.drained = self.failed = False
        self.cancelled = 0

    async def _wait(self):
        if self.peer is not None:
            while not (await self.peer.state.remote())[0]:
                await asyncio.sleep(0.01)
            self.failed = True
            raise RuntimeError("agent RPC failed")
        self.blocked = True
        await self.gate.wait()

    async def generate_sequences(self, batch):
        await self._wait()
        await super().generate_sequences(batch)

    async def _run_prompt(self, *args, **kwargs):
        try:
            await self.prompt_gate.wait()
        finally:
            self.cancelled += 1

    async def close_reward_streaming(self):
        await self._wait()
        await super().close_reward_streaming()
        self.drained = True

    async def state(self):
        return self.blocked, self.failed, self.drained, len(self.background_tasks), self.cancelled

    async def release(self):
        self.gate.set()


@ray.remote(num_cpus=0)
class GatedReward:
    def __init__(self, failure=None):
        self.gate = asyncio.Event()
        self.started = self.finished = False
        self.failure = failure

    async def compute_score_batch(self, data):
        self.started = True
        await self.gate.wait()
        self.finished = True
        if self.failure:
            raise self.failure("delayed reward failure")
        return [{"reward_score": float(data.batch["responses"].item())}]

    async def state(self):
        return self.started, self.finished

    async def release(self):
        self.gate.set()


@pytest.fixture(scope="module", autouse=True)
def cluster():
    with tempfile.TemporaryDirectory(prefix="vosr-") as temp_dir:
        ray.init(
            address="local",
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            _temp_dir=temp_dir,
            object_store_memory=128 * 1024 * 1024,
        )
        try:
            yield
        finally:
            ray.shutdown()


async def _release_workers(*workers):
    for worker in workers:
        with suppress(ray.exceptions.RayError):
            await worker.release.remote()


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["timeout", "cancel", "peer_death", "cancel_without_fatal"])
async def test_real_ray_reward_drains_after_exit(exit_kind):
    fatal = exit_kind in {"timeout", "cancel"}
    worker = GatedReward.remote(ArtifactContractError if fatal else None)
    peer = GatedReward.remote(RuntimeError)
    tasks = []
    try:
        async with asyncio.timeout(180):
            await asyncio.gather(worker.state.remote(), peer.state.remote())
        client = create_async_reward_client(
            {"peer": (peer,), "score": (worker,)},
            StreamingRewardConfig(max_inflight=1, timeout=0.01 if exit_kind == "timeout" else None),
        )
        sample = DataProto.from_dict(tensors={"responses": torch.tensor([[2]])})
        async with asyncio.timeout(30), client.sample_slot():
            score = asyncio.create_task(client.compute_score(sample))
            tasks.append(score)
            while not all(state[0] for state in await asyncio.gather(worker.state.remote(), peer.state.remote())):
                await asyncio.sleep(0.01)
            if exit_kind == "peer_death":
                ray.kill(peer)
            elif exit_kind.startswith("cancel"):
                score.cancel()
                await asyncio.sleep(0)
                score.cancel()
            if exit_kind != "peer_death":
                while not score.cancelling():
                    await asyncio.sleep(0)
                await peer.release.remote()
            close = asyncio.create_task(client.close())
            tasks.append(close)
            assert await worker.state.remote() == (True, False)
            assert not score.done() and not close.done()
            await worker.release.remote()
            error = (
                ArtifactContractError
                if fatal
                else (ray.exceptions.RayActorError if exit_kind == "peer_death" else asyncio.CancelledError)
            )
            with pytest.raises(error):
                await score
            await close
            assert await worker.state.remote() == (True, True)
    finally:
        await _release_workers(worker, peer)
        await asyncio.gather(*tasks, return_exceptions=True)
        ray.kill(worker)
        ray.kill(peer)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["generation", "close"])
async def test_failed_rpc_waits_for_peer(operation):
    peer = GatedAgent.remote()
    failed = GatedAgent.remote(peer)
    manager = object.__new__(DiffusionAgentLoopManagerTQ)
    manager.agent_loop_workers = [failed, peer]
    dataloader = DiffusionStreamingDataloader.__new__(DiffusionStreamingDataloader)
    dataloader.config = _streaming_config()
    dataloader.agent_loop_manager = manager
    close_models = AsyncMock()
    trainer = SimpleNamespace(
        reward_loop_manager=SimpleNamespace(
            multi_reward_model_manager=SimpleNamespace(close_native_models=close_models)
        )
    )
    tasks = []
    try:
        async with asyncio.timeout(180):
            await asyncio.gather(peer.state.remote(), failed.state.remote())
        if operation == "generation":
            prompts = TensorDict({"uid": NonTensorData("prompt")}, batch_size=[2])
            work = asyncio.to_thread(manager.generate_sequences, prompts)
        else:
            work = asyncio.to_thread(
                finish_training_resources,
                trainer,
                dataloader.config,
                lambda: None,
                shutdown_streaming_dataloader=dataloader.shutdown,
            )
        task = asyncio.create_task(work)
        tasks.append(task)
        async with asyncio.timeout(30):
            while not (await failed.state.remote())[1]:
                await asyncio.sleep(0.01)
            assert not task.done()
            close_models.assert_not_awaited()
            await peer.release.remote()
            with pytest.raises(ray.exceptions.RayTaskError, match="agent RPC failed"):
                await task
            if operation == "generation":
                assert (await peer.state.remote())[3] == 1
                await peer.close_reward_streaming.remote()
                assert (await peer.state.remote())[2:] == (True, 0, 1)
            else:
                assert (await peer.state.remote())[2]
                close_models.assert_awaited_once_with()
    finally:
        await _release_workers(peer, failed)
        await asyncio.gather(*tasks, return_exceptions=True)
        ray.kill(failed)
        ray.kill(peer)


def score_image_shapes(data_source, solution_image, ground_truth, extra_info):
    visual_reward_frames(solution_image, extra_info)
    return {"score": float(sum(height * width for _, height, width in extra_info["img_shapes"]))}


@pytest.mark.asyncio
async def test_real_ray_named_media_matches_batch_and_rejects_invalid_preview():
    # The tiny rollout checkpoint ships the tokenizer; the reward-loop smoke image provisions it.
    tokenizer = os.environ.get("STREAMING_TEST_TOKENIZER", os.path.join(ROLLOUT_MODEL_PATH, "tokenizer"))
    assert os.path.isdir(tokenizer), f"tiny tokenizer missing at {tokenizer}; set STREAMING_TEST_TOKENIZER to override"
    config_dir = Path(__file__).resolve().parents[3] / "verl_omni/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="diffusion_trainer")
    config.actor_rollout_ref.model.tokenizer_path = tokenizer
    config.reward.reward_manager.name = "MultiVisualRewardManager"
    config.reward.reward_functions = {
        "geometry": dict(path=__file__, name="score_image_shapes", weight=0.7, required=False)
    }
    worker = ray.remote(OmniRewardLoopWorker).options(num_cpus=1).remote(config)
    client = create_async_reward_client({"geometry": (worker,)}, StreamingRewardConfig(extra_fields=[]))
    try:
        latent = torch.ones(16, 2, 2)
        fields = artifact_fields(
            {
                "latent": MediaArtifact(MediaSpec("image", "latent", "CHW"), latent),
                "image": MediaArtifact(MediaSpec("image", "decoded", "CHW"), torch.zeros(3, 8, 8, dtype=torch.uint8)),
            },
            "latent",
            "image",
        )
        fields["img_shapes"] = [(1, 4, 6), (1, 8, 8)]
        sample = DataProto.from_dict(
            tensors={"responses": latent.unsqueeze(0)},
            non_tensors={
                "data_source": ["ray"],
                "reward_model": [{"ground_truth": "prompt"}],
                "tool_extra_fields": [fields],
            },
        )
        batch = await worker.compute_score_batch.remote(sample)
        assert batch[0]["reward_extra_info"]["reward/geometry"] == 88.0
        async with client.sample_slot():
            assert await client.compute_score(sample) == batch[0]
            fields["preview_artifact"] = "absent"
            for invoke in (worker.compute_score_batch.remote, client.compute_score):
                with pytest.raises(ray.exceptions.RayTaskError, match="absent") as err:
                    await invoke(sample)
                assert isinstance(err.value, ArtifactContractError)
    finally:
        try:
            await client.close()
        finally:
            ray.kill(worker)
