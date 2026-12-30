# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import multiprocessing
import os
from multiprocessing.connection import Connection

import pytest
import torch
from verl.utils.distributed.device import is_cuda_available

from tests.utils.gpu_test_topology import enabled_gpu_count
from verl_omni.pipelines.diffusion_rollout_output import rollout_output
from verl_omni.utils.trajectory_transport import (
    TrajectoryReceiver,
    publish_trajectory,
    receive_trajectory,
    trajectory_receiver,
)

pytestmark = pytest.mark.skipif(
    not enabled_gpu_count() or not is_cuda_available,
    reason="requires an NVIDIA GPU",
)


def _produce(pipe: Connection, receiver: TrajectoryReceiver, exit_before_read: bool) -> None:
    with pipe, torch.cuda.stream(torch.cuda.Stream()):
        latents = torch.zeros((1, 4, 256, 128), device="cuda", dtype=torch.bfloat16)
        next_latents = torch.zeros_like(latents)
        torch.cuda._sleep(50_000_000)
        latents.fill_(3)
        next_latents.fill_(7)
        fields = {"all_latents": latents, "all_next_latents": next_latents}
        assert publish_trajectory(fields, {**receiver, "max_bytes": 1}) is None
        publication = publish_trajectory(fields, receiver)
        assert publication is not None
        assert publish_trajectory(fields, receiver) is None
        fallback = rollout_output(media=None, trajectory_latents=latents, rl={"all_next_latents": next_latents})
        assert fallback.trajectory_latents.device.type == "cpu"
        assert fallback.output["metadata"]["rl"]["all_next_latents"].device.type == "cpu"
        assert torch.all(fallback.trajectory_latents == 3)
        assert torch.all(fallback.output["metadata"]["rl"]["all_next_latents"] == 7)
        pipe.send(publication)
        if exit_before_read:
            os._exit(0)
        assert pipe.poll(30)
        assert pipe.recv() == "received"
        publication = publish_trajectory(fields, receiver)
        assert publication is not None
        pipe.send(publication)
        assert pipe.poll(30)
        assert pipe.recv() == "received"


@pytest.mark.parametrize("exit_before_read", [False, True])
def test_gpu_trajectory_publication_across_processes(exit_before_read: bool) -> None:
    receiver = trajectory_receiver(4 * 1024**2)
    assert receiver is not None
    context = multiprocessing.get_context("spawn")
    local, remote = context.Pipe()
    worker = context.Process(target=_produce, args=(remote, receiver, exit_before_read))
    worker.start()
    remote.close()
    try:
        assert local.poll(60)
        publication = local.recv()
        if exit_before_read:
            worker.join(20)
            assert worker.exitcode == 0
            with pytest.raises(RuntimeError, match="producer became unavailable"):
                receive_trajectory(publication, receiver)
            return
        for retrieval in range(2):
            tensors = receive_trajectory(publication, receiver)
            for name, value in [("all_latents", 3), ("all_next_latents", 7)]:
                torch.testing.assert_close(
                    tensors[name], torch.full((1, 4, 256, 128), value, dtype=torch.bfloat16), rtol=0, atol=0
                )
            local.send("received")
            if retrieval == 0:
                assert local.poll(20)
                publication = local.recv()
        worker.join(20)
        assert worker.exitcode == 0
        assert torch.all(tensors["all_next_latents"] == 7)
    finally:
        local.close()
        if worker.is_alive():
            worker.terminate()
            worker.join(10)
