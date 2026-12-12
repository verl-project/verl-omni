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
"""CPU integration test for the diffusion V1 actor mesh with real Ray workers."""

import ray
import torch
from tensordict import TensorDict
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.single_controller.base.worker import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup

from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync


def test_actor_mesh_dispatches_each_shard_to_both_workers():
    @ray.remote
    class ShardRecorder(Worker):
        def __init__(self):
            super().__init__()
            dp_rank, mp_rank = divmod(self.rank, 2)
            self._register_dispatch_collect_info("actor", dp_rank, is_collect=mp_rank == 0, is_mp_src=mp_rank == 0)

        @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
        def record_shard(self, batch: TensorDict) -> TensorDict:
            self.sample_ids = batch["sample_id"].tolist()
            return batch

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def received_shard(self) -> tuple[int, list[int]]:
            return self.rank, self.sample_ids

    with ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False):
        pool = RayResourcePool([4], use_gpu=False, max_colocate_count=1)
        workers = RayWorkerGroup(pool, RayClassWithInitArgs(cls=ShardRecorder))
        trainer = object.__new__(PolicyGradientDiffusionTrainerV1Sync)
        trainer.actor_rollout_wg = workers
        assert trainer._actor_dp_size == 2

        workers.record_shard(TensorDict({"sample_id": torch.tensor([11, 12, 21, 22])}, batch_size=[4]))
        assert dict(workers.received_shard()) == {0: [11, 12], 1: [11, 12], 2: [21, 22], 3: [21, 22]}
