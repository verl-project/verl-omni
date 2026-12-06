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
import pytest
import torch
from torch.distributed.tensor import Replicate, Shard

from verl_omni.trainer.diffusion.distillation.fsdp_checkpoint import merge_placement, read_fsdp_model_state


def test_merge_placement_concatenates_shards():
    shards = [torch.arange(4), torch.arange(4, 8)]
    torch.testing.assert_close(merge_placement(shards, Shard(0)), torch.arange(8))


def test_merge_placement_keeps_replicated_tensor():
    shard = torch.arange(3)
    torch.testing.assert_close(merge_placement([shard, shard.clone()], Replicate()), shard)


def test_merge_placement_rejects_mismatched_replicas():
    with pytest.raises(ValueError, match="rank 1"):
        merge_placement([torch.zeros(2), torch.ones(2)], Replicate())


def test_merge_placement_rejects_unsupported_placement():
    class UnknownPlacement:
        def is_replicate(self):
            return False

        def is_shard(self):
            return False

    with pytest.raises(NotImplementedError, match="placement"):
        merge_placement([torch.zeros(2)], UnknownPlacement())


def test_read_fsdp_model_state_merges_rank_files(tmp_path):
    for rank in range(2):
        torch.save({"weight": torch.ones(3), "step": torch.tensor(7)}, tmp_path / f"model_world_size_2_rank_{rank}.pt")
    state = read_fsdp_model_state(str(tmp_path / "model_world_size_2_rank_1.pt"))
    torch.testing.assert_close(state["weight"], torch.ones(3))
    torch.testing.assert_close(state["step"], torch.tensor(7))


def test_read_fsdp_model_state_rejects_diverging_replicas(tmp_path):
    torch.save({"weight": torch.zeros(3)}, tmp_path / "model_world_size_2_rank_0.pt")
    torch.save({"weight": torch.ones(3)}, tmp_path / "model_world_size_2_rank_1.pt")
    with pytest.raises(ValueError, match="differs"):
        read_fsdp_model_state(str(tmp_path / "model_world_size_2_rank_0.pt"))


def test_read_fsdp_model_state_requires_rank_filename(tmp_path):
    with pytest.raises(ValueError, match="rank checkpoint"):
        read_fsdp_model_state(str(tmp_path / "model.pt"))
