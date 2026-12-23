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
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.workers.utils.padding import normalize_position_ids


@pytest.mark.parametrize("coordinates", [3, 4])
def test_equal_length_rollouts_keep_all_positions_after_microbatch_split(coordinates):
    # The four text rollouts in the GSPO failure each had 57 prompt and 128 response tokens.
    tokens = torch.arange(4 * 185).reshape(4, 185)
    positions = torch.arange(4 * coordinates * 185).reshape(4, coordinates, 185)
    batch = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(list(tokens), layout=torch.jagged),
            "position_ids": torch.nested.as_nested_tensor(list(positions), layout=torch.jagged),
        },
        batch_size=[4],
    )
    normalize_position_ids(batch)
    for index, micro in enumerate(tu.chunk_tensordict(batch, chunks=2)):
        torch.testing.assert_close(micro["input_ids"].values(), tokens[2 * index : 2 * index + 2].flatten())
        torch.testing.assert_close(micro["position_ids"].offsets(), micro["input_ids"].offsets())
        expected = torch.cat(positions[2 * index : 2 * index + 2].unbind(), dim=1)
        torch.testing.assert_close(micro["position_ids"].values(), expected)


@pytest.mark.parametrize("token_layout", ["jagged", "dense", "missing"])
def test_token_packed_positions_recover_the_sequence_axis_only_once(token_layout):
    values = torch.arange(21).reshape(3, 7)
    positions = torch.nested.nested_tensor_from_jagged(values, torch.tensor([0, 2, 7]), jagged_dim=2)
    positions._ragged_idx = 1  # Simulate a lost axis tag after deserialization.
    batch = TensorDict({"position_ids": positions}, batch_size=[2])
    if token_layout == "jagged":
        batch["input_ids"] = torch.nested.as_nested_tensor([torch.arange(2), torch.arange(5)], layout=torch.jagged)
    elif token_layout == "dense":
        batch["input_ids"] = torch.arange(10).reshape(2, 5)

    normalize_position_ids(batch)
    normalized = batch["position_ids"]
    torch.testing.assert_close(normalized.unbind(), (values[:, :2], values[:, 2:]))

    normalize_position_ids(batch)
    assert batch["position_ids"] is normalized


def test_dense_and_single_coordinate_positions_are_unchanged():
    tokens = torch.nested.as_nested_tensor([torch.arange(3), torch.arange(3)], layout=torch.jagged)
    for positions in (torch.arange(18).reshape(2, 3, 3), tokens.clone()):
        batch = TensorDict({"input_ids": tokens, "position_ids": positions}, batch_size=[2])
        normalize_position_ids(batch)
        assert batch["position_ids"] is positions
