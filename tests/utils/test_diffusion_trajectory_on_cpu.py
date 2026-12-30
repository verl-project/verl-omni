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

from verl_omni.utils.diffusion_trajectory import (
    pack_trajectory_endpoints,
    restore_trajectory_endpoints,
    trajectory_endpoint_projection,
)


def _trajectory(steps):
    latents = torch.arange(8 * 5 * 4, dtype=torch.float32).reshape(8, 5, 4)
    steps = torch.tensor(steps)
    return {
        "all_latents": latents[steps],
        "all_next_latents": latents[steps + 1],
        "trajectory_step_ids": steps,
        "condition_image_latents": torch.randn(2, 4),
        "prompt_embeds": torch.randn(3, 4),
        "all_timesteps": torch.linspace(0.9, 0.2, len(steps)),
    }


@pytest.mark.parametrize(("steps", "slots"), [([0], 2), ([0, 1, 2], 4), ([2, 3, 6], 5), ([0, 2, 4], 6)])
def test_selected_transitions_are_restored_exactly(steps, slots):
    row = _trajectory(steps)
    legacy = row.copy()
    pack_trajectory_endpoints(row)
    assert row["trajectory_endpoints"].shape == (slots, 5, 4)
    assert row["trajectory_step_ids"].tolist() == steps
    assert "all_next_latents" not in row and "all_latents" not in row
    for name in ("all_timesteps", "condition_image_latents", "prompt_embeds"):
        assert row[name] is legacy[name]

    batch = TensorDict({key: value.unsqueeze(0) for key, value in row.items()}, batch_size=[1])
    restore_trajectory_endpoints(batch, None)
    assert set(batch.keys()) == set(legacy) - {"trajectory_step_ids"}
    for name in batch.keys():
        torch.testing.assert_close(batch[name][0], legacy[name], rtol=0, atol=0)


def test_adjacent_steps_keep_distinct_replay_bytes():
    row = _trajectory([0, 1, 2])
    row["all_next_latents"][0, 0, 0] = -0.0
    row["all_latents"][1, 0, 0] = 0.0
    row["all_next_latents"][1, 0, 0] = float("nan")
    row["all_latents"][2, 0, 0] = float("nan")
    expected = row["all_next_latents"]
    pack_trajectory_endpoints(row)
    assert row["trajectory_endpoint_indices"].tolist() == [[0, 1], [2, 3], [3, 4]]

    fields = ["all_next_latents"]
    projected = trajectory_endpoint_projection(fields)
    batch = TensorDict({key: value.unsqueeze(0) for key, value in row.items() if key in projected}, batch_size=[1])
    restore_trajectory_endpoints(batch, fields)
    assert set(batch.keys()) == set(fields)
    torch.testing.assert_close(
        batch["all_next_latents"][0].view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


@pytest.mark.parametrize("nested_indices", [False, True])
def test_ragged_endpoint_pools_keep_per_row_indices(nested_indices):
    rows = [_trajectory([0, 1, 2]), _trajectory([0, 2, 4])]
    legacy = [row.copy() for row in rows]
    for row in rows:
        pack_trajectory_endpoints(row)
    pairs = [row["trajectory_endpoint_indices"] for row in reversed(rows)]
    batch = TensorDict(
        {
            "trajectory_endpoints": torch.nested.as_nested_tensor(
                [rows[1]["trajectory_endpoints"], rows[0]["trajectory_endpoints"]], layout=torch.jagged
            ),
            "trajectory_endpoint_indices": torch.nested.as_nested_tensor(pairs, layout=torch.jagged)
            if nested_indices
            else torch.stack(pairs),
        },
        batch_size=[2],
    )
    restore_trajectory_endpoints(batch, None)
    for name in ("all_latents", "all_next_latents"):
        torch.testing.assert_close(batch[name], torch.stack([legacy[1][name], legacy[0][name]]), rtol=0, atol=0)


def test_paired_rows_are_compatible():
    row = _trajectory([0, 1, 2])
    del row["trajectory_step_ids"]
    pack_trajectory_endpoints(row)
    batch = TensorDict({key: value.unsqueeze(0) for key, value in row.items()}, batch_size=[1])
    restore_trajectory_endpoints(batch, None)
    assert set(batch.keys()) == set(row)


def test_incomplete_indexed_rows_raise():
    batch = TensorDict({"trajectory_endpoints": torch.zeros(1, 2, 3, 4)}, batch_size=[1])
    with pytest.raises(ValueError, match="both storage columns"):
        restore_trajectory_endpoints(batch, None)


@pytest.mark.parametrize("pair", [[-1, 1], [0, 1, 2]])
def test_invalid_endpoint_indices_cannot_silently_select_a_pair(pair):
    batch = TensorDict(
        {
            "trajectory_endpoints": torch.arange(12).reshape(1, 3, 4),
            "trajectory_endpoint_indices": torch.tensor([[pair]]),
        },
        batch_size=[1],
    )
    with pytest.raises(ValueError, match="endpoint indices"):
        restore_trajectory_endpoints(batch, None)
