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

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu

from verl_omni.workers.engine_workers import _normalize_position_ids


def test_equal_length_rollouts_keep_all_positions_after_microbatch_split():
    # The four text rollouts in the GSPO failure each had 57 prompt and 128 response tokens.
    tokens = torch.arange(4 * 185).reshape(4, 185)
    positions = torch.arange(185).expand(4, 185)
    batch = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor(list(tokens), layout=torch.jagged),
            "position_ids": torch.nested.as_nested_tensor([positions] * 4, layout=torch.jagged),
        },
        batch_size=[4],
    )
    _normalize_position_ids(batch)
    for index, micro in enumerate(tu.chunk_tensordict(batch, chunks=2)):
        torch.testing.assert_close(micro["input_ids"].values(), tokens[2 * index : 2 * index + 2].flatten())
        torch.testing.assert_close(micro["position_ids"].offsets(), micro["input_ids"].offsets())
        torch.testing.assert_close(micro["position_ids"].values(), torch.cat([positions, positions], dim=1))
