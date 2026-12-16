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
"""CPU test for the per-step loss inputs the DiffusionART engine hands to the loss.

The first GPU run crashed here (a non-tensor round trip of ``num_train_timesteps`` read without the
``default`` the pinned verl requires); the computation is now a pure static method over the micro batch, so
``sigma_next`` and the optional anchor are pinned without an FSDP engine.
"""

import torch
from tensordict import TensorDict

from verl_omni.workers.engine.fsdp.diffusers_impl import ARTDiffusersFSDPEngine

B, T, TOKENS, C = 3, 2, 6, 4


def make_micro_batch(with_anchor: bool) -> TensorDict:
    data = {
        "train_latents": torch.randn(B, T, TOKENS, C),
        "train_timesteps": torch.tensor([[900.0, 500.0]] * B),
        "train_timesteps_next": torch.tensor([[500.0, 0.0]] * B),
        "art_guidance": torch.randn(B, TOKENS, C),
    }
    if with_anchor:
        data["art_anchor"] = torch.tensor([False, True, False])
    return TensorDict(data, batch_size=[B])


def test_loss_inputs_take_sigma_next_from_the_scheduler_count():
    micro_batch = make_micro_batch(with_anchor=True)
    inputs = ARTDiffusersFSDPEngine.art_loss_inputs(micro_batch, 0, 1000)
    assert set(inputs) == {"art_guidance", "sigma_next", "art_anchor"}
    torch.testing.assert_close(inputs["sigma_next"], torch.full((B,), 0.5))
    assert inputs["art_guidance"] is micro_batch["art_guidance"]
    torch.testing.assert_close(
        ARTDiffusersFSDPEngine.art_loss_inputs(micro_batch, 1, 1000)["sigma_next"], torch.zeros(B)
    )


def test_loss_inputs_omit_the_anchor_when_absent():
    inputs = ARTDiffusersFSDPEngine.art_loss_inputs(make_micro_batch(with_anchor=False), 0, 1000)
    assert set(inputs) == {"art_guidance", "sigma_next"}
