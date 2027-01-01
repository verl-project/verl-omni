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

"""CPU tests for per-sample SDE window sampling under request packing."""

from types import SimpleNamespace

import pytest
import torch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from verl_omni.pipelines.request_batch import make_rollout_generators, sample_per_sample_sde_windows


def _advanced_generator(seed: int, latent_numel: int = 8) -> torch.Generator:
    generator = torch.Generator().manual_seed(seed)
    _ = torch.randn(latent_numel, generator=generator)
    return generator


def test_per_sample_sde_windows_match_serial_and_ignore_pack_order():
    seeds = [11, 22, 33]
    serial = [
        sample_per_sample_sde_windows(
            sde_window_size=2,
            sde_window_range=(0, 5),
            num_timesteps=10,
            batch_size=1,
            generator=_advanced_generator(seed),
            device="cpu",
        )[0]
        for seed in seeds
    ]

    packed_order = [2, 0, 1]
    packed = sample_per_sample_sde_windows(
        sde_window_size=2,
        sde_window_range=(0, 5),
        num_timesteps=10,
        batch_size=len(packed_order),
        generator=[_advanced_generator(seeds[i]) for i in packed_order],
        device="cpu",
    )
    assert packed == [serial[i] for i in packed_order]


def test_group_streams():
    requests = [
        OmniDiffusionSamplingParams(extra_args={"initial_seed": seed, "sde_window_seed": 0}) for seed in (23, 42, 23)
    ]
    batch = SimpleNamespace(sampling_params_list=requests)
    actions = [torch.Generator().manual_seed(seed) for seed in (1, 2, 3)]
    states = [action.get_state() for action in actions]
    latents, windows, device = make_rollout_generators(batch, generator=actions, device="cpu")
    assert device == "cpu"
    assert [latent.initial_seed() for latent in latents] == [23, 42, 23]
    assert windows[0].initial_seed() == windows[2].initial_seed() != windows[1].initial_seed()
    for latent, window in zip(latents, windows, strict=True):
        assert not torch.equal(latent.get_state(), window.get_state())
    torch.randn(123, generator=latents[0])
    assert torch.equal(windows[0].get_state(), windows[2].get_state())
    torch.randint(0, 10, (1,), generator=windows[1])
    assert all(torch.equal(action.get_state(), state) for action, state in zip(actions, states, strict=True))


@pytest.mark.parametrize(
    "changes",
    [
        {"initial_seed": None},
        {"noise_level": 0.1},
        {"sde_window_size": 2},
        {"sde_window_range": [1, 3]},
        {"sde_type": "cps"},
        {"logprobs": False},
        {"num_outputs_per_prompt": 2},
    ],
)
@pytest.mark.parametrize("position", [0, 1])
def test_mixed_requests(changes, position):
    shared = {
        "initial_seed": 23,
        "noise_level": 0.8,
        "sde_window_size": 1,
        "sde_window_range": [0, 6],
        "sde_type": "sde",
        "logprobs": True,
    }
    requests = [OmniDiffusionSamplingParams(extra_args=dict(shared)) for _ in range(2)]
    if "num_outputs_per_prompt" in changes:
        requests[position].num_outputs_per_prompt = 2
    else:
        requests[position].extra_args.update(changes)
    with pytest.raises(ValueError, match="seed group"):
        make_rollout_generators(SimpleNamespace(sampling_params_list=requests), generator=None, device="cpu")


@pytest.mark.parametrize("extra_args", [{}, {"initial_seed": None}])
def test_default_streams(extra_args):
    sample = OmniDiffusionSamplingParams(extra_args=extra_args)
    batch = SimpleNamespace(sampling_params_list=[sample])
    actions = [torch.Generator().manual_seed(1)]
    latents, windows, device = make_rollout_generators(batch, generator=actions, device="cpu")
    assert latents is windows is actions and device == "cpu"
    sample.extra_args.update(sde_window_seed=7, global_steps=3)
    latents, windows, device = make_rollout_generators(batch, generator=actions, device="cpu")
    assert latents is actions and windows.initial_seed() == 9 and device == "cpu"
