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
"""CPU checks for averaging a shared combined reward onto one AR trace."""

from types import SimpleNamespace

import pytest

from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker


def test_combined_reward_is_averaged_and_kept_on_diffusion_samples():
    worker = object.__new__(CompositeAgentLoopWorker)
    worker.reward_loop_worker_handles = [object()]
    output = SimpleNamespace(ar_reward_score=None)
    ar_internal = SimpleNamespace(ar_reward_score=None, extra_fields={})
    diffusion = [
        SimpleNamespace(extra_fields={"reward_extra_info": {"reward/combined": 1.0, "reward/clap": 0.25}}),
        SimpleNamespace(extra_fields={"reward_extra_info": {"reward/combined": 3.0, "reward/clap": 0.75}}),
    ]

    worker._apply_ar_reward_from_diffusion_internals(output, ar_internal, diffusion)

    assert output.ar_reward_score == pytest.approx(2.0)
    assert ar_internal.ar_reward_score == pytest.approx(2.0)
    assert ar_internal.extra_fields["reward_extra_info"]["reward/combined"] == pytest.approx(2.0)
    assert "reward/ar" not in ar_internal.extra_fields["reward_extra_info"]
    assert ar_internal.extra_fields["reward_extra_info"]["reward/clap"] == pytest.approx(0.5)
    assert diffusion[0].extra_fields["reward_extra_info"]["reward/combined"] == 1.0
    assert diffusion[1].extra_fields["reward_extra_info"]["reward/clap"] == 0.75


def test_missing_combined_reward_names_reward_combined():
    worker = object.__new__(CompositeAgentLoopWorker)
    worker.reward_loop_worker_handles = [object()]
    output = SimpleNamespace(ar_reward_score=None)
    ar_internal = SimpleNamespace(ar_reward_score=None, extra_fields={})
    diffusion = [SimpleNamespace(extra_fields={"reward_extra_info": {"reward/clap": 0.25}})]

    with pytest.raises(AssertionError, match="reward/combined"):
        worker._apply_ar_reward_from_diffusion_internals(output, ar_internal, diffusion)
