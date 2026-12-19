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

"""CPU tests for the Bagel Co-RL UND image credit (``und/no_image_credit``)."""

import pytest

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.samples import EpisodeRollout, GenSample, gen_sample_uid
from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.und_reward import (
    episode_und_reward,
    trusted_image_reward_fields,
)


def _sample(*, call: str, index: int, score: float | None, valid: bool = True) -> GenSample:
    return GenSample(
        gen_sample_uid=gen_sample_uid(call, index),
        gen_group_uid=call,
        seed_index=index,
        valid=valid,
        prompt_token_ids=[1],
        rm_score=score,
        rm_score_source="bagel_corl_tool_rm",
    )


def _episode(*, gens: list[GenSample], und_reward: float = 0.0) -> EpisodeRollout:
    return EpisodeRollout(
        und_group_uid="group",
        episode_uid="episode",
        policy_version=1,
        prompt_ids=[1],
        response_ids=[1],
        response_mask=[1],
        turns=1,
        gen_samples=list(gens),
        und_reward=und_reward,
    )


def test_rewrite_cost_is_applied_to_the_final_call():
    episode = _episode(gens=[_sample(call="a", index=0, score=0.2), _sample(call="b", index=0, score=0.8)])
    episode.bagel_corl_reward = trusted_image_reward_fields(episode.gen_samples, num_gen_calls=2)
    reward, no_image = episode_und_reward(episode)
    assert reward == pytest.approx(0.79)
    assert not no_image


def test_a_pattern_3_episode_still_falls_back_to_the_non_image_scalar():
    """``K = 0`` must not have its token-GRPO signal zeroed."""
    reward, used_non_image = episode_und_reward(_episode(gens=[], und_reward=0.73))

    assert reward == pytest.approx(0.73)
    assert used_non_image is True
