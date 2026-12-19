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

"""Source-isolated CPU reward tests; no serving stack import."""

from types import SimpleNamespace

import pytest

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen import reward as adapter
from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.und_reward import (
    episode_und_reward,
    trusted_image_reward_fields,
)
from verl_omni.utils.reward_score import bagel_rm_image_scorer as scorer
from verl_omni.utils.reward_score.bagel_corl_multidim_reward import _trusted_v2_reward


def sample(call, seed, score):
    return SimpleNamespace(
        gen_group_uid=call,
        seed_index=seed,
        gen_call_index=ord(call) - ord("a"),
        rm_score=score,
        valid=True,
        rm_score_source="bagel_corl_tool_rm",
    )


def test_final_quality_cost_has_no_first_pass_bonus():
    a = trusted_image_reward_fields([sample("a", 0, 0.2), sample("b", 0, 0.8)], num_gen_calls=2)
    b = trusted_image_reward_fields([sample("a", 0, 0.7), sample("b", 0, 0.8)], num_gen_calls=2)
    assert a["image_reward_objective"] == pytest.approx(0.79)
    assert a["image_reward_objective"] == b["image_reward_objective"]
    assert trusted_image_reward_fields([sample("a", 0, 0.8)], num_gen_calls=1)[
        "image_reward_objective"
    ] == pytest.approx(0.8)


def test_seed_means_and_order_are_explicit():
    r = trusted_image_reward_fields([sample("a", 1, 0.9), sample("a", 0, 0.5)], num_gen_calls=1)
    assert r["image_reward_final"] == pytest.approx(0.7)
    assert r["call_seed_scores"] == [[0.5, 0.9]]
    assert r["image_reward_best"] == pytest.approx(0.7)


def test_missing_or_untrusted_quality_fails_closed():
    s = sample("a", 0, 0.4)
    s.rm_score_source = None
    with pytest.raises(ValueError, match="trusted"):
        trusted_image_reward_fields([s], num_gen_calls=1)
    with pytest.raises(ValueError):
        trusted_image_reward_fields([sample("a", 0, float("nan"))], num_gen_calls=1)


def test_v2_ignores_policy_claims_and_requires_envelope():
    with pytest.raises(ValueError):
        _trusted_v2_reward({"image_reward_final": 1.0})
    fields = trusted_image_reward_fields([sample("a", 0, 0.4)], num_gen_calls=1)
    assert _trusted_v2_reward({"bagel_corl_reward": fields, "image_reward_final": 1.0})["image_reward_final"] == 0.4


def _facets():
    return {
        "correctness_scores": dict.fromkeys(
            ("subject_entities", "attributes", "relations_layout", "scene_context", "completeness"), 0.8
        ),
        "aesthetics_scores": dict.fromkeys(("composition", "lighting", "color", "fidelity", "appeal"), 0.6),
    }


def test_v2_rubric_disagreement_keeps_score_stop(monkeypatch):
    import sys

    client = SimpleNamespace(
        call_reflect_vlm=lambda **kw: {
            **_facets(),
            "ok": True,
            "correctness": 1.0,
            "aesthetics": 1.0,
            "good_enough": True,
        }
    )
    monkeypatch.setitem(sys.modules, "verl_omni.utils.reward_score.agentic_image_judge_client", client)
    seen = []

    def unified(**kw):
        seen.append(kw["caption"])
        return (
            (0.5 if kw["path"] == "a" else 0.9),
            kw["path"] != "a",
            {"alignment": 3.0, "coherence": 3.0, "style": 3.0},
        )

    monkeypatch.setattr(scorer, "_score_image_unified", unified)
    payload = {
        "image_paths": ["a", "b"],
        "image_prompt": "policy target",
        "extra_info": {"user_prompt": "original"},
        "scorer_knobs": {
            "good_enough_threshold": 0.8,
            "score_backend": "unified_reward_rubric",
            "corl_reward_version": "v2",
        },
    }
    result = scorer.compute_score(extra_info={"bagel_corl": payload})
    # Each image is 0.5 * UnifiedReward + 0.5 * (C + A) / 2 = (0.75 + 0.95) / 2.
    assert result["score"] == pytest.approx(0.85)
    assert result["sample_good_enough"] == [False, True]
    assert result["good_enough"] is False
    assert seen == ["original", "original"]
    assert result["sample_judge"][0]["correctness"] == 1.0

    seen.clear()
    payload["extra_info"] = {"user_prompt": "original Keep any private thinking short.", "raw_prompt": "original"}
    scorer.compute_score(extra_info={"bagel_corl": payload})
    assert seen == ["original", "original"]


def _rubric_scorer(monkeypatch, verdict):
    import sys

    client = SimpleNamespace(call_reflect_vlm=lambda **kw: verdict)
    monkeypatch.setitem(sys.modules, "verl_omni.utils.reward_score.agentic_image_judge_client", client)
    monkeypatch.setattr(scorer, "_score_image_unified", lambda **kw: (0.6, True, {"alignment": 3.4}))
    return scorer


def _rubric_payload(**knobs):
    return {
        "image_paths": ["a"],
        "extra_info": {"raw_prompt": "a poster that reads 'OPEN AT 7 AM'"},
        "scorer_knobs": {
            "good_enough_threshold": 0.8,
            "score_backend": "unified_reward_rubric",
            "corl_reward_version": "v2",
            **knobs,
        },
    }


def test_v2_rubric_no_vetoes_the_unified_reward_yes(monkeypatch):
    """sample_9001: UnifiedReward clears its cut, the judge scores C=0.68 (< 0.8) and says NO."""
    verdict = {**_facets(), "ok": True, "correctness": 0.68, "aesthetics": 0.76, "good_enough": False}
    scorer = _rubric_scorer(monkeypatch, verdict)

    result = scorer.compute_score(extra_info={"bagel_corl": _rubric_payload()})
    assert result["sample_good_enough"] == [False]
    assert result["score"] == pytest.approx(0.5 * 0.6 + 0.5 * 0.72)

    legacy = scorer.compute_score(
        extra_info={"bagel_corl": _rubric_payload(stop_requires_rubric=False, gen_rubric_weight=0.0)}
    )
    assert legacy["sample_good_enough"] == [True]
    assert legacy["score"] == pytest.approx(0.6)


def test_v2_rubric_yes_and_unified_yes_stop(monkeypatch):
    verdict = {**_facets(), "ok": True, "correctness": 0.84, "aesthetics": 0.8, "good_enough": True}
    scorer = _rubric_scorer(monkeypatch, verdict)
    result = scorer.compute_score(extra_info={"bagel_corl": _rubric_payload(gen_rubric_weight=1.0)})
    assert result["sample_good_enough"] == [True]
    assert result["score"] == pytest.approx(0.82)


def test_v2_rubric_failure_fails_closed(monkeypatch):
    scorer = _rubric_scorer(monkeypatch, None)
    with pytest.raises(ValueError, match="failed to score"):
        scorer.compute_score(extra_info={"bagel_corl": _rubric_payload()})


def test_gen_rubric_weight_out_of_range_fails_loud(monkeypatch):
    scorer = _rubric_scorer(
        monkeypatch, {**_facets(), "ok": True, "correctness": 0.8, "aesthetics": 0.8, "good_enough": True}
    )
    with pytest.raises(ValueError, match="gen_rubric_weight"):
        scorer.compute_score(extra_info={"bagel_corl": _rubric_payload(gen_rubric_weight=1.5)})


def test_unified_and_rubric_share_the_reward_router(monkeypatch):
    import sys

    rubric_calls = []

    def fake_rubric(**kw):
        rubric_calls.append(kw["extra_info"])
        return {**_facets(), "ok": True, "correctness": 0.8, "aesthetics": 0.6, "good_enough": False}

    client = SimpleNamespace(call_reflect_vlm=fake_rubric)
    monkeypatch.setitem(sys.modules, "verl_omni.utils.reward_score.agentic_image_judge_client", client)
    unified_calls = []

    def unified(**kw):
        unified_calls.append(kw["knobs"])
        return 0.7, True, {"alignment": 4.0, "coherence": 4.0, "style": 4.0}

    monkeypatch.setattr(scorer, "_score_image_unified", unified)
    payload = {
        "image_paths": ["a"],
        "image_prompt": "policy target",
        "extra_info": {"raw_prompt": "original"},
        "scorer_knobs": {
            "good_enough_threshold": 0.8,
            "score_backend": "unified_reward_rubric",
            "corl_reward_version": "v2",
        },
    }
    manager_kwargs = {
        "reward_router_address": "ur-router:8000",
        "model_name": "/models/unified_reward",
    }
    result = scorer.compute_score(extra_info={"bagel_corl": payload}, **manager_kwargs)

    assert result["score"] == pytest.approx(0.7)
    assert unified_calls[0]["vllm_url"] == "http://ur-router:8000"
    assert unified_calls[0]["vllm_model"] == "/models/unified_reward"
    assert rubric_calls[0]["vllm_url"] == "http://ur-router:8000"
    assert rubric_calls[0]["vllm_model"] == "/models/unified_reward"
    assert result["sample_judge"][0]["correctness"] == 0.8


def test_reordered_transport_retains_call_chronology():
    items = [sample("a", 0, 0.2), sample("a", 1, 0.4), sample("b", 0, 0.7), sample("b", 1, 0.9)]
    assert trusted_image_reward_fields(items, num_gen_calls=2) == trusted_image_reward_fields(
        list(reversed(items)), num_gen_calls=2
    )


def test_v2_terminal_composite_is_authoritative_for_tq_reward():
    ep = SimpleNamespace(
        corl_reward_version="v2",
        terminal_reward=0.73,
        used_image_credit=True,
        bagel_corl_reward={"image_reward_objective": 0.4},
    )
    assert episode_und_reward(ep) == (0.73, False)


def test_nonfinite_rm_response_is_rejected():
    with pytest.raises(adapter.RMScoringError, match="nonfinite"):
        adapter.parse_rm_result({"reward_score": float("nan")}, ["image"])


@pytest.mark.parametrize("failure", ["timeout", "reward_failure", "missing_score", "wrong_seed_count"])
def test_rm_failure_cannot_mark_a_sample_as_trusted(failure):
    """A failed real adapter invocation must not manufacture successful RM credit."""
    import asyncio

    item = SimpleNamespace(valid=True, image_path="fixture.png", rm_score=None, rm_score_source=None)

    async def compute(data):
        if failure == "timeout":
            raise TimeoutError("RM request timed out")
        if failure == "reward_failure":
            raise RuntimeError("reward backend unavailable")
        if failure == "missing_score":
            return {"reward_extra_info": {}}
        return {"reward_score": 0.8, "reward_extra_info": {"sample_scores": [0.7, 0.9]}}

    score = adapter.make_rm_score_fn(SimpleNamespace(compute_score=compute), data_builder=lambda p: p)
    error = TimeoutError if failure == "timeout" else RuntimeError
    with pytest.raises(error):
        asyncio.run(score([item]))
    assert item.rm_score is None
    assert item.rm_score_source is None


def test_rubric_rejects_partial_facets(monkeypatch):
    verdict = {**_facets(), "ok": True, "correctness": 0.8, "aesthetics": 0.6}
    del verdict["aesthetics_scores"]["color"]
    with pytest.raises(ValueError, match="failed to score"):
        _rubric_scorer(monkeypatch, verdict).compute_score(extra_info={"bagel_corl": _rubric_payload()})


def test_trusted_ca_uses_final_call_in_call_order():
    first, last = sample("a", 0, 0.4), sample("b", 0, 0.8)
    first.rm_judge = {"correctness": 0.2, "aesthetics": 0.2}
    last.rm_judge = {"correctness": 0.8, "aesthetics": 0.6}
    assert trusted_image_reward_fields([last, first], num_gen_calls=2)["judge_ca"] == pytest.approx(0.7)
