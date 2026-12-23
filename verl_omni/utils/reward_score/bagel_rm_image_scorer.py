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
"""Score each generated image and its rubric on the same UnifiedReward engine."""

from __future__ import annotations

import base64
import logging
import math
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["BAGEL_RM_EXTRA_INFO_KEY", "compute_score"]

DEFAULT_UNIFIED_GOOD_ENOUGH = 0.62
# Wire key shared with the producer (verl_omni/pipelines/bagel_flow_grpo/agentic_und_gen/reward.py). Spelled
# out in both modules rather than imported so this module stays importable in
# isolation (the CPU test loads it by path without the agent_loop package).
BAGEL_RM_EXTRA_INFO_KEY = "bagel_corl"

DEFAULT_GEN_RUBRIC_WEIGHT = 0.5


def _mid_loop_payload(extra_info: Any) -> dict[str, Any] | None:
    """Return the in-loop payload riding ``extra_info``, or ``None`` for episodes."""
    if not isinstance(extra_info, dict):
        return None
    payload = extra_info.get(BAGEL_RM_EXTRA_INFO_KEY)
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise ValueError(
            f"bagel_rm_image_scorer: extra_info[{BAGEL_RM_EXTRA_INFO_KEY!r}] must be a dict, got {type(payload)!r}"
        )
    return payload


def _resolve_judge_endpoint(knobs: dict[str, Any], manager_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Use the reward manager's router for both scoring calls."""
    router = str(manager_kwargs.get("reward_router_address") or "").strip()
    if not router:
        return dict(knobs)
    out = dict(knobs)
    out["vllm_url"] = router if router.startswith(("http://", "https://")) else f"http://{router}"
    model_name = str(manager_kwargs.get("model_name") or "").strip()
    if model_name:
        # vLLM serves the checkpoint path as its model id; an empty model id is rejected
        # by the OpenAI route, so carry the RM's own path through.
        out["vllm_model"] = model_name
    return out


def _score_image_unified(
    *, path: str, caption: str, knobs: dict[str, Any]
) -> tuple[float, bool, dict[str, float]] | None:
    """Score one image with UnifiedReward 2.0; ``(normalized_score, good_enough, axes)`` or None."""
    from verl_omni.utils.agentic.vllm_chat import post_vllm_chat
    from verl_omni.utils.reward_score.unified_reward import (
        aggregate_unified_reward_scores,
        build_unified_reward_prompt,
        parse_unified_reward_scores,
    )

    vllm_url = str(knobs.get("vllm_url") or "").strip()
    if not vllm_url:
        logger.warning("unified reward: no judge endpoint (vllm_url) in knobs; cannot score %s", path)
        return None
    try:
        image_b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    except OSError as exc:
        logger.warning("unified reward: cannot read image %s: %s", path, exc)
        return None

    raw, err = post_vllm_chat(
        vllm_url=vllm_url,
        image_b64=image_b64,
        prompt_text=build_unified_reward_prompt(caption),
        max_tokens=int(knobs.get("reflect_max_new_tokens") or 512),
        model=str(knobs.get("vllm_model") or ""),
        timeout=float(knobs.get("reflect_vlm_timeout") or 120.0),
        enable_thinking=bool(knobs.get("judge_enable_thinking", False)),
    )
    if raw is None:
        logger.warning("unified reward: call failed for %s: %s", path, err)
        return None
    axes = parse_unified_reward_scores(raw)
    if not axes:
        logger.warning(
            "unified reward: reply lacks the 1-5 axes for %s; raw=%r",
            path,
            re.sub(r"\s+", " ", raw.strip())[:200],
        )
        return None

    normalized, raw_score = aggregate_unified_reward_scores(axes)
    threshold = float(knobs.get("unified_good_enough_threshold", DEFAULT_UNIFIED_GOOD_ENOUGH))
    logger.debug(
        "unified reward %s: axes=%s raw=%.3f normalized=%.3f good_enough=%s",
        path,
        axes,
        raw_score,
        normalized,
        normalized >= threshold,
    )
    return float(normalized), bool(normalized >= threshold), {k: float(v) for k, v in axes.items()}


def _rubric_row(judged: dict[str, Any]) -> dict[str, Any]:
    """The parts of a Mode-2a rubric verdict the loop's ``judge_image`` response quotes."""
    return {
        "correctness": float(judged.get("correctness", 0.0)),
        "aesthetics": float(judged.get("aesthetics", 0.0)),
        "findings": str(judged.get("findings") or ""),
        "suggested_fixes": str(judged.get("suggested_fixes") or ""),
        "rubber_stamp": bool(judged.get("rubber_stamp", False)),
        "correctness_scores": dict(judged.get("correctness_scores") or {}),
        "aesthetics_scores": dict(judged.get("aesthetics_scores") or {}),
    }


def _score_one_image(
    *,
    path: str,
    rubric_weight: float,
    stop_requires_rubric: bool,
    user_request: str,
    notes: str,
    knobs: dict[str, Any],
) -> tuple[float, bool, dict[str, float] | None, dict[str, Any] | None] | None:
    from verl_omni.utils.reward_score.agentic_image_judge_client import call_reflect_vlm

    unified = _score_image_unified(path=path, caption=user_request, knobs=knobs)
    if unified is None:
        return None
    score, good_enough, axes = unified
    judged = call_reflect_vlm(
        user_request=user_request,
        image_prompt=user_request,
        notes=notes,
        image_path=path,
        extra_info=knobs,
    )
    if not judged or not judged.get("ok"):
        return None
    from verl_omni.utils.agentic_image_judge_parse import has_complete_rubric

    if not has_complete_rubric(judged):
        return None
    judge_row = _rubric_row(judged)
    if stop_requires_rubric:
        good_enough = good_enough and bool(judged.get("good_enough"))
    ca = 0.5 * (judge_row["correctness"] + judge_row["aesthetics"])
    score = (1.0 - rubric_weight) * score + rubric_weight * ca
    return score, good_enough, axes, judge_row


def _prepare_scoring_context(
    payload: dict[str, Any], manager_kwargs: dict[str, Any]
) -> tuple[list[str], dict[str, Any], str, str, float, bool]:
    image_paths = [str(p) for p in payload.get("image_paths") or []]
    if not image_paths:
        raise ValueError("bagel_rm_image_scorer: payload has no image_paths")
    extra_info = dict(payload.get("extra_info") or {})
    knobs = dict(payload.get("scorer_knobs") or {})
    knobs.setdefault("good_enough_threshold", extra_info.get("good_enough_threshold"))
    if knobs.get("good_enough_threshold") is None:
        raise ValueError(
            "bagel_rm_image_scorer: good_enough_threshold missing from payload "
            "scorer_knobs/extra_info; the loop must stamp agentic scorer knobs"
        )
    knobs["good_enough_threshold"] = float(knobs["good_enough_threshold"])
    knobs = _resolve_judge_endpoint(knobs, manager_kwargs)
    raw_request = extra_info.get("raw_prompt")
    user_request = (
        raw_request.strip()
        if isinstance(raw_request, str) and raw_request.strip()
        else str(extra_info.get("user_prompt") or "")
    )
    reference_paths = [str(p) for p in payload.get("reference_paths") or []]
    notes = (
        f"reference images: {', '.join(reference_paths)}"
        if reference_paths
        else str(extra_info.get("judge_notes") or "")
    )
    if (
        knobs.get("score_backend", "unified_reward_rubric") != "unified_reward_rubric"
        or knobs.get("corl_reward_version", "v2") != "v2"
    ):
        raise ValueError("BAGEL requires v2 UnifiedReward with rubric feedback")
    if not user_request:
        raise ValueError("V2 image scorer requires original user request")
    rubric_weight = float(knobs.get("gen_rubric_weight", DEFAULT_GEN_RUBRIC_WEIGHT))
    if not 0.0 <= rubric_weight <= 1.0:
        raise ValueError(f"gen_rubric_weight must be in [0, 1], got {rubric_weight}")
    return image_paths, knobs, user_request, notes, rubric_weight, bool(knobs.get("stop_requires_rubric", True))


def compute_score(
    data_source: str = "",
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Dispatch on payload shape: mid-loop image scoring vs post-hoc episode scoring.

    Args:
        data_source: Unused; kept for the verl ``compute_score`` signature.
        solution_str: Decoded trajectory text. The reward managers pass this for a *token*
            response: ``NaiveRewardManager`` from its own decode, and ``VisualRewardManager``
            for the Bagel lane, whose episode is a Hermes text trajectory
            (``_is_token_response``). Unused when the in-loop payload is present — that
            carries image paths, not text.
        ground_truth: Episode ground truth, forwarded to the episode scorer.
        extra_info: Manager-forwarded metadata. Carries ``bagel_corl`` →
            mid-loop GEN scoring; absent → post-hoc episode scoring.
        **kwargs: Manager-supplied scorer extras. ``reward_router_address`` and
            ``model_name`` (``VisualRewardManager`` with a deployed reward model)
            are consumed to scope the judge to the reward pool's own model.

    Returns:
        Flat dict with ``score`` plus metric keys (``sample_scores``,
        ``sample_good_enough``, ``good_enough`` for the in-loop path). Flat, not
        nested under ``reward_extra_info``: the manager does the nesting.

    Raises:
        ValueError: If the payload is malformed, ``good_enough_threshold`` is
            missing, or any image fails to score (fail-loud, no zero-fill).
    """
    payload = _mid_loop_payload(extra_info)
    if payload is None:
        from verl_omni.utils.reward_score.bagel_corl_multidim_reward import compute_score as episode_compute_score

        return episode_compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            **kwargs,
        )

    image_paths, knobs, user_request, notes, rubric_weight, stop_requires_rubric = _prepare_scoring_context(
        payload, kwargs
    )

    scores: list[float] = []
    flags: list[bool] = []
    per_image: list[dict[str, Any]] = []
    sample_axes: list[dict[str, float]] = []
    sample_judge: list[dict[str, Any] | None] = []
    failed: list[str] = []
    for path in image_paths:
        item = _score_one_image(
            path=path,
            rubric_weight=rubric_weight,
            stop_requires_rubric=stop_requires_rubric,
            user_request=user_request,
            notes=notes,
            knobs=knobs,
        )
        if item is None:
            failed.append(path)
            continue
        score, good_enough, axes, judge_row = item
        if axes is not None:
            sample_axes.append(axes)
        if judge_row is not None:
            sample_judge.append(judge_row)
        if not math.isfinite(float(score)):
            raise ValueError("bagel_rm_image_scorer: nonfinite quality; refusing zero-fill")
        scores.append(score)
        flags.append(good_enough)
        per_image.append({"image_path": path, "score": score, "good_enough": good_enough})
    if failed:
        raise ValueError(
            f"bagel_rm_image_scorer: failed to score {len(failed)}/{len(image_paths)} image(s) "
            f"(first: {failed[0]}); refusing zero-fill for FlowGRPO"
        )

    reward_score = sum(scores) / len(scores)
    # Flat, manager-shaped dict: NaiveRewardManager does result["score"] and merges
    # every key into reward_extra_info, which is where parse_rm_result looks for
    # sample_scores / sample_good_enough. Nesting these under reward_extra_info
    # here would KeyError on "score" before scoring ever returns.
    result = {
        "score": float(reward_score),
        "sample_scores": scores,
        "sample_good_enough": flags,
        "good_enough": all(flags),
        "per_image": per_image,
    }
    result["sample_axes"] = sample_axes
    result["sample_judge"] = sample_judge
    return result
