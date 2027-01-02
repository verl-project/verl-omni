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

import re
import unicodedata
from typing import Any

_ANSWER_PATTERN = re.compile(r"<answer\s*>(.*?)</answer\s*>", flags=re.IGNORECASE | re.DOTALL)
_FISH_ANSWER_TAG = re.compile(r"<\s*/?\s*answer\b", re.IGNORECASE)


def _normalize_answer(value: Any) -> str:
    surrounding_punctuation = " \t\r\n\"'`“”‘’.,;:!?！？。，；："
    value = unicodedata.normalize("NFKC", str(value))
    value = " ".join(value.split())
    return value.strip(surrounding_punctuation).casefold()


def _ground_truth_fields(ground_truth: Any) -> tuple[str, list[str], list[int]]:
    if isinstance(ground_truth, str):
        return ground_truth, [ground_truth], [0]
    if not isinstance(ground_truth, dict):
        raise TypeError(f"AudioMCQ ground truth must be a string or dictionary, got {type(ground_truth)}")

    answer = str(ground_truth["answer"])
    choices = [str(choice) for choice in ground_truth["choices"]]
    normalized_answer = _normalize_answer(answer)
    matching_indices = [index for index, choice in enumerate(choices) if _normalize_answer(choice) == normalized_answer]
    if not matching_indices:
        raise ValueError("AudioMCQ answer is absent from choices")

    if "correct_choice_indices" in ground_truth:
        correct_choice_indices = [int(index) for index in ground_truth["correct_choice_indices"]]
        if set(correct_choice_indices) != set(matching_indices):
            raise ValueError("AudioMCQ correct_choice_indices disagree with answer-equivalent choices")
    elif "correct_choice_index" in ground_truth:
        correct_choice_index = int(ground_truth["correct_choice_index"])
        if correct_choice_index not in matching_indices:
            raise ValueError("AudioMCQ answer and correct_choice_index disagree")
        correct_choice_indices = matching_indices
    else:
        correct_choice_indices = matching_indices
    if not correct_choice_indices or any(not 0 <= index < len(choices) for index in correct_choice_indices):
        raise ValueError(f"correct_choice_indices {correct_choice_indices} are outside {len(choices)} choices")
    return answer, choices, correct_choice_indices


def compute_score(solution_str: str, ground_truth: Any, **kwargs) -> dict[str, float]:
    """Score an AudioMCQ response using exact answer text or an exact choice label."""
    answer, _, correct_choice_indices = _ground_truth_fields(ground_truth)
    matches = _ANSWER_PATTERN.findall(solution_str)
    if not matches:
        return {"score": 0.0, "content_correct": 0.0, "format_valid": 0.0}

    normalized_matches = [_normalize_answer(match) for match in matches]
    conflicting_tags = len(set(normalized_matches)) > 1
    format_valid = len(matches) == 1 and bool(normalized_matches[-1])
    if conflicting_tags or not normalized_matches[-1]:
        return {"score": 0.0, "content_correct": 0.0, "format_valid": float(format_valid)}

    predicted = normalized_matches[-1]
    normalized_answer = _normalize_answer(answer)
    labels = [chr(ord("a") + index) for index in correct_choice_indices]
    label_forms = {form for label in labels for form in (label, f"{label})", f"({label})")}
    content_correct = predicted == normalized_answer or predicted in label_forms

    return {
        "score": float(content_correct),
        "content_correct": float(content_correct),
        "format_valid": float(format_valid),
    }


def compute_score_fish_thinking(solution_str: str, ground_truth: Any, **kwargs: Any) -> dict[str, float]:
    """Score the completion after the Fish chat template has opened the thinking block."""
    reasoning, end, final = solution_str.partition("</think>")
    if not end:
        final = solution_str
    think_valid = bool(end and reasoning.strip() and "<think>" not in solution_str and "</think>" not in final)
    if isinstance(ground_truth, str):
        answer, indices = ground_truth, []
    else:
        answer, _, indices = _ground_truth_fields(ground_truth)
    tags = _FISH_ANSWER_TAG.findall(final)
    match = _ANSWER_PATTERN.search(final) if len(tags) == 2 else None
    predicted = _normalize_answer(match.group(1) if match else final)
    format_valid = match is not None and bool(predicted)
    expected = _normalize_answer(answer)
    labels = {chr(ord("a") + index) for index in indices}
    if isinstance(ground_truth, str) and re.fullmatch("[a-z]", expected):
        labels.add(expected)
    labeled = re.fullmatch(r"\(?([a-z])[.):]\s*(.*)", predicted)
    correct = predicted == expected or predicted in labels
    if labeled and not correct:
        label, text = labeled.groups()
        correct = label in labels and (not text or _normalize_answer(text) == expected)
    if tags and not format_valid:
        correct = False
    return {
        "score": 0.8 * correct + 0.15 * format_valid + 0.05 * think_valid,
        "acc": float(correct),
        "format_valid": float(format_valid),
        "think_valid": float(think_valid),
    }
