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
"""Multimodal on-policy self-distillation (SDPO / OPSD) helpers.

Provides:
- Privileged context selection per rollout group (sibling winning rollout,
  verifier text feedback, reference solution for OPSD down to ``rollout.n=1``,
  and fallback marking for GSPO/GRPO).
- Multimodal-preserving teacher reprompting that keeps image/audio/video
  content blocks, raw media payloads, and processor tensors intact while
  injecting privileged text context.
- Exact response-token alignment mapping teacher sequence logprobs and top-k
  token IDs from length ``P_t + R`` back onto student sequence length ``P_s + R``
  matching verl's ``no_padding_2_padding`` left-shift convention.
"""

from __future__ import annotations

import string
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from verl_omni.workers.config.omni.distillation import SelfDistillationConfig

__all__ = [
    "MEDIA_BLOCK_SPECS",
    "MEDIA_BLOCK_TYPES",
    "SELF_DISTILLATION_PROMPT_FIELD",
    "RepromptedTeacherSample",
    "TeacherContextDecision",
    "align_teacher_sequence_outputs",
    "build_multimodal_teacher_prompt",
    "build_neutral_teacher_outputs",
    "extract_sequence_rewards",
    "format_privileged_context",
    "reprompt_multimodal_messages",
    "select_teacher_contexts",
    "summarize_self_distillation_metrics",
]

MEDIA_BLOCK_SPECS: dict[str, tuple[str, str, str]] = {
    "image": ("images", "image", "image_url"),
    "image_url": ("images", "image", "image_url"),
    "audio": ("audios", "audio", "audio_url"),
    "audio_url": ("audios", "audio", "audio_url"),
    "video": ("videos", "video", "video_url"),
    "video_url": ("videos", "video", "video_url"),
}
MEDIA_BLOCK_TYPES: frozenset[str] = frozenset(MEDIA_BLOCK_SPECS)

# Dataset parquet scripts stamp teacher-prompt wording under this extra_info key.
SELF_DISTILLATION_PROMPT_FIELD = "self_distillation"


@dataclass(frozen=True)
class TeacherContextDecision:
    """Privileged context selection decision for one rollout sample."""

    has_context: bool
    source: str
    demonstration: Optional[str] = None
    feedback: Optional[str] = None
    reference_solution: Optional[str] = None
    sibling_index: Optional[int] = None
    sibling_reward: Optional[float] = None
    privileged_text: str = ""
    reprompt_template: str = ""


@dataclass
class RepromptedTeacherSample:
    """Reprompted multimodal teacher input aligned with its original media payloads."""

    teacher_messages: Any
    teacher_prompt_ids: list[int]
    multi_modal_data: dict[str, Any] = field(default_factory=dict)
    mm_processor_kwargs: dict[str, Any] = field(default_factory=dict)
    added_prompt_tokens: int = 0
    trimmed_context: bool = False
    context_retained: bool = True


def _unwrap_scalar(value: Any) -> Any:
    """Unwrap 0-d numpy/torch scalars and NonTensorData wrappers."""
    if hasattr(value, "data") and type(value).__name__ == "NonTensorData":
        value = value.data
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        return value.item()
    return value


def _extract_non_empty_text(value: Any) -> Optional[str]:
    """Normalize arbitrary feedback/reference metadata into a stripped non-empty string."""
    value = _unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if isinstance(value, Mapping):
        for candidate_key in ("solution", "reference", "ground_truth", "answer", "feedback", "text"):
            if candidate_key in value:
                nested = _extract_non_empty_text(value[candidate_key])
                if nested is not None:
                    return nested
        return None
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        parts = [text for item in value if (text := _extract_non_empty_text(item)) is not None]
        return "\n".join(parts) if parts else None
    text = str(value).strip()
    return text if text else None


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text to ``max_chars`` characters cleanly."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def extract_sequence_rewards(rm_scores: torch.Tensor) -> list[float]:
    """Sum per-token jagged ``rm_scores`` into one scalar reward per sample."""
    if not isinstance(rm_scores, torch.Tensor) or not rm_scores.is_nested:
        raise TypeError(f"Expected jagged nested torch.Tensor for rm_scores, got {type(rm_scores).__name__}.")
    return [float(row.sum().item()) for row in rm_scores.unbind()]


def _prompt_block(extra_info: Any) -> Optional[Mapping[str, Any]]:
    """Return the dataset-stamped self-distillation prompt block, if present."""
    row = _unwrap_scalar(extra_info)
    if not isinstance(row, Mapping):
        return None
    block = row.get(SELF_DISTILLATION_PROMPT_FIELD)
    if not isinstance(block, Mapping):
        return None
    return block


def _replacement_field(placeholder: str) -> str:
    """Return the ``str.format`` field name inside ``{placeholder}``."""
    if len(placeholder) >= 3 and placeholder.startswith("{") and placeholder.endswith("}"):
        return placeholder[1:-1]
    return placeholder


def _has_replacement_field(template: str, field: str) -> bool:
    """True when ``template`` has an active ``str.format`` field named ``field``.

    Doubled braces such as ``{{text}}`` are literal text, not a replacement field.
    """
    try:
        parsed = string.Formatter().parse(template)
    except ValueError:
        return False
    return any(name == field for _, name, _, _ in parsed)


def _require_prompt_template(template: Any, *, key: str, placeholder: str, index: int) -> str:
    """Return a dataset prompt template, or raise when the parquet row did not stamp one."""
    field = _replacement_field(placeholder)
    if not isinstance(template, str) or not _has_replacement_field(template, field):
        raise ValueError(
            f"Sample {index} is missing extra_info[{SELF_DISTILLATION_PROMPT_FIELD!r}][{key!r}] "
            f"with an active {placeholder!r} replacement field. Stamp self-distillation prompt templates "
            "in the dataset's parquet preparation script."
        )
    return template


def _apply_text_template(template: Any, text: str, *, key: str, index: int) -> str:
    """Fill a ``{text}`` section template from the dataset parquet row."""
    resolved = _require_prompt_template(template, key=key, placeholder="{text}", index=index)
    return resolved.format(text=text)


def format_privileged_context(
    *,
    demonstration: Optional[str] = None,
    feedback: Optional[str] = None,
    reference_solution: Optional[str] = None,
    demonstration_template: Optional[str] = None,
    feedback_template: Optional[str] = None,
    reference_template: Optional[str] = None,
    max_demonstration_chars: int = 4096,
    max_feedback_chars: int = 2048,
    sample_index: int = 0,
) -> str:
    """Apply dataset section templates to privileged sibling, feedback, or reference text."""
    sections: list[str] = []
    if demonstration:
        clipped = _truncate_text(demonstration.strip(), max_demonstration_chars)
        sections.append(
            _apply_text_template(demonstration_template, clipped, key="demonstration_template", index=sample_index)
        )
    if reference_solution:
        clipped = _truncate_text(reference_solution.strip(), max_demonstration_chars)
        sections.append(_apply_text_template(reference_template, clipped, key="reference_template", index=sample_index))
    if feedback:
        clipped = _truncate_text(feedback.strip(), max_feedback_chars)
        sections.append(_apply_text_template(feedback_template, clipped, key="feedback_template", index=sample_index))
    return "\n\n".join(sections)


def _compose_privileged_prompt(
    *,
    index: int,
    extra_infos: Optional[Sequence[Any]],
    demonstration: Optional[str],
    feedback: Optional[str],
    reference_solution: Optional[str],
    max_demonstration_chars: int,
    max_feedback_chars: int,
) -> tuple[str, str]:
    """Format privileged text with the row's parquet prompt templates."""
    if not demonstration and not feedback and not reference_solution:
        return "", ""
    prompt_block = _prompt_block(extra_infos[index]) if extra_infos is not None and index < len(extra_infos) else None
    privileged = format_privileged_context(
        demonstration=demonstration,
        feedback=feedback,
        reference_solution=reference_solution,
        demonstration_template=None if prompt_block is None else prompt_block.get("demonstration_template"),
        feedback_template=None if prompt_block is None else prompt_block.get("feedback_template"),
        reference_template=None if prompt_block is None else prompt_block.get("reference_template"),
        max_demonstration_chars=max_demonstration_chars,
        max_feedback_chars=max_feedback_chars,
        sample_index=index,
    )
    if not privileged:
        return "", ""
    reprompt_template = _require_prompt_template(
        None if prompt_block is None else prompt_block.get("reprompt_template"),
        key="reprompt_template",
        placeholder="{context}",
        index=index,
    )
    return privileged, reprompt_template


def _lookup_row_field(
    index: int,
    key: str,
    sources: Sequence[Optional[Sequence[Any]]],
) -> Optional[str]:
    """Find a non-empty text value for sample ``index`` across candidate metadata tables."""
    for table in sources:
        if table is None or index >= len(table):
            continue
        row = _unwrap_scalar(table[index])
        if isinstance(row, Mapping):
            if key in row:
                found = _extract_non_empty_text(row[key])
                if found is not None:
                    return found
        elif key == "":
            found = _extract_non_empty_text(row)
            if found is not None:
                return found
    return None


def _select_best_sibling_demo(
    idx: int,
    group_indices: Sequence[int],
    response_texts: Sequence[str],
    rewards: Sequence[float],
    config: SelfDistillationConfig,
) -> tuple[Optional[int], Optional[float], Optional[str]]:
    """Pick the highest-reward (then shortest, then earliest) qualifying sibling rollout."""
    if config.mode not in ("sdpo", "auto"):
        return None, None, None
    best_key: Optional[tuple[float, int, int]] = None
    sibling_idx: Optional[int] = None
    sibling_reward: Optional[float] = None
    sibling_demo: Optional[str] = None
    for cand_idx in group_indices:
        if config.dont_reprompt_on_self_success and cand_idx == idx:
            continue
        cand_reward = float(rewards[cand_idx])
        if cand_reward < float(config.reward_threshold):
            continue
        cand_text = response_texts[cand_idx].strip()
        if not cand_text:
            continue
        # Highest reward first, then shorter response, then earlier index.
        sort_key = (cand_reward, -len(cand_text), -cand_idx)
        if best_key is None or sort_key > best_key:
            best_key = sort_key
            sibling_idx = cand_idx
            sibling_reward = cand_reward
            sibling_demo = cand_text
    return sibling_idx, sibling_reward, sibling_demo


def _resolve_mode_privileged_inputs(
    mode: str,
    sibling_demo: Optional[str],
    feedback_text: Optional[str],
    reference_text: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Select active (demonstration, feedback, reference) tuple for the configured mode."""
    if mode == "sdpo":
        return sibling_demo, feedback_text, None
    if mode == "opsd":
        return None, None, reference_text
    # auto: prefer SDPO sibling/feedback, fall back to OPSD reference.
    if sibling_demo is not None or feedback_text is not None:
        return sibling_demo, feedback_text, None
    return None, None, reference_text


def select_teacher_contexts(
    *,
    uids: Sequence[Any],
    response_texts: Sequence[str],
    rewards: Sequence[float],
    config: SelfDistillationConfig,
    extra_infos: Optional[Sequence[Any]] = None,
    reward_extra_infos: Optional[Sequence[Any]] = None,
    reward_models: Optional[Sequence[Any]] = None,
    feedbacks: Optional[Sequence[Any]] = None,
    reference_solutions: Optional[Sequence[Any]] = None,
) -> list[TeacherContextDecision]:
    """Select per-sample privileged context for SDPO, OPSD, or auto self-distillation.

    Args:
        uids: Group identifiers aligning rollouts generated from the same prompt.
        response_texts: Decoded student responses, one per sample.
        rewards: Sequence-level scalar rewards, one per sample.
        config: ``SelfDistillationConfig`` controlling mode and thresholds.
        extra_infos: Optional per-sample ``extra_info`` dicts. Teacher-prompt wording is read
            from ``extra_info["self_distillation"]`` when a sample has privileged context.
        reward_extra_infos: Optional per-sample ``reward_extra_info`` dicts.
        reward_models: Optional per-sample ``reward_model`` dicts (containing e.g.
            ``ground_truth``).
        feedbacks: Optional explicit per-sample verifier feedback strings.
        reference_solutions: Optional explicit per-sample reference solutions.

    Returns:
        List of ``TeacherContextDecision`` objects aligned 1-to-1 with inputs.
    """
    n = len(uids)
    if len(response_texts) != n or len(rewards) != n:
        raise ValueError(
            f"Length mismatch: len(uids)={n}, len(response_texts)={len(response_texts)}, len(rewards)={len(rewards)}."
        )

    groups: dict[Any, list[int]] = defaultdict(list)
    for idx, uid in enumerate(uids):
        groups[_unwrap_scalar(uid)].append(idx)

    decisions: list[TeacherContextDecision] = []
    for idx in range(n):
        group_indices = groups[_unwrap_scalar(uids[idx])]
        sibling_idx, sibling_reward, sibling_demo = _select_best_sibling_demo(
            idx, group_indices, response_texts, rewards, config
        )

        feedback_text: Optional[str] = None
        if config.mode in ("sdpo", "auto") and config.include_environment_feedback:
            if feedbacks is not None and idx < len(feedbacks):
                feedback_text = _extract_non_empty_text(feedbacks[idx])
            if feedback_text is None:
                feedback_text = _lookup_row_field(
                    idx,
                    config.environment_feedback_key,
                    (reward_extra_infos, extra_infos),
                )

        reference_text: Optional[str] = None
        if config.mode in ("opsd", "auto"):
            if reference_solutions is not None and idx < len(reference_solutions):
                reference_text = _extract_non_empty_text(reference_solutions[idx])
            if reference_text is None:
                reference_text = _lookup_row_field(
                    idx,
                    config.reference_solution_key,
                    (reward_models, extra_infos, reward_extra_infos),
                )

        use_demo, use_fb, use_ref = _resolve_mode_privileged_inputs(
            config.mode, sibling_demo, feedback_text, reference_text
        )
        privileged, reprompt_template = _compose_privileged_prompt(
            index=idx,
            extra_infos=extra_infos,
            demonstration=use_demo,
            feedback=use_fb,
            reference_solution=use_ref,
            max_demonstration_chars=config.max_demonstration_chars,
            max_feedback_chars=config.max_feedback_chars,
        )
        if not privileged:
            decisions.append(TeacherContextDecision(has_context=False, source="none"))
            continue

        source_parts = [
            label
            for label, val in (("sibling", use_demo), ("reference", use_ref), ("feedback", use_fb))
            if val is not None
        ]
        decisions.append(
            TeacherContextDecision(
                has_context=True,
                source="+".join(source_parts),
                demonstration=use_demo,
                feedback=use_fb,
                reference_solution=use_ref,
                sibling_index=sibling_idx if use_demo is not None else None,
                sibling_reward=sibling_reward if use_demo is not None else None,
                privileged_text=privileged,
                reprompt_template=reprompt_template,
            )
        )

    return decisions


def _shallow_copy_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Copy message containers without deep-copying heavy image/audio objects."""
    copied: list[dict[str, Any]] = []
    for msg in messages:
        new_msg = dict(msg)
        content = new_msg.get("content")
        if isinstance(content, list):
            new_msg["content"] = [dict(block) if isinstance(block, Mapping) else block for block in content]
        copied.append(new_msg)
    return copied


def reprompt_multimodal_messages(
    raw_prompt: Any,
    privileged_text: str,
    *,
    reprompt_template: str = "{context}",
) -> Any:
    """Inject privileged text into a chat message list or prompt string without touching media blocks.

    For structured multimodal chat messages (e.g. Qwen3-Omni / Qwen2.5-VL where
    ``content`` is a list of ``{"type": "image"|"audio"|"video"|"text", ...}``
    blocks), all media blocks are preserved in their exact original order and
    the privileged text is appended as a trailing text block on the last user
    turn.
    """
    if not privileged_text:
        return raw_prompt

    injected = reprompt_template.format(context=privileged_text)

    if isinstance(raw_prompt, str):
        return f"{raw_prompt}{injected}"

    if not isinstance(raw_prompt, Sequence) or isinstance(raw_prompt, bytes | bytearray):
        raise TypeError(f"Unsupported raw_prompt type for reprompting: {type(raw_prompt).__name__}")

    messages = _shallow_copy_messages(raw_prompt)
    if not messages:
        return [{"role": "user", "content": injected.lstrip()}]

    target_idx: Optional[int] = None
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "user":
            target_idx = idx
            break

    if target_idx is None:
        messages.append({"role": "user", "content": injected.lstrip()})
        return messages

    target = messages[target_idx]
    content = target.get("content")
    if isinstance(content, str):
        target["content"] = f"{content}{injected}"
    elif isinstance(content, list):
        # Append strictly after existing media/text blocks so media placeholder order never shifts.
        content.append({"type": "text", "text": injected})
    elif content is None:
        target["content"] = injected.lstrip()
    else:
        raise TypeError(f"Unsupported message content type: {type(content).__name__}")

    return messages


def _encode_text_token_len(tokenizer: Any, text: str) -> int:
    """Measure token length of a plain text snippet using the tokenizer alone."""
    if hasattr(tokenizer, "encode"):
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _tokenize_teacher_prompt(
    teacher_messages: Any,
    *,
    tokenizer: Any,
    processor: Any = None,
    multi_modal_data: Optional[Mapping[str, Any]] = None,
    mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
) -> list[int]:
    """Render and tokenize a reprompted multimodal teacher prompt."""
    mm_data = dict(multi_modal_data or {})
    proc_kwargs = dict(mm_processor_kwargs or {})
    if isinstance(teacher_messages, str):
        rendered_text = teacher_messages
    elif processor is not None and hasattr(processor, "apply_chat_template"):
        rendered_text = processor.apply_chat_template(
            teacher_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    elif hasattr(tokenizer, "apply_chat_template"):
        rendered_text = tokenizer.apply_chat_template(
            teacher_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        raise TypeError("Rendering structured teacher messages requires a processor or tokenizer chat template.")

    if processor is not None and callable(processor):
        call_kwargs: dict[str, Any] = {"text": [rendered_text], "return_tensors": "pt", **proc_kwargs}
        if mm_data.get("images") is not None:
            call_kwargs["images"] = mm_data["images"]
        if mm_data.get("videos") is not None:
            call_kwargs["videos"] = mm_data["videos"]
        if mm_data.get("audios") is not None:
            call_kwargs["audio"] = mm_data["audios"]
        encoded = processor(**call_kwargs)
        input_ids = encoded["input_ids"]
        if isinstance(input_ids, torch.Tensor):
            return [int(x) for x in input_ids[0].tolist()]
        return [int(x) for x in input_ids[0]]

    if hasattr(tokenizer, "encode"):
        return [int(x) for x in tokenizer.encode(rendered_text, add_special_tokens=False)]
    encoded = tokenizer(rendered_text, add_special_tokens=False)
    return [int(x) for x in encoded["input_ids"]]


def _fit_privileged_text_to_budget(
    privileged_text: str,
    *,
    reprompt_template: str,
    tokenizer: Any,
    allowed_added_tokens: Optional[int],
) -> tuple[str, bool, bool]:
    """Trim ``privileged_text`` to fit ``allowed_added_tokens`` using tokenizer length alone.

    Returns ``(fitted_text, trimmed, context_retained)``.
    """
    if not privileged_text.strip():
        return "", False, False
    if allowed_added_tokens is None:
        return privileged_text, False, True
    if allowed_added_tokens <= 0:
        return "", True, False
    if _encode_text_token_len(tokenizer, reprompt_template.format(context=privileged_text)) <= allowed_added_tokens:
        return privileged_text, False, True

    lo, hi = 1, len(privileged_text)
    best_text: Optional[str] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = privileged_text[:mid].rstrip()
        if not candidate:
            lo = mid + 1
            continue
        if _encode_text_token_len(tokenizer, reprompt_template.format(context=candidate)) <= allowed_added_tokens:
            best_text = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best_text is None:
        return "", True, False
    return best_text, True, True


def build_multimodal_teacher_prompt(
    *,
    raw_prompt: Any,
    student_prompt_ids: Sequence[int],
    privileged_text: str,
    tokenizer: Any,
    processor: Any = None,
    multi_modal_data: Optional[Mapping[str, Any]] = None,
    mm_processor_kwargs: Optional[Mapping[str, Any]] = None,
    config: Optional[SelfDistillationConfig] = None,
    max_prompt_tokens: Optional[int] = None,
    reprompt_template: str = "{context}",
) -> RepromptedTeacherSample:
    """Build a tokenized multimodal teacher prompt while preserving media blocks and payloads.

    When ``config.max_reprompt_tokens`` or ``max_prompt_tokens`` is set, the
    injected ``privileged_text`` is budgeted using the tokenizer alone on top
    of ``len(student_prompt_ids)`` so media preprocessing runs at most once.
    If no nonempty prefix of ``privileged_text`` fits, ``context_retained`` is
    set to ``False`` so the caller can route the sample to fallback.
    """
    cfg = config or SelfDistillationConfig(enabled=True)
    mm_data = dict(multi_modal_data or {})
    proc_kwargs = dict(mm_processor_kwargs or {})
    if privileged_text and not _has_replacement_field(reprompt_template, "context"):
        raise ValueError("reprompt_template must contain an active '{context}' replacement field.")

    budget_candidates = [b for b in (cfg.max_reprompt_tokens, max_prompt_tokens) if b is not None]
    effective_budget: Optional[int] = min(budget_candidates) if budget_candidates else None
    allowed_added_tokens = effective_budget - len(student_prompt_ids) if effective_budget is not None else None

    fitted_text, trimmed, context_retained = _fit_privileged_text_to_budget(
        privileged_text,
        reprompt_template=reprompt_template,
        tokenizer=tokenizer,
        allowed_added_tokens=allowed_added_tokens,
    )
    if not context_retained:
        return RepromptedTeacherSample(
            teacher_messages=raw_prompt,
            teacher_prompt_ids=list(student_prompt_ids),
            multi_modal_data=mm_data,
            mm_processor_kwargs=proc_kwargs,
            added_prompt_tokens=0,
            trimmed_context=trimmed,
            context_retained=False,
        )

    teacher_messages = reprompt_multimodal_messages(
        raw_prompt,
        fitted_text,
        reprompt_template=reprompt_template,
    )
    teacher_prompt_ids = _tokenize_teacher_prompt(
        teacher_messages,
        tokenizer=tokenizer,
        processor=processor,
        multi_modal_data=mm_data,
        mm_processor_kwargs=proc_kwargs,
    )
    # Guard against 1-2 token BPE/chat-template boundary overshoot exceeding max_model_len.
    if effective_budget is not None and len(teacher_prompt_ids) > effective_budget:
        overshoot = len(teacher_prompt_ids) - effective_budget
        tighter_added = (allowed_added_tokens if allowed_added_tokens is not None else 0) - overshoot
        fitted_text, _, context_retained = _fit_privileged_text_to_budget(
            privileged_text,
            reprompt_template=reprompt_template,
            tokenizer=tokenizer,
            allowed_added_tokens=tighter_added,
        )
        trimmed = True
        if context_retained:
            teacher_messages = reprompt_multimodal_messages(
                raw_prompt,
                fitted_text,
                reprompt_template=reprompt_template,
            )
            teacher_prompt_ids = _tokenize_teacher_prompt(
                teacher_messages,
                tokenizer=tokenizer,
                processor=processor,
                multi_modal_data=mm_data,
                mm_processor_kwargs=proc_kwargs,
            )
        if not context_retained or len(teacher_prompt_ids) > effective_budget:
            return RepromptedTeacherSample(
                teacher_messages=raw_prompt,
                teacher_prompt_ids=list(student_prompt_ids),
                multi_modal_data=mm_data,
                mm_processor_kwargs=proc_kwargs,
                added_prompt_tokens=0,
                trimmed_context=True,
                context_retained=False,
            )
    return RepromptedTeacherSample(
        teacher_messages=teacher_messages,
        teacher_prompt_ids=teacher_prompt_ids,
        multi_modal_data=mm_data,
        mm_processor_kwargs=proc_kwargs,
        added_prompt_tokens=len(teacher_prompt_ids) - len(student_prompt_ids),
        trimmed_context=trimmed,
        context_retained=True,
    )


def align_teacher_sequence_outputs(
    *,
    teacher_logprobs: torch.Tensor,
    teacher_ids: Optional[torch.Tensor],
    teacher_prompt_len: int,
    student_prompt_len: int,
    response_len: int,
    pad_token_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align reprompted teacher outputs onto student sequence positions.

    Matches verl's ``extract_prompt_logprobs`` / ``no_padding_2_padding``
    left-shifted layout: for a sequence of prompt length ``P`` and response
    length ``R``, predictions for ``response[0..R-1]`` sit at indices
    ``[P - 1 : P + R - 1]`` inside a tensor of shape ``(P + R, K)``.

    Also accepts response-only tensors of shape ``(R, K)`` (or ``(R,)``) when
    teacher logprobs were already sliced to response tokens.

    Args:
        teacher_logprobs: Teacher logprobs of shape ``(P_t + R, K)``, ``(P_t + R,)``,
            ``(R, K)``, or ``(R,)``.
        teacher_ids: Optional teacher token IDs matching ``teacher_logprobs`` shape.
        teacher_prompt_len: Token length ``P_t >= 1`` of the reprompted teacher prompt.
        student_prompt_len: Token length ``P_s >= 1`` of the original student prompt.
        response_len: Number of student response tokens ``R >= 0``.
        pad_token_id: Fill value for non-response prompt/terminal slots in ``aligned_ids``.

    Returns:
        Tuple ``(aligned_ids, aligned_logprobs)`` each of shape ``(P_s + R, K)``.
    """
    if student_prompt_len <= 0:
        raise ValueError(f"student_prompt_len must be >= 1, got {student_prompt_len}.")
    if teacher_prompt_len <= 0:
        raise ValueError(f"teacher_prompt_len must be >= 1, got {teacher_prompt_len}.")
    if response_len < 0:
        raise ValueError(f"response_len must be >= 0, got {response_len}.")

    lp = teacher_logprobs.unsqueeze(-1) if teacher_logprobs.ndim == 1 else teacher_logprobs
    if lp.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D teacher_logprobs, got shape {tuple(teacher_logprobs.shape)}.")

    topk = lp.shape[1]
    if teacher_ids is None:
        tids = torch.full(lp.shape, pad_token_id, dtype=torch.int32, device=lp.device)
    else:
        tids = teacher_ids.unsqueeze(-1) if teacher_ids.ndim == 1 else teacher_ids
        if tids.shape != lp.shape:
            raise ValueError(
                f"teacher_ids shape {tuple(tids.shape)} does not match teacher_logprobs shape {tuple(lp.shape)}."
            )

    expected_full_len = teacher_prompt_len + response_len
    if lp.shape[0] == expected_full_len:
        resp_lp = lp[teacher_prompt_len - 1 : teacher_prompt_len + response_len - 1]
        resp_ids = tids[teacher_prompt_len - 1 : teacher_prompt_len + response_len - 1]
    elif lp.shape[0] == response_len:
        resp_lp = lp
        resp_ids = tids
    else:
        raise ValueError(
            f"teacher_logprobs length {lp.shape[0]} matches neither teacher sequence length "
            f"({expected_full_len}) nor response_len ({response_len})."
        )

    student_seq_len = student_prompt_len + response_len
    aligned_lp = torch.zeros((student_seq_len, topk), dtype=lp.dtype, device=lp.device)
    aligned_ids = torch.full((student_seq_len, topk), pad_token_id, dtype=tids.dtype, device=tids.device)
    if response_len > 0:
        aligned_lp[student_prompt_len - 1 : student_prompt_len + response_len - 1] = resp_lp
        aligned_ids[student_prompt_len - 1 : student_prompt_len + response_len - 1] = resp_ids

    return aligned_ids, aligned_lp


def build_neutral_teacher_outputs(
    *,
    student_prompt_len: int,
    response_len: int,
    topk: int = 1,
    pad_token_id: int = 0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build zero/pad teacher tensors of shape ``(P_s + R, topk)`` for fallback samples."""
    seq_len = student_prompt_len + response_len
    neutral_ids = torch.full((seq_len, topk), pad_token_id, dtype=torch.int32)
    neutral_logprobs = torch.zeros((seq_len, topk), dtype=dtype)
    return neutral_ids, neutral_logprobs


def summarize_self_distillation_metrics(
    decisions: Sequence[TeacherContextDecision],
    *,
    added_prompt_tokens: Optional[Sequence[int]] = None,
    fallback_to_pg: bool = True,
) -> dict[str, float]:
    """Compute scalar logging metrics summarizing self-distillation coverage for one batch."""
    total = len(decisions)
    if total == 0:
        return {}
    valid = sum(1 for d in decisions if d.has_context)
    fallback = total - valid if fallback_to_pg else 0
    sibling = sum(1 for d in decisions if d.has_context and "sibling" in d.source)
    feedback = sum(1 for d in decisions if d.has_context and "feedback" in d.source)
    reference = sum(1 for d in decisions if d.has_context and "reference" in d.source)
    metrics: dict[str, float] = {
        "self_distillation/valid_ratio": valid / total,
        "self_distillation/fallback_ratio": fallback / total,
        "self_distillation/source_sibling_ratio": sibling / total,
        "self_distillation/source_feedback_ratio": feedback / total,
        "self_distillation/source_reference_ratio": reference / total,
    }
    if added_prompt_tokens:
        metrics["self_distillation/mean_reprompt_delta_tokens"] = float(
            sum(added_prompt_tokens) / len(added_prompt_tokens)
        )
    return metrics
