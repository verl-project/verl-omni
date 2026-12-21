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

"""Splits a decoded rollout into turns and labels each stage for the dumps."""

from __future__ import annotations

import json
import re
from typing import Any

from verl_omni.utils.agentic.plan_protocol import plan_lines_from_prose

_QWEN_TOOL_CALL_PAT = r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>"
_QWEN_PARAM_PAT = r"<parameter=([^>\s]+)\s*>\s*(.*?)\s*</parameter>"

ADVANTAGE_POLICY = "policy"
ADVANTAGE_POLICY_AND_CUE = "policy+cue"
ADVANTAGE_CUE = "cue"
ADVANTAGE_ENV = "env"


def advantage_class(*, policy_tokens: int | None, injected_cue: bool) -> str:
    """Classify a turn by its ``response_mask`` composition.

    Args:
        policy_tokens: Count of mask=1 tokens in the turn, or ``None`` when unknown.
        injected_cue: Whether a harness-injected (mask=0) Reflection span is attached.

    Returns:
        One of ``"policy"``, ``"policy+cue"``, ``"cue"``, ``"env"``, or ``""``.
    """
    if policy_tokens is None:
        return ""
    if policy_tokens > 0:
        return ADVANTAGE_POLICY_AND_CUE if injected_cue else ADVANTAGE_POLICY
    return ADVANTAGE_CUE if injected_cue else ADVANTAGE_ENV


def _parse_hermes_call(raw: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    name = str(payload.get("name", "")).strip()
    if not name:
        return None
    args = payload.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return {"name": name, "arguments": args}


def extract_tool_calls(decoded_response: str) -> list[dict[str, Any]]:
    """Parse assistant tool calls in one decoded turn, in emission order.

    Args:
        decoded_response: Decoded assistant / trajectory text.

    Returns:
        ``[{"name": str, "arguments": dict}, ...]`` ordered by position.
    """
    calls = []
    text = decoded_response or ""
    decoder = json.JSONDecoder()
    pos = 0
    opening = re.compile(r"<tool_call>\s*", re.IGNORECASE)
    while match := opening.search(text, pos):
        pos = match.end()
        if text.startswith("{", pos):
            try:
                _, end = decoder.raw_decode(text, pos)
            except ValueError:
                depth = 1
                for tag in re.finditer(r"</?tool_call>", text[pos:], re.IGNORECASE):
                    depth += -1 if tag.group().startswith("</") else 1
                    if depth == 0:
                        pos += tag.end()
                        break
                else:
                    break
                continue
            close = re.compile(r"\s*</tool_call>", re.IGNORECASE).match(text, end)
            if close:
                call = _parse_hermes_call(text[pos:end])
                if call is not None:
                    calls.append(call)
                pos = close.end()
        elif qwen := re.compile(_QWEN_TOOL_CALL_PAT, re.IGNORECASE | re.DOTALL).match(text, match.start()):
            params = re.findall(_QWEN_PARAM_PAT, qwen.group(2), re.IGNORECASE | re.DOTALL)
            calls.append(
                {"name": qwen.group(1).strip(), "arguments": {key.strip(): value.strip() for key, value in params}}
            )
            pos = qwen.end()
    return calls


def tool_call_order(decode: str) -> list[str]:
    """Return the parsed tool names this turn calls, in emission order.

    Args:
        decode: Decoded assistant text for one turn.

    Returns:
        Tool names in emission order, e.g. ``["generate_image", "judge_image"]``.
    """
    return [call["name"] for call in extract_tool_calls(decode)]


def first_tool_call(decode: str) -> dict[str, Any] | None:
    """Return the first parsed tool call in ``decode``, or ``None``."""
    calls = extract_tool_calls(decode)
    return calls[0] if calls else None


def tool_prompt_of(call: dict[str, Any] | None) -> str:
    """Return the prompt string carried by a parsed ``generate_image`` or ``judge_image`` call."""
    if not call:
        return ""
    args = call.get("arguments") or {}
    if call.get("name") == "generate_image":
        value = args.get("prompt")
    elif call.get("name") == "judge_image":
        value = args.get("image_prompt")
    else:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _tool_call_turn_kind(called: list[str], *, cue_attached: bool, planned: bool) -> str:
    first, trailing = called[0], called[1:]
    if first == "judge_image":
        label = "call_judge_image"
    elif first == "generate_image" and cue_attached:
        label = "agent_rewrite_after_forced_reflection_then_call_generate_image"
    else:
        label = f"call_{first}"
    if planned:
        label = f"plan_then_{label}"
    for name in trailing:
        label = f"{label}_then_call_{name}"
    return label


def _cue_turn_kind(decode: str, turn_prompt: str, resp: str) -> str | None:
    empty_decode = not (decode or "").strip()
    if re.search(r"\bagentic_force_stop_max_passes=1\b", resp) or (
        empty_decode and re.search(r"\bagentic_force_stop_max_passes=1\b", turn_prompt or "")
    ):
        return "forced_reflection_max_passes_stop_cue"
    if re.search(r"\bagentic_forced_reflection=1\b", resp, re.IGNORECASE):
        if re.search(r"\bagentic_stop_decision_required=1\b", resp, re.IGNORECASE):
            return "forced_reflection_stop_cue"
        return "forced_reflection_continue"
    if empty_decode and re.search(r"\bagentic_forced_reflection=1\b", turn_prompt or "", re.IGNORECASE):
        if re.search(r"\bagentic_stop_decision_required=1\b", turn_prompt or "", re.IGNORECASE):
            return "forced_reflection_stop_cue"
        return "forced_reflection_continue"
    return None


def turn_kind(
    decode: str,
    turn_prompt: str,
    response: str = "",
    *,
    task_type: str = "",
    advantage: str = "",
) -> str:
    """Label a turn so trajectory dumps make protocol stages grep-able.

    Args:
        decode: Decoded assistant text for this turn.
        turn_prompt: Prompt / observation text feeding the turn.
        response: Optional response text used for forced-reflection cues.
        task_type: Unused monitoring metadata kept for caller signature stability.
        advantage: :func:`advantage_class` of this turn, or ``""`` when unknown.

    Returns:
        Stage label string (for example ``call_generate_image``).
    """
    del task_type
    resp = response or ""
    forced_context = f"{turn_prompt or ''}\n{resp}"
    called = tool_call_order(decode)
    mask_aware = bool(advantage)
    policy_side_ok = not mask_aware or advantage in (ADVANTAGE_POLICY, ADVANTAGE_POLICY_AND_CUE)
    cue_side_ok = not mask_aware or advantage in (ADVANTAGE_CUE, ADVANTAGE_POLICY_AND_CUE)
    cue_attached = (
        advantage in (ADVANTAGE_CUE, ADVANTAGE_POLICY_AND_CUE)
        if mask_aware
        else bool(re.search(r"\bagentic_forced_reflection=1\b", forced_context, re.IGNORECASE))
    )
    planned = policy_side_ok and bool(plan_lines_from_prose(decode or ""))
    if called and policy_side_ok:
        return _tool_call_turn_kind(called, cue_attached=cue_attached, planned=planned)
    if planned:
        return "plan"
    if (
        policy_side_ok
        and cue_attached
        and re.search(r"(?is)^\s*(?:Reflection\s*:.*?)?Done\.?\s*(?:<\|im_end\|>)?\s*$", decode or "")
        and re.search(r"\bagentic_stop_decision_required=1\b", forced_context, re.IGNORECASE)
    ):
        if re.search(r"\bagentic_force_stop_max_passes=1\b", forced_context):
            return "agent_done_after_max_passes"
        return "agent_done_after_forced_reflection"
    if cue_side_ok:
        cue_label = _cue_turn_kind(decode, turn_prompt, resp)
        if cue_label is not None:
            return cue_label
    if policy_side_ok and re.search(r"\bReflection\s*:", decode or "", re.IGNORECASE):
        return "agent_reflection_done"
    if re.search(r"\b(?:VL judge|agentic_judge)\b", turn_prompt or "", re.IGNORECASE):
        return "after_judge_feedback"
    if "path=" in (turn_prompt or "") and "agentic_tool" in (turn_prompt or ""):
        return "after_generate_image"
    return "other"


def extract_generate_image_prompts(decoded_response: str) -> list[str]:
    """Extract ordered ``generate_image`` prompts from decoded trajectory text.

    Args:
        decoded_response: Decoded assistant / trajectory text.

    Returns:
        List of prompt strings in call order.
    """
    prompts: list[str] = []
    for call in extract_tool_calls(decoded_response):
        if call["name"] != "generate_image":
            continue
        prompt = call["arguments"].get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            prompts.append(prompt.strip())
    return prompts


def split_env_blob(blob: str) -> tuple[str, str]:
    """Split mask=0 env text into turn prompt and response.

    Args:
        blob: Environment / observation text blob.

    Returns:
        ``(turn_prompt, response)``.
    """
    text = (blob or "").strip()
    if not text:
        return "", ""
    force_idx = -1
    for match in re.finditer(r"(?:^|\n)\s*Reflection\s*:", text, re.IGNORECASE):
        window = text[match.start() : match.start() + 400]
        if "agentic_forced_reflection=1" in window or force_idx < 0:
            force_idx = match.start()
            if "agentic_forced_reflection=1" in window:
                break
    if force_idx < 0 or not re.search(r"\bagentic_forced_reflection=1\b", text, re.IGNORECASE):
        return text, ""
    cut = force_idx
    preamble = text[:force_idx]
    tool_end = preamble.rfind("</tool_response>")
    if tool_end >= 0:
        turn_prompt = text[: tool_end + len("</tool_response>")].strip()
        response = text[tool_end + len("</tool_response>") :].strip()
        refl = re.search(r"Reflection\s*:", response, re.IGNORECASE)
        if refl:
            response = response[refl.start() :].strip()
        return turn_prompt, response
    return text[:cut].strip(), text[cut:].strip()


def unpad_left_ids(token_ids, pad_token_id: int | None) -> list[int]:
    """Strip left padding from prompt token ids.

    Args:
        token_ids: Prompt token ids (possibly left-padded).
        pad_token_id: Pad id, or ``None`` to return as-is.

    Returns:
        Unpadded token id list.
    """
    ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
    pads = {0}
    if pad_token_id is not None:
        pads.add(int(pad_token_id))
    start = 0
    while start < len(ids) and int(ids[start]) in pads:
        start += 1
    return [int(x) for x in ids[start:]]


def turn_record(
    *,
    turn: int,
    turn_prompt: str,
    response: str,
    decode: str,
    turn_input: str = "",
    policy_tokens: int | None = None,
    env_tokens: int | None = None,
    injected_cue: bool = False,
) -> dict[str, Any]:
    """Build one trajectory-dump turn record with mask provenance."""
    call = first_tool_call(decode)
    return {
        "turn": turn,
        "turn_prompt": turn_prompt or "",
        "turn_input": turn_input or "",
        "decode": decode or "",
        "response": response or "",
        "tool_name": call["name"] if call else "",
        "tool_prompt": tool_prompt_of(call),
        "decode_has_tool_call": "<tool_call>" in (decode or "").lower(),
        "policy_tokens": policy_tokens,
        "env_tokens": env_tokens,
        "injected_cue": bool(injected_cue),
        "turn_advantage": advantage_class(policy_tokens=policy_tokens, injected_cue=injected_cue),
    }


class _RolloutTurnSplitter:
    """Stateful splitter for ``response_mask`` model / env spans."""

    def __init__(self, token_ids, response_mask, tokenizer, prompt_ids=None):
        self.ids = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        self.mask = response_mask.tolist() if hasattr(response_mask, "tolist") else list(response_mask)
        self.tokenizer = tokenizer
        self.prompt_prefix = (
            unpad_left_ids(prompt_ids, getattr(tokenizer, "pad_token_id", None)) if prompt_ids is not None else None
        )
        self.turns: list[dict[str, Any]] = []
        self.current_model: list[int] = []
        self.current_tool: list[int] = []
        self.pending_prompt = ""
        self.pending_response = ""
        self.pending_env_tokens = 0
        self.model_start = 0

    def _decode_input(self, response_prefix_len: int) -> str:
        if self.prompt_prefix is None:
            return ""
        prefix = self.prompt_prefix + [int(x) for x in self.ids[:response_prefix_len]]
        return self.tokenizer.decode(prefix, skip_special_tokens=False)

    def _flush_tool(self) -> None:
        if not self.current_tool:
            return
        tokens = self.current_tool
        blob = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        self.current_tool = []
        prompt, response = split_env_blob(blob)
        self.pending_prompt = prompt
        self.pending_response = response
        self.pending_env_tokens = len(tokens)

    def _flush_model(self) -> None:
        if not self.current_model:
            return
        decode = self.tokenizer.decode(self.current_model, skip_special_tokens=False)
        self.turns.append(
            turn_record(
                turn=len(self.turns) + 1,
                turn_prompt=self.pending_prompt,
                response=self.pending_response,
                decode=decode,
                turn_input=self._decode_input(self.model_start),
                policy_tokens=len(self.current_model),
                env_tokens=self.pending_env_tokens,
                injected_cue=bool(self.pending_response),
            )
        )
        self.pending_prompt = ""
        self.pending_response = ""
        self.pending_env_tokens = 0
        self.current_model = []

    def run(self) -> list[dict[str, Any]]:
        for idx, (token_id, is_model_token) in enumerate(zip(self.ids, self.mask, strict=True)):
            if int(is_model_token) == 1:
                if self.current_tool:
                    self._flush_tool()
                if not self.current_model:
                    self.model_start = idx
                self.current_model.append(int(token_id))
            else:
                if self.current_model:
                    self._flush_model()
                self.current_tool.append(int(token_id))
        if self.current_model:
            self._flush_model()
        if self.current_tool:
            self._flush_tool()
            if self.pending_prompt or self.pending_response:
                self.turns.append(
                    turn_record(
                        turn=len(self.turns) + 1,
                        turn_prompt=self.pending_prompt,
                        response=self.pending_response,
                        decode="",
                        turn_input=self._decode_input(len(self.ids)),
                        policy_tokens=0,
                        env_tokens=self.pending_env_tokens,
                        injected_cue=bool(self.pending_response),
                    )
                )
            self.pending_prompt = ""
            self.pending_response = ""
            self.pending_env_tokens = 0
        return self.turns


def split_assistant_rollouts(token_ids, response_mask, tokenizer) -> list[str]:
    """Decode contiguous model-token spans from a response.

    Args:
        token_ids: Response token ids.
        response_mask: Mask where model tokens are 1 and tool obs are 0.
        tokenizer: Tokenizer used for decode.

    Returns:
        List of decoded assistant span strings.
    """
    return [turn["decode"] for turn in split_rollout_turns(token_ids, response_mask, tokenizer)]


def split_rollout_turns(
    token_ids,
    response_mask,
    tokenizer,
    prompt_ids=None,
) -> list[dict[str, Any]]:
    """Split a response into turns with prompt / response / decode / mask fields.

    Args:
        token_ids: Response token ids.
        response_mask: Model-token mask.
        tokenizer: Tokenizer used for decode.
        prompt_ids: Optional prompt token ids for reconstructing per-turn input.

    Returns:
        List of turn record dicts.
    """
    return _RolloutTurnSplitter(token_ids, response_mask, tokenizer, prompt_ids=prompt_ids).run()


def last_user_prompt(raw_prompt: Any) -> str:
    """Return the last user prompt from a raw prompt payload.

    Args:
        raw_prompt: String, message list, or other prompt payload.

    Returns:
        Last user text, or ``""`` if none.
    """
    messages = list(raw_prompt) if raw_prompt is not None else []
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, list):
            return "\n".join(
                str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text"
            )
        return str(content)
    return ""
