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
"""RPCO reward for Hermes image-generation trajectories.

Use the naive reward manager: the image-gen loop supplies runtime-owned
``trajectory_messages`` via ``extra_info``. Tool results are matched to calls and judge results
to the latest generated image. Decoded text alone cannot authenticate tool
outcomes. The scorer requires text input when ``solution_image`` is supplied.

The weighted dimensions are reflect, format, tool, result, and plan (plan rows
only). Done and tool-call indicators are metrics. Task type is required; a
rollout without a parsed generation call or successful PNG scores zero.
Trusted judge scores must be finite and in [0, 1]. Reflection and plan coverage
use token F1; a block or rewrite after YES disables result and Done credit.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

from verl_omni.utils.agentic.plan_protocol import plan_lines_from_prose

__all__ = ["DIMS", "REWARD_COMPONENTS", "compute_score"]

DIMS = ("reflect", "plan", "format", "tool", "result", "improve")
_DEFAULT_DIM_WEIGHTS = {"improve": 0.0}
REWARD_COMPONENTS = tuple(f"reward_{name}" for name in (*DIMS, "done", "tool_call"))
TASK_TYPES = ("reflect", "plan")

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
JUDGE_STATUS_RE = re.compile(r"^[ \t]*agentic_judge[ \t]+([^\r\n]*)$", re.IGNORECASE | re.MULTILINE)
JUDGE_OBS_HEADER = "VL judge on the last generated image"
TOOL_OBS_LINE_RE = re.compile(
    r"(?im)^(?!.*\bReflection\s*:).*\b("
    r"agentic_tool|agentic_reflect|agentic_judge|"
    r"VL judge on the last generated image|"
    r"image_vis=|Frozen (?:diffusion|Qwen)|Image reflection vs user request"
    r")\b.*$"
)
REFLECTION_RE = re.compile(r"\bReflection\s*:", re.IGNORECASE)
_BLOCKED_GENERATE_RE = re.compile(r"^generate_image blocked:", re.IGNORECASE)
_GENERATE_OK_RE = re.compile(r"\bagentic_tool\s+ok=1\b", re.IGNORECASE)
_PATH_RE = re.compile(r"\bpath=([^\s'\"]+)", re.IGNORECASE)
_JUDGE_PATH_RE = re.compile(r"^[ \t]*path=([^\s'\"]+)", re.IGNORECASE | re.MULTILINE)
# ``image_gen`` echoes the policy's prompt as a Python repr; its contents are policy-authored.
_PROMPT_ECHO_RE = re.compile(r"\bprompt=(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")")


def compute_score(
    data_source: str = "",
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, float | str | int | None]:
    """Score an image-generation trajectory and return its reward metrics.

    Args:
        data_source: Unused; kept for the verl ``compute_score`` signature.
        solution_str: Decoded trajectory text (NaiveRewardManager).
        ground_truth: Must include ``task_type`` (``reflect`` / ``plan``) plus
            optional references and ``w_*`` weights.
        extra_info: Fallback for task type / weights, tokenizer, and runtime
            ``trajectory_messages`` with role and tool-call identity preserved.
        **kwargs: May include decoded ``responses`` + tokenizer, or ``solution_image`` (rejected).

    Returns:
        Dict with ``score``, per-dim ``reward_*``, and metric schema fields.
    """
    del data_source
    gt = as_dict(ground_truth)
    metadata = dict(extra_info or {})
    task_type = require_task_type(gt, metadata)
    if task_type is None:
        return zero_result(method="agentic_multidim_missing_task_type", components=REWARD_COMPONENTS)
    weights = active_weights(gt, metadata, task_type=task_type, dims=DIMS, defaults=_DEFAULT_DIM_WEIGHTS)
    if weights is None:
        return zero_result(method="agentic_multidim_bad_weights", components=REWARD_COMPONENTS)
    expected = expected_num_images(gt, metadata)

    text = resolve_solution_text(solution_str, kwargs=kwargs, extra_info=metadata, scorer="agentic_multidim_reward")
    kwargs.pop("solution_image", None)
    if not text.strip() and "trajectory_messages" not in metadata:
        result = zero_result(method="agentic_multidim_empty", components=REWARD_COMPONENTS)
        result.update(task_type=task_type, expected_num_images=expected)
        return result

    assessment = TrajectoryAssessment.from_messages(text, metadata.get("trajectory_messages"))
    result = zero_result(method="agentic_multidim", components=REWARD_COMPONENTS)
    result.update(assessment.metrics(), expected_num_images=expected, task_type=task_type)
    if not assessment.valid:
        return result

    rewards = assessment.dimension_scores(task_type=task_type, expected=expected, ground_truth=gt)
    score = weighted_score(rewards, weights)
    if assessment.needs_improvement and weights.keys() - {"improve"}:
        baseline = dict(rewards, reflect=assessment.first_pass_reflection(gt), improve=0.0)
        # A first-pass YES earns the result point without a revision. A better
        # second NO can earn lift below that ceiling without receiving result credit.
        if task_type == "reflect":
            baseline["result"] = 1.0
        score = min(score, weighted_score(baseline, weights))
    result.update(
        score=score,
        **{f"reward_{dim}": float(rewards[dim]) for dim in DIMS},
        reward_done=float(assessment.closed),
        protocol_ok=int(rewards["format"] == 1.0),
        rollout_valid=1,
    )
    return result


@dataclass(frozen=True)
class ToolObservation:
    """A runtime tool response accepted by the trajectory resolver.

    Attributes:
        name: Matched tool name, either ``generate_image`` or ``judge_image``.
        content: Original response text, retained for judge parsing.
        end: Exclusive end offset of the blanked response in ``Trajectory.text``.
        image_id: Runtime ``(position, path)`` identity of the image this observation
            produced or judged.
    """

    name: str
    content: str
    end: int
    image_id: tuple[int, str] | None = None


class JudgeHit(NamedTuple):
    """One trusted judge verdict; ``end`` is its offset in the resolved text."""

    correctness: float
    aesthetics: float
    good_enough: bool | None
    end: int
    image_id: tuple[int, str] | None = None


@dataclass(frozen=True)
class Trajectory:
    """Policy text and accepted tool observations in a shared offset space.

    Attributes:
        text: Policy prose and structured calls; accepted tool response bodies are
            replaced by spaces to preserve their offsets.
        observations: Matched runtime tool responses that passed provenance checks.
        forced_reflection_ends: End offsets of runtime-injected reflection turns.
        blocked: Whether a matched generation response reported a block.
    """

    text: str
    observations: tuple[ToolObservation, ...]
    blocked: bool
    forced_reflection_ends: tuple[int, ...] = ()


class TerminalDecision(NamedTuple):
    """How the policy closed after the final trusted verdict."""

    terminal_done: bool
    policy_reflection: bool
    forced_context: bool


@dataclass(frozen=True)
class TrajectoryAssessment:
    """Cache a resolved Hermes trajectory for diagnostics and five RPCO dimensions.

    Create instances with ``from_messages``. The private fields hold the resolved
    trajectory, parsed calls, trusted judge verdicts, terminal decision, and counts
    used by ``metrics`` and ``dimension_scores``. Scorers choose active dimensions
    and weights separately.
    """

    _trajectory: Trajectory
    _calls: tuple[tuple[int, int, dict[str, Any]], ...]
    _judges: tuple[JudgeHit, ...]
    _decision: TerminalDecision
    _successful_generates: int
    _judge_failed: int
    _blocked: bool
    _rewrites_after_yes: int

    @classmethod
    def from_messages(cls, text: str, messages: Any) -> TrajectoryAssessment:
        """Resolve provenance, calls, verdicts, and the final policy decision."""
        trajectory = resolve_runtime_trajectory(messages)
        if trajectory is None:
            trajectory = Trajectory(text, (), False)
        calls = extract_tool_calls(trajectory.text)
        judges = trusted_judges(trajectory.observations)
        last_generate = max((obs.end for obs in trajectory.observations if obs.name == "generate_image"), default=0)
        last_judge = max((obs.end for obs in trajectory.observations if obs.name == "judge_image"), default=0)
        terminal_judges = judges if judges and judges[-1].end == last_judge > last_generate else []
        return cls(
            _trajectory=trajectory,
            _calls=tuple(calls),
            _judges=tuple(judges),
            _decision=terminal_decision(trajectory, terminal_judges),
            _successful_generates=sum(obs.name == "generate_image" for obs in trajectory.observations),
            _judge_failed=sum(obs.name == "judge_image" for obs in trajectory.observations) - len(judges),
            _blocked=trajectory.blocked,
            _rewrites_after_yes=generates_after_first_yes(calls, judges),
        )

    @property
    def valid(self) -> bool:
        """Whether a parsed generation call has a successful runtime image result."""
        return bool(generate_prompts(self._calls)) and self._successful_generates > 0

    @property
    def closed(self) -> bool:
        """Whether the final policy decision closes a valid, unblocked judge context."""
        return bool(
            self._judges and not self._blocked and self._rewrites_after_yes == 0 and self._decision.terminal_done
        )

    @property
    def needs_improvement(self) -> bool:
        """Whether the rollout started with an explicit ``good_enough=NO`` verdict."""
        return bool(self._judges) and self._judges[0].good_enough is False

    @property
    def _trusted_judge_reward(self) -> float:
        return float(bool(self._judges))

    def metrics(self) -> dict[str, float | int]:
        """Return trajectory diagnostics without choosing the scorer's output schema."""
        judge_ok = len(self._judges)
        judge_total = judge_ok + self._judge_failed
        _, raw_delta = improve_score(
            self._judges,
            closed=self.closed,
            blocked=self._blocked,
            rewrite_after_yes=self._rewrites_after_yes,
        )
        return {
            "num_hermes_tool_calls": len(self._calls),
            "num_generate_image_prompts": len(generate_prompts(self._calls)),
            "num_judge_image_calls": sum(tool_name(call) == "judge_image" for _, _, call in self._calls),
            "judge_parse_ok": judge_ok,
            "judge_parse_fail": self._judge_failed,
            "judge_parse_ok_rate": judge_ok / judge_total if judge_total else 0.0,
            "judge_delta": float(raw_delta),
            "terminal_done": int(self._decision.terminal_done),
            "terminal_policy_reflection": int(self._decision.policy_reflection),
            "forced_reflection_context": int(self._decision.forced_context),
            "n_successful_generates": self._successful_generates,
            "rewrite_after_yes": self._rewrites_after_yes,
            "reward_tool_call": float(bool(self._calls)),
            "reward_tool": self._trusted_judge_reward,
        }

    def first_pass_reflection(self, ground_truth: Mapping[str, Any]) -> float:
        """Score the preferred verdict without credit for revisions preceding it."""
        verdict = preferred_judge(self._judges)
        reference = reference_reflection(ground_truth) or judge_feedback(
            obs.content for obs in self._trajectory.observations if obs.end == verdict.end
        )
        return reflection_score(
            judge_quality(self._judges), reflection_text(self._trajectory.text[verdict.end :]), reference
        )

    def dimension_scores(self, *, task_type: str, expected: int, ground_truth: Mapping[str, Any]) -> dict[str, float]:
        """Evaluate the RPCO dimensions, preserving task-specific result counts."""
        text = self._trajectory.text
        trusted_ends = {hit.end for hit in self._judges}
        reference = reference_reflection(ground_truth) or judge_feedback(
            obs.content for obs in self._trajectory.observations if obs.end in trusted_ends
        )
        names = [tool_name(call) for _, _, call in self._calls]
        generate_indices = [index for index, name in enumerate(names) if name == "generate_image"]
        judge_indices = [index for index, name in enumerate(names) if name == "judge_image"]
        first_call_start = self._calls[0][0] if self._calls else len(text)
        plan_lines = extract_plan_lines(text[:first_call_start])
        submission_images = (
            sum(obs.name == "generate_image" and obs.end < self._judges[0].end for obs in self._trajectory.observations)
            if self._judges
            else None
        )
        reflect = (
            reflection_score(judge_quality(self._judges), reflection_text(text[self._judges[0].end :]), reference)
            if self._judges
            else 0.0
        )
        improve, _ = improve_score(
            self._judges,
            closed=self.closed,
            blocked=self._blocked,
            rewrite_after_yes=self._rewrites_after_yes,
        )
        improve = min(improve, reflect)
        return {
            "reflect": reflect,
            "plan": plan_coverage(plan_lines, reference_subtasks(ground_truth)),
            "format": format_score(
                text,
                task_type=task_type,
                successful_generates=self._successful_generates,
                judged_after_last_generate=bool(judge_indices)
                and (not generate_indices or max(judge_indices) > max(generate_indices)),
                terminal_done=self._decision.terminal_done,
                plan_lines=plan_lines,
            ),
            "tool": self._trusted_judge_reward,
            "result": result_score(
                task_type=task_type,
                expected=expected,
                successful_generates=self._successful_generates,
                terminal_done=self._decision.terminal_done,
                blocked=self._blocked,
                rewrite_after_yes=self._rewrites_after_yes,
                judges=self._judges,
                submission_images=submission_images,
            ),
            "improve": improve,
        }


def message_text(content: Any) -> str | None:
    """Text of a chat ``content`` field (string or OpenAI-style part list)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text") or "") for item in content if isinstance(item, dict) and item.get("type") == "text"
        )
    return None


def _structured_tool_calls(calls: list[Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for call in calls:
        if not isinstance(call, dict):
            continue
        call_id = call.get("id")
        function = call.get("function")
        if isinstance(call_id, str) and call_id and isinstance(function, dict):
            yield call_id, function


def _generation_result(content: str) -> tuple[bool, str | None]:
    status = _PROMPT_ECHO_RE.sub("", content)
    if _BLOCKED_GENERATE_RE.match(status.lstrip()):
        return True, None
    paths = _PATH_RE.findall(status)
    if _GENERATE_OK_RE.search(status) and len(paths) == 1 and paths[0].lower().endswith(".png"):
        return False, paths[0]
    return False, None


def _take_tool_call(
    message: Mapping[str, Any], pending: Mapping[str, deque[tuple[str, tuple[int, str] | None]]]
) -> tuple[str, tuple[int, str] | None] | None:
    call_id = message.get("tool_call_id")
    queue = pending.get(call_id) if isinstance(call_id, str) else None
    if not queue:
        return None
    call = queue.popleft()
    return call if message.get("name", call[0]) == call[0] else None


def resolve_runtime_trajectory(messages: Any) -> Trajectory | None:
    """Separate policy text from runtime observations, binding call and image IDs.

    Responses consume pending calls in order for each ``tool_call_id`` because
    parsers can reuse IDs. A ``judge_image`` response is trusted only when it judges the
    latest successful ``generate_image`` image, both when called and when answered.
    Tool-call markup inside assistant ``content`` is dropped: only structured
    ``tool_calls`` are re-rendered, so policy-authored markup cannot pose as a call.
    A matched generation refusal sets ``blocked``.
    """
    if not isinstance(messages, list):
        return None
    parts: list[str] = []
    observations: list[ToolObservation] = []
    forced_reflection_ends: list[int] = []
    pending: defaultdict[str, deque[tuple[str, tuple[int, str] | None]]] = defaultdict(deque)
    latest_image: tuple[int, str] | None = None
    blocked = False
    position = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message_text(message.get("content"))
        if content is None:
            continue
        role = message.get("role")
        if role == "assistant":
            if message.get("forced_reflection") is True:
                parts.append(" " * len(content) + "\n")
                position += len(content) + 1
                forced_reflection_ends.append(position)
                continue
            tool_calls = message.get("tool_calls") or []
            if not isinstance(tool_calls, list):
                continue
            content = TOOL_CALL_RE.sub("", content)
            for call_id, function in _structured_tool_calls(tool_calls):
                name = tool_name(function)
                content += f"\n<tool_call>{json.dumps(function)}</tool_call>"
                pending[call_id].append((name, latest_image))
            parts.append(content + "\n")
            position += len(content) + 1
        elif role == "tool":
            call = _take_tool_call(message, pending)
            if call is None:
                continue
            name, image_at_call = call
            if name == "generate_image":
                refused, path = _generation_result(content)
                blocked |= refused
                if path is None:
                    continue
                latest_image = (position, path)
            elif name == "judge_image":
                paths = _JUDGE_PATH_RE.findall(content)
                if latest_image is None or image_at_call != latest_image or paths != [latest_image[1]]:
                    continue
            else:
                continue
            observations.append(ToolObservation(name, content, position + len(content), image_id=latest_image))
            parts.append(" " * len(content) + "\n")
            position += len(content) + 1
    return Trajectory("".join(parts), tuple(observations), blocked, tuple(forced_reflection_ends))


def zero_result(*, method: str, components: Sequence[str]) -> dict[str, float | str | int | None]:
    """Return the complete metric schema with every reward component disabled."""
    return {
        "score": 0.0,
        **{component: 0.0 for component in components},
        "num_hermes_tool_calls": 0,
        "num_generate_image_prompts": 0,
        "num_judge_image_calls": 0,
        "judge_parse_ok": 0,
        "judge_parse_fail": 0,
        "judge_parse_ok_rate": 0.0,
        "judge_delta": 0.0,
        "protocol_ok": 0,
        "rewrite_after_yes": 0,
        "rollout_valid": 0,
        "terminal_done": 0,
        "terminal_policy_reflection": 0,
        "forced_reflection_context": 0,
        "n_successful_generates": 0,
        "expected_num_images": 0,
        "task_type": "",
        "method": method,
    }


def as_dict(value: Any) -> dict[str, Any]:
    """Normalize mapping or JSON ground truth without mutating caller data."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("{"):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        return {"user_request": raw}
    return {}


def as_sequence(value: Any) -> list[Any]:
    """Coerce a dataset reference field into a list of items."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def parse_tool_call_body(body: str) -> dict[str, Any] | None:
    """Parse a JSON tool call."""
    try:
        call = json.loads(body)
    except json.JSONDecodeError:
        return None
    return call if isinstance(call, dict) and call.get("name") else None


def extract_tool_calls(text: str) -> list[tuple[int, int, dict[str, Any]]]:
    """Collect recognized ``<tool_call>`` blocks and their offsets."""
    calls = []
    for match in TOOL_CALL_RE.finditer(text or ""):
        call = parse_tool_call_body((match.group(1) or "").strip())
        if call is not None:
            calls.append((match.start(), match.end(), call))
    return calls


def call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """Decode mapping or JSON-string tool arguments."""
    arguments = call.get("arguments") or {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    return arguments if isinstance(arguments, dict) else {}


def tool_name(call: dict[str, Any]) -> str:
    """Normalize the name of a parsed tool call."""
    return str(call.get("name") or "").strip().lower()


def generate_prompts(calls: Sequence[tuple[int, int, dict[str, Any]]]) -> list[str]:
    """Collect nonempty prompts from parsed ``generate_image`` calls."""
    prompts = []
    for _, _, call in calls:
        if tool_name(call) != "generate_image":
            continue
        prompt = str(call_arguments(call).get("prompt") or "").strip()
        if prompt:
            prompts.append(prompt)
    return prompts


def assistant_prose(text: str) -> str:
    """Remove tool syntax and think blocks from policy prose."""
    prose = TOOL_CALL_RE.sub(" ", text or "")
    prose = TOOL_OBS_LINE_RE.sub(" ", prose)
    prose = re.sub(r"<think>.*?</think>|</?think>", " ", prose, flags=re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", prose).strip()


def tokens(text: str) -> set[str]:
    """Extract normalized unique word and CJK tokens for coverage scoring."""
    return set(re.findall(r"[a-z0-9_']+|[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", (text or "").lower()))


def coverage(candidate: str, reference: str) -> float:
    """Token F1 of candidate vs reference (recall-only bag-of-words is not enough).

    Precision penalizes dumping the reference tokens into a long unrelated blob;
    recall still rewards covering the reference. Exact copy scores 1.0.
    """
    reference_tokens = tokens(reference)
    candidate_tokens = tokens(candidate)
    if not reference_tokens or not candidate_tokens:
        return 0.0
    overlap = len(reference_tokens & candidate_tokens)
    if overlap == 0:
        return 0.0
    recall = overlap / len(reference_tokens)
    precision = overlap / len(candidate_tokens)
    return 2.0 * precision * recall / (precision + recall)


def good_enough(window: str) -> bool | None:
    """Read an explicit judge acceptance decision from one observation."""
    values = re.findall(r"(?im)^[ \t]*good_enough[ \t]*=[ \t]*(YES|NO|1|0|true|false)[ \t]*$", window)
    if len(values) != 1:
        return None
    return values[0].lower() in {"yes", "1", "true"}


def trusted_judges(observations: Iterable[ToolObservation]) -> list[JudgeHit]:
    """Parse judge values only inside validated runtime ``judge_image`` observations."""
    hits = []
    for observation in observations:
        if observation.name != "judge_image":
            continue
        window = observation.content
        statuses = JUDGE_STATUS_RE.findall(window)
        if len(statuses) != 1 or JUDGE_OBS_HEADER not in window:
            continue
        status = statuses[0].lower().split()
        if any(
            [token for token in status if token.startswith(key + "=")] != [f"{key}={value}"]
            for key, value in (("ok", 1), ("parse_ok", 1), ("stub", 0))
        ):
            continue
        values = []
        for field in ("correctness", "aesthetics"):
            matches = re.findall(r"(?im)^\s*" + field + r"\s*=\s*(\S+)\s*$", window)
            if len(matches) != 1:
                break
            try:
                value = float(matches[0])
            except ValueError:
                break
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                break
            values.append(value)
        accepted = good_enough(window)
        if len(values) == 2 and accepted is not None:
            hits.append(JudgeHit(values[0], values[1], accepted, observation.end, image_id=observation.image_id))
    return hits


def terminal_decision(trajectory: Trajectory, judges: Sequence[JudgeHit]) -> TerminalDecision:
    """Recognize policy completion after the final verdict and runtime reflection."""
    if not judges:
        return TerminalDecision(False, False, False)

    judge_end = judges[-1].end
    forced_end = max(trajectory.forced_reflection_ends, default=0)
    forced_context = forced_end > judge_end
    text = trajectory.text
    anchor = max(judge_end, forced_end)
    done = r"Done\.?"
    suffix = assistant_prose(text[anchor:])
    suffix = re.sub(r"<\|[^>]+\|>|</?tool_response>|</?assistant>", " ", suffix, flags=re.IGNORECASE)
    suffix = re.sub(r"^\s*(?:assistant|user)\s+", "", suffix, flags=re.IGNORECASE)
    suffix = re.sub(r"\s+", " ", suffix).strip()
    policy_reflection = bool(REFLECTION_RE.search(suffix))
    if policy_reflection:
        terminal_done = bool(re.search(rf"\b{done}\s*$", suffix, re.IGNORECASE))
    else:
        terminal_done = bool(re.fullmatch(done, suffix, re.IGNORECASE))
    return TerminalDecision(terminal_done, policy_reflection, forced_context)


def generates_after_first_yes(calls: list[tuple[int, int, dict[str, Any]]], judges: Sequence[JudgeHit]) -> int:
    """Count ``generate_image`` calls made after the first trusted acceptance."""
    yes_position = next((hit.end for hit in judges if hit.good_enough is True), None)
    if yes_position is None:
        return 0
    return sum(1 for start, _, call in calls if start > yes_position and tool_name(call) == "generate_image")


def extract_plan_lines(text: str) -> list[str]:
    """Extract substantive numbered or bulleted policy plan items."""
    return plan_lines_from_prose(TOOL_OBS_LINE_RE.sub("", text or ""))


def reflection_text(text: str) -> str:
    """Extract policy reflection prose without its terminal ``Done`` marker."""
    prose = re.sub(r"\bDone\.?\s*$", "", assistant_prose(text), flags=re.IGNORECASE)
    return REFLECTION_RE.sub(" ", prose).strip()


def preferred_judge(judges: Sequence[JudgeHit]) -> JudgeHit:
    """Return the first accepted verdict, or the final verdict when none accepted."""
    return next((hit for hit in judges if hit.good_enough is True), judges[-1])


def judge_quality(judges: Sequence[JudgeHit]) -> float:
    """Mean C/A of the first accepted verdict, else of the last verdict."""
    if not judges:
        return 0.0
    preferred = preferred_judge(judges)
    return 0.5 * (preferred.correctness + preferred.aesthetics)


def improve_score(
    judges: Sequence[JudgeHit],
    *,
    closed: bool,
    blocked: bool,
    rewrite_after_yes: int,
) -> tuple[float, float]:
    """Return ``(score, raw_delta)`` for judge lift across distinct generated images.

    Gated on a closed, unblocked trajectory with no rewrites after YES, at least two
    trusted verdicts starting from ``good_enough=False``, and distinct runtime
    ``image_id`` provenance between the first and preferred verdicts so re-judging the
    same PNG cannot farm VLM variance.
    """
    if not closed or blocked or rewrite_after_yes > 0 or len(judges) < 2:
        return 0.0, 0.0
    first = judges[0]
    if first.good_enough is not False:
        return 0.0, 0.0
    best = preferred_judge(judges)
    if first.image_id is None or best.image_id is None or best.image_id == first.image_id:
        return 0.0, 0.0
    raw_delta = ((best.correctness - first.correctness) + (best.aesthetics - first.aesthetics)) / 2.0
    return max(0.0, min(1.0, raw_delta)), raw_delta


def reference_reflection(ground_truth: Mapping[str, Any]) -> str:
    """Join the dataset ``reference_steps[*].reflection`` texts."""
    steps = as_sequence(ground_truth.get("reference_steps"))
    return " ".join(str(step.get("reflection") or "") for step in steps if isinstance(step, dict)).strip()


def judge_feedback(windows: Iterable[str]) -> str:
    """Join the ``findings`` / ``suggested_fixes`` lines of trusted judge windows."""
    feedback = [
        match.group(1).strip()
        for window in windows
        for match in re.finditer(r"(?im)^\s*(?:findings|suggested_fixes)\s*:\s*(.*)$", window)
    ]
    return " ".join(item for item in feedback if item.lower() not in {"", "none", "n/a"}).strip()


def reflection_score(quality: float, reflection: str, reference: str) -> float:
    """Blend judge quality with the coverage of the policy reflection over ``reference``."""
    if not reference:
        return quality
    return 0.5 * quality + 0.5 * coverage(reflection, reference)


def reference_subtasks(ground_truth: Mapping[str, Any]) -> list[str]:
    """Nonempty dataset ``reference_subtasks`` as strings."""
    return [str(item).strip() for item in as_sequence(ground_truth.get("reference_subtasks")) if str(item).strip()]


def plan_coverage(candidates: Sequence[str], references: Sequence[str]) -> float:
    """Average, over reference subtasks, the best coverage by any policy plan line."""
    if not references or not candidates:
        return 0.0
    return sum(max(coverage(candidate, reference) for candidate in candidates) for reference in references) / len(
        references
    )


def format_score(
    text: str,
    *,
    task_type: str,
    successful_generates: int,
    judged_after_last_generate: bool,
    terminal_done: bool,
    plan_lines: Sequence[str],
) -> float:
    """Fraction of structural protocol checks the trajectory passes.

    A valid rollout with fully parsed tool calls earns the first two checks,
    setting a format floor of 0.5 for reflect and 0.4 for plan.
    """
    raw_blocks = len(TOOL_CALL_RE.findall(text))
    calls = extract_tool_calls(text)
    checks = [
        raw_blocks > 0 and len(calls) == raw_blocks,
        successful_generates >= 1,
        judged_after_last_generate,
        terminal_done,
    ]
    if task_type == "plan":
        checks.append(bool(plan_lines))
    return sum(checks) / len(checks)


def result_score(
    *,
    task_type: str,
    expected: int,
    successful_generates: int,
    terminal_done: bool,
    blocked: bool,
    rewrite_after_yes: int,
    judges: Sequence[JudgeHit],
    submission_images: int | None = None,
) -> float:
    """Reward exact plan counts or a terminal YES after the initial reflect submission."""
    if blocked or not terminal_done or successful_generates < 1 or rewrite_after_yes > 0:
        return 0.0
    if task_type == "plan":
        return float((submission_images if submission_images is not None else successful_generates) == expected)
    counted = successful_generates if submission_images is None else submission_images
    final_yes = bool(judges) and judges[-1].good_enough is True
    # Fail closed on a terminal NO: early-stop alone is not a free result point.
    return 1.0 if final_yes and counted <= expected else 0.0


def resolve_solution_text(
    solution_str: str,
    *,
    kwargs: dict[str, Any],
    extra_info: dict[str, Any],
    scorer: str,
) -> str:
    """Resolve trajectory text for ``NaiveRewardManager`` (and optional decode).

    ``solution_image`` from ``VisualRewardManager`` is the wrong modality: raise
    instead of scoring an empty blob as zeros.
    """
    blob = (solution_str or "").strip()
    if not blob:
        alt = kwargs.get("solution_str")
        if isinstance(alt, str):
            blob = alt.strip()
    if blob:
        return blob

    responses = kwargs.get("responses")
    tokenizer = kwargs.get("tokenizer") or extra_info.get("tokenizer")
    if responses is not None and tokenizer is not None:
        try:
            ids = responses.tolist() if hasattr(responses, "tolist") else list(responses)
            if ids and isinstance(ids[0], list | tuple):
                ids = list(ids[0])
            decoded = tokenizer.decode(ids, skip_special_tokens=False)
            if isinstance(decoded, str) and decoded.strip():
                return decoded.strip()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{scorer}.compute_score failed to decode responses into solution_str") from exc

    if "solution_image" in kwargs:
        raise ValueError(
            f"{scorer}.compute_score requires solution_str (text trajectory). "
            "Got solution_image from VisualRewardManager — set "
            "reward.reward_manager.name=naive for Mode (2a)."
        )
    return ""


def require_task_type(ground_truth: Mapping[str, Any], extra_info: Mapping[str, Any]) -> str | None:
    """Require an explicit supported task type from ground truth or metadata."""
    raw = ground_truth.get("task_type")
    if raw is None:
        raw = extra_info.get("task_type")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    task_type = str(raw).strip()
    return task_type if task_type in TASK_TYPES else None


def expected_num_images(ground_truth: Mapping[str, Any], extra_info: Mapping[str, Any]) -> int:
    """``expected_num_images`` from ground truth or metadata, at least 1."""
    try:
        return max(1, int(ground_truth.get("expected_num_images", extra_info.get("expected_num_images", 1))))
    except (TypeError, ValueError):
        return 1


def active_weights(
    ground_truth: Mapping[str, Any],
    extra_info: Mapping[str, Any],
    *,
    task_type: str,
    dims: Sequence[str],
    defaults: Mapping[str, float] | None = None,
) -> dict[str, float] | None:
    """Positive weights of the active dimension set, or ``None`` if a ``w_*`` is garbage.

    ``plan`` is active only for plan rows. A row's ``w_<dim>`` (ground truth first,
    then metadata) overrides ``defaults`` (1.0 when absent); a non-numeric,
    non-finite or negative value fails closed. A zero weight drops the dimension.
    """
    weights = {}
    for dim in dims:
        if dim == "plan" and task_type != "plan":
            continue
        raw = ground_truth.get(f"w_{dim}")
        if raw is None:
            raw = extra_info.get(f"w_{dim}")
        if raw is None:
            value = float((defaults or {}).get(dim, 1.0))
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(value) or value < 0:
                return None
        if value > 0:
            weights[dim] = value
    return weights


def weighted_score(rewards: Mapping[str, float], weights: Mapping[str, float]) -> float:
    """Weighted mean of the active dimensions, capped at 1.

    Weights are rescaled by their maximum first, so large finite ``w_*`` values
    cannot overflow the sum.
    """
    scale = max(weights.values(), default=0.0)
    if not scale:
        return 0.0
    normalized = {dim: weight / scale for dim, weight in weights.items()}
    weight_sum = sum(normalized.values())
    return float(min(1.0, sum(normalized[dim] * rewards[dim] for dim in normalized) / weight_sum))
