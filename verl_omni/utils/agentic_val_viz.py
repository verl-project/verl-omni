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
"""Config-driven holdout batch builder for agentic validation visualization."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

__all__ = [
    "AgenticValVizProvider",
    "ValVizCase",
    "load_val_viz_cases",
    "resolve_agentic_val_viz_provider",
]


def _as_1d_object_array(items: Sequence[Any]) -> np.ndarray:
    """Build a 1D object array without NumPy broadcasting nested equal-length sequences."""
    arr = np.empty(len(items), dtype=object)
    arr[:] = list(items)
    return arr


@dataclass(frozen=True)
class ValVizCase:
    """One fixed validation visualization sample."""

    sample_index: int
    viz_id: str
    task_type: str
    system_prompt: str
    user_request: str
    expected_num_images: int = 1
    reference_subtasks: tuple[str, ...] | None = None


class AgenticValVizProvider:
    """Build a fixed ``DataProto`` batch for holdout validation visualization."""

    def __init__(self, cases: Sequence[ValVizCase]):
        if not cases:
            raise ValueError("AgenticValVizProvider requires at least one ValVizCase")
        self.cases = list(cases)

    def build_batch(self, step: Any, *, eos_token_id: int | None, pad_token_id: int | None) -> Any:
        """Construct a validation ``DataProto`` for the configured holdout cases.

        Args:
            step: Global step stamped on ``meta_info["global_steps"]``.
            eos_token_id: Tokenizer EOS token id.
            pad_token_id: Tokenizer PAD token id.

        Returns:
            ``DataProto`` with 1D object arrays for every non-tensor column.
        """
        from verl import DataProto

        non_tensor: dict[str, list[Any]] = {
            key: [] for key in ("raw_prompt", "index", "data_source", "reward_model", "extra_info")
        }
        attempt = uuid.uuid4().hex
        for case in self.cases:
            ground_truth: dict[str, Any] = {
                "user_request": case.user_request,
                "task_type": case.task_type,
                "expected_num_images": case.expected_num_images,
            }
            if case.reference_subtasks:
                ground_truth["reference_subtasks"] = list(case.reference_subtasks)
            non_tensor["raw_prompt"].append(
                [
                    {"role": "system", "content": case.system_prompt},
                    {"role": "user", "content": case.user_request},
                ]
            )
            non_tensor["index"].append(case.sample_index)
            non_tensor["data_source"].append("agentic_val_viz")
            non_tensor["reward_model"].append({"style": "rule", "ground_truth": ground_truth})
            non_tensor["extra_info"].append(
                {
                    "viz_id": case.viz_id,
                    "holdout_attempt": attempt,
                    "task_type": case.task_type,
                    "expected_num_images": case.expected_num_images,
                    "raw_prompt": case.user_request,
                }
            )
        batch = DataProto.from_single_dict({key: _as_1d_object_array(value) for key, value in non_tensor.items()})
        batch.meta_info = {
            "global_steps": step,
            "validate": True,
            "eos_token_id": eos_token_id,
            "pad_token_id": pad_token_id,
            "recompute_log_prob": False,
            "do_sample": False,
        }
        return batch


def _default_system_prompt(task_type: str) -> str:
    from verl_omni.utils.dataset.visual_reflection import build_unicot_agentic_rl

    if task_type == "plan":
        return build_unicot_agentic_rl.PLAN_SYSTEM_PROMPT
    return build_unicot_agentic_rl.REFLECT_SYSTEM_PROMPT


def _coerce_case(raw: Mapping[str, Any]) -> ValVizCase:
    for key in ("task_type", "user_request", "viz_id"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"Holdout {key} must be a nonempty string")
    if type(raw.get("sample_index")) is not int:
        raise ValueError("Holdout sample_index must be an integer")
    task_type = raw["task_type"].strip().lower()
    if task_type not in ("reflect", "plan"):
        raise ValueError(f"Unknown holdout task_type {task_type!r}")
    if raw.get("system_prompt") is not None and not isinstance(raw["system_prompt"], str):
        raise ValueError("Holdout system_prompt must be a string")
    system_prompt = str(raw.get("system_prompt") or _default_system_prompt(task_type))
    subtasks_raw = raw.get("reference_subtasks")
    reference_subtasks: tuple[str, ...] | None = None
    if subtasks_raw is not None and (
        not isinstance(subtasks_raw, list) or not all(isinstance(task, str) and task.strip() for task in subtasks_raw)
    ):
        raise ValueError("reference_subtasks must be a list of nonempty strings")
    if subtasks_raw:
        from verl_omni.utils.agentic.plan_protocol import delta_subtasks

        reference_subtasks = delta_subtasks([str(item) for item in subtasks_raw]) or None
    expected_raw = raw.get("expected_num_images")
    if expected_raw is None:
        expected_num_images = 1
    else:
        if type(expected_raw) is not int or expected_raw < 1:
            raise ValueError("expected_num_images must be a positive integer")
        expected_num_images = expected_raw
    return ValVizCase(
        sample_index=int(raw["sample_index"]),
        viz_id=str(raw["viz_id"]),
        task_type=task_type,
        system_prompt=system_prompt,
        user_request=str(raw["user_request"]),
        expected_num_images=expected_num_images,
        reference_subtasks=reference_subtasks,
    )


def load_val_viz_cases(path: str | Path) -> list[ValVizCase]:
    """Load holdout visualization cases from a JSON list file.

    Args:
        path: Path to a JSON file containing a list of case mappings.

    Returns:
        Parsed list of :class:`ValVizCase` records.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the JSON payload is not a non-empty list of mappings.
    """
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload or not all(isinstance(item, Mapping) for item in payload):
        raise ValueError(f"val_viz_cases_path must contain a non-empty JSON list of objects: {source}")
    cases = [_coerce_case(item) for item in payload]
    if len({case.sample_index for case in cases}) != len(cases):
        raise ValueError("Duplicate holdout sample_index")
    return cases


def resolve_agentic_val_viz_provider(config: Any = None) -> AgenticValVizProvider | None:
    """Resolve the holdout visualization provider from Hydra config.

    Reads ``agentic_image_gen.val_viz_cases_path`` when ``config`` is supplied.
    Returns ``None`` when unset.

    Args:
        config: Composed Hydra config (or ``None``).

    Returns:
        Configured :class:`AgenticValVizProvider`, or ``None`` when disabled.
    """
    if config is None:
        return None
    raw_path = OmegaConf.select(config, "agentic_image_gen.val_viz_cases_path", default=None)
    if not raw_path or not str(raw_path).strip():
        return None
    return AgenticValVizProvider(load_val_viz_cases(str(raw_path).strip()))
