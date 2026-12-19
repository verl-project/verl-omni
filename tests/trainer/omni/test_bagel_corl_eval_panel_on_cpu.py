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

"""Offline evaluation contracts; no verl/serving imports."""

import json
from pathlib import Path
from runpy import run_path

import pytest

build_eval_panel = run_path(str(Path(__file__).resolve().parents[3] / "scripts/bagel_corl/build_eval_panel.py"))[
    "build_eval_panel"
]


def dump(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def examples():
    return [
        dict(id=f"{task}-{i}", task=task, prompt=f"{task} prompt {i}", reference_subtasks=[str(i)], split="val")
        for task in ("reflection", "breakdown")
        for i in range(210)
    ]


def test_panel_order_invariant_and_exact_seeds(tmp_path):
    rows = examples()
    first = build_eval_panel(dump(tmp_path / "data.jsonl", rows), tmp_path / "a.json")
    second = build_eval_panel(dump(tmp_path / "data.jsonl", rows[::-1]), tmp_path / "b.json")
    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    assert a == b
    assert {task: sum(r["task"] == task for r in a["rows"]) for task in a["tasks"]} == {
        "reflection": 200,
        "breakdown": 200,
    }
    assert all(r["prompt_hash"] and r["reference_hash"] and r["render_seeds"] == [42, 43] for r in a["rows"])


@pytest.mark.parametrize("mutation", ["insufficient", "duplicate", "overlap"])
def test_panel_fails_closed(tmp_path, mutation):
    rows = examples()
    if mutation == "insufficient":
        rows = rows[:213]
    elif mutation == "duplicate":
        rows.append(dict(rows[0]))
    else:
        rows.append(dict(rows[0], id="training-copy", split="train"))
    with pytest.raises(ValueError):
        build_eval_panel(dump(tmp_path / "data.jsonl", rows), tmp_path / "panel.json")


def test_native_unicot_metadata_and_source_prompt_overlap(tmp_path):
    native = [
        dict(
            prompt=[{"role": "user", "content": f"request {i}"}],
            extra_info={"data_id": str(i), "task_type": task, "split": "val", "raw_prompt": f"request {i}"},
            reward_model={"ground_truth": {"reference_subtasks": ["draw"]}},
        )
        for i, task in enumerate(("plan", "reflect"))
    ]
    result = json.loads(
        build_eval_panel(dump(tmp_path / "native.jsonl", native), tmp_path / "panel.json", per_task=1).read_text()
    )
    assert {r["task"] for r in result["rows"]} == {"breakdown", "reflection"}
    native.append(
        dict(
            native[0],
            prompt=[{"role": "system", "content": "different system"}],
            extra_info=dict(native[0]["extra_info"], data_id="train-copy", split="train"),
        )
    )
    with pytest.raises(ValueError, match="overlap"):
        build_eval_panel(dump(tmp_path / "native.jsonl", native), tmp_path / "panel.json", per_task=1)


def test_native_parquet_panel_remains_trainer_readable(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    native = [
        dict(
            prompt=[{"role": "user", "content": f"request {i}"}],
            extra_info={"data_id": str(i), "task_type": task, "split": "val", "raw_prompt": f"request {i}"},
            reward_model={"ground_truth": {"reference_subtasks": ["draw"]}},
            data_source="unicot_breakdown" if task == "plan" else "unicot_reflection",
        )
        for i, task in enumerate(("plan", "reflect"))
    ]
    output = build_eval_panel(dump(tmp_path / "native.jsonl", native), tmp_path / "panel.parquet", per_task=1)
    rows = pq.read_table(output).to_pylist()
    assert {r["extra_info"]["data_id"] for r in rows} == {"0", "1"}
    assert all(r["extra_info"]["eval_render_seeds"] == [42, 43] for r in rows)
    assert json.loads(output.with_suffix(".panel.json").read_text())["panel_hash"]


def test_eval_panel_drops_repeated_prompts_only_when_asked(tmp_path):
    rows = [
        dict(id=f"{task}-{i}", task=task, prompt=f"{task} prompt {i}", reference_subtasks=[str(i)], split="val")
        for task in ("reflection", "breakdown")
        for i in range(3)
    ]
    rows.append(
        dict(
            id="reflection-dup",
            task="reflection",
            prompt="reflection prompt 0",
            reference_subtasks=["duplicate"],
            split="val",
        )
    )
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        build_eval_panel(data, tmp_path / "strict.json", per_task=3)
    panel = json.loads(
        build_eval_panel(data, tmp_path / "dedup.json", per_task=3, drop_duplicate_prompts=True).read_text()
    )
    assert sorted(row["id"] for row in panel["rows"] if row["task"] == "reflection") == [
        "reflection-0",
        "reflection-1",
        "reflection-2",
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)), encoding="utf-8")
    reordered = build_eval_panel(data, tmp_path / "reverse.json", per_task=3, drop_duplicate_prompts=True)
    assert json.loads(reordered.read_text())["rows"] == panel["rows"]
    del rows[0]["reference_subtasks"]
    data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing reference"):
        build_eval_panel(data, tmp_path / "missing.json", per_task=3)
