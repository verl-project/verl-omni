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

"""Exercise the single-step V1 JPEG and JSONL replay contract on CPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from tools.consistency_checking.compare_rollout_artifacts import compare_artifacts

SCRIPT = Path(__file__).resolve().parents[2] / "tools/consistency_checking/compare_rollout_artifacts.py"


def _write(root, rows):
    (root / "1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _read(root):
    return [json.loads(line) for line in (root / "1.jsonl").read_text().splitlines()]


@pytest.fixture
def pair(tmp_path):
    spec = tmp_path / "fixture.json"
    prompts = [
        {"position": [0, i], "input": text, "slots": [[0, 0], [1, 0]]}
        for i, text in enumerate(["red boat", "orange cat"])
    ]
    spec.write_text(json.dumps({"step": 1, "prompts": prompts}))
    left, right = tmp_path / "a", tmp_path / "b"
    for root in (left, right):
        (root / "1").mkdir(parents=True)
        rows = []
        for i in range(4):
            name = f"{i}.jpg"
            Image.new("RGB", (5, 3), (i * 40, 0, 0)).save(root / "1" / name)
            rows.append(
                {
                    "input": prompts[i // 2]["input"],
                    "output": f"/original/{root.name}/1/{name}",
                    "uid": f"{root.name}_prompt_{i // 2}_{i % 2}_0",
                    "gts": None,
                    "step": 1,
                    "score": i / 10,
                }
            )
        _write(root, rows)
    return spec, left, right


def test_relocated_runs_compare_decoded_pixels_and_normalized_records(pair):
    _, left, right = pair
    image = right / "1/0.jpg"
    Image.new("RGB", (5, 3)).save(image, comment=b"other encoder metadata")
    assert image.read_bytes() != (left / "1/0.jpg").read_bytes()
    report = compare_artifacts(*pair)
    assert report["status"] == "exact"
    assert report["coverage"] == {"expected": 4, "records_exact": 4, "images_exact": 4}
    assert report["order_matches_fixture"] == {"left": True, "right": True}


@pytest.mark.parametrize("both", [True, False])
def test_order_is_checked_separately_even_if_both_dumps_are_reordered(pair, both):
    _, left, right = pair
    for root in (left, right) if both else (right,):
        _write(root, _read(root)[::-1])
    report = compare_artifacts(*pair)
    assert report["status"] == "mismatch" and not report["differences"]
    assert report["order_matches_fixture"] == {"left": not both, "right": False}
    assert report["row_order"]["right"][0] == (0, 1, 1, 0)
    assert report["coverage"]["images_exact"] == 4


@pytest.mark.parametrize("field,value", [("score", -0.0), ("score", 1e-20), ("gts", ""), ("extra", None)])
def test_exact_record_fields(pair, field, value):
    right = pair[2]
    rows = _read(right)
    rows[0][field] = value
    _write(right, rows)
    report = compare_artifacts(*pair)
    assert report["status"] == "mismatch"
    assert report["differences"][0]["row"] == (0, 0, 0, 0)
    assert report["differences"][0]["fields"] == [field]


def test_swapped_scores_preserve_mean_but_fail_replay(pair):
    right = pair[2]
    rows = _read(right)
    rows[0]["score"], rows[1]["score"] = rows[1]["score"], rows[0]["score"]
    _write(right, rows)
    report = compare_artifacts(*pair)
    assert report["status"] == "mismatch"
    assert report["differences"][0]["score"] == {"left": 0.0, "right": 0.1}
    assert [d["row"] for d in report["differences"]] == [(0, 0, 0, 0), (0, 0, 1, 0)]


@pytest.mark.parametrize("size,field", [((3, 5), "size"), ((5, 3), "pixels")])
def test_image_difference(pair, size, field):
    Image.new("RGB", size, "white").save(pair[2] / "1/2.jpg")
    report = compare_artifacts(*pair)
    assert report["status"] == "mismatch"
    assert report["coverage"]["images_exact"] == 3
    (diff,) = report["differences"]
    assert diff["field"] == field and diff["row"] == (0, 1, 0, 0)
    if field == "pixels":
        assert (diff["x"], diff["y"], diff["channel"]) == (0, 0, "R")


@pytest.mark.parametrize("damage", ["missing", "duplicate", "unexpected", "empty"])
def test_matching_coverage_defects_are_incomplete(pair, damage):
    for root in pair[1:]:
        rows = _read(root)
        if damage == "missing":
            rows.pop()
        elif damage == "duplicate":
            rows[-1]["uid"] = rows[-2]["uid"]
        elif damage == "unexpected":
            rows[-1]["uid"] = "other_9_0"
        else:
            rows.clear()
        _write(root, rows)
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert [issue["side"] for issue in report["issues"]] == ["left", "right"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("score", float("nan")),
        ("score", float("inf")),
        ("score", False),
        ("score", "0.1"),
        ("input", "unknown"),
        ("uid", "no-slot"),
        ("uid", "b_prompt_0_x_0"),
        ("uid", "b_prompt_0_00_0"),
        ("uid", "b_prompt_1_0_0"),
        ("uid", "split_0_0"),
        ("uid", None),
        ("step", True),
        ("step", 2),
        ("image_export_error", "encoder failed"),
        ("output", None),
        ("output", "/old/2/0.jpg"),
        ("output", "/old/1/../0.jpg"),
        ("output", "/other/1/1.jpg"),
        ("output", "/old/1/9.jpg"),
    ],
)
def test_invalid_record(pair, field, value):
    right = pair[2]
    rows = _read(right)
    rows[0][field] = value
    _write(right, rows)
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["side"] == "right"


def test_relative_writer_path_only_reads_from_dump_root(pair, monkeypatch):
    _, left, right = pair
    monkeypatch.chdir(right)
    rows = _read(right)
    rows[0]["output"] = f"../{left.name}/1/0.jpg"
    _write(right, rows)
    assert compare_artifacts(*pair)["status"] == "exact"

    (right / "1/0.jpg").unlink()
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["side"] == "right"


def test_unreferenced_image_is_incomplete(pair):
    folder = pair[2] / "1"
    (folder / "4.jpg").write_bytes((folder / "0.jpg").read_bytes())
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert "4.jpg" in report["issues"][0]["error"]


def test_output_references_bind_pixels_to_the_sample(pair):
    right = pair[2]
    rows = _read(right)
    rows[0]["output"], rows[1]["output"] = rows[1]["output"], rows[0]["output"]
    _write(right, rows)
    report = compare_artifacts(*pair)
    assert report["status"] == "mismatch"
    assert report["coverage"] == {"expected": 4, "records_exact": 4, "images_exact": 2}
    assert [d["field"] for d in report["differences"]] == ["pixels", "pixels"]


@pytest.mark.parametrize("damage", ["missing", "truncated", "symlink", "other_format"])
def test_broken_image_cannot_pass(pair, damage):
    _, left, right = pair
    path = right / "1/0.jpg"
    if damage == "truncated":
        path.write_bytes(path.read_bytes()[:-20])
    elif damage == "other_format":
        Image.new("RGB", (5, 3)).save(path, format="PNG")
    else:
        path.unlink()
        if damage == "symlink":
            path.symlink_to(left / "1/0.jpg")
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["row"] == (0, 0, 0, 0)


@pytest.mark.parametrize("damage", ["empty", "ambiguous", "repeated_position", "duplicate_slot", "bad_slot"])
def test_invalid_fixture(pair, damage):
    path = pair[0]
    spec = json.loads(path.read_text())
    prompts = spec["prompts"]
    if damage == "empty":
        prompts.clear()
    elif damage == "ambiguous":
        prompts[1]["input"] = prompts[0]["input"]
    elif damage == "repeated_position":
        prompts[1]["position"] = prompts[0]["position"]
    elif damage == "duplicate_slot":
        prompts[0]["slots"].append([0, 0])
    else:
        prompts[0]["slots"] = [[True, 0]]
    path.write_text(json.dumps(spec))
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["side"] == "fixture"


def test_copied_run_is_not_independent(pair):
    spec, left, right = pair
    _write(right, _read(left))
    for other in (left, right):
        report = compare_artifacts(spec, left, other)
        assert report["status"] == "incomplete"
        assert "independent" in report["issues"][0]["error"]


@pytest.mark.parametrize("field", ["score", "gts"])
def test_overflow_is_incomplete_even_in_nested_metadata(pair, field):
    right = pair[2]
    rows = _read(right)
    rows[0][field] = "overflow" if field == "score" else {"nested": ["overflow"]}
    _write(right, rows)
    index = right / "1.jsonl"
    index.write_text(index.read_text().replace('"overflow"', "1e999"))
    report = compare_artifacts(*pair)
    assert report["status"] == "incomplete"
    assert "line 1" in report["issues"][0]["error"]


@pytest.mark.parametrize("data", [b"{", b"\xff", b"{}", b'{"score":1,"score":2}', b"[]"])
def test_invalid_index(pair, data):
    (pair[1] / "1.jsonl").write_bytes(data)
    assert compare_artifacts(*pair)["status"] == "incomplete"


@pytest.mark.parametrize("side", ["fixture", "right"])
def test_cli_reports_deeply_nested_json_as_incomplete(pair, side):
    spec, left, right = pair
    nested = "[" * 100_000 + "0" + "]" * 100_000
    if side == "fixture":
        spec.write_text('{"step": 1, "prompts": ' + nested + "}")
    else:
        index = right / "1.jsonl"
        index.write_text(index.read_text().replace('"gts": null', '"gts": ' + nested, 1))

    proc = subprocess.run([sys.executable, SCRIPT, "--fixture", spec, left, right], capture_output=True, text=True)
    assert proc.returncode == 3, proc.stderr
    report = json.loads(proc.stdout)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["side"] == side


def test_cli_json_and_exit_codes(pair):
    spec, left, right = pair

    def invoke(code, status):
        proc = subprocess.run(
            [sys.executable, SCRIPT, "--fixture", spec, left, right], capture_output=True, text=True, check=False
        )
        assert proc.returncode == code, proc.stderr
        assert json.loads(proc.stdout)["status"] == status

    invoke(0, "exact")
    rows = _read(right)
    rows[0]["score"] = 1.0
    _write(right, rows)
    invoke(1, "mismatch")
    (right / "1/1.jpg").unlink()
    invoke(3, "incomplete")
