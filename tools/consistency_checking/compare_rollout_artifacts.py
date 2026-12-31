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

"""Compare one step of two V1 diffusion image dumps against an ordered fixture."""

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

if __package__:
    from .check_diffusion_consistency import _json, _number, _relative, _require, _resolve_existing
else:
    from check_diffusion_consistency import _json, _number, _relative, _require, _resolve_existing

Row = tuple[int, int, int, int]
Dump = dict[Row, tuple[dict[str, str], str]]


def _pair(value: Any, label: str) -> tuple[int, int]:
    _require(
        isinstance(value, list) and len(value) == 2 and all(type(v) is int and v >= 0 for v in value),
        f"{label} must be a pair of nonnegative integers",
    )
    return value[0], value[1]


def _fixture(path: Path) -> tuple[int, dict[str, tuple[int, int]], list[Row]]:
    spec = _json(path.read_bytes(), "fixture")
    _require(isinstance(spec, dict) and spec.keys() == {"step", "prompts"}, "expected step and prompts")
    step, prompts = spec["step"], spec["prompts"]
    _require(type(step) is int and step >= 0, "invalid fixture step")
    _require(isinstance(prompts, list) and prompts, "expected a nonempty prompt list")
    positions = {}
    rows = []
    for prompt in prompts:
        _require(isinstance(prompt, dict) and prompt.keys() == {"input", "position", "slots"}, "invalid prompt spec")
        text = prompt["input"]
        position = _pair(prompt["position"], "position")
        _require(isinstance(text, str) and text not in positions, "invalid or ambiguous decoded input")
        _require(position not in positions.values(), f"duplicate prompt position {position}")
        positions[text] = position
        slots = prompt["slots"]
        _require(isinstance(slots, list) and slots, f"missing slots for {position}")
        rows.extend((*position, *_pair(slot, "slot")) for slot in slots)
    _require(len(set(rows)) == len(rows), "duplicate fixture row")
    return step, positions, rows


def _read_dump(
    root: Path, step: int, positions: dict[str, tuple[int, int]], expected: set[Row]
) -> tuple[Dump, set[str]]:
    index = _relative(root, f"{step}.jsonl")
    rows: Dump = {}
    prefixes = {}
    filenames = set()
    required = {"input", "output", "uid", "step", "gts", "score"}
    for line_no, line in enumerate(index.read_bytes().splitlines(), 1):
        label = f"{index.name} line {line_no}"
        record = _json(line, label)
        _require(isinstance(record, dict) and required <= record.keys(), f"{label}: missing V1 record fields")
        _require(type(record["step"]) is int and record["step"] == step, f"{label}: wrong step")
        _require(not record.get("image_export_error"), f"{label}: image export failed")
        _number(record["score"], f"{label} score")
        text = record["input"]
        _require(isinstance(text, str) and text in positions, f"{label}: unexpected decoded input")
        position = positions[text]
        uid = record.pop("uid")
        parts = uid.rsplit("_", 2) if isinstance(uid, str) else []
        _require(len(parts) == 3 and parts[0].strip(), f"{label}: invalid uid")
        prefix, session, output = parts
        _require(session.isdecimal() and output.isdecimal(), f"{label}: invalid uid slot")
        row = (*position, int(session), int(output))
        _require(uid == f"{prefix}_{row[2]}_{row[3]}" and row in expected, f"{label}: unexpected slot {uid!r}")
        _require(row not in rows, f"{label}: duplicate row {row}")
        if position not in prefixes:
            _require(prefix not in prefixes.values(), f"{label}: uid shared by different prompts")
            prefixes[position] = prefix
        _require(prefixes[position] == prefix, f"{label}: multiple uids for prompt {position}")

        # Relocated dumps still contain the producer's absolute paths. Only open files under this dump.
        output_path = record.pop("output")
        _require(isinstance(output_path, str), f"{label}: missing image path")
        path = Path(output_path)
        _require(path.parent.name == str(step), f"{label}: invalid image path")
        _require(path.name not in filenames, f"{label}: reused image {path.name}")
        filenames.add(path.name)
        # JSON equality must distinguish false, 0, 0.0 and -0.0, even in nested reward metadata.
        try:
            fields = {k: json.dumps(v, sort_keys=True, allow_nan=False) for k, v in record.items()}
        except ValueError as exc:
            raise ValueError(f"{label}: invalid record: {exc}") from exc
        rows[row] = (fields, path.name)
    _require(rows.keys() == expected, f"missing rows {sorted(expected - rows.keys())}")
    _require(filenames == {f"{i}.jpg" for i in range(len(expected))}, "expected one numbered JPEG per row")
    folder = root / str(step)
    _require(not folder.is_symlink(), f"invalid image directory {folder}")
    extra = {p.name for p in folder.iterdir() if p.suffix == ".jpg"} - filenames
    _require(not extra, f"unreferenced JPEGs: {sorted(extra)}")
    return rows, set(prefixes.values())


def _pixels(root: Path, step: int, name: str) -> tuple[tuple[int, int], bytes]:
    path = _relative(root, f"{step}/{name}")
    with Image.open(path, formats=["JPEG"]) as image:
        return image.size, image.convert("RGB").tobytes()


def _image_difference(left, right) -> dict | None:
    (size_a, pixels_a), (size_b, pixels_b) = left, right
    if size_a != size_b:
        return {"field": "size", "left": size_a, "right": size_b}
    if pixels_a == pixels_b:
        return None
    offset = next(i for i, (a, b) in enumerate(zip(pixels_a, pixels_b, strict=True)) if a != b)
    y, x = divmod(offset // 3, size_a[0])
    return {
        "field": "pixels",
        "x": x,
        "y": y,
        "channel": "RGB"[offset % 3],
        "left": pixels_a[offset],
        "right": pixels_b[offset],
    }


def compare_artifacts(fixture_path: Path, left: Path, right: Path) -> dict[str, Any]:
    """Align rows by decoded prompt and trajectory slot, checking dump order independently."""
    try:
        step, positions, expected = _fixture(fixture_path)
    except (OSError, ValueError, RecursionError) as exc:
        return {"status": "incomplete", "issues": [{"side": "fixture", "error": str(exc)}]}

    issues = []
    differences = []
    coverage = {"expected": len(expected), "records_exact": 0, "images_exact": 0}
    report = {"status": "incomplete", "step": step, "coverage": coverage, "differences": differences, "issues": issues}
    roots = {}
    dumps = {}
    prefixes = {}
    for side, path in (("left", left), ("right", right)):
        try:
            roots[side] = _resolve_existing(path)
            dumps[side], prefixes[side] = _read_dump(roots[side], step, positions, set(expected))
        except (OSError, ValueError, RecursionError) as exc:
            issues.append({"side": side, "error": str(exc)})
    if issues:
        return report
    if prefixes["left"] & prefixes["right"]:
        issues.append({"error": "expected independent runs with disjoint prompt UIDs"})
        return report

    order = {side: list(dump) == expected for side, dump in dumps.items()}
    report["order_matches_fixture"] = order
    if not all(order.values()):
        report["row_order"] = {"fixture": expected, **{side: list(dump) for side, dump in dumps.items()}}

    for row in expected:
        a, b = dumps["left"][row][0], dumps["right"][row][0]
        fields = [key for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)]
        if fields:
            diff = {"row": row, "fields": fields}
            if "score" in fields:
                diff["score"] = {"left": json.loads(a["score"]), "right": json.loads(b["score"])}
            differences.append(diff)
        else:
            coverage["records_exact"] += 1

        images = {}
        for side, dump in dumps.items():
            _, name = dump[row]
            try:
                images[side] = _pixels(roots[side], step, name)
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                issues.append({"side": side, "row": row, "image": name, "error": str(exc)})
        if len(images) == 2:
            image_diff = _image_difference(images["left"], images["right"])
            if image_diff:
                differences.append({"row": row, **image_diff})
            else:
                coverage["images_exact"] += 1
    if not issues:
        report["status"] = "mismatch" if differences or not all(order.values()) else "exact"
    return report


def main() -> int:
    """Print a JSON report and succeed only for complete, exact matches in fixture order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--fixture", required=True, type=Path)
    args = parser.parse_args()
    report = compare_artifacts(args.fixture, args.left, args.right)
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"exact": 0, "mismatch": 1, "incomplete": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
