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

"""Compare one worker's V1 diffusion TQ put receipts from two fresh rollouts."""

import argparse
import json
import re
from pathlib import Path

_TENSOR_FIELDS = {"all_latents", "all_timesteps", "rollout_log_probs"}


def _valid_tensor_receipt(receipt: dict) -> bool:
    return (
        isinstance(receipt.get("dtype"), str)
        and receipt["dtype"].startswith("torch.")
        and isinstance(receipt.get("shape"), list)
        and all(type(size) is int and size > 0 for size in receipt["shape"])
        and isinstance(receipt.get("finite"), bool)
        and isinstance(receipt.get("sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", receipt["sha256"]) is not None
    )


def _read_capture(path: Path, expected_rows: set[tuple[int, ...]]) -> tuple[str, list[tuple[int, ...]], dict]:
    puts = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not puts or any(put["schema_version"] != 1 or not put["rows"] for put in puts):
        raise ValueError(f"{path}: expected nonempty v1 put receipts")
    run_id = puts[0]["run_id"]
    if not run_id or any(put["run_id"] != run_id for put in puts):
        raise ValueError(f"{path}: expected one run ID")
    puts.sort(key=lambda put: put["put_index"])
    if [put["put_index"] for put in puts] != list(range(len(puts))):
        raise ValueError(f"{path}: missing or duplicate put index")
    observations = [row for put in puts for row in put["rows"]]
    order = [tuple(row["row"]) for row in observations]
    if len(order) != len(expected_rows) or set(order) != expected_rows:
        raise ValueError(f"{path}: missing, duplicate or unexpected stable row identity")
    for row in observations:
        tensors = row["tensors"]
        if type(row["step"]) is not int or tensors.keys() != _TENSOR_FIELDS:
            raise ValueError(f"{path}: missing model step or required tensor field")
        if not all(_valid_tensor_receipt(receipt) for receipt in tensors.values()):
            raise ValueError(f"{path}: invalid native tensor receipt")
    if len({row["step"] for row in observations}) != 1:
        raise ValueError(f"{path}: expected one rollout model step")
    values = {row_id: (row["step"], row["tensors"]) for row_id, row in zip(order, observations, strict=True)}
    return run_id, order, values


def compare_captures(left: Path, right: Path, expected_rows: list[list[int]]) -> dict:
    """Report tensor equality by row identity and raw put row order separately."""
    expected = {tuple(row) for row in expected_rows}
    if (
        not expected
        or len(expected) != len(expected_rows)
        or any(len(row) != 4 or any(type(value) is not int or value < 0 for value in row) for row in expected)
    ):
        raise ValueError("expected rows must be nonempty, unique, and contain four nonnegative integers")
    if left.samefile(right):
        raise ValueError("two independent receipts are required")
    left_id, left_order, left_values = _read_capture(left, expected)
    right_id, right_order, right_values = _read_capture(right, expected)
    if left_id == right_id:
        raise ValueError("two distinct run IDs are required")
    mismatched_rows = [row for row in sorted(expected) if left_values[row] != right_values[row]]
    nonfinite = {
        run_id: [
            row
            for row, (_step, tensors) in values.items()
            if not all(receipt["finite"] for receipt in tensors.values())
        ]
        for run_id, values in ((left_id, left_values), (right_id, right_values))
    }
    return {
        "tensor_values_equal": not mismatched_rows,
        "nonfinite_rows": nonfinite,
        "raw_row_order_equal": left_order == right_order,
        "mismatched_rows": mismatched_rows,
        "left_raw_order": left_order,
        "right_raw_order": right_order,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--expected-rows", type=Path, required=True)
    args = parser.parse_args()
    result = compare_captures(args.left, args.right, json.loads(args.expected_rows.read_text()))
    print(json.dumps(result, indent=2))
    passed = result["tensor_values_equal"] and result["raw_row_order_equal"]
    return 0 if passed and not any(result["nonfinite_rows"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
