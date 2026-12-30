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

"""Compare two saved, single-rank step-1 training runs against an independent fixture."""

import argparse
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

if __package__:
    from .check_diffusion_consistency import _digest, _json, _number, _relative, _require, _resolve_existing
else:
    from check_diffusion_consistency import _digest, _json, _number, _relative, _require, _resolve_existing


def _object(value, label, keys=None):
    _require(type(value) is dict and all(type(k) is str and k for k in value), f"{label}: expected a named object")
    if keys is not None:
        _require(value.keys() == set(keys), f"{label}: missing or unexpected keys {sorted(value.keys() ^ set(keys))}")
    return value


def _list(value, label):
    _require(type(value) is list and value, f"{label}: expected a nonempty list")
    return value


def _position(value, size):
    _require(
        type(value) is list and len(value) == size and all(type(i) is int and i >= 0 for i in value),
        f"expected {size} nonnegative row coordinates, got {value!r}",
    )
    return tuple(value)


def _prompt_identity(record):
    _object(record, "prompt", ("position", "input_id"))
    _require(isinstance(record["input_id"], str) and record["input_id"].strip(), "invalid prompt input_id")
    return _position(record["position"], 2), record["input_id"]


def _schedule(batches, row_id):
    schedule = []
    for batch in _list(batches, "microbatches"):
        _object(batch, "microbatch", ("rows", "timesteps"))
        slots = _list(batch["timesteps"], "timestep slots")
        _require(all(type(i) is int and i >= 0 for i in slots), "invalid timestep slot")
        schedule.append({"rows": [row_id(row) for row in _list(batch["rows"], "rows")], "timesteps": slots})
    return schedule


def _field_spec(spec, kind, field):
    if spec is None and kind == "gradients":
        return
    _object(spec, field)
    _require(
        {"shape", "dtype"} <= spec.keys() <= {"shape", "dtype", "tolerance", "scope"}, f"invalid tensor spec: {field}"
    )
    _require(
        type(spec["shape"]) is list and all(type(n) is int and n > 0 for n in spec["shape"]), f"bad shape: {field}"
    )
    if "scope" in spec:
        _require(kind == "reductions" and spec["scope"] in ("row", "step"), f"invalid reduction scope: {field}")
    floats = ("float16", "bfloat16", "float32", "float64")
    _require(spec["dtype"] in (*floats, "bool", "uint8", "int8", "int16", "int32", "int64"), f"bad dtype: {field}")
    if "tolerance" in spec:
        policy = _object(spec["tolerance"], field, ("atol", "rtol", "reason"))
        _require(
            spec["dtype"] in floats and isinstance(policy["reason"], str) and policy["reason"].strip(),
            f"tolerance needs a floating field and a reason: {field}",
        )
        for name in ("atol", "rtol"):
            _number(policy[name], name, nonnegative=True)


def _fixture(path):
    fixture = _object(
        _json(path.read_bytes(), "fixture"),
        "fixture",
        ("version", "config_id", "model_step", "prompts", "updates", "fields"),
    )
    _require(type(fixture["version"]) is int and fixture["version"] == 1, "expected fixture version 1")
    _require(isinstance(fixture["config_id"], str) and fixture["config_id"].strip(), "invalid fixture config_id")
    _require(type(fixture["model_step"]) is int and fixture["model_step"] >= 0, "invalid fixture model_step")
    schedule = [_schedule(update, lambda row: _position(row, 4)) for update in _list(fixture["updates"], "updates")]
    row_order = [row for update in schedule for batch in update for row in batch["rows"]]
    rows = set(row_order)
    _require(len(row_order) == len(rows), "single-pass fixture repeats a trajectory row")
    prompt_records = _list(fixture["prompts"], "fixture prompts")
    inputs = dict(_prompt_identity(record) for record in prompt_records)
    _require(
        len(inputs) == len(prompt_records) and inputs.keys() == {r[:2] for r in rows},
        "fixture prompts must cover each scheduled prompt exactly once",
    )
    fields = _object(fixture["fields"], "fields", ("rewards", "reductions", "trajectories", "gradients", "parameters"))
    expected = {}
    for kind, specs in fields.items():
        _require(_object(specs, kind), f"empty fixture category: {kind}")
        for field, spec in specs.items():
            _field_spec(spec, kind, field)
            if kind in ("rewards", "trajectories") or (kind == "reductions" and spec.get("scope") == "row"):
                owners = sorted(rows)
            elif kind == "reductions":
                owners = ["step"]
            else:
                owners = range(len(schedule))
            for owner in owners:
                expected[kind, owner, field] = spec
    _require("rm_scores" in fields["rewards"], "fixture needs per-row rm_scores")
    trajectory = fields["trajectories"]
    _require(
        {"all_latents", "all_timesteps", "rollout_log_probs"} <= trajectory.keys(), "missing fixture trajectory fields"
    )
    steps = trajectory["all_timesteps"]["shape"]
    latents = trajectory["all_latents"]["shape"]
    _require(
        len(steps) == 1
        and latents
        and latents[0] == steps[0] + 1
        and trajectory["rollout_log_probs"]["shape"] == steps,
        "fixture needs T timesteps, T log-probs and T+1 latent endpoints",
    )
    for update in schedule:
        for batch in update:
            _require(
                sorted(batch["timesteps"]) == list(range(steps[0])),
                "fixture must schedule every timestep once per microbatch",
            )
    _require(fields["rewards"]["rm_scores"]["shape"] in ([], [1]), "expected one rm_score per row")
    _require(fields["gradients"].keys() == fields["parameters"].keys(), "gradient and parameter name sets differ")
    for name, grad in fields["gradients"].items():
        _require(
            grad is None or grad["shape"] == fields["parameters"][name]["shape"],
            f"gradient shape differs from parameter: {name}",
        )
    return fixture, schedule, inputs, expected


@dataclass
class _Run:
    run_id: str
    schedule: list
    tensors: dict


def _read_run(root: Path, fixture: dict, inputs: dict) -> _Run:
    root = _resolve_existing(root)
    meta = _object(
        _json(_relative(root, "run.json").read_bytes(), "run.json"),
        "run.json",
        (
            "version",
            "run_id",
            "config_id",
            "global_step",
            "model_step",
            "actor_world_size",
            "source_root",
            "payload",
            "payload_sha256",
            "prompts",
        ),
    )
    for name, value in (
        ("version", 1),
        ("global_step", 1),
        ("actor_world_size", 1),
        ("model_step", fixture["model_step"]),
    ):
        _require(type(meta[name]) is int and meta[name] == value, f"{name}: expected {value}, got {meta[name]!r}")
    _require(meta["config_id"] == fixture["config_id"], "config_id differs from fixture")
    _require(type(meta["run_id"]) is str and meta["run_id"].strip(), "invalid run_id")
    prompts = {uid: _prompt_identity(record) for uid, record in _object(meta["prompts"], "prompts").items()}
    _require(
        len(prompts) == len(inputs) and dict(prompts.values()) == inputs,
        "prompt UID mapping must match every fixture position and input_id",
    )

    def row_id(key):
        _require(type(key) is str, f"invalid trajectory key: {key!r}")
        uid, session, output = key.rsplit("_", 2)
        _require(uid in prompts, f"unknown prompt UID: {uid}")
        slot = int(session), int(output)
        _require(min(slot) >= 0 and key == f"{uid}_{slot[0]}_{slot[1]}", f"invalid trajectory key: {key}")
        position, _ = prompts[uid]
        return (*position, *slot)

    _require(type(meta["payload"]) is str and type(meta["source_root"]) is str, "invalid payload or source_root")
    source = Path(meta["source_root"])
    _require(source.is_absolute(), "source_root must be absolute")
    name = Path(meta["payload"])
    if name.is_absolute():
        name = name.relative_to(source)
    data = _relative(root, name.as_posix()).read_bytes()
    _require(_digest(data) == meta["payload_sha256"], "payload SHA256 mismatch")
    try:
        payload = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    except MemoryError:
        raise
    except Exception as exc:
        raise ValueError("unreadable tensor payload") from exc
    _object(payload, "payload", ("rows", "reductions", "updates"))
    observed = {}

    def collect(kind, owner, values):
        for field, tensor in _object(values, f"{kind} {owner}").items():
            observed[kind, owner, field] = tensor

    for key, record in _object(payload["rows"], "rows").items():
        row = row_id(key)
        _object(record, key)
        _require(
            {"rewards", "trajectories"} <= record.keys() <= {"rewards", "trajectories", "reductions"},
            f"invalid fields for row {key}",
        )
        for kind, values in record.items():
            collect(kind, row, values)
        _require(record["rewards"] or record["trajectories"], f"empty trajectory row: {row}")
    collect("reductions", "step", payload["reductions"])
    schedule = []
    for index, record in enumerate(_list(payload["updates"], "updates")):
        _object(record, f"update {index}", ("microbatches", "stepped", "gradients", "parameters"))
        _require(record["stepped"] is True, f"optimizer update {index} did not step")
        schedule.append(_schedule(record["microbatches"], row_id))
        for kind in ("gradients", "parameters"):
            collect(kind, index, record[kind])
    return _Run(meta["run_id"], schedule, observed)


def _printable(number):
    return number if math.isfinite(number) else str(number)


def _compare_tensor(left, right, spec):
    if spec is None:
        return {"status": "exact"}
    a, b = left.detach().resolve_neg().reshape(-1), right.detach().resolve_neg().reshape(-1)
    size = a.element_size()

    # An extent-one slice can be contiguous with a non-unit stride. dtype views require unit stride.
    def byte_rows(flat):
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        return flat.view(torch.uint8).reshape(-1, size)

    left_bytes, right_bytes = byte_rows(a), byte_rows(b)
    if torch.equal(left_bytes, right_bytes):
        return {"status": "exact"}
    different = (left_bytes != right_bytes).any(dim=1)
    count = int(different.sum())
    first = int(different.to(torch.uint8).argmax())
    report = {
        "status": "mismatch",
        "differing_elements": count,
        "elements": a.numel(),
        "first_flat_index": first,
        "shape": spec["shape"],
        "dtype": spec["dtype"],
        "left": a[first].item(),
        "right": b[first].item(),
        "left_bytes": bytes(left_bytes[first].tolist()).hex(),
        "right_bytes": bytes(right_bytes[first].tolist()).hex(),
    }
    if a.is_floating_point():
        reference, actual = a.double(), b.double()
        error = (actual - reference).abs()
        relative = error / reference.abs()
        relative[error == 0] = 0
        overflow = error.isinf()
        half_error = (actual[overflow] * 0.5 - reference[overflow] * 0.5).abs()
        relative[overflow] = (half_error / reference[overflow].abs()) * 2
        report.update(
            max_abs=_printable(error.max().item()),
            max_abs_flat_index=int(error.argmax()),
            max_rel=_printable(relative.max().item()),
        )
        if policy := spec.get("tolerance"):
            atol, rtol = float(policy["atol"]), float(policy["rtol"])
            outside = error > atol + reference.abs() * rtol
            outside[overflow] = half_error > atol * 0.5 + reference[overflow].abs() * 0.5 * rtol
            report.update(tolerance=policy, outside_tolerance=int(outside.sum()))
            if not report["outside_tolerance"]:
                report["status"] = "residual"
    return report


def _invalid_tensor(value, spec):
    if spec is None:
        return None if value is None else "expected an absent gradient (None)"
    if (
        type(value) not in (torch.Tensor, torch.nn.Parameter)
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or value.is_nested
    ):
        return "expected a dense CPU tensor"
    if str(value.dtype) != f"torch.{spec['dtype']}" or list(value.shape) != spec["shape"]:
        return f"expected {spec['dtype']} {spec['shape']}, got {value.dtype} {list(value.shape)}"
    finite = torch.isfinite(value)
    if not bool(finite.all()):
        return f"nonfinite at flat index {int((~finite).flatten().to(torch.uint8).argmax())}"
    return None


def _difference_order(diff):
    kind, owner = diff["kind"], diff["owner"]
    if kind in ("gradients", "parameters"):
        return (0, owner, kind == "parameters", diff["field"])
    # Row and step observations have identities but no capture timestamps.
    return (1, kind, () if owner == "step" else owner, diff["field"])


def compare_step1(fixture_path: Path, left: Path, right: Path) -> dict[str, Any]:
    """Compare saved tensors by fixture identity and verify each run's optimizer consumption order."""
    report, _ = _compare_with_runs(fixture_path, left, right)
    return report


def _compare_with_runs(fixture_path: Path, left: Path, right: Path) -> tuple[dict, dict[str, _Run]]:
    """Share the validated CPU tensors with the layered replay without reloading either payload."""
    fixture, schedule, inputs, expected = _fixture(fixture_path)
    issues = []
    runs = {}
    for side, path in (("left", left), ("right", right)):
        try:
            runs[side] = _read_run(path, fixture, inputs)
        except (ValueError, OSError) as exc:
            issues.append({"side": side, "error": str(exc)})
    if len(runs) != 2:
        return {"status": "incomplete", "issues": issues}, {}
    if runs["left"].run_id == runs["right"].run_id:
        issues.append({"error": "two distinct run IDs are required"})
    order = {side: run.schedule == schedule for side, run in runs.items()}
    coverage = {kind: {"expected": 0, "left": 0, "right": 0, "exact": 0} for kind in fixture["fields"]}
    differences = []
    for side, run in runs.items():
        for kind, owner, field in sorted(run.tensors.keys() - expected.keys(), key=repr):
            issues.append({"side": side, "kind": kind, "owner": owner, "field": field, "error": "unexpected field"})
    for key, spec in expected.items():
        kind, owner, field = key
        location = {"kind": kind, "owner": owner, "field": field}
        coverage[kind]["expected"] += 1
        pair = []
        for side, run in runs.items():
            if key not in run.tensors:
                issues.append({**location, "side": side, "error": "missing"})
                continue
            coverage[kind][side] += 1
            if problem := _invalid_tensor(run.tensors[key], spec):
                issues.append({**location, "side": side, "error": problem})
            else:
                pair.append(run.tensors[key])
        if len(pair) == 2:
            result = _compare_tensor(*pair, spec)
            if result["status"] == "exact":
                coverage[kind]["exact"] += 1
            else:
                differences.append({**location, **result})
    differences.sort(key=_difference_order)
    status = "exact"
    if differences:
        status = "residual" if all(d["status"] == "residual" for d in differences) else "mismatch"
    if not all(order.values()):
        status = "mismatch"
    if issues:
        status = "incomplete"
    report = {
        "status": status,
        "run_ids": {side: run.run_id for side, run in runs.items()},
        "config_id": fixture["config_id"],
        "global_step": 1,
        "model_step": fixture["model_step"],
        "order_matches_fixture": order,
        "coverage": coverage,
        "differences": differences,
        "issues": issues,
    }
    if not issues and all(order.values()):
        first = next((d for d in differences if d["kind"] in ("gradients", "parameters")), None)
        report["earliest_optimizer_divergence"] = {"update": first["owner"], "kind": first["kind"]} if first else None
    if not all(order.values()):
        report["microbatch_order"] = {"fixture": schedule, **{side: run.schedule for side, run in runs.items()}}
    return report, runs if not issues else {}


def main() -> int:
    """Write the diagnostic report to stdout and return its strict comparison status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        report = compare_step1(args.fixture, args.left, args.right)
    except (ValueError, OSError) as exc:
        report = {"status": "incomplete", "issues": [{"error": str(exc)}]}
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"exact": 0, "mismatch": 1, "residual": 2, "incomplete": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
