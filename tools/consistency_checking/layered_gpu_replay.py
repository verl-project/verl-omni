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

"""Run two single-GPU SD3.5 jobs or compare a saved replay directory on CPU."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

if __package__:
    from . import sd35_replay as recipe
    from .check_diffusion_consistency import _json, _relative, _require
    from .compare_tq_rollout import compare_captures
else:
    import sd35_replay as recipe
    from check_diffusion_consistency import _json, _relative, _require
    from compare_tq_rollout import compare_captures


def _read(root: Path, name: str) -> dict:
    data = _json(_relative(root, name).read_bytes(), name)
    _require(isinstance(data, dict), f"invalid {name}")
    return data


def _launch(root: Path, model: Path, side: str, config_id: str, pair_id: str, model_cache: dict | None = None) -> int:
    run = root / side
    run.mkdir()
    tq = run / f"tq-{uuid4().hex}"
    tq.mkdir()
    paths = {
        "data.train_files": root / "train.parquet",
        "data.val_files": root / "train.parquet",
        "actor_rollout_ref.model.path": model,
        "trainer.rollout_data_dir": run / "rollouts",
        "trainer.default_local_dir": run / "checkpoints",
        "hydra.run.dir": run / "hydra",
        "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR": tq,
        "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_STEP1_CAPTURE_DIR": run / "capture",
        "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_STEP1_CONFIG_ID": config_id,
    }
    command = [sys.executable, "-m", "verl_omni.trainer.main_diffusion_v1", *recipe.overrides()]
    command.extend(f"{key}={json.dumps(str(path))}" for key, path in paths.items())
    env = dict(
        os.environ,
        PYTHONHASHSEED="42",
        CUBLAS_WORKSPACE_CONFIG=":16:8",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        HYDRA_FULL_ERROR="1",
    )
    source = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source, env.get("PYTHONPATH"))))
    for name in (
        "RAY_ADDRESS",
        "VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR",
        "VERL_OMNI_STEP1_CAPTURE_DIR",
        "VERL_OMNI_STEP1_CONFIG_ID",
    ):
        env.pop(name, None)
    runtime = recipe.runtime()
    start = time.monotonic()
    runtime["model_sha256"] = recipe._model_digest(model, model_cache)
    model_seconds = round(time.monotonic() - start, 3)
    data_digest = hashlib.sha256((root / "train.parquet").read_bytes()).hexdigest()
    start = time.monotonic()
    with (run / "train.log").open("xb") as log:
        result = subprocess.run(command, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    job = {
        "model_check_seconds": model_seconds,
        "exit_code": result.returncode,
        "seconds": round(time.monotonic() - start, 3),
        "tq": tq.name,
    }
    if result.returncode == 0:
        job.update(version=2, pair_id=pair_id, side=side, model=str(model), runtime=runtime, data_sha256=data_digest)
        config = run / "hydra/.hydra/config.yaml"
        if config.is_file() and (run / "capture/run.json").is_file():
            job.update(
                capture_id=_read(run, "capture/run.json")["run_id"],
                config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
            )
    (run / "job.json").write_text(json.dumps(job) + "\n", encoding="utf-8")
    return result.returncode


def _receipt(run: Path, job: dict, training: dict) -> tuple[Path, dict]:
    files = list(run.glob("tq-*/tq-rollout-*.jsonl"))
    _require(len(files) == 1, f"{run.name}: expected one worker receipt, found {len(files)}")
    path = _relative(run, files[0].relative_to(run).as_posix())
    receipts = {}
    for line in path.read_bytes().splitlines():
        put = _json(line, path.name)
        _require(put["run_id"] == job["tq"] == path.parent.name, f"{run.name}: foreign TQ receipt")
        _require(type(put["put_index"]) is int and type(put["schema_version"]) is int, "invalid TQ header")
        for item in put["rows"]:
            _require(all(type(v) is int for v in item["row"]), "invalid TQ coordinates")
            _require(item["step"] == training["model_step"], f"{run.name}: unexpected TQ model step")
            for name, tensor in item["tensors"].items():
                spec = training["fields"]["trajectories"][name]
                _require(
                    tensor["dtype"] == "torch." + spec["dtype"] and tensor["shape"] == spec["shape"],
                    f"{run.name}: unexpected TQ tensor {name} for {item['row']}",
                )
            receipts[tuple(item["row"])] = item["tensors"]
    return path, receipts


def _tq(runs, jobs, training):
    paths, receipts = zip(*(_receipt(run, jobs[run.name], training) for run in runs), strict=True)
    result = compare_captures(*paths, recipe.ROWS)
    if result["mismatched_rows"]:
        row = result["mismatched_rows"][0]
        left, right = (side[row] for side in receipts)
        field = next(key for key in sorted(left) if left[key] != right[key])
        result["first_tensor_difference"] = {
            "field": field,
            "left": left[field]["sha256"],
            "right": right[field]["sha256"],
        }
    result["coverage"] = {
        "expected": len(recipe.ROWS),
        "left": len(result["left_raw_order"]),
        "right": len(result["right_raw_order"]),
    }
    if any(result["nonfinite_rows"].values()):
        result["status"] = "incomplete"
    else:
        result["status"] = "exact" if result["tensor_values_equal"] and result["raw_row_order_equal"] else "mismatch"
    return result, dict(zip(("left", "right"), receipts, strict=True))


def _cross_check(run, artifacts, capture, receipts, tensors):
    import torch
    from PIL import Image

    inputs = {p["input"]: p["position"] for p in artifacts["prompts"]}
    rows = {}
    for index, line in enumerate(_relative(run, "rollouts/1.jsonl").read_bytes().splitlines()):
        record = _json(line, "rollout")
        prefix, session, output = record["uid"].rsplit("_", 2)
        position = inputs[record["input"]]
        _require(
            capture["prompts"].get(prefix, {}).get("position") == position,
            f"{run.name}: rollout UID does not match training prompt position",
        )
        row = (*position, int(session), int(output))
        _require(Path(record["output"]).name == f"{index}.jpg", f"row {row}: output must reference {index}.jpg")
        rows[row] = record

    differences = []
    coverage = {"tq_actor": 0, "jpeg_rewards": 0, "image_sizes": 0}
    for row in sorted(receipts):
        where = {"side": run.name, "row": row}
        for field, receipt in receipts[row].items():
            value = tensors["trajectories", row, field]
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != receipt["sha256"]:
                differences.append({**where, "field": field, "tq": receipt["sha256"], "actor": digest})
            else:
                coverage["tq_actor"] += 1

        record = rows[row]
        # This JPEG recipe exports one float32 reward via tolist(), without decimal rounding.
        score = float(record["score"])
        reward = tensors["rewards", row, "rm_scores"].item()
        if score.hex() != reward.hex():
            differences.append({**where, "field": "rm_scores", "jsonl": score, "training": reward})
        else:
            coverage["jpeg_rewards"] += 1
        image = _relative(run, f"rollouts/1/{Path(record['output']).name}")
        with Image.open(image, formats=["JPEG"]) as jpeg:
            if jpeg.size != (384, 384):
                differences.append({**where, "field": "size", "expected": [384, 384], "actual": jpeg.size})
            else:
                coverage["image_sizes"] += 1
    return coverage, differences


def _conditions(run, job, capture, expected):
    import yaml

    def value(key):
        node = config
        for part in key.split("."):
            _require(isinstance(node, dict) and part in node, f"missing Hydra setting {key}")
            node = node[part]
        return node

    raw = _relative(run, "hydra/.hydra/config.yaml").read_bytes()
    try:
        config = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError("invalid Hydra config") from exc

    original = Path(capture["source_root"]).parent
    env = "ray_kwargs.ray_init.runtime_env.env_vars."
    paths = {
        env + "VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR": str(original / job["tq"]),
        env + "VERL_OMNI_STEP1_CAPTURE_DIR": str(original / "capture"),
        env + "VERL_OMNI_STEP1_CONFIG_ID": capture["config_id"],
        "trainer.rollout_data_dir": str(original / "rollouts"),
        "trainer.default_local_dir": str(original / "checkpoints"),
        "data.train_files": str(original.parent / "train.parquet"),
    }
    for key, wanted in {**expected, **paths}.items():
        actual = value(key)
        # Resolve only the known Flow-GRPO alias. Never evaluate arbitrary archived resolvers.
        if actual == "${oc.select:actor_rollout_ref.model.algorithm,flow_grpo}":
            actual = value("actor_rollout_ref.model.algorithm")
        _require(type(actual) is type(wanted) and actual == wanted, f"{key}: expected {wanted!r}, got {actual!r}")

    _require(job.get("version") == 2, "legacy job lacks verified runtime and capture binding")
    _require(value("actor_rollout_ref.rollout.seed_group_size") is None, "unexpected seed grouping")
    _require(job["side"] == run.name and job["capture_id"] == capture["run_id"], "foreign job or training capture")
    _require(job["config_sha256"] == hashlib.sha256(raw).hexdigest(), "Hydra config changed after completion")
    _require(job["model"] == value("actor_rollout_ref.model.path"), "model path differs from launch")
    _require(isinstance(job["pair_id"], str) and job["pair_id"].strip(), "missing pair identity")
    recipe.check_runtime(job["runtime"])

    # Only these four validated output paths vary between jobs.
    del config["trainer"]["rollout_data_dir"], config["trainer"]["default_local_dir"]
    variables = value("ray_kwargs.ray_init.runtime_env.env_vars")
    del variables["VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR"], variables["VERL_OMNI_STEP1_CAPTURE_DIR"]
    return config


def _config_difference(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            field = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                return field
            if diff := _config_difference(left[key], right[key], field):
                return diff
    elif json.dumps(left, sort_keys=True, allow_nan=False) != json.dumps(right, sort_keys=True, allow_nan=False):
        return path
    return None


def _slots(schedule):
    return Counter(
        (tuple(row), slot)
        for update in schedule
        for batch in update
        for row in batch["rows"]
        for slot in batch["timesteps"]
    )


def _training(root, runs, training):
    if __package__:
        from .compare_step1_training import _compare_with_runs
    else:
        from compare_step1_training import _compare_with_runs

    result, observed = _compare_with_runs(root / "training.json", *(run / "capture" for run in runs))
    if order := result.get("microbatch_order"):
        for run in runs:
            if _slots(order[run.name]) != _slots(training["updates"]):
                result["issues"].append({"side": run.name, "error": "incomplete training schedule"})
                result["status"] = "incomplete"
    return result, observed


def _first(artifacts, tq, training, cross=()):
    # The actor reads canonical rows regardless of put order. Dumps are exported asynchronously after the update.
    if tq["mismatched_rows"]:
        row = tq["mismatched_rows"][0]
        first = {"stage": "rollout_tensors", "row": row, **tq.get("first_tensor_difference", {})}
        sides = [d["side"] for d in cross if d["row"] == row and d["field"] == first.get("field")]
        if len(sides) == 1:
            first["side"] = sides[0]
        return first
    for diff in cross:
        if "tq" in diff:
            return {"stage": "tq_actor", **diff}
    for kind in ("trajectories", "rewards", "reductions", "gradients", "parameters"):
        if kind == "gradients" and not all(training["order_matches_fixture"].values()):
            return {"stage": "actor_execution_order"}
        for diff in training["differences"]:
            if diff["kind"] == kind:
                return {"stage": kind, "difference": diff}
    if cross:
        return {"stage": "jpeg_export", **cross[0]}
    if not tq["raw_row_order_equal"]:
        return {"stage": "tq_submission_order"}
    if artifacts["differences"]:
        return {"stage": "rollout_artifacts", "difference": artifacts["differences"][0]}
    if not all(artifacts["order_matches_fixture"].values()):
        return {"stage": "artifact_order"}
    return None


def compare(root: Path) -> dict:
    """Recheck process completion, fixture identity and all three saved layers."""
    root = root.resolve()
    runs = [root / "left", root / "right"]
    jobs = {}
    report = {
        "status": "incomplete",
        "comparison_status": "incomplete",
        "conditions_verified": False,
        "jobs": jobs,
        "layers": {},
        "issues": [],
        "first_difference": None,
    }
    for run in runs:
        try:
            job = _read(run, "job.json")
            seconds = job.get("seconds")
            _require(type(seconds) in (int, float) and 0 <= seconds < math.inf, f"{run.name}: invalid job duration")
            _require(
                isinstance(job.get("tq"), str) and type(job.get("exit_code")) is int,
                f"{run.name}: invalid job metadata",
            )
            json.dumps(job, allow_nan=False)
            jobs[run.name] = job
            if job["exit_code"] != 0:
                report["issues"].append(f"{run.name}: training failed, see train.log")
        except (OSError, ValueError) as exc:
            report["issues"].append(f"{run.name}: {exc}")
    if report["issues"]:
        return report
    try:
        artifacts, training = _read(root, "artifacts.json"), _read(root, "training.json")
        legacy = recipe.config_id(artifacts, training) != training.get("config_id")
        if legacy:
            _require(
                recipe.config_id(artifacts, training, legacy=True) == training.get("config_id"),
                "fixture or recipe changed",
            )
    except (OSError, ValueError) as exc:
        report["issues"].append(str(exc))
        return report

    if __package__:
        from .compare_rollout_artifacts import compare_artifacts
    else:
        from compare_rollout_artifacts import compare_artifacts

    layers = report["layers"]
    errors = (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError, OverflowError)
    layers["artifacts"] = compare_artifacts(root / "artifacts.json", *(run / "rollouts" for run in runs))
    try:
        layers["tq"], receipts = _tq(runs, jobs, training)
    except errors as exc:
        layers["tq"] = {"status": "incomplete", "issues": [str(exc)]}
    try:
        layers["training"], observed = _training(root, runs, training)
    except errors as exc:
        layers["training"] = {"status": "incomplete", "issues": [str(exc)]}
    incomplete = [name for name, layer in layers.items() if layer["status"] == "incomplete"]
    if incomplete:
        report["issues"].append(f"incomplete layers: {', '.join(incomplete)}")
        return report

    conditions = ["legacy fixture lacks current recipe identity"] if legacy else []
    try:
        recipe.check_fixture(artifacts, training)
    except errors as exc:
        conditions.append(str(exc))
    expected = recipe.expected_config()
    configs = {}
    cross = {"coverage": {}, "differences": []}
    report["cross_layer"] = cross
    for run in runs:
        side = run.name
        try:
            capture = _read(run, "capture/run.json")
            coverage, diffs = _cross_check(run, artifacts, capture, receipts[side], observed[side].tensors)
            cross["coverage"][side] = coverage
            cross["differences"].extend(diffs)
        except errors as exc:
            report["issues"].append(f"{side}: cross-layer check: {exc}")
            continue
        try:
            _require({p.name for p in (run / "rollouts").glob("*.jsonl")} == {"1.jsonl"}, "unexpected rollout step")
            configs[side] = _conditions(run, jobs[side], capture, expected)
        except errors as exc:
            conditions.append(f"{side}: {exc}")

    if not conditions and not report["issues"]:
        left, right = jobs["left"], jobs["right"]
        try:
            data = _relative(root, "train.parquet").read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            _require(all(job["data_sha256"] == digest for job in jobs.values()), "input parquet differs from launch")
            recipe.check_inputs(data)
            if field := _config_difference(configs["left"], configs["right"]):
                conditions.append(f"training config differs: {field}")
        except errors as exc:
            conditions.append(str(exc))
        if left["pair_id"] != right["pair_id"]:
            conditions.append("jobs from different pairs")
        for key in sorted(left["runtime"].keys() | right["runtime"].keys()):
            if left["runtime"].get(key) != right["runtime"].get(key):
                conditions.append(f"runtime differs: {key}")

    if not report["issues"]:
        cross["status"] = "mismatch" if cross["differences"] else "exact"
        report["first_difference"] = _first(**layers, cross=cross["differences"])
        exact = not cross["differences"] and all(layer["status"] == "exact" for layer in layers.values())
        report["comparison_status"] = "exact" if exact else "mismatch"
    else:
        cross["status"] = "incomplete"
    report["issues"].extend(conditions)
    if not report["issues"]:
        report["conditions_verified"] = True
        report["status"] = report["comparison_status"]
    return report


def main() -> int:
    """Print a JSON report. A new run never writes into an existing directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "compare"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--model", type=Path, help="local SD3.5 Medium directory for run")
    args = parser.parse_args()
    try:
        root = args.root.resolve()
        if args.mode == "run":
            if not args.model:
                parser.error("run requires --model")
            gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            _require(gpu.isdecimal(), "set CUDA_VISIBLE_DEVICES to one GPU index")
            model = args.model.resolve(strict=True)
            root.mkdir(mode=0o700, parents=True)
            config_id = recipe.prepare(root, model)
            pair_id = uuid4().hex
            model_cache = {}
            for side in ("left", "right"):
                if _launch(root, model, side, config_id, pair_id, model_cache):
                    break
        report = compare(root)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as exc:
        report = {"status": "incomplete", "issues": [str(exc)]}
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"exact": 0, "mismatch": 1, "incomplete": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
