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

"""CPU contracts for the SD3.5 replay launcher and cross-layer report."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from PIL import Image


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools/consistency_checking"))
    import layered_gpu_replay

    return layered_gpu_replay


@pytest.fixture
def manifests(gate, tmp_path):
    def encode(text, add_special_tokens):
        assert not add_special_tokens
        return [gate.recipe.PROMPTS.index(text) + 1]

    def decode(ids, skip_special_tokens):
        assert len(ids) == 512 and skip_special_tokens
        return str(ids[0])

    tokenizer = SimpleNamespace(encode=encode, decode=decode, pad_token_id=0)
    artifacts, training = gate.recipe.fixtures(tokenizer)
    for key, value in (("artifacts", artifacts), ("training", training)):
        (tmp_path / f"{key}.json").write_text(json.dumps(value))
    return artifacts, training


def test_independent_manifests_cover_the_same_rows(gate, manifests):
    artifacts, training = manifests
    rows = [p["position"] + slot for p in artifacts["prompts"] for slot in p["slots"]]
    assert rows == gate.recipe.ROWS == [batch["rows"][0] for batch in training["updates"][0]]
    assert len({p["input_id"] for p in training["prompts"]}) == 2
    assert all(batch["timesteps"] == [0, 1, 2] for batch in training["updates"][0])
    fields = training["fields"]
    assert len(fields["gradients"]) == len(fields["parameters"]) == 486
    assert "transformer_blocks.23.attn.to_add_out.lora_A.default.weight" not in fields["parameters"]
    assert fields["trajectories"]["all_latents"]["shape"] == [4, 16, 48, 48]
    training["updates"][0].pop()
    assert training["config_id"] != gate.recipe.config_id(artifacts, training)


@pytest.mark.parametrize("exit_codes", [[0, 0], [17], [0, -9]])
def test_launch_fresh_jobs_and_stop_on_failure(gate, tmp_path, monkeypatch, capsys, exit_codes):
    root = tmp_path / "new replay"
    calls = []

    def launch(command, *, cwd, env, **kwargs):
        calls.append(cwd.name)
        assert sys.executable == command[0] and "verl_omni.trainer.main_diffusion_v1" in command
        assert env["CUDA_VISIBLE_DEVICES"] == "1" and "RAY_ADDRESS" not in env
        assert "trainer.determinism.strict_actor=true" in command and "trainer.total_training_steps=1" in command
        assert "actor_rollout_ref.actor.fsdp_config.param_offload=true" in command
        assert "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false" in command
        assert "+ray_kwargs.ray_init.address=local" in command
        assert any(arg.endswith("install_step1_capture") for arg in command)
        assert any("TQ_ROLLOUT_CAPTURE_DIR" in arg and str(cwd) in arg for arg in command)
        assert any("STEP1_CAPTURE_DIR" in arg and str(cwd) in arg for arg in command)
        assert any(arg.startswith("trainer.rollout_data_dir=") and str(cwd) in arg for arg in command)
        return subprocess.CompletedProcess(command, exit_codes[len(calls) - 1])

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("RAY_ADDRESS", "auto")
    monkeypatch.setattr(sys, "argv", ["gate", "run", str(root), "--model", str(tmp_path)])

    def prepare(root, model):
        (root / "train.parquet").write_bytes(b"fixture")
        return "test"

    monkeypatch.setattr(gate.recipe, "prepare", prepare)
    monkeypatch.setattr(gate.recipe, "runtime", dict)
    monkeypatch.setattr(gate.recipe, "_model_digest", lambda model, cache: "a" * 64)
    monkeypatch.setattr(gate.subprocess, "run", launch)
    assert gate.main() == 3
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "incomplete"
    assert calls == ["left", "right"][: len(exit_codes)]
    assert [json.loads((root / name / "job.json").read_text())["exit_code"] for name in calls] == exit_codes
    assert gate.main() == 3
    assert len(calls) == len(exit_codes)


def _receipts(gate, tmp_path, training, mutate):
    runs, jobs = [], {}
    for side in ("left", "right"):
        run = tmp_path / side
        runs.append(run)
        folder = run / f"tq-{side}"
        folder.mkdir(parents=True)
        jobs[side] = {"tq": folder.name}
        puts = []
        for index, row in enumerate(reversed(gate.recipe.ROWS)):
            tensors = {
                name: {"dtype": "torch." + spec["dtype"], "shape": spec["shape"], "sha256": "a" * 64, "finite": True}
                for name, spec in training["fields"]["trajectories"].items()
                if name != "old_log_probs"
            }
            puts.append(
                {
                    "schema_version": 1,
                    "put_index": index,
                    "run_id": folder.name,
                    "rows": [{"row": row, "step": 0, "tensors": tensors}],
                }
            )
        mutate(side, puts)
        (folder / "tq-rollout-1.jsonl").write_text("".join(json.dumps(p) + "\n" for p in puts))
    return gate._tq(runs, jobs, training)[0]


@pytest.mark.parametrize(
    "change,expected", [("same", "exact"), ("swap", "mismatch"), ("value", "mismatch"), ("nan", "incomplete")]
)
def test_tq_order_is_compared_between_jobs_not_to_actor_schedule(gate, tmp_path, manifests, change, expected):
    def mutate(side, puts):
        if side == "left":
            return
        tensor = puts[0]["rows"][0]["tensors"]["all_latents"]
        if change == "swap":
            puts[0]["put_index"], puts[1]["put_index"] = 1, 0
        if change == "value":
            tensor["sha256"] = "b" * 64
        if change == "nan":
            tensor["finite"] = False

    result = _receipts(gate, tmp_path, manifests[1], mutate)
    assert result["status"] == expected
    assert result["raw_row_order_equal"] == (change != "swap")
    assert result["tensor_values_equal"] == (change not in {"value", "nan"})


@pytest.mark.parametrize("change", ["omit", "foreign", "version", "dtype", "duplicate"])
def test_tq_matching_invalid_dumps_are_rejected(gate, tmp_path, manifests, change):
    def mutate(side, puts):
        row = puts[0]["rows"][0]
        if change == "omit":
            puts.pop()
        elif change == "foreign":
            puts[0]["run_id"] = "other"
        elif change == "version":
            row["step"] = 1
        elif change == "dtype":
            row["tensors"]["all_latents"]["dtype"] = "torch.float16"
        else:
            row["row"] = puts[1]["rows"][0]["row"]

    with pytest.raises(ValueError):
        _receipts(gate, tmp_path, manifests[1], mutate)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ([], None),
        (["pixels"], "rollout_artifacts"),
        (["dump_order"], "artifact_order"),
        (["put_order"], "tq_submission_order"),
        (["put_order", "actor_order", "gradients"], "actor_execution_order"),
        (["parameters", "gradients"], "gradients"),
        (["parameters", "reductions", "rewards", "pixels"], "rewards"),
        (["parameters", "gradients", "trajectories"], "trajectories"),
        (["pixels", "trajectories", "tq"], "rollout_tensors"),
    ],
)
def test_first_difference_uses_dependencies_not_layer_or_report_order(gate, changes, expected):
    artifacts = {
        "differences": [{"field": "pixels"}] if "pixels" in changes else [],
        "order_matches_fixture": {"left": "dump_order" not in changes},
    }
    tq = {
        "mismatched_rows": [[0, 0, 0, 0]] if "tq" in changes else [],
        "raw_row_order_equal": "put_order" not in changes,
    }
    training = {
        "differences": [{"kind": kind} for kind in changes],
        "order_matches_fixture": {"left": "actor_order" not in changes},
    }
    first = gate._first(artifacts, tq, training)
    assert (first["stage"] if first else None) == expected


@pytest.mark.parametrize("damage", ["missing", "nonzero", "config", "malformed"])
def test_failed_job_or_edited_fixture_never_compares(gate, tmp_path, manifests, damage):
    for side in ("left", "right"):
        run = tmp_path / side
        run.mkdir()
        if side == "right" and damage == "missing":
            continue
        job = {"exit_code": 1 if damage == "nonzero" else 0, "seconds": 12, "tq": side}
        (run / "job.json").write_text("{" if damage == "malformed" else json.dumps(job))
    if damage == "config":
        artifacts, _ = manifests
        artifacts["prompts"].pop()
        (tmp_path / "artifacts.json").write_text(json.dumps(artifacts))
    result = gate.compare(tmp_path)
    assert result["status"] == "incomplete" and result["issues"] and not result["layers"]


def test_schedule_coverage_includes_each_timestep_once(gate, manifests):
    schedule = manifests[1]["updates"]
    expected = gate._slots(schedule)
    schedule[0].reverse()
    assert gate._slots(schedule) == expected
    schedule[0][0]["timesteps"] = [2, 0, 0]
    assert gate._slots(schedule) != expected


def _write_capture(run, artifacts, training):
    rows, puts, records, batches = {}, [], [], []
    (run / "rollouts/1").mkdir(parents=True)
    (run / "capture").mkdir()
    tq = next(run.glob("tq-*"))
    prompts = {f"{run.name}_{i}": prompt for i, prompt in enumerate(training["prompts"])}
    for index, batch in enumerate(training["updates"][0]):
        row = batch["rows"][0]
        _, prompt, session, output = row
        uid = f"{run.name}_{prompt}_{session}_{output}"
        batches.append({"rows": [uid], "timesteps": batch["timesteps"]})
        reward = torch.tensor([-(index + 1) / 10], dtype=torch.float32)
        trace = {k: torch.full(v["shape"], index + 0.5) for k, v in training["fields"]["trajectories"].items()}
        rows[uid] = {"trajectories": trace, "rewards": {"rm_scores": reward}}
        tensors = {
            k: {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "finite": True,
                "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest(),
            }
            for k, t in trace.items()
            if k != "old_log_probs"
        }
        puts.append({"row": row, "step": 0, "tensors": tensors})
        path = run / f"rollouts/1/{index}.jpg"
        Image.new("RGB", (384, 384)).save(path)
        records.append(
            {
                "uid": uid,
                "input": artifacts["prompts"][prompt]["input"],
                "output": str(path),
                "step": 1,
                "gts": "",
                "score": reward.item(),
            }
        )
    (run / "rollouts/1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    receipt = {"schema_version": 1, "run_id": tq.name, "put_index": 0, "rows": puts}
    (tq / "tq-rollout-1.jsonl").write_text(json.dumps(receipt) + "\n")
    update = {
        "stepped": True,
        "microbatches": batches,
        "gradients": {"w": torch.ones(1)},
        "parameters": {"w": torch.zeros(1)},
    }
    payload = run / "capture/tensors.pt"
    torch.save({"rows": rows, "reductions": {"mean": torch.tensor(0.0)}, "updates": [update]}, payload)
    meta = {
        "version": 1,
        "global_step": 1,
        "model_step": 0,
        "actor_world_size": 1,
        "run_id": run.name,
        "config_id": training["config_id"],
        "source_root": str(payload.parent),
        "prompts": prompts,
        "payload": payload.name,
        "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
    }
    (run / "capture/run.json").write_text(json.dumps(meta))


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "snapshots" / ("a" * 40)
    (root / "transformer").mkdir(parents=True)
    (tmp_path / "encoder").mkdir()
    (root / "text_encoder").symlink_to(tmp_path / "encoder", target_is_directory=True)
    index = {
        "_class_name": "StableDiffusion3Pipeline",
        "transformer": ["diffusers", "SD3Transformer2DModel"],
        "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
    }
    config = {
        "num_layers": 24,
        "num_attention_heads": 24,
        "attention_head_dim": 64,
        "dual_attention_layers": list(range(13)),
        "qk_norm": "rms_norm",
    }
    (root / "model_index.json").write_text(json.dumps(index))
    (root / "transformer/config.json").write_text(json.dumps(config))
    (root / "transformer/model.safetensors").write_bytes(b"transformer")
    (root / "text_encoder/model.safetensors").write_bytes(b"encoder")
    return root


@pytest.fixture
def pair(gate, tmp_path, monkeypatch, manifests, model):
    artifacts, training = manifests
    fields = training["fields"]
    fields["trajectories"]["all_latents"]["shape"] = [4, 2]
    fields["reductions"] = {"mean": {"shape": [], "dtype": "float32"}}
    fields["parameters"] = fields["gradients"] = {"w": {"shape": [1], "dtype": "float32"}}
    monkeypatch.setattr(gate.recipe, "_fields", lambda: fields)
    training["config_id"] = gate.recipe.config_id(artifacts, training)
    (tmp_path / "training.json").write_text(json.dumps(training))
    runtime = {
        "gpu": "test GPU",
        "uuid": "gpu-0",
        "visible_devices": 1,
        "cuda": "13",
        "source_sha256": "b" * 64,
        "packages": dict.fromkeys(gate.recipe._PACKAGES, "1"),
    }
    pq.write_table(pa.Table.from_pylist(gate.recipe.input_rows()), tmp_path / "train.parquet")
    expected = gate.recipe.expected_config()
    expected["actor_rollout_ref.rollout.seed_group_size"] = None
    expected["actor_rollout_ref.actor.optim.betas"] = [0.9, 0.999]

    def train(command, *, cwd, **kwargs):
        _write_capture(cwd, artifacts, training)
        options = {**expected}
        for arg in command[3 + len(gate.recipe.overrides()) :]:
            key, raw = arg.split("=", 1)
            options[key.lstrip("+")] = json.loads(raw)
        options.pop("hydra.run.dir")  # Hydra stores its own settings separately in hydra.yaml.
        config = {}
        for key, value in options.items():
            node = config
            *parents, leaf = key.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        folder = cwd / "hydra/.hydra"
        folder.mkdir(parents=True)
        (folder / "config.yaml").write_text(yaml.safe_dump(config))
        return subprocess.CompletedProcess(command, 0)

    with monkeypatch.context() as launch:
        launch.setattr(gate.recipe, "runtime", runtime.copy)
        launch.setattr(gate.subprocess, "run", train)
        for side in ("left", "right"):
            gate._launch(tmp_path, model, side, training["config_id"], "same-pair")
    return tmp_path


def test_relocated_pair_compares_all_boundaries(gate, pair):
    result = gate.compare(pair.rename(pair.with_name(pair.name + "-moved")))
    assert result["status"] == "exact", result["issues"]
    assert result["first_difference"] is None and result["conditions_verified"]
    for side in ("left", "right"):
        assert result["jobs"][side]["model_check_seconds"] >= 0
        assert result["cross_layer"]["coverage"][side] == {"tq_actor": 12, "jpeg_rewards": 4, "image_sizes": 4}


@pytest.mark.parametrize("field", ["all_timesteps", "rollout_log_probs"])
def test_first_tq_difference_identifies_the_disagreeing_side(gate, pair, field):
    path = next((pair / "right").glob("tq-*/*.jsonl"))
    receipt = json.loads(path.read_text())
    row = receipt["rows"][1]
    original = row["tensors"][field]["sha256"]
    row["tensors"][field]["sha256"] = "e" * 64
    path.write_text(json.dumps(receipt))
    result = gate.compare(pair)
    assert result["status"] == "mismatch"
    assert result["first_difference"] == {
        "stage": "rollout_tensors",
        "side": "right",
        "row": tuple(row["row"]),
        "field": field,
        "left": original,
        "right": "e" * 64,
    }


@pytest.mark.parametrize(
    "change,field", [("tq", "all_latents"), ("score", "rm_scores"), ("round", "rm_scores"), ("size", "size")]
)
def test_equal_runs_with_wrong_session_or_image(gate, pair, change, field):
    for run in (pair / "left", pair / "right"):
        if change == "tq":
            path = next(run.glob("tq-*/*.jsonl"))
            receipt = json.loads(path.read_text())
            a, b = receipt["rows"][:2]
            a["tensors"], b["tensors"] = b["tensors"], a["tensors"]
            path.write_text(json.dumps(receipt))
        elif change == "size":
            Image.new("RGB", (1, 1)).save(run / "rollouts/1/0.jpg")
        else:
            path = run / "rollouts/1.jsonl"
            records = list(map(json.loads, path.read_text().splitlines()))
            a, b = records[:2]
            if change == "score":
                a["score"], b["score"] = b["score"], a["score"]
            else:
                a["score"] = -0.1
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
    result = gate.compare(pair)
    assert all(layer["status"] == "exact" for layer in result["layers"].values())
    assert result["status"] == "mismatch"
    first = result["first_difference"]
    assert (first["side"], first["row"], first["field"]) == ("left", (0, 0, 0, 0), field)
    assert {d["side"] for d in result["cross_layer"]["differences"]} == {"left", "right"}


@pytest.mark.parametrize(
    "change,reason",
    [
        ("mix", "TQ_ROLLOUT"),
        ("uid", "UID"),
        ("capture", "training capture"),
        ("pair", "different pairs"),
        ("strict", "strict_actor"),
        ("betas", "actor_rollout_ref.actor.optim.betas"),
        ("extra", "unexpected rollout step"),
        ("parquet", "input parquet"),
        ("version", "legacy fixture"),
        ("legacy", "legacy job"),
        ("linked_weights", "model_sha256"),
        ("uuid", "uuid"),
        ("packages", "packages"),
        ("count", "visible GPU"),
        ("fixture", "inventory"),
    ],
)
def test_compare_requires_current_job_evidence(gate, pair, model, change, reason):
    left, right = pair / "left", pair / "right"
    job = right / "job.json"
    data = json.loads(job.read_text())
    if change == "mix":
        for a, b in ((left / "job.json", job), (next(left.glob("tq-*")), next(right.glob("tq-*")))):
            a.rename(pair / "tmp")
            b.rename(left / b.name)
            (pair / "tmp").rename(right / a.name)
    elif change == "uid":
        path = right / "rollouts/1.jsonl"
        path.write_text(path.read_text().replace("right_0_", "foreign_0_"))
    elif change in {"strict", "betas"}:
        path = right / "hydra/.hydra/config.yaml"
        config = yaml.safe_load(path.read_text())
        if change == "strict":
            config["trainer"]["determinism"]["strict_actor"] = False
        else:
            config["actor_rollout_ref"]["actor"]["optim"]["betas"][0] = 0.8
        path.write_text(yaml.safe_dump(config))
        data["config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        job.write_text(json.dumps(data))
    elif change == "extra":
        for run in (left, right):
            (run / "rollouts/2.jsonl").write_text("{}")
    elif change == "parquet":
        (pair / "train.parquet").write_bytes(b"changed")
    elif change == "version":
        training = json.loads((pair / "training.json").read_text())
        artifacts = json.loads((pair / "artifacts.json").read_text())
        old_id = gate.recipe.config_id(artifacts, training, legacy=True)
        for path in (pair / "training.json", left / "capture/run.json", right / "capture/run.json"):
            path.write_text(path.read_text().replace(training["config_id"], old_id))
    elif change == "fixture":
        fields = gate.recipe._fields()
        fields["trajectories"]["required"] = fields["trajectories"]["all_timesteps"]
    else:
        if change == "legacy":
            data = {k: data[k] for k in ("tq", "exit_code", "seconds")}
        elif change == "capture":
            data["capture_id"] = "left"
        elif change == "pair":
            data["pair_id"] = "another-pair"
        elif change == "linked_weights":
            (model / "text_encoder/model.safetensors").write_bytes(b"changed")
            data["runtime"]["model_sha256"] = gate.recipe._model_digest(model)
        elif change == "packages":
            data["runtime"]["packages"]["torch"] = "2"
        elif change == "count":
            data["runtime"]["visible_devices"] = 2
        else:
            data["runtime"][change] = "c" * 64
        job.write_text(json.dumps(data))
    result = gate.compare(pair)
    assert result["status"] == "incomplete" and not result["conditions_verified"]
    assert any(reason in issue for issue in result["issues"]), result
    if change != "uid":
        assert result["comparison_status"] == "exact"


def test_jpeg_reference_follows_jsonl_position(gate, pair):
    for side in ("left", "right"):
        index = pair / side / "rollouts/1.jsonl"
        records = list(map(json.loads, index.read_text().splitlines()))
        a, b = records[:2]
        a["output"], b["output"] = b["output"], a["output"]
        index.write_text("".join(json.dumps(record) + "\n" for record in records))
    result = gate.compare(pair)
    assert result["layers"]["artifacts"]["status"] == "exact"
    assert result["status"] == "incomplete"
    assert all(any(side in issue and "0.jpg" in issue for issue in result["issues"]) for side in ("left", "right"))


@pytest.mark.parametrize("change", ["count", "prompt", "data_source"])
def test_input_semantics_are_independent_of_both_job_digests(gate, pair, change):
    rows = gate.recipe.input_rows()
    if change == "count":
        rows.pop()
    elif change == "prompt":
        rows[0]["prompt"][0]["content"] = "other prompt"
    else:
        rows[0]["data_source"] = "other_reward"
    path = pair / "train.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    for side in ("left", "right"):
        job = pair / side / "job.json"
        data = json.loads(job.read_text())
        data["data_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        job.write_text(json.dumps(data))
    result = gate.compare(pair)
    assert result["status"] == "incomplete"
    assert any("fixed JPEG" in issue for issue in result["issues"])


def test_model_identity_uses_logical_paths_and_rejects_cycles(gate, model, tmp_path):
    original = gate.recipe._model_digest(model)
    (model / "text_encoder/README.md").write_text("notes")
    (model / "text_encoder").unlink()
    (tmp_path / "encoder").rename(model / "text_encoder")
    assert gate.recipe._model_digest(model) == original
    (model / "text_encoder/cycle").symlink_to(model / "text_encoder", target_is_directory=True)
    with pytest.raises(ValueError, match="cycle"):
        gate.recipe._model_digest(model)


def test_only_verified_snapshot_weights_are_reused(gate, model, tmp_path, monkeypatch):
    weights = model / "transformer/model.safetensors"
    blob = tmp_path / "blobs" / hashlib.sha256(weights.read_bytes()).hexdigest()
    blob.parent.mkdir()
    weights.rename(blob)
    weights.symlink_to(blob)
    cache = {}
    original = gate.recipe._model_digest(model, cache)
    reads = []
    file_digest = hashlib.file_digest

    def track(stream, algorithm):
        reads.append(Path(stream.name))
        return file_digest(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", track)
    assert gate.recipe._model_digest(model, cache) == original
    assert blob not in reads and (tmp_path / "encoder/model.safetensors") in reads
    blob.write_bytes(b"modified")
    assert gate.recipe._model_digest(model, cache) != original
    assert blob in reads
