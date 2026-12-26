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

"""Exercise the offline step-1 contract with two CPU optimizer updates."""

import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "tools/consistency_checking/compare_step1_training.py"


@pytest.fixture
def compare_step1(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from compare_step1_training import compare_step1

    return compare_step1


@pytest.fixture
def fixture(tmp_path):
    manifest = {
        "version": 1,
        "config_id": "tiny-fp32-sgd-v1",
        "model_step": 0,
        "prompts": [{"position": [0, prompt], "input_id": f"toy/{prompt}"} for prompt in range(2)],
        "updates": [
            [{"rows": [[0, prompt, session, 0]], "timesteps": [0, 1]} for session in range(2)] for prompt in range(2)
        ],
        "fields": {
            "rewards": {"rm_scores": {"dtype": "float32", "shape": [1]}},
            "reductions": {
                "reward/mean": {"dtype": "float32", "shape": []},
                "advantages": {"scope": "row", "dtype": "float32", "shape": [2]},
            },
            "trajectories": {
                "all_latents": {"dtype": "float32", "shape": [3, 2]},
                "all_timesteps": {"dtype": "int64", "shape": [2]},
                "rollout_log_probs": {"dtype": "float32", "shape": [2]},
            },
            "gradients": {
                "weight": {"dtype": "float32", "shape": [1, 2]},
                "bias": {"dtype": "float32", "shape": [1]},
                "unused": None,
            },
            "parameters": {
                "weight": {"dtype": "float32", "shape": [1, 2]},
                "bias": {"dtype": "float32", "shape": [1]},
                "unused": {"dtype": "float32", "shape": []},
            },
        },
    }
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(manifest))
    return path


@torch.no_grad()
def collect_rollout(run_id, policy):
    rows, prompts = {}, {}
    for prompt_index in range(2):
        uid = f"worker_{run_id}_{prompt_index}"
        prompts[uid] = {"position": [0, prompt_index], "input_id": f"toy/{prompt_index}"}
        for session in range(2):
            x = torch.tensor([prompt_index + 1.0, session + 1.0])
            latents = torch.stack([x, x + 1, x + 2])
            reward = x.sum().reshape(1)
            rows[f"{uid}_{session}_0"] = {
                "rewards": {"rm_scores": reward},
                "trajectories": {
                    "all_latents": latents,
                    "all_timesteps": torch.tensor([8, 4]),
                    "rollout_log_probs": torch.nn.functional.logsigmoid(policy(latents[:-1]).flatten()),
                },
                "reductions": {"advantages": reward.expand(2) - 1.0},
            }
    return prompts, rows


def train(run_id, lr=0.01):
    with torch.random.fork_rng(devices=[]):
        actor = torch.nn.Linear(2, 1)
    actor.register_parameter("unused", torch.nn.Parameter(torch.tensor(2.0)))
    with torch.no_grad():
        actor.weight.copy_(torch.tensor([[0.5, -0.5]]))
        actor.bias.fill_(0.25)
    prompts, rows = collect_rollout(run_id, deepcopy(actor).eval())
    optimizer = torch.optim.SGD(actor.parameters(), lr=lr)
    updates = []
    for uid in prompts:
        optimizer.zero_grad(set_to_none=True)
        microbatches = []
        for session in range(2):
            key = f"{uid}_{session}_0"
            row = rows[key]
            trajectory = row["trajectories"]
            slots = []
            for t, old_log_prob in enumerate(trajectory["rollout_log_probs"]):
                slots.append(t)
                log_prob = torch.nn.functional.logsigmoid(actor(trajectory["all_latents"][t]).squeeze())
                ratio = (log_prob - old_log_prob).exp()
                advantage = row["reductions"]["advantages"][t]
                (-ratio * advantage / 4).backward()
            microbatches.append({"rows": [key], "timesteps": slots})
        grads = {name: None if param.grad is None else param.grad.clone() for name, param in actor.named_parameters()}
        before = actor.weight.detach().clone()
        optimizer.step()
        torch.testing.assert_close(actor.weight, before - lr * grads["weight"])
        assert (before != actor.weight).any()
        updates.append(
            {
                "microbatches": microbatches,
                "stepped": True,
                "gradients": grads,
                "parameters": {name: param.detach().clone() for name, param in actor.named_parameters()},
            }
        )
    score = torch.cat([r["rewards"]["rm_scores"] for r in rows.values()])
    return prompts, {"rows": rows, "reductions": {"reward/mean": score.mean()}, "updates": updates}


def save_run(root, run_id, prompts, payload):
    root.mkdir(exist_ok=True)
    name = f"tensors-{run_id}.pt"
    path = root / name
    torch.save(payload, path)
    source_root = f"/old-machine/{run_id}"
    manifest = {
        "version": 1,
        "config_id": "tiny-fp32-sgd-v1",
        "model_step": 0,
        "global_step": 1,
        "actor_world_size": 1,
        "run_id": run_id,
        "source_root": source_root,
        "payload": f"{source_root}/{name}",
        "payload_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "prompts": prompts,
    }
    (root / "run.json").write_text(json.dumps(manifest))


@pytest.fixture
def pair(tmp_path, fixture, compare_step1):
    def compare(change=None):
        for side in ("a", "b"):
            prompts, payload = train(side)
            if side == "b":
                payload["rows"] = dict(reversed(payload["rows"].items()))
            if change:
                change(side, payload)
            save_run(tmp_path / side, side, prompts, payload)
        return compare_step1(fixture, tmp_path / "a", tmp_path / "b")

    return compare


def test_real_updates_align_across_relocated_roots_uids_and_storage_order(pair):
    result = pair()
    assert result["status"] == "exact"
    assert result["earliest_optimizer_divergence"] is None
    counts = {"rewards": 4, "trajectories": 12, "reductions": 5, "gradients": 6, "parameters": 6}
    assert result["coverage"] == {
        k: dict.fromkeys(("expected", "left", "right", "exact"), v) for k, v in counts.items()
    }


@pytest.mark.parametrize(
    "kind,field",
    [
        ("rewards", "rm_scores"),
        ("trajectories", "all_latents"),
        ("reductions", "reward/mean"),
        ("gradients", "weight"),
        ("parameters", "weight"),
    ],
)
def test_reports_first_difference_in_each_category(pair, kind, field):
    def change(side, payload):
        if side == "a":
            return
        if kind == "reductions":
            payload[kind][field] += 1
        elif kind in ("gradients", "parameters"):
            payload["updates"][-1][kind][field][0, -1] *= -1
        else:
            payload["rows"][f"worker_{side}_1_1_0"][kind][field].view(-1)[-1] += 1

    report = pair(change)
    assert report["status"] == "mismatch"
    (diff,) = report["differences"]
    assert (diff["kind"], diff["field"], diff["differing_elements"]) == (kind, field, 1)
    assert diff["first_flat_index"] == diff["elements"] - 1
    assert diff["left"] != diff["right"]


def test_rewards_swapped_without_changing_mean(pair):
    def change(side, payload):
        if side == "b":
            a, b = (payload["rows"][f"worker_b_0_{i}_0"] for i in (0, 1))
            a["rewards"], b["rewards"] = b["rewards"], a["rewards"]

    report = pair(change)
    assert report["earliest_optimizer_divergence"] is None
    assert report["coverage"]["reductions"]["exact"] == 5
    assert [d["owner"] for d in report["differences"]] == [(0, 0, 0, 0), (0, 0, 1, 0)]


@pytest.mark.parametrize("damage", ["row", "field", "endpoints", "parameter", "gradient_none", "update", "extra"])
def test_independent_fixture_rejects_common_omissions_or_schema_drift(pair, damage):
    def change(side, payload):
        key = f"worker_{side}_1_1_0"
        if damage == "row":
            del payload["rows"][key]
        elif damage == "field":
            del payload["rows"][key]["reductions"]["advantages"]
        elif damage == "endpoints":
            payload["rows"][key]["trajectories"]["all_latents"] = torch.zeros(2, 2)
        elif damage == "parameter":
            del payload["updates"][-1]["parameters"]["bias"]
        elif damage == "gradient_none":
            payload["updates"][-1]["gradients"]["unused"] = torch.tensor(0.0)
        elif damage == "update":
            payload["updates"].pop()
        else:
            payload["reductions"]["unexpected"] = torch.tensor(1)

    report = pair(change)
    assert report["status"] == "incomplete"
    assert {i["side"] for i in report["issues"]} == {"left", "right"}


@pytest.mark.parametrize("both", [True, False])
def test_microbatch_order_independent_from_value_alignment(pair, both):
    def change(side, payload):
        if both or side == "b":
            payload["updates"][1]["microbatches"].reverse()

    report = pair(change)
    assert report["status"] == "mismatch"
    assert "earliest_optimizer_divergence" not in report
    assert not report["differences"]
    assert report["order_matches_fixture"] == {"left": not both, "right": False}
    assert report["microbatch_order"]["right"][1][0]["rows"] == [(0, 1, 1, 0)]


def scalar_case(fixture, pair, left, right, dtype, tolerance=None):
    manifest = json.loads(fixture.read_text())
    field = {"dtype": dtype, "shape": []}
    if tolerance is not None:
        field["tolerance"] = {"atol": tolerance[0], "rtol": tolerance[1], "reason": "declared CPU test residual"}
    manifest["fields"]["reductions"]["reward/mean"] = field
    fixture.write_text(json.dumps(manifest))

    def change(side, payload):
        payload["reductions"]["reward/mean"] = torch.tensor(left if side == "a" else right, dtype=getattr(torch, dtype))

    return pair(change)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_signed_zero_needs_bitwise_comparison(fixture, pair, dtype):
    report = scalar_case(fixture, pair, -0.0, +0.0, dtype)
    assert report["status"] == "mismatch"
    assert report["differences"][0]["max_abs"] == 0
    assert report["differences"][0]["differing_elements"] == 1


@pytest.mark.parametrize(
    "left,right,atol,rtol,status",
    [
        (0.0, 1.0, 1.0, 0.0, "residual"),
        (0.0, 1.0, 0.99, 0.0, "mismatch"),
        (2.0, 3.0, 0.0, 0.5, "residual"),
        (1.0, 2.0, 0.0, 0.5, "mismatch"),
        (-1.7e308, 1.7e308, 0.0, 1.1, "mismatch"),
        (-1.7e308, 1.7e308, 0.0, 2.0, "residual"),
    ],
)
def test_tolerance_is_explicit_relative_to_left(fixture, pair, left, right, atol, rtol, status):
    report = scalar_case(fixture, pair, left, right, "float64", (atol, rtol))
    assert report["status"] == status
    (diff,) = report["differences"]
    assert diff["outside_tolerance"] == (status == "mismatch")
    assert diff["tolerance"]["atol"] == atol
    assert diff["max_rel"] == ("inf" if left == 0 else abs((right / left) - 1))
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_equal_nonfinite_values_cannot_pass(fixture, pair, bad):
    report = scalar_case(fixture, pair, bad, bad, "float32")
    assert report["status"] == "incomplete"
    assert all("nonfinite at flat index 0" in issue["error"] for issue in report["issues"])


def test_noncontiguous_logical_values(pair):
    def change(side, payload):
        if side == "b":
            fields = next(iter(payload["rows"].values()))["trajectories"]
            fields["all_latents"] = fields["all_latents"].T.contiguous().T
            assert not fields["all_latents"].is_contiguous()

    assert pair(change)["status"] == "exact"


@pytest.mark.parametrize("delta", [0, 1])
def test_saved_parameter_compared_to_plain_tensor(pair, delta):
    def change(side, payload):
        if side == "b":
            params = payload["updates"][0]["parameters"]
            params["weight"] = torch.nn.Parameter(params["weight"] + delta)

    report = pair(change)
    if delta == 0:
        assert report["status"] == "exact"
    else:
        assert report["status"] == "mismatch"
        (diff,) = report["differences"]
        assert (diff["kind"], diff["owner"], diff["field"]) == ("parameters", 0, "weight")


@pytest.mark.parametrize(
    "damage,expected", [("dtype", "expected"), ("skipped", "did not step"), ("unknown", "unknown prompt UID")]
)
def test_malformed_training_evidence(pair, damage, expected):
    def change(side, payload):
        if side == "a":
            return
        update = payload["updates"][0]
        if damage == "dtype":
            update["parameters"]["weight"] = update["parameters"]["weight"].double()
        elif damage == "skipped":
            update["stepped"] = False
        else:
            update["microbatches"][0]["rows"][0] = "absent_0_0"

    report = pair(change)
    assert report["status"] == "incomplete"
    assert expected in report["issues"][0]["error"]


@pytest.mark.parametrize(
    "damage",
    ["same_run", "config", "model_step", "alias", "wrong_input", "foreign_path", "escape", "checksum", "truncated"],
)
def test_invalid_run_envelope(fixture, tmp_path, pair, damage, compare_step1):
    pair()
    path = tmp_path / "b/run.json"
    meta = json.loads(path.read_text())
    if damage == "same_run":
        meta["run_id"] = "a"
    elif damage == "config":
        meta["config_id"] = "different"
    elif damage == "model_step":
        meta["model_step"] = 1
    elif damage == "alias":
        meta["prompts"]["worker_b_1"] = meta["prompts"]["worker_b_0"]
    elif damage == "wrong_input":
        meta["prompts"]["worker_b_1"]["input_id"] = "toy/0"
    elif damage == "foreign_path":
        meta["payload"] = "/foreign/tensors-b.pt"
    elif damage == "escape":
        meta["payload"] = "../b/tensors-b.pt"
    elif damage == "checksum":
        meta["payload_sha256"] = "0" * 64
    else:
        (tmp_path / "b/tensors-b.pt").write_bytes(b"broken")
        meta["payload_sha256"] = hashlib.sha256(b"broken").hexdigest()
    path.write_text(json.dumps(meta))
    assert compare_step1(fixture, tmp_path / "a", tmp_path / "b")["status"] == "incomplete"


@pytest.fixture
def invoke_cli(fixture, tmp_path):
    def invoke():
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--fixture", str(fixture), "a", "b"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        return result.returncode, json.loads(result.stdout)

    return invoke


@pytest.mark.parametrize("relative_path", ["b", "b/run.json", "b/tensors-b.pt"])
def test_cli_reports_symlink_loop_on_affected_side(tmp_path, pair, invoke_cli, relative_path):
    pair()
    path = tmp_path / relative_path
    path.rename(path.with_name("original"))
    path.symlink_to(path.name)
    code, report = invoke_cli()
    assert (code, report["status"]) == (3, "incomplete")
    (issue,) = report["issues"]
    assert issue["side"] == "right"
    assert path.name in issue["error"]


def test_cli_writes_machine_readable_result_and_propagates_exit_codes(fixture, pair, invoke_cli):
    def invoke():
        code, report = invoke_cli()
        return code, report["status"]

    pair()
    assert invoke() == (0, "exact")
    scalar_case(fixture, pair, 1, 2, "float32", (1, 0))
    assert invoke() == (2, "residual")
    scalar_case(fixture, pair, 1, 2, "float32")
    assert invoke() == (1, "mismatch")
    fixture.write_text('{"version":1,"version":1}')
    assert invoke() == (3, "incomplete")


def test_one_element_strided_view(pair):
    def change(side, payload):
        if side == "b":
            for row in payload["rows"].values():
                score = row["rewards"]["rm_scores"]
                row["rewards"]["rm_scores"] = score.repeat(3)[::3]

    assert pair(change)["status"] == "exact"


def test_timestep_execution_order_separate_from_stored_values(pair):
    def change(side, payload):
        if side == "b":
            payload["updates"][1]["microbatches"][0]["timesteps"].reverse()
            payload["updates"][1]["parameters"]["bias"] += 1

    report = pair(change)
    assert report["status"] == "mismatch"
    assert report["order_matches_fixture"] == {"left": True, "right": False}
    (diff,) = report["differences"]
    assert (diff["owner"], diff["kind"], diff["field"]) == (1, "parameters", "bias")
    assert "earliest_optimizer_divergence" not in report


def test_combined_residual_and_missing_evidence(fixture, pair):
    manifest = json.loads(fixture.read_text())
    manifest["fields"]["parameters"]["weight"]["tolerance"] = {"atol": 0.1, "rtol": 0, "reason": "test"}
    fixture.write_text(json.dumps(manifest))

    def change(side, payload):
        if side == "b":
            del payload["updates"][0]["gradients"]["bias"]
            weights = payload["updates"][1]["parameters"]["weight"]
            weights[0, 1] = torch.nextafter(weights[0, 1], torch.tensor(float("inf")))

    result = pair(change)
    assert result["status"] == "incomplete"
    assert "earliest_optimizer_divergence" not in result
    (diff,) = result["differences"]
    assert diff["status"] == "residual"
    assert diff["outside_tolerance"] == 0
    assert diff["left_bytes"] != diff["right_bytes"]


@pytest.mark.parametrize(
    "damage",
    [
        "missing_class",
        "no_endpoints",
        "bad_tol",
        "no_reason",
        "bad_dtype",
        "wrong_grad_shape",
        "empty_dimension",
        "duplicate_row",
        "missing_slot",
        "duplicate_slot",
    ],
)
def test_fixture_rejects_ambiguous_contract(fixture, tmp_path, damage, compare_step1):
    data = json.loads(fixture.read_text())
    fields = data["fields"]
    batch = data["updates"][0][0]
    if damage == "missing_class":
        del fields["rewards"]
    elif damage == "no_endpoints":
        fields["trajectories"]["all_latents"]["shape"] = [2, 2]
    elif damage == "bad_tol":
        fields["parameters"]["bias"]["tolerance"] = {"atol": -1, "rtol": 0, "reason": "test"}
    elif damage == "no_reason":
        fields["parameters"]["bias"]["tolerance"] = {"atol": 1, "rtol": 0}
    elif damage == "bad_dtype":
        fields["gradients"]["weight"]["dtype"] = "complex128"
    elif damage == "wrong_grad_shape":
        fields["gradients"]["weight"]["shape"] = [1, 4]
    elif damage == "empty_dimension":
        fields["reductions"]["reward/mean"]["shape"] = [0]
    elif damage == "duplicate_row":
        batch["rows"].append(batch["rows"][0])
    elif damage == "missing_slot":
        batch["timesteps"] = [0]
    else:
        batch["timesteps"] = [0, 0]
    fixture.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        compare_step1(fixture, tmp_path / "a", tmp_path / "b")


def test_changed_learning_rate_first_diverges_after_optimizer_step(tmp_path, fixture, compare_step1):
    first_grads = {}
    for side, lr in (("a", 0.01), ("b", 0.02)):
        prompts, payload = train(side, lr=lr)
        first_grads[side] = payload["updates"][0]["gradients"]
        save_run(tmp_path / side, side, prompts, payload)
    for name in ("weight", "bias"):
        assert torch.equal(first_grads["a"][name].view(torch.uint8), first_grads["b"][name].view(torch.uint8))
    assert first_grads["a"]["unused"] is first_grads["b"]["unused"] is None

    report = compare_step1(fixture, tmp_path / "a", tmp_path / "b")
    assert report["status"] == "mismatch"
    for kind in ("trajectories", "rewards", "reductions"):
        assert report["coverage"][kind]["exact"] == report["coverage"][kind]["expected"]
    assert report["earliest_optimizer_divergence"] == {"update": 0, "kind": "parameters"}
    assert [(d["owner"], d["kind"], d["field"]) for d in report["differences"]] == [
        (0, "parameters", "bias"),
        (0, "parameters", "weight"),
        (1, "gradients", "bias"),
        (1, "gradients", "weight"),
        (1, "parameters", "bias"),
        (1, "parameters", "weight"),
    ]

    manifest = json.loads(fixture.read_text())
    manifest["fields"] = {kind: dict(reversed(fields.items())) for kind, fields in reversed(manifest["fields"].items())}
    fixture.write_text(json.dumps(manifest))
    assert compare_step1(fixture, tmp_path / "a", tmp_path / "b") == report


def test_gradient_residual_precedes_same_update_parameter_mismatch(fixture, pair):
    manifest = json.loads(fixture.read_text())
    manifest["fields"]["gradients"]["weight"]["tolerance"] = {"atol": 1, "rtol": 0, "reason": "test"}
    fixture.write_text(json.dumps(manifest))

    def change(side, payload):
        if side == "b":
            update = payload["updates"][0]
            update["gradients"]["weight"] += 0.5
            update["parameters"]["bias"] += 1
            payload["reductions"]["reward/mean"] += 2

    report = pair(change)
    assert report["status"] == "mismatch"
    assert report["earliest_optimizer_divergence"] == {"update": 0, "kind": "gradients"}
    assert [(d["kind"], d["status"]) for d in report["differences"]] == [
        ("gradients", "residual"),
        ("parameters", "mismatch"),
        ("reductions", "mismatch"),
    ]


def test_large_integer_difference_preserves_native_values(fixture, pair):
    left = 2**62
    report = scalar_case(fixture, pair, left, left + 1, "int64")
    (diff,) = report["differences"]
    assert report["status"] == "mismatch"
    assert (diff["left"], diff["right"]) == (left, left + 1)
    assert diff["left_bytes"] != diff["right_bytes"]
