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

"""Non-finite tensor comparison through the standalone dump reader."""

import argparse
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def comparator(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "nightly"))
    import compare_dumps

    return compare_dumps


def _compare(root, comparator, ref, cur, key="old_log_probs", stage="driver_forward"):
    for name, value in (("base", ref), ("run", cur)):
        directory = root / name / stage
        directory.mkdir(parents=True)
        torch.save({"batch": {key: value}}, directory / "payload.pt")
    args = argparse.Namespace(
        baseline=root / "base",
        current=root / "run",
        atol=1e-3,
        mean_atol=1e-4,
        rmse_atol=1e-3,
        p99_atol=2e-3,
        max_frac_abs_over_atol=0.02,
        min_cos_sim=0.99,
    )
    return comparator.compare(args)


@pytest.mark.parametrize("side", ["base", "current", "both"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_numerical_comparison(tmp_path, comparator, side, bad):
    ref, cur = torch.ones(128), torch.ones(128)
    if side != "current":
        ref[0] = bad
    if side != "base":
        cur[0] = bad
    passed, report = _compare(tmp_path, comparator, ref, cur)
    assert not passed
    failures = comparator._dump_failures(report)
    assert len(failures) == 1
    assert "old_log_probs" in failures[0]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("stage,key", [("actor_update_batch", "old_log_probs"), ("driver_forward", "advantages")])
def test_informational_fields_keep_existing_policy(tmp_path, comparator, stage, key):
    passed, report = _compare(tmp_path, comparator, torch.ones(1), torch.tensor([float("nan")]), key, stage)
    assert passed and not comparator._dump_failures(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("values", [[], [0.0], [1.0, -2.0]])
def test_finite_controls(tmp_path, comparator, values):
    passed, report = _compare(tmp_path, comparator, torch.tensor(values), torch.tensor(values))
    assert passed and not comparator._dump_failures(report)


def test_shape_mismatch_still_fails_for_informational_tensors(tmp_path, comparator):
    passed, report = _compare(tmp_path, comparator, torch.ones(2), torch.ones(3), "advantages")
    assert not passed and comparator._dump_failures(report)


def test_finite_drift_still_fails(tmp_path, comparator):
    passed, report = _compare(tmp_path, comparator, torch.ones(16), torch.zeros(16))
    assert not passed and comparator._dump_failures(report)


def _args(root):
    return argparse.Namespace(
        baseline=root / "baseline",
        current=root / "current",
        bootstrap_missing=True,
        atol=1e-3,
        mean_atol=1e-4,
        rmse_atol=1e-3,
        p99_atol=2e-3,
        max_frac_abs_over_atol=0.02,
        min_cos_sim=0.99,
    )


@pytest.mark.parametrize("key", ["atol", "mean_atol", "rmse_atol", "p99_atol", "max_frac_abs_over_atol", "min_cos_sim"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_invalid_threshold_never_creates_a_baseline(tmp_path, comparator, key, bad):
    args = _args(tmp_path)
    args.current.mkdir()
    torch.save({"value": torch.ones(1)}, args.current / "payload.pt")
    setattr(args, key, bad)
    with pytest.raises(ValueError, match="threshold"):
        comparator.compare(args)
    assert not args.baseline.exists()


@pytest.mark.parametrize("case", ["absent", "current", "later"])
def test_failed_bootstrap_does_not_replace_destination(tmp_path, comparator, case):
    args = _args(tmp_path)
    args.baseline.mkdir()
    marker = args.baseline / "marker"
    marker.write_text("keep")
    args.current.mkdir()
    if case != "absent":
        for i in range(3):
            folder = args.current / str(i)
            folder.mkdir()
            bad_index = 0 if case == "current" else 2
            value = float("inf") if i == bad_index else 1.0
            torch.save({"gradients": [torch.tensor([value])]}, folder / "payload.pt")
    with pytest.raises(ValueError):
        comparator.compare(args)
    assert marker.read_text() == "keep"
    assert not any(args.baseline.rglob("payload.pt"))


def test_bootstrap_can_report_informational_nonfinite(tmp_path, comparator):
    args = _args(tmp_path)
    args.current.mkdir()
    torch.save({"batch": {"advantages": torch.tensor([float("nan")])}}, args.current / "payload.pt")
    assert comparator.compare(args)[0]
    passed, report = comparator.compare(args)
    assert passed and not comparator._dump_failures(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("payload", [{"step": 0}, {"grad": torch.full((8,), 1e32)}])
def test_baseline_requires_comparable_tensors(tmp_path, comparator, payload):
    args = _args(tmp_path)
    args.current.mkdir()
    torch.save(payload, args.current / "payload.pt")
    with pytest.raises(ValueError):
        comparator.compare(args)
    assert not args.baseline.exists()


def test_bootstrap_handles_auxiliary_files_and_empty_tensor(tmp_path, comparator):
    args = _args(tmp_path)
    args.current.mkdir()
    torch.save({"step": 0}, args.current / "payload.pt")
    directory = args.current / "lora_gradients"
    directory.mkdir()
    torch.save({"gradients": [torch.empty(0), torch.arange(8)[::2]]}, directory / "payload.pt")
    assert comparator.compare(args)[0]
    passed, report = comparator.compare(args)
    assert passed and not comparator._dump_failures(report)
