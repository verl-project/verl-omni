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
"""Finite subprocess and schema contract tests for the offline controller."""

import importlib.util
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parents[1] / "tools" / "offline_microbatch_tuner" / "tune_microbatch.py"
WORKER = HERE / "fixtures" / "offline_microbatch_worker.py"
spec = importlib.util.spec_from_file_location("offline_microbatch_tuner", SCRIPT)
assert spec is not None and spec.loader is not None
tuner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tuner
spec.loader.exec_module(tuner)
SearchPlan = tuner.SearchPlan
WorkloadIdentity = tuner.WorkloadIdentity
run = tuner.run


class PlanTests(unittest.TestCase):
    """Validate canonical plan and workload admission."""

    def setUp(self) -> None:
        self.data = dict(
            effective_batch=8, candidates=[1, 2, 4], baseline=2, max_trials=3, steps=3, atol=1e-10, rtol=1e-10
        )

    def test_legal_and_order(self) -> None:
        self.assertEqual(SearchPlan.parse(self.data).ordered(), (2, 1, 4))

    def test_illegal_batches_and_schema(self) -> None:
        for change in (
            {"candidates": [1, 1]},
            {"candidates": [3]},
            {"baseline": 8},
            {"max_trials": 0},
            {"steps": True},
            {"rtol": float("nan")},
            {"extra": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                SearchPlan.parse({**self.data, **change})

    def test_token_budget_schema_does_not_require_divisibility(self) -> None:
        data = {**self.data, "candidate_kind": "token_budget", "candidates": [9, 16, 12], "baseline": 16, "steps": 1}
        self.assertEqual(SearchPlan.parse(data).ordered(), (16, 9, 12))
        for change in (
            {"candidate_kind": "microbatch"},
            {"candidate_kind": None},
            {"steps": 2},
            {"steps": True},
            {"candidates": [16, 9, 9]},
            {"candidates": [16, 0]},
            {"candidates": [16, True]},
            {"baseline": 8},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                SearchPlan.parse({**data, **change})

    def test_identity_canonical(self) -> None:
        self.assertEqual(
            WorkloadIdentity.parse({"b": "2", "a": "1"}).digest(), WorkloadIdentity.parse({"a": "1", "b": "2"}).digest()
        )
        with self.assertRaises(ValueError):
            WorkloadIdentity.parse({"seed": 1})

    def test_direct_constructor_cannot_bypass_admission(self) -> None:
        valid = SearchPlan.parse(self.data)
        invalid = [
            SearchPlan(8, (1, 3), 1, 2, 2, 0, 0),
            SearchPlan(8, (1, 1), 1, 2, 2, 0, 0),
            SearchPlan(8, (1,), 1, 0, 2, 0, 0),
            SearchPlan(8, (1,), 1, -1, 2, 0, 0),
            SearchPlan(8, (1,), 1, 1, 0, 0, 0),
            SearchPlan(8, (16,), 16, 1, 2, 0, 0, "token_budget"),
            SearchPlan(8, (1,), 1, 1, 1, 0, 0, "unsupported"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for index, plan in enumerate(invalid):
                output = Path(directory) / f"bad-{index}"
                with self.subTest(index=index), self.assertRaises(ValueError):
                    run(plan, WorkloadIdentity.parse({"mode": "ok"}), [sys.executable], output)
                self.assertFalse(output.exists())
            output = Path(directory) / "bad-identity"
            with self.assertRaises(ValueError):
                run(valid, WorkloadIdentity((("mode", "ok"), ("mode", "bad"))), [sys.executable], output)
            self.assertFalse(output.exists())


class WorkerTests(unittest.TestCase):
    """Validate fresh workers, numerical alignment and failure exclusion."""

    def test_token_budget_artifacts_are_owner_only_with_permissive_umask(self) -> None:
        assert os.name == "posix", "POSIX file modes and umask"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            workload = root / "workload.json"
            output = root / "search"
            plan.write_text(
                json.dumps(
                    dict(
                        candidate_kind="token_budget",
                        effective_batch=8,
                        candidates=[16, 9],
                        baseline=16,
                        max_trials=2,
                        steps=1,
                        atol=1e-10,
                        rtol=1e-10,
                    )
                )
            )
            workload.write_text(json.dumps({"mode": "ok,param_mismatch"}))
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--plan",
                    str(plan),
                    "--workload",
                    str(workload),
                    "--output",
                    str(output),
                    "--",
                    sys.executable,
                    str(WORKER),
                ],
                umask=0,
                check=True,
                capture_output=True,
            )
            aggregate = json.loads((output / "aggregate.json").read_text())
            self.assertEqual([row["status"] for row in aggregate["trials"]], ["valid", "excluded"])
            for index in range(2):
                trial = output / f"trial-{index:03d}"
                self.assertEqual(
                    {path.name for path in trial.iterdir()},
                    {"request.json", "result.json", "evaluation.json", "stdout.txt", "stderr.txt"},
                )
            for path in [output, *output.rglob("*")]:
                with self.subTest(path=path.relative_to(output)):
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o777, 0o700 if path.is_dir() else 0o600)

    def test_standalone_ar_worker_output_is_private_and_exclusive(self) -> None:
        assert os.name == "posix", "POSIX file modes and umask"
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "identity.json"
            command = [
                sys.executable,
                "-c",
                "import sys; sys.path.insert(0, sys.argv.pop(1)); import ar_token_budget_worker as worker; "
                "worker._identity = lambda *_: worker.WorkloadIdentity.parse({'batch': 'fixture'}); worker.main()",
                str(SCRIPT.parent),
                "--mode",
                "identity",
                "--model",
                "unused",
                "--batch",
                "unused",
                "--result",
                str(result),
            ]
            subprocess.run(command, umask=0, check=True, capture_output=True)
            self.assertEqual(stat.S_IMODE(result.stat().st_mode) & 0o777, 0o600)
            self.assertEqual(json.loads(result.read_text()), {"batch": "fixture"})
            repeat = subprocess.run(command, umask=0, capture_output=True)
            self.assertNotEqual(repeat.returncode, 0)
            self.assertIn(b"FileExistsError", repeat.stderr)
            self.assertEqual(json.loads(result.read_text()), {"batch": "fixture"})

    def execute(
        self,
        modes: str,
        *,
        max_trials: int = 3,
        candidates: list[int] | None = None,
        probe_marker: str | None = None,
        token_mode: bool = False,
    ) -> dict:
        plan = SearchPlan.parse(
            dict(
                effective_batch=8,
                candidates=candidates or ([9, 16, 12, 20] if token_mode else [1, 2, 4]),
                baseline=16 if token_mode else 1,
                max_trials=max_trials,
                steps=1 if token_mode else 2,
                atol=1e-10,
                rtol=1e-10,
                **({"candidate_kind": "token_budget"} if token_mode else {}),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            if probe_marker is not None:
                print("\n" + probe_marker, flush=True)
            result = run(plan, WorkloadIdentity.parse({"mode": modes}), [sys.executable, str(WORKER)], output)
            self.assertEqual(json.loads((output / "aggregate.json").read_text()), result)
            self.assertEqual(len(list(output.glob("trial-*/request.json"))), min(max_trials, len(plan.candidates)))
            self.assertEqual(
                json.loads((output / "source.json").read_text())["workload_digest"], result["source"]["workload_digest"]
            )
            return result

    def test_baseline_first_budget_and_tie(self) -> None:
        result = self.execute("ok,ok,ok", max_trials=2)
        self.assertEqual([trial["microbatch"] for trial in result["trials"]], [1, 2])
        self.assertEqual(result["budget_excluded"], [4])
        self.assertEqual(result["recommendation"]["microbatch"], 1)

    def test_faster_valid_candidate(self) -> None:
        result = self.execute("ok,fast,slow")
        self.assertEqual(result["recommendation"]["microbatch"], 2)

    def test_signed_loss_gradient_and_parameter_witnesses_are_valid(self) -> None:
        result = self.execute("signed,signed,signed")
        self.assertEqual([row["status"] for row in result["trials"]], ["valid"] * 3)
        self.assertEqual(result["recommendation"]["microbatch"], 1)

    def test_baseline_failure_and_all_invalid(self) -> None:
        result = self.execute("oom,fast,fast")
        self.assertIsNone(result["recommendation"])
        self.assertTrue(all(item["status"] == "excluded" for item in result["trials"]))

    def test_failure_modes_cannot_win(self) -> None:
        for mode in (
            "oom",
            "failure",
            "malformed",
            "missing",
            "partial",
            "exit",
            "nonfinite",
            "identity",
            "wrong_trial",
            "wrong_workload",
            "wrong_steps",
            "zero_time",
            "inf_time",
            "state",
            "shape",
            "grad_shape",
            "param_mismatch",
        ):
            with self.subTest(mode=mode):
                result = self.execute(f"ok,{mode},ok")
                self.assertEqual(result["trials"][1]["status"], "excluded")
                self.assertEqual(result["recommendation"]["microbatch"], 1)

    def test_element_mismatch_with_same_norm_is_rejected(self) -> None:
        result = self.execute("ok,mismatch")
        self.assertIn("mismatch", result["trials"][1]["reason"])

    def test_token_budget_ranks_valid_candidates_by_latency_then_memory_then_order(self) -> None:
        memory_tie_break = self.execute("ok,low_memory,low_memory", token_mode=True)
        self.assertEqual([trial["status"] for trial in memory_tie_break["trials"]], ["valid"] * 3)
        self.assertEqual([trial["token_budget"] for trial in memory_tie_break["trials"]], [16, 9, 12])
        self.assertEqual(memory_tie_break["budget_excluded"], [20])
        self.assertEqual(memory_tie_break["trials"][0]["evidence"]["packed_token_counts"], [16])
        self.assertEqual(memory_tie_break["trials"][1]["evidence"]["packed_token_counts"], [8, 8])
        self.assertEqual(
            memory_tie_break["recommendation"], {"token_budget": 9, "per_update_seconds": 1.0, "peak_memory_bytes": 128}
        )
        faster = self.execute("ok,low_memory,fast", token_mode=True)
        self.assertEqual(
            faster["recommendation"], {"token_budget": 12, "per_update_seconds": 0.1, "peak_memory_bytes": 256}
        )

    def test_token_budget_excludes_invalid_evidence_and_numerical_witnesses(self) -> None:
        for mode, reason in (
            ("over_budget", "exceeds token_budget"),
            ("empty_counts", "nonempty list"),
            ("bad_count", "positive integer"),
            ("too_many_packs", "inconsistent with the replay batch"),
            ("zero_action_tokens", "positive integer"),
            ("too_many_actions", "inconsistent with the replay batch"),
            ("bad_digest", "lowercase SHA256"),
            ("bad_memory", "positive integer"),
            ("missing_evidence", "expected exactly"),
            ("extra_evidence", "expected exactly"),
            ("wrong_effective_batch", "effective_batch mismatch"),
            ("wrong_budget", "token_budget mismatch"),
            ("batch_mismatch", "batch identity or action-token mismatch"),
            ("action_mismatch", "batch identity or action-token mismatch"),
            ("total_token_mismatch", "total attended token count differs"),
            ("loss_mismatch", "numerical or initial-state mismatch"),
            ("mismatch", "numerical or initial-state mismatch"),
            ("param_mismatch", "numerical or initial-state mismatch"),
            ("state", "numerical or initial-state mismatch"),
            ("oom", "declared oom"),
            ("oom_with_evidence", "failed result has successful evidence"),
            ("exit", "worker exited 2"),
        ):
            with self.subTest(mode=mode):
                result = self.execute(f"ok,{mode},fast", token_mode=True)
                excluded = result["trials"][1]
                self.assertEqual(excluded["status"], "excluded")
                self.assertIn(reason, excluded["reason"])
                self.assertNotIn("evidence", excluded)
                self.assertIsNone(excluded["per_update_seconds"])
                self.assertEqual(result["recommendation"]["token_budget"], 12)

    def test_invalid_token_budget_baseline_prevents_recommendation(self) -> None:
        for mode, reason in (("over_budget", "exceeds token_budget"), ("oom", "declared oom")):
            with self.subTest(mode=mode):
                result = self.execute(f"{mode},fast,fast", token_mode=True)
                self.assertIsNone(result["recommendation"])
                self.assertIn(reason, result["trials"][0]["reason"])
                self.assertEqual([trial["reason"] for trial in result["trials"][1:]], ["baseline unavailable"] * 2)

    def test_overflow_results_do_not_abort(self) -> None:
        result = self.execute("ok,overflowing_times,ok", probe_marker="MICRO_TUNER_OVERFLOW_PROBE_ENTERED")
        self.assertEqual(result["trials"][1]["status"], "excluded")
        self.assertIn("derived", result["trials"][1]["reason"])
        self.assertEqual(result["recommendation"]["microbatch"], 1)
        invalid_baseline = self.execute("overflowing_times,ok,ok")
        self.assertIsNone(invalid_baseline["recommendation"])
        self.assertTrue(all(item["status"] == "excluded" for item in invalid_baseline["trials"]))

    def test_huge_integer_results_do_not_abort(self) -> None:
        for mode in ("huge_time_integer", "huge_witness_integer"):
            with self.subTest(mode=mode):
                result = self.execute(f"ok,{mode},ok", probe_marker="MICRO_TUNER_INTEGER_PROBE_ENTERED")
                self.assertEqual(result["trials"][1]["status"], "excluded")
                self.assertEqual(result["recommendation"]["microbatch"], 1)

    def test_fresh_process_boundary(self) -> None:
        plan = SearchPlan.parse(
            dict(effective_batch=8, candidates=[1, 2, 4], baseline=1, max_trials=3, steps=1, atol=0, rtol=0)
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            result = run(
                plan,
                WorkloadIdentity.parse({"mode": "isolation"}),
                [sys.executable, str(WORKER)],
                output,
            )
            reports = [json.loads((output / f"trial-{index:03d}" / "stdout.txt").read_text()) for index in range(3)]
            self.assertEqual([item["status"] for item in result["trials"]], ["valid"] * 3)
            self.assertEqual([item["process_calls"] for item in reports], [1, 1, 1])
            self.assertEqual(len({item["pid"] for item in reports}), 3)

    def test_launch_failure_is_recorded(self) -> None:
        plan = SearchPlan.parse(
            dict(effective_batch=8, candidates=[1, 2], baseline=1, max_trials=2, steps=1, atol=0, rtol=0)
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            result = run(plan, WorkloadIdentity.parse({"mode": "ok"}), [str(Path(directory) / "absent-worker")], output)
            self.assertIsNone(result["recommendation"])
            self.assertEqual(len(result["trials"]), 2)
            self.assertTrue(all("launch failed" in item["reason"] for item in result["trials"]))
            self.assertTrue((output / "aggregate.json").exists())

    def test_nonmain_thread_rejected_before_output_creation(self) -> None:
        plan = SearchPlan.parse(
            dict(effective_batch=8, candidates=[1], baseline=1, max_trials=1, steps=1, atol=0, rtol=0)
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            failures = []

            def attempt() -> None:
                try:
                    run(plan, WorkloadIdentity.parse({"mode": "ok"}), [sys.executable], output)
                except ValueError as error:
                    failures.append(str(error))

            worker = threading.Thread(target=attempt)
            worker.start()
            worker.join(timeout=5)
            self.assertFalse(worker.is_alive())
            self.assertEqual(len(failures), 1)
            self.assertIn("main thread", failures[0])
            self.assertFalse(output.exists())

    def test_interrupt_settles_sigterm_ignoring_owned_child(self) -> None:
        plan = dict(effective_batch=8, candidates=[1], baseline=1, max_trials=1, steps=1, atol=0, rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "workload.json").write_text(json.dumps({"mode": "ignore_term"}))
            output = root / "output"
            command = [
                sys.executable,
                str(SCRIPT),
                "--plan",
                str(root / "plan.json"),
                "--workload",
                str(root / "workload.json"),
                "--output",
                str(output),
                "--",
                sys.executable,
                str(WORKER),
            ]
            controller = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            child_pid = None
            try:
                stream = output / "trial-000" / "stdout.txt"
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if stream.exists() and stream.read_text().startswith("ready "):
                        child_pid = int(stream.read_text().split()[1])
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(child_pid, "fixture never entered its gated blocking phase")
                controller.send_signal(signal.SIGINT)
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if "shutdown-observed" in stream.read_text():
                        break
                    self.assertIsNone(controller.poll(), "controller exited before the shutdown phase")
                    time.sleep(0.02)
                self.assertIn("shutdown-observed", stream.read_text())
                self.assertIsNone(controller.poll(), "controller did not remain live for repeated interrupt")
                controller.send_signal(signal.SIGINT)
                controller.communicate(timeout=5)
                self.assertNotEqual(controller.returncode, 0)
                with self.assertRaises(ProcessLookupError):
                    os.kill(child_pid, 0)
            finally:
                if controller.poll() is None:
                    controller.kill()
                    controller.communicate(timeout=5)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_output_not_overwritten(self) -> None:
        plan = SearchPlan.parse(
            dict(effective_batch=8, candidates=[1], baseline=1, max_trials=1, steps=1, atol=0, rtol=0)
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                run(
                    plan,
                    WorkloadIdentity.parse({"mode": "ok"}),
                    [sys.executable, str(WORKER)],
                    Path(directory),
                )


class CLITests(unittest.TestCase):
    """Exercise the public file CLI and persisted artifacts."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.plan = self.root / "plan.json"
        self.workload = self.root / "workload.json"
        self.output = self.root / "search"
        self.plan.write_text(
            json.dumps(
                {
                    "effective_batch": 8,
                    "candidates": [1, 2, 4],
                    "baseline": 1,
                    "max_trials": 2,
                    "steps": 2,
                    "atol": 1e-10,
                    "rtol": 1e-10,
                }
            )
        )
        self.workload.write_text(json.dumps({"mode": "ok,ok,ok"}))

    def invoke(self, *worker: str) -> subprocess.CompletedProcess[str]:
        """Run the public CLI with a fixture plan in a fresh test directory."""
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--plan",
                str(self.plan),
                "--workload",
                str(self.workload),
                "--output",
                str(self.output),
                "--",
                *worker,
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_missing_worker_and_bad_plan_do_not_create_output(self) -> None:
        missing = self.invoke()
        self.assertNotEqual(missing.returncode, 0)
        self.assertFalse(self.output.exists())
        self.plan.write_text(json.dumps({"effective_batch": 8, "candidates": [3]}))
        bad = self.invoke(sys.executable, str(WORKER))
        self.assertNotEqual(bad.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_cli_budget_tie_stdout_and_output_exclusivity(self) -> None:
        self.workload.write_text(json.dumps({"mode": "isolation"}))
        result = self.invoke(sys.executable, str(WORKER))
        self.assertEqual(result.returncode, 0, result.stderr)
        aggregate = json.loads((self.output / "aggregate.json").read_text())
        self.assertEqual([row["microbatch"] for row in aggregate["trials"]], [1, 2])
        self.assertEqual(aggregate["budget_excluded"], [4])
        self.assertEqual(aggregate["recommendation"]["microbatch"], 1)
        self.assertEqual(aggregate["source"]["plan"], json.loads(self.plan.read_text()))
        request = json.loads((self.output / "trial-000" / "request.json").read_text())
        self.assertEqual(
            set(request),
            {"trial_id", "microbatch", "accumulation", "steps", "effective_batch", "workload", "workload_digest"},
        )
        self.assertEqual(set(aggregate["recommendation"]), {"microbatch", "per_update_seconds"})
        self.assertNotIn("evidence", aggregate["trials"][0])
        self.assertEqual(json.loads(result.stdout), aggregate)
        self.assertTrue((self.output / "trial-000" / "stdout.txt").is_file())
        self.assertEqual(json.loads((self.output / "trial-000" / "stdout.txt").read_text())["process_calls"], 1)
        self.assertTrue((self.output / "trial-000" / "stderr.txt").is_file())
        repeated = self.invoke(sys.executable, str(WORKER))
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn("FileExistsError", repeated.stderr)

    def test_cli_token_budget_artifacts_have_separate_protocol(self) -> None:
        plan = {
            **json.loads(self.plan.read_text()),
            "candidate_kind": "token_budget",
            "candidates": [9, 16],
            "baseline": 16,
            "steps": 1,
        }
        self.plan.write_text(json.dumps(plan))
        result = self.invoke(sys.executable, str(WORKER))
        self.assertEqual(result.returncode, 0, result.stderr)
        aggregate = json.loads((self.output / "aggregate.json").read_text())
        self.assertEqual(aggregate["source"]["plan"], plan)
        trial = self.output / "trial-000"
        request = json.loads((trial / "request.json").read_text())
        self.assertEqual(
            set(request), {"trial_id", "token_budget", "steps", "effective_batch", "workload", "workload_digest"}
        )
        report = json.loads((trial / "result.json").read_text())
        self.assertEqual(
            set(report),
            set(request) | {"status", "reason", "initial_state_digest", "update_seconds", "witnesses", "evidence"},
        )
        evaluation = json.loads((trial / "evaluation.json").read_text())
        self.assertEqual(evaluation, aggregate["trials"][0])
        self.assertEqual(evaluation["evidence"], report["evidence"])
        self.assertEqual(aggregate["recommendation"]["token_budget"], 16)

    def test_cli_baseline_failure_cannot_recommend_candidate(self) -> None:
        self.workload.write_text(json.dumps({"mode": "oom,fast,fast"}))
        result = self.invoke(sys.executable, str(WORKER))
        self.assertEqual(result.returncode, 0, result.stderr)
        aggregate = json.loads((self.output / "aggregate.json").read_text())
        self.assertEqual([row["status"] for row in aggregate["trials"]], ["excluded", "excluded"])
        self.assertIsNone(aggregate["recommendation"])


if __name__ == "__main__":
    unittest.main()
