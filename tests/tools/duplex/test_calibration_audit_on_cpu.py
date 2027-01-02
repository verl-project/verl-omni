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
"""CPU tests for ``tools/duplex/calibration.py`` and ``tools/duplex/calibration_audit.py``.

The two-sided audit over raw per-axis rewards, and the gate scripts' shared
plumbing (run for both the audit and the m0-parity script): the
env-overridable stage timeout, the prefix-caching-off engine kwargs and the
deploy config landing next to the report.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.tools.duplex._gate_fixtures import (
    gate_arguments,
    load_gate,
    recorded_duplex_omni,
    register_fixture_adapter,
)


@pytest.fixture
def calibration(monkeypatch):
    return load_gate(monkeypatch, "calibration")


@pytest.fixture(params=["calibration_audit", "m0_parity_check"])
def gate(monkeypatch, request):
    return load_gate(monkeypatch, request.param)


@pytest.fixture
def gate_argv(monkeypatch, tmp_path) -> list[str]:
    return gate_arguments(register_fixture_adapter(monkeypatch), tmp_path / "out.json")


def test_calibration_gate_requires_a_mid_band_reward_on_both_sides(calibration):
    # Rule rewards live in [-1, 0]: a floored base model floors an axis and a
    # saturated one leaves the group no variance to learn from.
    report = calibration.audit_calibration(
        axis_rewards={"pause": [0.0] * 10, "turn": [-1.0] * 10, "interruption": [-0.5] * 10}
    )
    assert report.passed is False
    assert report["pause"]["passed"] is False  # normalized 1.0: saturated
    assert "saturates" in report["pause"]["reason"]
    assert report["turn"]["passed"] is False  # normalized 0.0: floored
    assert "< 0.30" in report["turn"]["reason"]
    assert report["interruption"]["passed"] is True  # normalized 0.5
    good = calibration.audit_calibration(
        axis_rewards={"pause": [-0.25] * 10, "turn": [-0.5] * 10, "interruption": [-0.65] * 10}
    )
    assert good.passed is True
    assert calibration.audit_calibration({"turn": [-0.1] * 10})["turn"]["passed"] is False  # normalized 0.9
    assert calibration.audit_calibration({"turn": [-0.8] * 10})["turn"]["passed"] is False  # normalized 0.2
    too_few = calibration.audit_calibration({"pause": [0.0]})
    assert too_few.passed is False
    # An empty rollout measures nothing; the gate must fail closed.
    empty = calibration.audit_calibration({})
    assert empty["overall_pass"] is False
    assert empty.passed is False
    assert "no axes measured" in empty["reason"]


def test_script_stage_init_timeout_defaults_are_env_overridable(gate, gate_argv, monkeypatch):
    monkeypatch.delenv("VERL_OMNI_DUPLEX_STAGE_INIT_TIMEOUT", raising=False)
    args = gate._parse_args(gate_argv)
    assert args.stage_init_timeout == 1800
    assert args.tensor_parallel_size == 1  # bare top-level TP>1 is rejected by the multi-stage layout
    assert (args.temperature, args.top_p, args.top_k) == (0.7, None, None)
    monkeypatch.setenv("VERL_OMNI_DUPLEX_STAGE_INIT_TIMEOUT", "900")
    assert gate._parse_args(gate_argv).stage_init_timeout == 900


def test_build_engine_disables_prefix_caching(gate, gate_argv, monkeypatch):
    seen, engines = recorded_duplex_omni(monkeypatch)
    args = gate._parse_args([*gate_argv, "--model", "unused-model"])
    engine = gate._build_engine(args)
    assert engines == [engine]  # the builder returns the constructed engine
    assert seen["enable_prefix_caching"] is False
    assert seen["model"] == "unused-model"
    assert seen["enforce_eager"] is True
    assert seen["max_model_len"] == 8192
    assert seen["max_num_batched_tokens"] == 8192
    assert seen["deploy_config"] == str(Path(args.output).with_suffix(".deploy.yaml"))


def test_script_deploy_config_path_defaults_next_to_the_output(gate, gate_argv, tmp_path):
    args = gate._parse_args(gate_argv)
    path = gate._duplex_deploy_config_path(args)
    assert path == str(tmp_path / "out.deploy.yaml")
    deploy = yaml.safe_load(Path(path).read_text())
    assert deploy["session_mode"] == "duplex"
    assert deploy["async_chunk"] is False
    explicit = tmp_path / "elsewhere" / "deploy.yaml"
    assert gate._duplex_deploy_config_path(gate._parse_args([*gate_argv, "--deploy-config", str(explicit)])) == str(
        explicit
    )


def _roll_rows(index_range: int) -> list[dict]:
    return [
        {
            "duplex_episode": {
                "episode_id": f"ep-{index}",
                "axis": "turn",
                "sample_rate_hz": 16000,
                "unit_samples": 16000,
                "chunks": [{"pcm": [0.0] * 100, "is_speech": False}],
                "event": {"axis": "turn", "user_turn_end_s": 1.0},
                "instructions": f"inst-{index}",
            },
            "duplex_seed": 100 + index,
        }
        for index in range(index_range)
    ]


def test_roll_rewards_drives_every_episode_on_one_event_loop(gate_argv, monkeypatch):
    """All episodes ride one ``asyncio.run``: the engine's output router starts on

    the first session's loop and is never restarted across loops, so a
    per-episode ``asyncio.run`` would strand every episode after the first.
    """
    audit = load_gate(monkeypatch, "calibration_audit")
    register_fixture_adapter(monkeypatch)
    rows = _roll_rows(2)

    class FakeDataset:
        def __init__(self, paths):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    monkeypatch.setattr("verl_omni.utils.duplex.episode_dataset.DuplexEpisodeDataset", FakeDataset)
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: object())
    shutdowns: list[bool] = []

    class FakeEngine:
        def shutdown(self):
            shutdowns.append(True)

    monkeypatch.setattr(audit, "_build_engine", lambda args: FakeEngine())
    loops: list = []
    instructions: list[str] = []

    async def run_duplex_episode(run_spec):
        loops.append(asyncio.get_running_loop())
        instructions.append(run_spec["session_config"].get("instructions"))
        return {"session_id": "s", "status": "completed", "record_sets": [], "event": {}, "client_chunks": []}

    monkeypatch.setattr(
        audit, "standalone_duplex_driver", lambda engine: SimpleNamespace(run_duplex_episode=run_duplex_episode)
    )
    monkeypatch.setattr(audit, "_replay_info", lambda result, **kwargs: {})
    monkeypatch.setattr(
        "verl_omni.utils.reward_score.duplex_turn_taking.compute_score_duplex_turn_taking",
        lambda *args, **kwargs: {"score": -0.5},
    )

    rewards = audit.roll_rewards(audit._parse_args([*gate_argv, "--num-episodes", "2"]))

    assert len(loops) == 2
    assert loops[0] is loops[1]  # one event loop carries both episodes
    assert instructions == ["inst-0", "inst-1"]  # each session gets its row's instructions
    assert rewards == {"turn": [-0.5, -0.5]}
    assert shutdowns == [True]  # the engine is shut down exactly once


def test_main_fails_closed_when_a_required_axis_is_not_measured(gate_argv, monkeypatch, capsys):
    """A rollout that measured no pause (or interruption) episodes cannot pass the gate:

    ``main`` exits non-zero with a report naming each unmeasured axis — the
    audit API itself stays subset-capable.
    """
    audit = load_gate(monkeypatch, "calibration_audit")
    register_fixture_adapter(monkeypatch)
    monkeypatch.setattr(audit, "roll_rewards", lambda args: {"turn": [-0.5] * 12})
    output = Path(gate_argv[gate_argv.index("--output") + 1])

    assert audit.main(gate_argv) == 1

    report = json.loads(output.read_text())
    assert report["overall_pass"] is False
    for axis in ("pause", "interruption"):
        assert report[axis]["passed"] is False
        assert report[axis]["num_samples"] == 0
        assert "no measurement" in report[axis]["reason"]
    assert "pause" in capsys.readouterr().err


def test_non_positive_num_episodes_is_rejected_before_the_engine_boots(gate_argv, monkeypatch):
    """The audit refuses the count where M0 does, in argument parsing, before ``DuplexOmni`` starts."""
    audit = load_gate(monkeypatch, "calibration_audit")
    with pytest.raises(SystemExit):
        audit._parse_args([*gate_argv, "--num-episodes", "0"])
