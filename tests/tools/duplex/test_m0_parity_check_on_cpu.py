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
"""CPU tests for ``tools/duplex/m0_parity_check.py``.

The gate's wiring on CPU: the barge-in search, the actor-logit read-back, the
captured-vs-recomputed comparison, the strict KL tier's ordering and
fail-closed paths, and the audio-embedding diagnostic. The script's engine
plumbing tests live with the audit suite, which runs them for both gate
scripts. The engine-spawning roll and the model load run on a GPU host only.
The two-stage measure itself is covered by the MiniCPM policy-measure suite.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.tools.duplex._gate_fixtures import (
    FIXTURE_PIPELINE_NAME,
    FixtureDuplexAdapter,
    gate_arguments,
    load_gate,
    register_fixture_adapter,
)
from tests.utils.duplex._duplex_fixtures import (
    CHUNK_EOS_TOKEN_ID,
    LISTEN_TOKEN_ID,
    SPEAK_CONTENT_TOKEN_ID,
    FakeDuplexLayout,
    listening_then_speaking_wires,
    record_set_wire,
)
from verl_omni.pipelines.minicpm.duplex_policy_measure import two_stage_logprob
from verl_omni.utils.duplex.replay import build_replay
from verl_omni.utils.duplex.trajectory import AXIS_TURN, DuplexEpisodeEvent, DuplexTrajectory

# Vocab of 8 ids: 0 = chunk_eos, 1 = tts_pad, 2 = bad, 3-7 content.
_CHUNK_EOS_ID = 0
_FORBIDDEN = [1, 2, 0]  # the resolver's composition order: tts_pad, bad_token_ids, chunk_eos


@pytest.fixture
def parity(monkeypatch):
    return load_gate(monkeypatch, "m0_parity_check")


@pytest.fixture
def gate_argv(monkeypatch, tmp_path) -> list[str]:
    return gate_arguments(register_fixture_adapter(monkeypatch), tmp_path / "out.json")


def _logits_row() -> torch.Tensor:
    return torch.tensor([2.0, -5.0, -5.0, 0.5, 0.2, 0.0, -0.5, -1.0])


def test_parity_rows_compares_captured_values_and_skips_forced_or_reemit(parity):
    """The gate's wiring: captured values replayed through the same measure give

    a zero delta, one perturbed captured value breaches the band, and rows
    without a draw (forced / reemit) are skipped, not compared.
    """
    row = _logits_row()
    logits = torch.stack([row, row, row, row])
    forbidden_index = torch.tensor(_FORBIDDEN)

    def captured(token_id, temperature=0.7):
        return two_stage_logprob(
            row, token_id, chunk_eos_id=_CHUNK_EOS_ID, forbidden_index=forbidden_index, temperature=temperature
        )

    actions = [
        (4, "sampled", 0.7, captured(4)),
        (5, "forced", 0.7, None),
        (6, "sampled", 0.7, captured(6)),
        (7, "reemit", 0.7, None),
    ]
    decision_ids = frozenset({4, 6})
    parity_rows = parity._parity_rows
    result = parity_rows(
        logits, actions, chunk_eos_id=_CHUNK_EOS_ID, forbidden_index=forbidden_index, decision_token_ids=decision_ids
    )
    assert result["num_compared"] == 2
    assert result["num_decision"] == 2
    assert result["num_skipped_forced_or_reemit"] == 2
    assert result["max_abs_delta"] == 0.0
    assert result["mean_abs_delta"] == 0.0
    assert result["text_max_abs_delta"] == 0.0

    # One perturbed decision token breaches the max band.
    actions[0] = (4, "sampled", 0.7, captured(4) + 0.2)
    result = parity_rows(
        logits, actions, chunk_eos_id=_CHUNK_EOS_ID, forbidden_index=forbidden_index, decision_token_ids=decision_ids
    )
    assert result["max_abs_delta"] == pytest.approx(0.2)
    assert result["max_abs_delta"] > 0.05

    # A larger residual on a content token is reported and does not gate.
    actions[2] = (5, "sampled", 0.7, captured(5) + 0.3)
    result = parity_rows(
        logits, actions, chunk_eos_id=_CHUNK_EOS_ID, forbidden_index=forbidden_index, decision_token_ids=decision_ids
    )
    assert result["max_abs_delta"] == pytest.approx(0.2)
    assert result["text_max_abs_delta"] == pytest.approx(0.3)
    assert result["num_decision"] == 1

    # chunk_eos is log p0. A residual past 0.05 is reported and does not gate.
    actions[0] = (0, "sampled", 0.7, captured(0) + 0.2)
    result = parity_rows(
        logits,
        actions,
        chunk_eos_id=_CHUNK_EOS_ID,
        forbidden_index=forbidden_index,
        decision_token_ids=decision_ids | {_CHUNK_EOS_ID},
    )
    assert result["max_abs_delta"] == 0.0
    assert result["chunk_eos_max_abs_delta"] == pytest.approx(0.2)
    assert result["num_chunk_eos"] == 1
    assert result["num_decision"] == 0


def test_parity_rows_refuse_a_misaligned_column_and_a_non_finite_comparison(parity):
    row = _logits_row()
    forbidden_index = torch.tensor(_FORBIDDEN)
    logits = torch.stack([row, row])

    def rows_of(*actions):
        return parity._parity_rows(
            logits, list(actions), chunk_eos_id=0, forbidden_index=forbidden_index, decision_token_ids=frozenset()
        )

    with pytest.raises(ValueError, match="2 logit rows for 1 actions"):
        rows_of((4, "sampled", 0.7, -1.0))
    with pytest.raises(ValueError, match="unknown duplex action kind 'guessed'"):
        rows_of((4, "guessed", 0.7, -1.0), (4, "sampled", 0.7, -1.0))
    with pytest.raises(ValueError, match="compares non-finite"):
        rows_of((4, "sampled", 0.7, float("nan")), (4, "sampled", 0.7, -1.0))


def test_actor_logits_reads_every_action_token_of_each_unit(parity):
    """One logit row per action token, each read at its predicting position.

    The fake forward's row ``t`` carries the token after position ``t``: the
    rows the gate reads back must name the replayed action tokens, in unit
    then token order — a spoken unit's content tokens and boundary included.
    """
    trajectory = DuplexTrajectory.assemble(
        session_id="duplex-abc",
        seed=7,
        event=DuplexEpisodeEvent(axis=AXIS_TURN, user_turn_end_s=2.0),
        record_set_wires=listening_then_speaking_wires(),
        client_audio_chunks=[np.zeros(16000, dtype=np.float32) for _ in range(4)],
    )
    replay = build_replay(trajectory, FakeDuplexLayout())
    sequence = np.asarray(replay.prompt_ids + replay.response_ids)
    next_token = np.concatenate([sequence[1:], [-1]])  # the token row t predicts
    logits = torch.from_numpy(next_token).float().reshape(1, -1, 1)

    def forward(**model_inputs):
        return SimpleNamespace(logits=logits)

    rows = parity._actor_logits(forward, {}, replay)
    assert rows[:, 0].tolist() == [float(token_id) for token_id in replay.action_token_ids()]
    assert rows.shape[0] == 8  # 1 + 1 listen tokens, 3 + 3 tokens of the two spoken units


def _barge_in_search(parity, statuses_by_index, axes, **kwargs):
    """Run ``_select_and_roll`` over fake episodes; each index's first roll ends with its scripted status.

    A list scripts the sealed scopes' statuses in order; the result then carries ``record_sets``
    and reports the final scope's status at the top level, as the driver does.
    """
    import asyncio

    rolled: list[int] = []
    dataset = [{"duplex_episode": {"axis": axis, "episode_id": f"ep-{index}"}} for index, axis in enumerate(axes)]

    async def roll_pair(sample, index):
        rolled.append(index)
        status = statuses_by_index.get(index, "completed")
        result = {"episode_id": f"ep-{index}", "status": status}
        if isinstance(status, list):
            result["status"] = status[-1]
            result["record_sets"] = [{"status": scope} for scope in status]
        return result, result

    pairs = asyncio.run(parity._select_and_roll(dataset, roll_pair, **kwargs))
    return rolled, pairs


@pytest.mark.parametrize(
    ("axes", "statuses_by_index", "select_kwargs", "rolled_expected", "stopping_episode_id"),
    [
        pytest.param(
            ["pause"] * 4 + ["pause", "turn", "pause", "interruption", "turn", "turn"],
            {7: "truncated_interruption"},
            dict(num_episodes=4, max_episodes=64, require_barge_in=True),
            [0, 1, 2, 3, 5, 7],
            "ep-7",
            id="stops-at-barge-in",
        ),
        pytest.param(
            ["turn"] * 10,
            {},
            dict(num_episodes=2, max_episodes=5, require_barge_in=True),
            [0, 1, 2, 3, 4],
            None,
            id="bounded-by-max-episodes",
        ),
        pytest.param(
            ["turn"] * 10,
            {},
            dict(num_episodes=2, max_episodes=5, require_barge_in=False),
            [0, 1],
            None,
            id="off-without-flag",
        ),
        pytest.param(
            ["turn"] * 10,
            {1: "truncated_interruption"},
            dict(num_episodes=2, max_episodes=5, require_barge_in=True),
            [0, 1],
            None,
            id="early-barge-in-stops",
        ),
        pytest.param(
            ["turn"] * 10,
            {1: ["truncated_interruption", "truncated_close"]},
            dict(num_episodes=2, max_episodes=5, require_barge_in=True),
            [0, 1],
            "ep-1",
            id="multi-scope-barge-in-stops",
        ),
        pytest.param(
            ["pause", "turn", "interruption"],
            {},
            dict(num_episodes=1, max_episodes=1, require_barge_in=False, episode_ids={"ep-2"}),
            [2],
            "ep-2",
            id="named-episode-ids-skip-head",
        ),
    ],
)
def test_barge_in_search_rolls_episodes_until_one_barges_in(
    parity, axes, statuses_by_index, select_kwargs, rolled_expected, stopping_episode_id
):
    rolled, pairs = _barge_in_search(parity, statuses_by_index, axes, **select_kwargs)
    assert rolled == rolled_expected
    if stopping_episode_id is not None:
        # The episode that ended the search — a barge-in, or the named id — is the pair the caller sees.
        assert pairs[-1][0]["episode_id"] == stopping_episode_id


def test_audio_embedding_parity_reports_per_unit_streaming_vs_offline_gaps(parity):
    """The diagnostic reads every clip twice through the patched audio path —

    streamed with ``audio_clip_kinds`` present, offline without — and reports
    one gap per streaming unit, the reference clip excluded.
    """

    class _AudioModel:
        """Patched-shaped get_audio_embedding: streamed units carry a known gap."""

        def __init__(self):
            self.streamed = []  # per call: whether the data carried audio_clip_kinds

        def get_audio_embedding(self, data):
            self.streamed.append("audio_clip_kinds" in data)
            embeddings = []
            for index, frames in enumerate(torch.hstack(data["audio_feature_lens"]).tolist()):
                rows = (((frames - 1) // 2 + 1) - 5) // 5 + 1
                gap = (0.0, 0.25, 0.75)[index] if self.streamed[-1] else 0.0
                embeddings.append(torch.full((rows, 4), gap))
            return [embeddings]

    model = _AudioModel()
    # One episode: a 130-frame reference block, then two 104-frame units.
    model_inputs = {
        "data": {
            "input_ids": torch.ones(1, 40, dtype=torch.long),
            "position_ids": torch.arange(40)[None],
            "audio_features": [[np.zeros((80, frames), dtype=np.float32) for frames in (130, 102, 104)]],
            "audio_feature_lens": [[130, 102, 104]],
            "audio_bounds": [[[3, 16], [18, 28], [30, 40]]],
            "audio_clip_kinds": ["reference", "unit", "unit"],
        }
    }

    result = parity._audio_embedding_parity(model, model_inputs, has_reference=True)

    assert model.streamed == [True, False]
    assert result == {"unit0_max_abs": 0.25, "units_ge1_max_abs": 0.75, "per_unit": [0.25, 0.75]}
    assert json.loads(json.dumps(result)) == result

    # Without a reference block every clip is a unit, the first one included.
    model_inputs["data"]["audio_clip_kinds"] = ["unit", "unit", "unit"]
    result = parity._audio_embedding_parity(model, model_inputs, has_reference=False)
    assert result["per_unit"] == [0.0, 0.25, 0.75]
    assert result["unit0_max_abs"] == 0.0 and result["units_ge1_max_abs"] == 0.75

    # A single-unit episode has no units >= 1 to summarize.
    model_inputs["data"].update(audio_feature_lens=[[130, 102]], audio_clip_kinds=["reference", "unit"])
    model_inputs["data"]["audio_features"] = [[np.zeros((80, frames), dtype=np.float32) for frames in (130, 102)]]
    result = parity._audio_embedding_parity(model, model_inputs, has_reference=True)
    assert result == {"unit0_max_abs": 0.25, "units_ge1_max_abs": None, "per_unit": [0.25]}


def test_kl_tier_skips_unless_a_dump_is_required(parity, tmp_path):
    ok, line = parity.kl_tier(None, require=False)
    assert ok
    assert line == "raw_logits_kl: skipped (pass --raw-logits-dir or --require-kl to enforce)"
    ok, line = parity.kl_tier(None, require=True)
    assert not ok
    assert "missing" in line
    ok, line = parity.kl_tier(str(tmp_path), require=True)
    assert not ok
    assert "index.jsonl" in line


def _strict_argv(gate_argv: list[str], tmp_path: Path) -> list[str]:
    raw_dir = tmp_path / "raw_logits"
    raw_dir.mkdir(exist_ok=True)
    return [*gate_argv, "--raw-logits-dir", str(raw_dir), "--require-kl"]


def test_strict_tier_rolls_before_it_checks_the_dump(parity, gate_argv, tmp_path, monkeypatch):
    """The engine writes ``index.jsonl`` while the episodes roll.

    An empty ``--raw-logits-dir`` at startup is the normal state of a strict launch, so the tier must
    roll first and fail closed only on a dump that is still empty afterwards.
    """
    raw_dir = tmp_path / "raw_logits"
    events: list[str] = []
    real_kl_tier = parity.kl_tier

    def recording_kl_tier(raw_dir_arg, *, require):
        events.append("kl_tier")
        return real_kl_tier(raw_dir_arg, require=require)

    class Rolled(Exception):
        pass

    def roll_then_dump(args):
        events.append("roll")
        assert os.environ.get("VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR") == str(raw_dir)
        (raw_dir / "index.jsonl").write_text(json.dumps({"session_id": "s", "unit_index": 0, "seq": 0}) + "\n")
        raise Rolled()

    monkeypatch.setattr(parity, "kl_tier", recording_kl_tier)
    monkeypatch.setattr(parity, "_roll_episodes", roll_then_dump)
    try:
        with pytest.raises(Rolled):
            parity.main(_strict_argv(gate_argv, tmp_path))
        assert events == ["roll"]
    finally:
        os.environ.pop("VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR", None)


def test_strict_tier_fails_closed_when_the_dump_stays_empty(parity, gate_argv, tmp_path, monkeypatch, capsys):
    """A strict launch whose rolls produced no dump fails, and names the missing index.

    The rolls do evaluate episodes, so the empty-set guard does not fire first.
    """
    pair = ({"episode_id": "ep-0", "session_id": "duplex-0", "record_sets": []}, {"record_sets": []})
    monkeypatch.setattr(parity, "_roll_episodes", lambda args: [pair])
    try:
        assert parity.main(_strict_argv(gate_argv, tmp_path)) == 1
        assert "no index.jsonl" in capsys.readouterr().err
        assert not Path(gate_argv[gate_argv.index("--output") + 1]).exists()
    finally:
        os.environ.pop("VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR", None)


def test_require_kl_without_a_dump_dir_fails_before_rolling(parity, gate_argv, monkeypatch, capsys):
    monkeypatch.setattr(parity, "_roll_episodes", lambda args: pytest.fail("a missing dump dir must not roll"))
    assert parity.main([*gate_argv, "--require-kl"]) == 1
    assert "missing" in capsys.readouterr().err


def test_strict_row_kl_passes_an_equal_row_and_names_a_missing_session(parity, tmp_path):
    row = torch.tensor([0.2, 0.4, -0.1])
    torch.save(row, tmp_path / "s__u000000__s00000001.pt")
    record = {
        "session_id": "s",
        "unit_index": 0,
        "seq": 1,
        "epoch": 0,
        "token_id": 3,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "response_index": 0,
        "effective_seed": 1,
        "path": "s__u000000__s00000001.pt",
        "vocab_size": 3,
    }
    (tmp_path / "index.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    ok, line = parity.strict_row_kl(str(tmp_path), "s", row.view(1, -1), max_kl=0.01)
    assert ok, line
    assert "0.7" in line
    ok, line = parity.strict_row_kl(str(tmp_path), "other", row.view(1, -1), max_kl=0.01)
    assert not ok
    assert "other" in line
    reemit = dict(record, seq=2, path="missing-reemit.pt", action_kind="reemit")
    (tmp_path / "index.jsonl").write_text(json.dumps(record) + "\n" + json.dumps(reemit) + "\n", encoding="utf-8")
    ok, line = parity.strict_row_kl(str(tmp_path), "s", row.view(1, -1), max_kl=0.01)
    assert ok, line
    # A perturbed engine row past the band names the file; a missing one names it too.
    torch.save(torch.tensor([0.2, 0.4, 5.0]), tmp_path / "s__u000000__s00000001.pt")
    ok, line = parity.strict_row_kl(str(tmp_path), "s", row.view(1, -1), max_kl=0.01)
    assert not ok
    assert "s__u000000__s00000001.pt" in line
    perturbed = dict(record, path="absent.pt")
    (tmp_path / "index.jsonl").write_text(json.dumps(perturbed) + "\n", encoding="utf-8")
    ok, line = parity.strict_row_kl(str(tmp_path), "s", row.view(1, -1), max_kl=0.01)
    assert (ok, line) == (False, "raw_logits_kl: missing absent.pt")


def _episode_row() -> dict:
    return {
        "duplex_episode": {
            "episode_id": "ep-0",
            "axis": "turn",
            "sample_rate_hz": 16000,
            "unit_samples": 16000,
            "chunks": [{"pcm": [0.0] * 100, "is_speech": False}],
            "event": {"axis": "turn", "user_turn_end_s": 1.0},
            "instructions": "be brief",
        },
        "duplex_seed": 5,
    }


def test_roll_episodes_feeds_the_rows_instructions_and_keeps_one_event_loop(parity, gate_argv, monkeypatch):
    """The row's instructions reach both sessions and both results keep them —

    and the pair's two rolls share one event loop: the engine's output router
    starts on the first session's loop and is never restarted across loops, so
    a per-roll ``asyncio.run`` would strand the second roll.
    """
    rows = [_episode_row()]

    class FakeDataset:
        def __init__(self, paths):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    monkeypatch.setattr("verl_omni.utils.duplex.episode_dataset.DuplexEpisodeDataset", FakeDataset)
    loops: list = []
    instructions: list[str] = []

    async def run_duplex_episode(run_spec):
        loops.append(asyncio.get_running_loop())
        instructions.append(run_spec["session_config"].get("instructions"))
        return {
            "episode_id": run_spec["episode_id"],
            "session_id": f"duplex-{len(loops)}",
            "status": "completed",
            "record_sets": [],
            "event": {},
            "client_chunks": [],
        }

    def fake_engine(args):
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setattr(parity, "_build_engine", fake_engine)
    monkeypatch.setattr(
        parity, "standalone_duplex_driver", lambda engine: SimpleNamespace(run_duplex_episode=run_duplex_episode)
    )

    pairs = parity._roll_episodes(parity._parse_args([*gate_argv, "--num-episodes", "1"]))

    assert len(pairs) == 1
    first, second = pairs[0]
    assert instructions == ["be brief", "be brief"]  # both sessions receive the row's instructions
    assert first["session_instructions"] == second["session_instructions"] == "be brief"
    assert loops[0] is loops[1]  # the pair's two rolls share one event loop


def test_roll_episodes_builds_the_dataset_before_the_engine(parity, gate_argv, monkeypatch):
    """A parquet the dataset refuses must never start the engine — nothing to shut down."""

    def refusing_dataset(paths):
        raise ValueError("bad parquet")

    events: list[str] = []

    def build_engine(args):
        events.append("engine")
        return SimpleNamespace(shutdown=lambda: None)

    monkeypatch.setattr("verl_omni.utils.duplex.episode_dataset.DuplexEpisodeDataset", refusing_dataset)
    monkeypatch.setattr(parity, "_build_engine", build_engine)

    with pytest.raises(ValueError, match="bad parquet"):
        parity._roll_episodes(parity._parse_args(gate_argv))
    assert events == []  # the engine was never built


def test_non_positive_num_episodes_is_rejected(parity, gate_argv):
    with pytest.raises(SystemExit):
        parity._parse_args([*gate_argv, "--num-episodes", "0"])


def test_an_empty_evaluated_set_fails_closed(parity, gate_argv, monkeypatch, capsys):
    """Rolling zero episodes is no evidence, not a pass."""
    monkeypatch.setattr(parity, "_roll_episodes", lambda args: [])
    assert parity.main(gate_argv) == 1
    assert "no episodes" in capsys.readouterr().err
    assert not Path(gate_argv[gate_argv.index("--output") + 1]).exists()


def test_strict_row_kl_fails_a_non_finite_kl_row_and_names_it(parity, tmp_path):
    """A NaN KL is a failed row, not a silent ``max 0`` pass."""
    actor_row = torch.tensor([0.2, 0.4, -0.1])
    torch.save(torch.tensor([float("inf"), 0.0, 0.0]), tmp_path / "s__u000000__s00000001.pt")
    record = {
        "session_id": "s",
        "unit_index": 0,
        "seq": 1,
        "epoch": 0,
        "token_id": 3,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
        "response_index": 0,
        "effective_seed": 1,
        "path": "s__u000000__s00000001.pt",
        "vocab_size": 3,
    }
    (tmp_path / "index.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    ok, line = parity.strict_row_kl(str(tmp_path), "s", actor_row.view(1, -1), max_kl=0.01)

    assert not ok
    assert "non-finite" in line
    assert "s__u000000__s00000001.pt" in line


_PARITY_VOCAB = 152000  # above the fixture decision-token ids the wires carry


def _parity_passing_pair(*, deterministic: bool) -> tuple[dict, dict]:
    """A scripted pair whose captured values match a zero-logits actor, so parity passes.

    ``deterministic=False`` perturbs the second roll's content token, as an
    engine that drew differently under the same seed would.
    """
    forbidden_index = torch.tensor([1, 2, CHUNK_EOS_TOKEN_ID])

    def captured(token_id):
        return float(
            two_stage_logprob(
                torch.zeros(_PARITY_VOCAB),
                token_id,
                chunk_eos_id=CHUNK_EOS_TOKEN_ID,
                forbidden_index=forbidden_index,
                temperature=0.7,
            )
        )

    def listening_wire():
        return record_set_wire(
            session_id="duplex-0",
            response_id=None,
            status="truncated_close",
            units=[
                {
                    "actions": [
                        (LISTEN_TOKEN_ID, "sampled", captured(LISTEN_TOKEN_ID), "content", ""),
                        (LISTEN_TOKEN_ID, "reemit", None, "boundary", "terminator_reemit"),
                    ],
                    "emission_ns": 1_000_000_000,
                    "terminators": [{"token_id": LISTEN_TOKEN_ID, "kind": "listen"}],
                }
            ],
            seed=7,
        )

    def speaking_wire(*, perturbed: bool):
        wire = record_set_wire(
            session_id="duplex-0",
            response_id="resp-1",
            status="completed",
            units=[
                {
                    "actions": [
                        (SPEAK_CONTENT_TOKEN_ID, "sampled", captured(SPEAK_CONTENT_TOKEN_ID), "content", ""),
                        (CHUNK_EOS_TOKEN_ID, "sampled", captured(CHUNK_EOS_TOKEN_ID), "boundary", ""),
                        (CHUNK_EOS_TOKEN_ID, "reemit", None, "boundary", "terminator_reemit"),
                    ],
                    "emission_ns": 2_000_000_000,
                    "terminators": [{"token_id": CHUNK_EOS_TOKEN_ID, "kind": "chunk_eos"}],
                }
            ],
            seed=7,
        )
        if perturbed:
            wire["token_ids"][0] = SPEAK_CONTENT_TOKEN_ID + 1  # this roll drew differently
        return wire

    def result(record_sets):
        return {
            "episode_id": "ep-0",
            "session_id": "duplex-0",
            "status": "completed",
            "record_sets": record_sets,
            "event": {"axis": "turn", "user_turn_end_s": 2.0},
            "client_chunks": [np.zeros(16000, dtype=np.float32) for _ in range(2)],
        }

    first = result([listening_wire(), speaking_wire(perturbed=False)])
    # Only the second roll is perturbed: same seed, a different draw.
    second = result([listening_wire(), speaking_wire(perturbed=not deterministic)])
    return first, second


class _FakeActor:
    """A zero-logits stand-in: parity passes by construction, determinism decides."""

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, *, seq):
        return SimpleNamespace(logits=torch.zeros(1, seq, _PARITY_VOCAB))


def _run_gate_on_pair(parity, gate_argv, monkeypatch, pair, output_path, extra_argv=()):
    monkeypatch.setattr(parity, "_roll_episodes", lambda args: [pair])
    forbidden_ids = [1, 2, CHUNK_EOS_TOKEN_ID]
    monkeypatch.setattr(parity, "_load_actor", lambda model_path: (_FakeActor(), None, None, forbidden_ids))
    monkeypatch.setattr(parity, "resolve_duplex_layout", lambda tokenizer: FakeDuplexLayout())

    def fake_build_duplex_replay(cls, trajectory, *, processor, instructions, model_path, **kwargs):
        return build_replay(trajectory, FakeDuplexLayout())

    monkeypatch.setattr(FixtureDuplexAdapter, "build_duplex_replay", classmethod(fake_build_duplex_replay))
    monkeypatch.setattr(
        parity,
        "_actor_model_data",
        lambda replay, *, device: {"seq": len(replay.prompt_ids) + len(replay.response_ids)},
    )
    monkeypatch.setattr(
        parity,
        "_audio_embedding_parity",
        lambda model, model_inputs, *, has_reference: {
            "unit0_max_abs": 0.0,
            "units_ge1_max_abs": None,
            "per_unit": [0.0],
        },
    )
    argv = [
        *gate_argv,
        "--pipeline-name",
        FIXTURE_PIPELINE_NAME,
        "--output",
        str(output_path),
        *extra_argv,
    ]
    exit_code = parity.main(argv)
    report = json.loads(Path(output_path).read_text())
    return exit_code, report


def test_nondeterministic_rolls_fail_the_gate_even_when_parity_passes(parity, gate_argv, monkeypatch, tmp_path, capsys):
    """Same seed, different tokens: the episode fails even though parity and the

    mask taxonomy pass — determinism is part of the M0 verdict.
    """
    exit_code, report = _run_gate_on_pair(
        parity, gate_argv, monkeypatch, _parity_passing_pair(deterministic=False), tmp_path / "out.json"
    )
    assert report["episodes"][0]["parity"]["num_decision"] > 0
    assert report["episodes"][0]["parity"]["max_abs_delta"] == 0.0
    assert report["episodes"][0]["mask_taxonomy_ok"] is True
    assert report["episodes"][0]["deterministic"] is False
    assert report["overall_pass"] is False
    assert exit_code == 1
    assert "FAILED" in capsys.readouterr().err


def test_require_barge_in_counts_an_earlier_interrupted_scope(parity, gate_argv, monkeypatch, tmp_path, capsys):
    """``--require-barge-in`` counts an episode whose earlier scope sealed ``truncated_interruption``.

    The driver reports the final scope's status at the top level; after the interrupted response
    seals it still feeds the tail, so the final scope seals ``completed`` and only the earlier
    scope carries the barge-in.
    """
    pair = _parity_passing_pair(deterministic=True)
    for roll in pair:
        roll["record_sets"][0]["status"] = "truncated_interruption"
        assert roll["status"] == "completed"
    exit_code, report = _run_gate_on_pair(
        parity, gate_argv, monkeypatch, pair, tmp_path / "out.json", extra_argv=["--require-barge-in"]
    )
    assert report["saw_barge_in"] is True
    assert report["barge_in_episode_id"] == "ep-0"
    assert report["overall_pass"] is True
    assert exit_code == 0


def test_deterministic_parity_passing_rolls_pass_the_gate(parity, gate_argv, monkeypatch, tmp_path, capsys):
    """The positive control for the determinism verdict: identical rolls with a

    passing parity comparison pass overall.
    """
    exit_code, report = _run_gate_on_pair(
        parity, gate_argv, monkeypatch, _parity_passing_pair(deterministic=True), tmp_path / "out.json"
    )
    assert report["episodes"][0]["deterministic"] is True
    assert report["overall_pass"] is True
    assert exit_code == 0
    assert "passed" in capsys.readouterr().out
