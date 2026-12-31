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
"""CPU tests for ``tools/duplex/build_episodes.py``.

The stable dialogue split, per-split axis balancing and framing stamps.
"""

import importlib.util
import json
import zlib
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "tools" / "duplex" / "build_episodes.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("duplex_build_episodes_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_VAL_DIALOGUES = {"dd-0007", "dd-0012", "dd-0019"}  # crc32 buckets 44, 42, 26: held out at 5%
_TRAIN_DIALOGUES = {f"dd-{index:04d}" for index in range(6)}  # buckets >= 50
_FRAMING = ["--sample-rate-hz", "16000", "--unit-samples", "16000", "--tail-silence-s", "2.0"]


def _manifest(path: Path, *, with_source: bool = True) -> Path:
    """Nine dialogues mining two pauses and two turns each, plus one interruption
    for the five whose model speech overlaps the second user utterance. The
    first utterance is that clip's predecessor."""
    dialogues = []
    for dialogue_id in sorted(_TRAIN_DIALOGUES | _VAL_DIALOGUES):
        with_model_speech = dialogue_id in {"dd-0000", "dd-0002", "dd-0004", "dd-0007", "dd-0019"}
        dialogue = {
            "dialogue_id": dialogue_id,
            "user_audio": f"/data/user/{dialogue_id}.wav",
            "user_words": [
                {"text": "a", "start_s": start, "end_s": end}
                for start, end in [(1.0, 2.0), (2.6, 3.0), (6.0, 7.0), (7.7, 8.0)]
            ],
            "model_words": [{"text": "m", "start_s": 6.2, "end_s": 7.5}] if with_model_speech else [],
        }
        if with_source:
            dialogue["data_source"] = "fixture-corpus"
        dialogues.append(dialogue)
    manifest = path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(dialogue) + "\n" for dialogue in dialogues), encoding="utf-8")
    return manifest


def _axes(frame: pd.DataFrame) -> dict[str, int]:
    return frame["episode"].map(lambda spec: spec["axis"]).value_counts().to_dict()


def test_build_split_is_stable_per_dialogue_id(script):
    # The split is a pure function of the dialogue id — crc32 against the
    # fraction — so every process agrees regardless of PYTHONHASHSEED.
    for dialogue_id in ["dd-0000", "dd-0007", "dt-9999"]:
        expected = zlib.crc32(dialogue_id.encode("utf-8")) % 1000 < 50
        assert script._is_val(dialogue_id, 0.05) is expected
    assert script._is_val("dd-0007", 0.0) is False
    val_share = sum(script._is_val(f"dd-{index:04d}", 0.05) for index in range(2000)) / 2000
    assert 0.03 < val_share < 0.08


def test_build_rows_split_by_dialogue_stamp_the_framing_and_carry_the_corpus(script, tmp_path):
    args = script._parse_args(["--manifest", "unused", "--output", "unused", *_FRAMING])
    rows = script.build_rows(_manifest(tmp_path), args)
    flags_by_dialogue: dict[str, set[bool]] = defaultdict(set)
    for row in rows:
        flags_by_dialogue[row["dialogue_id"]].add(row["is_val"])
    assert all(len(flags) == 1 for flags in flags_by_dialogue.values())  # no dialogue straddles the split
    assert {row["dialogue_id"] for row in rows if row["is_val"]} == _VAL_DIALOGUES
    assert all(row["commit"] is True for row in rows)
    assert all(row["episode"]["start_s"] >= 0 for row in rows)
    assert {row["data_source"] for row in rows} == {"fixture-corpus"}  # the corpus tag, never a default
    # Every spec carries the framing the build stamped, whatever the miner left unset.
    assert all(
        (row["episode"]["sample_rate_hz"], row["episode"]["unit_samples"], row["episode"]["tail_silence_s"])
        == (16000, 16000, 2.0)
        for row in rows
    )
    # Miner defaults thread through: the 0.6 s and 0.7 s pauses, the 2 s clips.
    assert script._parse_args(["--manifest", "x", "--output", "y", *_FRAMING]).per_axis_cap is None  # auto
    assert script._parse_args(["--manifest", "x", "--output", "y", *_FRAMING, "--per-axis-cap", "0"]).per_axis_cap == 0
    assert script._parse_args(["--manifest", "x", "--output", "y", *_FRAMING, "--per-axis-cap", "7"]).per_axis_cap == 7
    assert (args.min_pause_s, args.max_pause_s, args.min_interrupt_s) == (0.6, 1.8, 1.5)


def test_build_rows_refuses_a_dialogue_without_a_usable_corpus_tag(script, tmp_path):
    args = script._parse_args(["--manifest", "unused", "--output", "unused", *_FRAMING])
    with pytest.raises(ValueError, match="dd-0000.*data_source"):
        script.build_rows(_manifest(tmp_path, with_source=False), args)
    # A null tag would become the string "None" on the rows, and a non-string one
    # is not a corpus tag either.
    for bad in (None, 5):
        manifest = _manifest(tmp_path, with_source=False)
        dialogues = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        dialogues[0]["data_source"] = bad
        manifest.write_text("".join(json.dumps(dialogue) + "\n" for dialogue in dialogues), encoding="utf-8")
        with pytest.raises(ValueError, match="usable data_source"):
            script.build_rows(manifest, args)


def test_build_auto_cap_balances_the_axes_inside_each_split(script, tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "episodes.parquet"
    base = ["--manifest", str(manifest), *_FRAMING]
    assert script.main([*base, "--output", str(output)]) == 0
    train, val = (pd.read_parquet(output.with_name(f"episodes_{split}.parquet")) for split in ("train", "val"))
    # Train mines 12 pauses / 12 turns / 3 interruptions and val 6 / 6 / 2;
    # auto caps every axis to the split's smallest, so both are 1:1:1.
    assert _axes(train) == {"pause": 3, "turn": 3, "interruption": 3}
    assert _axes(val) == {"pause": 2, "turn": 2, "interruption": 2}
    assert set(train["dialogue_id"]).isdisjoint(_VAL_DIALOGUES)
    assert set(val["dialogue_id"]) <= _VAL_DIALOGUES
    assert "is_val" not in train.columns and "dialogue_id" in train.columns
    assert (train["data_source"] == "fixture-corpus").all()
    # 0 = no cap keeps the imbalanced mix; an integer caps each axis during
    # mining (3 interruptions exist, so that axis stays below its cap).
    uncapped = tmp_path / "uncapped.parquet"
    script.main([*base, "--output", str(uncapped), "--per-axis-cap", "0"])
    assert _axes(pd.read_parquet(uncapped.with_name("uncapped_train.parquet"))) == {
        "pause": 12,
        "turn": 12,
        "interruption": 3,
    }
    capped = tmp_path / "capped.parquet"
    script.main([*base, "--output", str(capped), "--per-axis-cap", "4"])
    assert _axes(pd.read_parquet(capped.with_name("capped_train.parquet"))) == {
        "pause": 4,
        "turn": 4,
        "interruption": 3,
    }


def test_auto_cap_fails_when_a_split_mined_no_interruptions(script, tmp_path):
    # Two train dialogues mining pauses and turns only (no model speech to overlap):
    # auto must refuse a "balanced" 1:1:0 split instead of writing it.
    dialogues = [
        {
            "dialogue_id": dialogue_id,
            "data_source": "fixture-corpus",
            "user_audio": f"/data/user/{dialogue_id}.wav",
            "user_words": [
                {"text": "a", "start_s": start, "end_s": end}
                for start, end in [(1.0, 2.0), (2.6, 3.0), (6.0, 7.0), (7.7, 8.0)]
            ],
            "model_words": [],
        }
        for dialogue_id in ("dd-0000", "dd-0001")  # both crc32 buckets land in train
    ]
    manifest = tmp_path / "no-interruptions.jsonl"
    manifest.write_text("".join(json.dumps(dialogue) + "\n" for dialogue in dialogues), encoding="utf-8")
    base = ["--manifest", str(manifest), *_FRAMING]
    with pytest.raises(SystemExit, match="interruption"):
        script.main([*base, "--output", str(tmp_path / "episodes.parquet")])
    # 0 = no cap keeps the imbalanced mix writable.
    assert script.main([*base, "--output", str(tmp_path / "uncapped.parquet"), "--per-axis-cap", "0"]) == 0


def test_build_rejects_bad_thresholds_caps_and_framing(script):
    base = ["--manifest", "x", "--output", "y"]
    with pytest.raises(SystemExit):
        script._parse_args([*base, *_FRAMING, "--min-pause-s", "2.0", "--max-pause-s", "1.0"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, *_FRAMING, "--per-axis-cap", "many"])
    # The framing is the episode's audio clock: required, and positive where it must be.
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--unit-samples", "16000", "--tail-silence-s", "2.0"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "16000", "--tail-silence-s", "2.0"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "0", "--unit-samples", "16000"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "16000", "--unit-samples", "-1"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "16000", "--unit-samples", "16000", "--tail-silence-s", "-0.5"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "16000", "--unit-samples", "16000", "--tail-silence-s", "nan"])
    with pytest.raises(SystemExit):
        script._parse_args([*base, "--sample-rate-hz", "16000", "--unit-samples", "16000", "--tail-silence-s", "inf"])
    args = script._parse_args([*base, "--sample-rate-hz", "24000", "--unit-samples", "1920"])
    assert (args.sample_rate_hz, args.unit_samples, args.tail_silence_s) == (24000, 1920, 2.0)
