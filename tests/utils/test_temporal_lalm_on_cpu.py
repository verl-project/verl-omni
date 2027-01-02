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

import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from examples.gspo_trainer.data_process.temporal_lalm import convert


def _record(index):
    audio = io.BytesIO()
    sf.write(audio, np.full(1600, (index + 1) / 20), 16000, format="WAV")
    return {
        "filename": f"{index}.mp3",
        "audio": {"bytes": audio.getvalue()},
        "question": "Which sound starts earliest?",
        "task": "earliest_start",
        "option_a": "Wind",
        "option_b": "Bird",
        "option_c": "Car",
        "option_d": "Dog",
        "correct_answer": "B",
        "correct_text": "Bird",
    }


def test_recording_disjoint_splits(tmp_path):
    records = [_record(i) for i in range(10)]
    records.append(dict(records[0], filename="duplicate.mp3"))
    records.append(dict(records[1], task="latest_end", question="Which sound ends latest?"))
    source = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist(records), source)
    names = {}
    for output in (tmp_path / "first", tmp_path / "second"):
        counts = convert(source, output)
        assert sum(counts.values()) == len(records)
        for split, count in counts.items():
            rows = pq.read_table(output / f"{split}.parquet").to_pylist()
            assert len(rows) == count > 0
            for row in rows:
                path = Path(row["audios"][0])
                assert path.is_file()
                assert names.setdefault(path.name, split) == row["extra_info"]["split"] == split
                assert row["reward_model"]["ground_truth"]["correct_choice_index"] == 1
                assert "B. Bird" in row["prompt"][0]["content"]
    assert names["duplicate.mp3"] == names["0.mp3"]
    with pytest.raises(FileExistsError):
        convert(source, output)


@pytest.mark.parametrize("change", [{"filename": "../bad.mp3"}, {"correct_answer": "C"}, {"filename": "0.mp3"}])
def test_reject_invalid_record(tmp_path, change):
    source = tmp_path / "data.parquet"
    pq.write_table(pa.Table.from_pylist([_record(0), dict(_record(1), **change)]), source)
    with pytest.raises(ValueError, match="Invalid audio filename|Inconsistent answer|Inconsistent audio"):
        convert(source, tmp_path / "prepared")
