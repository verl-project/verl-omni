#!/usr/bin/env python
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
"""Build deterministic text-only prompt parquets for the MiniCPM-o talker OPD smoke.

The talker recipe's rollout is two-stage: the frozen thinker answers the prompt
on-policy and the talker speaks that answer, so the codec frames the actor
trains on come from the rollout, never from the data. ``talker_codec_reward``
scores the decoded response's frame count and ignores ``ground_truth``; the
column stays for schema parity with the other RL parquets.

Rows carry no media: ``MiniCPMORolloutAdapter.prepare_engine_prompt`` returns
``None`` for a text-only request, and the engine's stage bridge conditions the
talker on the whole generated assistant span when the chat template emits no
``<|tts_bos|>`` — the same span ``postprocess_agent_loop_output`` replays.
"""

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd

DATA_SOURCE = "minicpmo_talker_smoke"

_TRAIN_TEXTS = (
    "Please read this sentence at a calm and steady pace.",
    "A short speech sample checks the complete training path.",
    "Clear pronunciation makes this audio easy to inspect.",
    "The weather is pleasant and the morning train is on time.",
    "Four simple prompts are enough for one smoke-test batch.",
    "This second batch verifies another optimizer update.",
    "Generated speech is decoded before the reward is computed.",
    "The final checkpoint confirms that training completed.",
)
_VALIDATION_TEXTS = (
    "This is fixed validation sample one.",
    "This is fixed validation sample two.",
)


def _row(text: str, sample_id: str, split: str) -> dict:
    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": text}],
        "reward_model": {"style": "rule", "ground_truth": text},
        "extra_info": {"id": sample_id, "split": split},
    }


def build(output_dir: Path) -> None:
    """Write ``train.parquet`` (8 rows) and ``validation.parquet`` (2 rows) under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = [_row(text, f"train-{index}", "train") for index, text in enumerate(_TRAIN_TEXTS)]
    validation_rows = [_row(text, f"validation-{index}", "validation") for index, text in enumerate(_VALIDATION_TEXTS)]
    _write_split(pd.DataFrame(train_rows), output_dir / "train.parquet")
    _write_split(pd.DataFrame(validation_rows), output_dir / "validation.parquet")


def _write_split(frame: pd.DataFrame, path: Path) -> None:
    # Publish by rename, from a per-writer temporary: an interrupted write must not leave a split
    # under its final name, which the launcher's existence check would take for a finished build,
    # and two runs sharing a data directory must not write each other's temporary.
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    os.close(handle)
    try:
        frame.to_parquet(tmp_name, index=False)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    build(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
