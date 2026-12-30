#!/usr/bin/env python3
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

"""Exact edit-list and AAC-tail assertions for the frozen 1110640 fixture."""

import json
import re
import subprocess
import sys
from pathlib import Path


def read_audio_edits(trace):
    scale = re.search(r"time scale = ([0-9]+)", trace)
    track = re.search(r"track\[1\]\.edit_count = 2\n([^\n]+)\n([^\n]+)", trace)
    if scale is None or track is None or scale[1] != "48000":
        raise ValueError("fixture audio edit list or movie timescale unavailable")
    edits = [re.search(r"duration=([0-9]+) time=(-?[0-9]+) rate=([0-9.]+)", row) for row in track.groups()]
    if any(edit is None for edit in edits):
        raise ValueError("could not read both raw audio edit rows")
    return [edit.groups() for edit in edits]


def main():
    source, candidate, out = map(Path, sys.argv[1:])
    collector = Path(__file__).with_name("inspect_tail.py")
    subprocess.run([sys.executable, str(collector), str(source), str(candidate), str(out)], check=True)
    summary = json.loads((out / "summary.json").read_text())
    expected_edits = [("4976", "-1", "1.000000"), ("43024", "0", "1.000000")]
    pcm_sha = "ca279049e23c18149c04bb5051b86a64be48dd703873a6336651231166030968"
    for side in ("source", "candidate"):
        applied = summary[side]["edit-list-applied"]
        raw = summary[side]["edit-list-ignored"]
        trace = (out / f"{side}-edit-list-applied/streams-packets.log").read_text()
        if read_audio_edits(trace) != expected_edits:
            raise ValueError(f"{side}: audio edit list changed")
        if raw["first_and_last_audio_packets"][-1]["duration"] != 16:
            raise ValueError(f"{side}: raw AAC tail is not 16 ticks")
        if applied["reported_track_end_offset_s"] != "0" or applied["audio_track_end_s"] != "1":
            raise ValueError(f"{side}: fixture audio edit ends away from 1.000 s")
        if applied["audio_packet_count"] != 43 or applied["pcm_samples_per_channel"] != 44032:
            raise ValueError(f"{side}: packet count or PCM sample count changed")
        if applied["pcm_s16le_sha256"] != pcm_sha:
            raise ValueError(f"{side}: PCM payload changed")
    print("fixed fixture: AAC tail=16 ticks, original edit rows, end=1.000 s")


if __name__ == "__main__":
    main()
