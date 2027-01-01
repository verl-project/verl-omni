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

"""Compare source and candidate AAC edit lists and tail timing."""

import argparse
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


def read_audio_edits(trace, audio_index, audio_tick):
    scale = re.search(r"time scale = ([0-9]+)", trace)
    track = re.search(rf"track\[{audio_index}\]\.edit_count = ([0-9]+)\n", trace)
    if scale is None or track is None or int(scale[1]) <= 0:
        raise ValueError("audio edit list or movie timescale unavailable")
    count = int(track[1])
    movie_tick = Fraction(1, int(scale[1]))
    edits = []
    for row in trace[track.end() :].splitlines()[:count]:
        edit = re.search(r"duration=([0-9]+) time=(-?[0-9]+) rate=([0-9.]+)", row)
        if edit is None:
            raise ValueError("could not read audio edit row")
        media_time = None if edit[2] == "-1" else int(edit[2]) * audio_tick
        edits.append((int(edit[1]) * movie_tick, media_time, Fraction(edit[3])))
    if len(edits) != count:
        raise ValueError("audio edit list is incomplete")
    return edits, movie_tick


def compare_audio_edits(source, candidate):
    source_rows, source_tick = source
    candidate_rows, candidate_tick = candidate
    if len(source_rows) != len(candidate_rows):
        raise ValueError("audio edit list length changed")
    # An edit boundary may be rounded once when the mux changes movie timescale.
    tolerance = 0 if source_tick == candidate_tick else min(candidate_tick, Fraction(1, 1000))
    source_end = candidate_end = 0
    for (src_duration, *src_edit), (dst_duration, *dst_edit) in zip(source_rows, candidate_rows, strict=True):
        source_end += src_duration
        candidate_end += dst_duration
        if src_edit != dst_edit or abs(source_end - candidate_end) > tolerance:
            raise ValueError("audio edit list changed")
    return tolerance


def compare(out):
    summary = json.loads((out / "summary.json").read_text())
    measurements = {}
    for side in ("source", "candidate"):
        applied = summary[side]["edit-list-applied"]
        raw = summary[side]["edit-list-ignored"]
        trace = (out / f"{side}-edit-list-applied/streams-packets.log").read_text()
        edits = read_audio_edits(trace, applied["audio_stream_index"], Fraction(applied["audio_time_base"]))
        measurements[side] = {
            "audio edit list": edits,
            "raw AAC tail": raw["first_and_last_audio_packets"][-1]["duration"] * Fraction(raw["audio_time_base"]),
            "A/V track end offset": Fraction(applied["reported_track_end_offset_s"]),
            "AAC packet count": applied["audio_packet_count"],
            "PCM sample count": applied["pcm_samples_per_channel"],
            "PCM payload": applied["pcm_s16le_sha256"],
        }
    source = measurements["source"]
    candidate = measurements["candidate"]
    tolerance = compare_audio_edits(source.pop("audio edit list"), candidate.pop("audio edit list"))
    if abs(source.pop("A/V track end offset") - candidate.pop("A/V track end offset")) > tolerance:
        raise ValueError("A/V track end offset changed")
    for key, expected in source.items():
        if candidate[key] != expected:
            raise ValueError(f"{key} changed")
    print("source and candidate AAC tail, edit list, end offset and PCM match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collector = Path(__file__).with_name("inspect_tail.py")
    try:
        subprocess.run([sys.executable, str(collector), args.source, args.candidate, args.out], check=True)
        compare(args.out)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"check-timeline: {error}\n")


if __name__ == "__main__":
    main()
