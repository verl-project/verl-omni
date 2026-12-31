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

"""Record container, packet and decoded presentation evidence for a failed pair."""

import argparse
import json
import subprocess
from fractions import Fraction
from hashlib import sha256
from pathlib import Path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def ffprobe(clip, output, mode, *options, trace=False):
    verbosity = "trace" if trace else "error"
    command = ["ffprobe", "-v", verbosity, "-of", "json", "-ignore_editlist", str(mode), *options, str(clip)]
    response = subprocess.run(command, capture_output=True, timeout=30, check=False)
    output.with_suffix(".log").write_bytes(response.stderr)
    output.write_bytes(response.stdout)
    response.check_returncode()
    return json.loads(response.stdout)


def pts(row, tick):
    timestamp = row.get("best_effort_timestamp", row.get("pts"))
    if timestamp is None:
        raise ValueError("frame timestamp is missing")
    return int(timestamp) * tick


def probe_clip(clip, root, mode):
    root.mkdir()
    # Default MOV trace records raw edit durations/media times and applied edits.
    media = ffprobe(
        clip,
        root / "streams-packets.json",
        mode,
        "-show_streams",
        "-show_format",
        "-show_packets",
        "-show_data_hash",
        "sha256",
        trace=mode == 0,
    )
    streams = media.get("streams", [])
    audio = next((stream for stream in streams if stream["codec_type"] == "audio"), None)
    video = next((stream for stream in streams if stream["codec_type"] == "video"), None)
    missing = [kind for kind, stream in (("audio", audio), ("video", video)) if stream is None]
    if missing:
        return {"status": "incomplete", "reason": f"missing {' and '.join(missing)} stream"}
    audio_frames = ffprobe(clip, root / "audio-frames.json", mode, "-select_streams", "a:0", "-show_frames")
    frames = audio_frames.get("frames", [])
    video_frames = ffprobe(
        clip,
        root / "video-frames.json",
        mode,
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=pts,best_effort_timestamp,duration,pkt_duration",
    ).get("frames", [])
    audio_tick, video_tick = Fraction(audio["time_base"]), Fraction(video["time_base"])
    sample_rate = int(audio["sample_rate"])
    packets = [packet for packet in media.get("packets", []) if packet["stream_index"] == audio["index"]]
    missing = [
        name
        for name, rows in (("audio frames", frames), ("video frames", video_frames), ("AAC packets", packets))
        if not rows
    ]
    if missing:
        return {"status": "incomplete", "reason": f"missing {', '.join(missing)}"}
    video_first = pts(video_frames[0], video_tick)
    video_last = pts(video_frames[-1], video_tick)
    first_audio = min(pts(frame, audio_tick) for frame in frames)
    decoded_end = max(pts(frame, audio_tick) + Fraction(int(frame["nb_samples"]), sample_rate) for frame in frames)
    packet_end = max((int(packet["pts"]) + int(packet["duration"])) * audio_tick for packet in packets)
    track_end = (int(audio["start_pts"]) + int(audio["duration_ts"])) * audio_tick
    video_track_end = (int(video["start_pts"]) + int(video["duration_ts"])) * video_tick

    resolved_duration = video_frames[-1].get("duration", video_frames[-1].get("pkt_duration"))
    video_frame_end = None if resolved_duration is None else video_last + int(resolved_duration) * video_tick
    pcm = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "1",
            "-ignore_editlist",
            str(mode),
            "-i",
            str(clip),
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_s16le",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )
    (root / "pcm.log").write_bytes(pcm.stderr)
    pcm.check_returncode()
    channels = int(audio["channels"])
    bytes_per_sample_frame = 2 * channels
    if not pcm.stdout or len(pcm.stdout) % bytes_per_sample_frame:
        raise ValueError("incomplete decoded PCM sample frame")
    return {
        "status": "ok",
        "audio_stream_index": audio["index"],
        "audio_time_base": audio_tick,
        "audio_packet_count": len(packets),
        "first_and_last_audio_packets": packets if len(packets) <= 3 else [packets[0], *packets[-2:]],
        "video_first_s": video_first,
        "video_last_pts_s": video_last,
        "video_last_presented_frame_end_s": video_frame_end,
        "video_track_end_s": video_track_end,
        "audio_first_decoded_s": first_audio,
        "audio_last_decoded_end_s": decoded_end,
        "audio_packet_end_s": packet_end,
        "audio_track_end_s": track_end,
        "reported_track_end_offset_s": track_end - video_track_end,
        "decoded_end_minus_final_video_frame_s": (None if video_frame_end is None else decoded_end - video_frame_end),
        "audio_decoded_samples_per_channel": sum(int(frame["nb_samples"]) for frame in frames),
        "pcm_samples_per_channel": len(pcm.stdout) // bytes_per_sample_frame,
        "pcm_s16le_sha256": sha256(pcm.stdout).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    args.evidence.mkdir()
    result = {}
    incomplete = False
    for label, clip in (("source", args.source), ("candidate", args.candidate)):
        try:
            result[label] = {"file_sha256": sha256(clip.read_bytes()).hexdigest()}
        except OSError as error:
            result[label] = {"status": "incomplete", "reason": str(error)}
            incomplete = True
            continue
        for mode, name in ((0, "edit-list-applied"), (1, "edit-list-ignored")):
            try:
                summary = probe_clip(clip, args.evidence / f"{label}-{name}", mode)
            except (OSError, ValueError, TypeError, KeyError, ZeroDivisionError, subprocess.SubprocessError) as error:
                summary = {"status": "incomplete", "reason": str(error)}
            result[label][name] = summary
            incomplete |= summary["status"] != "ok"
    write_json(args.evidence / "summary.json", result)
    if incomplete:
        parser.exit(1, f"timeline evidence incomplete: {args.evidence / 'summary.json'}\n")


if __name__ == "__main__":
    main()
