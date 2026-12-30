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

"""Bicubic 720p-to-1080p baseline with verified AAC passthrough."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

FPS = 24
VIDEO_THREADS = "2"


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def command(args):
    result = subprocess.run(args, capture_output=True, check=False)
    if result.returncode:
        raise ContractError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def probe(clip, *args):
    return json.loads(command(["ffprobe", "-v", "error", "-of", "json", *args, str(clip)]))


def ffmpeg(*args):
    return command(["ffmpeg", "-v", "error", "-nostdin", *args])


def near(actual, expected, tick, label):
    require(abs(actual - expected) <= tick, f"{label}: {actual} vs {expected} seconds")


def read_clip(clip, dimensions):
    media = probe(clip, "-show_streams", "-show_format", "-show_data_hash", "sha256")
    require("mp4" in media["format"]["format_name"].split(","), "expected MP4 container")
    streams = media["streams"]
    video = [stream for stream in streams if stream["codec_type"] == "video"]
    audio = [stream for stream in streams if stream["codec_type"] == "audio"]
    require(len(video) == len(audio) == 1 and len(streams) == 2, "expected one video and one audio stream")
    video = video[0]
    audio = audio[0]
    require((video["width"], video["height"]) == dimensions, f"expected {dimensions[0]}x{dimensions[1]} video")
    aspect = video.get("sample_aspect_ratio")
    require(aspect in (None, "N/A", "1:1"), "expected square pixels")
    require(audio["codec_name"] == "aac" and audio["channels"] == 2, "expected stereo AAC audio")
    require("extradata_hash" in audio, "AAC codec configuration hash unavailable")

    tick = Fraction(video["time_base"])
    frames = probe(clip, "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp")[
        "frames"
    ]
    pts = [int(frame["best_effort_timestamp"]) * tick for frame in frames]
    require(2 <= len(pts) <= 121, "expected 2 to 121 presented video frames")
    for index, timestamp in enumerate(pts):
        require(index == 0 or timestamp > pts[index - 1], f"video PTS is not increasing at frame {index}")
        near(timestamp - pts[0], Fraction(index, FPS), tick, f"video timestamp at frame {index}")
    video_end = (int(video["start_pts"]) + int(video["duration_ts"])) * tick
    near(video_end, pts[0] + Fraction(len(pts), FPS), tick, "video end")
    return video, audio, pts, video_end


def audio_identity(clip):
    packets = probe(clip, "-select_streams", "a:0", "-show_packets", "-show_data_hash", "sha256")["packets"]
    require(bool(packets), "no AAC packets")
    payloads = [(packet["data_hash"], int(packet["size"]), packet.get("side_data_list", [])) for packet in packets]
    pcm = ffmpeg("-threads", "1", "-i", str(clip), "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le", "-")
    require(bool(pcm) and len(pcm) % 4 == 0, "invalid stereo PCM sample count")
    return packets, payloads, len(pcm) // 4, hashlib.sha256(pcm).hexdigest()


def aac_timing(clip, *, ignore_edits):
    audio = probe(
        clip,
        "-ignore_editlist",
        str(int(ignore_edits)),
        "-select_streams",
        "a:0",
        "-show_streams",
        "-show_packets",
        "-show_data_hash",
        "sha256",
    )
    tick = Fraction(audio["streams"][0]["time_base"])
    packets = audio["packets"]
    require(bool(packets), "no AAC packets for tail timing")
    start = int(packets[0]["dts"]) * tick
    shape = [
        (
            p["data_hash"],
            p["size"],
            p["flags"],
            p.get("side_data_list", []),
            int(p["pts"]) * tick - start,
            int(p["dts"]) * tick - start,
        )
        for p in packets
    ]
    durations = [int(p["duration"]) * tick for p in packets]
    return shape, durations


def aac_tail_options(source):
    raw_shape, raw_durations = aac_timing(source, ignore_edits=True)
    played_shape, played_durations = aac_timing(source, ignore_edits=False)
    raw_tail, played_tail = raw_durations[-1], played_durations[-1]
    if raw_tail == played_tail:
        return [], None

    # Restore a single shortened tail only when edit mapping preserves packet
    # identity and relative timing.
    require(
        raw_shape == played_shape and raw_durations[:-1] == played_durations[:-1] and 0 < raw_tail < played_tail,
        "unsupported AAC edit mapping for tail preservation",
    )
    tail_index = len(raw_durations) - 1
    # setts interprets duration in packet ticks. Convert from exact source seconds.
    duration = f"{raw_tail.numerator}/{raw_tail.denominator}/TB"
    expression = f"if(eq(N\\,{tail_index})\\,{duration}\\,DURATION)"
    options = ["-bsf:a", f"setts=pts=PTS:dts=DTS:duration={expression}", "-use_editlist", "1"]
    return options, (raw_shape, raw_durations)


def verify(source, candidate):
    src_v, src_a, src_pts, src_vend = read_clip(source, (1280, 720))
    dst_v, dst_a, dst_pts, dst_vend = read_clip(candidate, (1920, 1080))
    video_tick = max(Fraction(src_v["time_base"]), Fraction(dst_v["time_base"]))
    require(len(src_pts) == len(dst_pts), "presented video frame count changed")
    for index, (left, right) in enumerate(zip(src_pts, dst_pts, strict=True)):
        near(right - dst_pts[0], left - src_pts[0], video_tick, f"relative video PTS at frame {index}")
    for field in ("sample_rate", "channels", "channel_layout", "extradata_hash"):
        require(src_a.get(field) == dst_a.get(field), f"AAC {field} changed")

    src_packets, src_payloads, src_samples, src_pcm = audio_identity(source)
    dst_packets, dst_payloads, dst_samples, dst_pcm = audio_identity(candidate)
    require(src_payloads == dst_payloads, "AAC packet payload, count, order, or trim metadata changed")
    require((src_samples, src_pcm) == (dst_samples, dst_pcm), "decoded stereo PCM changed")

    src_tick = Fraction(src_a["time_base"])
    dst_tick = Fraction(dst_a["time_base"])
    audio_tick = max(src_tick, dst_tick)
    for index, (left, right) in enumerate(zip(src_packets, dst_packets, strict=True)):
        for field in ("pts", "dts"):
            near(
                int(right[field]) * dst_tick - dst_pts[0],
                int(left[field]) * src_tick - src_pts[0],
                audio_tick + video_tick,
                f"AAC packet {index} {field}",
            )
        near(
            int(right["duration"]) * dst_tick,
            int(left["duration"]) * src_tick,
            audio_tick,
            f"AAC packet {index} duration",
        )

    src_start = int(src_a["start_pts"]) * src_tick
    dst_start = int(dst_a["start_pts"]) * dst_tick
    src_end = src_start + int(src_a["duration_ts"]) * src_tick
    dst_end = dst_start + int(dst_a["duration_ts"]) * dst_tick
    near(dst_start - dst_pts[0], src_start - src_pts[0], audio_tick + video_tick, "A/V start offset")
    near(dst_end - dst_vend, src_end - src_vend, audio_tick + video_tick, "A/V end offset")
    return {
        "video_frames": len(dst_pts),
        "fps": FPS,
        "relative_video_pts_seconds": [str(pts - dst_pts[0]) for pts in dst_pts],
        "audio_packets": len(dst_packets),
        "audio_pcm_samples_per_channel": dst_samples,
        "audio_pcm_s16le_sha256": dst_pcm,
        "output_av_start_offset_seconds": str(dst_start - dst_pts[0]),
        "output_av_end_offset_seconds": str(dst_end - dst_vend),
    }


def upscale(source, output, failure_dir=None):
    require(output.suffix.lower() == ".mp4", "output must use .mp4")
    require(not output.exists(), "output already exists")
    video, _, _, _ = read_clip(source, (1280, 720))
    time_base = Fraction(video["time_base"])
    audio_options, source_raw_audio = aac_tail_options(source)
    with tempfile.TemporaryDirectory(prefix=".stage3-", dir=output.parent) as temp:
        candidate = Path(temp) / "candidate.mp4"
        ffmpeg(
            "-copyts",
            "-threads",
            VIDEO_THREADS,
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-filter_threads",
            VIDEO_THREADS,
            "-vf",
            "scale=1920:1080:flags=bicubic,setsar=1",
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            str(time_base),
            "-video_track_timescale",
            str(time_base.denominator),
            "-c:v",
            "libx264",
            "-threads:v",
            VIDEO_THREADS,
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            *audio_options,
            "-movie_timescale",
            "48000",
            "-avoid_negative_ts",
            "disabled",
            str(candidate),
        )
        try:
            report = verify(source, candidate)
            if source_raw_audio is not None:
                require(
                    aac_timing(candidate, ignore_edits=True) == source_raw_audio, "raw AAC timing changed after remux"
                )
        except (OSError, ValueError, KeyError) as error:
            if failure_dir is not None:
                try:
                    failure_dir.mkdir(mode=0o700)
                    (failure_dir / "candidate.mp4").hardlink_to(candidate)
                except OSError as preserve_error:
                    raise ContractError(f"{error}; failure capture: {preserve_error}") from error
            raise
        output.hardlink_to(candidate)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="verify an existing MP4 output")
    parser.add_argument("--failure-dir", type=Path, help="preserve rejected media in a new private directory")
    args = parser.parse_args()
    try:
        report = (
            verify(args.source, args.output)
            if args.verify_only
            else upscale(args.source, args.output, args.failure_dir)
        )
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"stage3-phase0: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
