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
import shutil
import struct
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

FRAME_RATES = (Fraction(25, 2), Fraction(24), Fraction(25))
MAX_FRAMES = 750
SYNC_LIMIT = Fraction(1, 1000)
VIDEO_THREADS = "2"


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def command(args):
    timeout = 30 if args[0] == "ffprobe" else 180
    try:
        result = subprocess.run(args, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as error:
        raise ContractError(f"{args[0]} timed out after {timeout} seconds") from error
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ContractError(detail or f"{args[0]} exited with status {result.returncode}")
    return result.stdout


def probe(clip, *args):
    return json.loads(command(["ffprobe", "-v", "error", "-of", "json", *args, str(clip)]))


def ffmpeg(*args):
    return command(["ffmpeg", "-v", "error", "-nostdin", *args])


def near(actual, expected, tick, label):
    require(abs(actual - expected) <= tick, f"{label}: {actual} vs {expected} seconds")


def positive_clock(value, label):
    try:
        require(isinstance(value, str), f"invalid {label}: {value!r}")
        result = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError) as error:
        raise ContractError(f"invalid {label}: {value!r}") from error
    require(result > 0, f"{label} must be positive")
    return result


def stream_tick(stream, label):
    tick = positive_clock(stream.get("time_base"), f"{label} time_base")
    require(tick <= SYNC_LIMIT, f"{label} time_base too coarse for 1 ms A/V verification")
    return tick


def frame_rate(video):
    fps = positive_clock(video.get("r_frame_rate"), "video frame rate")
    require(fps in FRAME_RATES, "expected 12.5, 24 or 25 fps video")
    return fps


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

    fps = frame_rate(video)
    tick = stream_tick(video, "video")
    require(tick.numerator == 1, "video time_base must use an integer track timescale")
    audio_tick = stream_tick(audio, "audio")
    require(tick + audio_tick <= SYNC_LIMIT, "combined time_base too coarse for 1 ms A/V verification")
    frames = probe(clip, "-select_streams", "v:0", "-show_frames", "-show_entries", "frame=best_effort_timestamp")[
        "frames"
    ]
    pts = [int(frame["best_effort_timestamp"]) * tick for frame in frames]
    require(2 <= len(pts) <= MAX_FRAMES, f"expected 2 to {MAX_FRAMES} presented video frames")
    for index, timestamp in enumerate(pts):
        require(index == 0 or timestamp > pts[index - 1], f"video PTS is not increasing at frame {index}")
        near(timestamp - pts[0], index / fps, tick, f"video timestamp at frame {index}")
    video_end = (int(video["start_pts"]) + int(video["duration_ts"])) * tick
    near(video_end, pts[0] + len(pts) / fps, tick, "video end")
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
    require(len(audio.get("streams", [])) == 1, "expected one AAC stream for tail timing")
    tick = stream_tick(audio["streams"][0], "audio")
    packets = audio["packets"]
    require(bool(packets), "no AAC packets for tail timing")
    start = int(packets[0]["dts"]) * tick
    shape = [
        (
            p["data_hash"],
            int(p["size"]),
            p["flags"],
            p.get("side_data_list", []),
            int(p["pts"]) * tick - start,
            int(p["dts"]) * tick - start,
        )
        for p in packets
    ]
    durations = [int(p["duration"]) * tick for p in packets]
    return shape, durations


def leading_priming_samples(raw, edited):
    if raw[:2] != edited[:2] or raw[4:] != edited[4:]:
        return 0
    flags, side_data = edited[2:4]
    if flags.replace("D", "_") != raw[2].replace("D", "_"):
        return 0
    priming = [item for item in side_data if item.get("side_data_type") == "Skip Samples"]
    if (
        len(priming) != 1
        or int(priming[0].get("discard_padding", 0)) != 0
        or [item for item in side_data if item.get("side_data_type") != "Skip Samples"] != raw[3]
    ):
        return 0
    return max(0, int(priming[0].get("skip_samples", 0)))


def aac_tail_options(source, raw_audio):
    raw_shape, raw_durations = raw_audio
    played_shape, played_durations = aac_timing(source, ignore_edits=False)
    raw_tail, played_tail = raw_durations[-1], played_durations[-1]
    if raw_tail == played_tail:
        return [], 0

    # Restore a single shortened tail only when edit mapping preserves packet
    # identity and relative timing.
    priming = leading_priming_samples(raw_shape[0], played_shape[0])
    require(
        len(raw_shape) == len(played_shape)
        and raw_shape[1:] == played_shape[1:]
        and (raw_shape[0] == played_shape[0] or priming > 0)
        and raw_durations[:-1] == played_durations[:-1]
        and 0 < raw_tail < played_tail,
        "unsupported AAC edit mapping for tail preservation",
    )
    tail_index = len(raw_durations) - 1
    # setts interprets duration in packet ticks. Convert from exact source seconds.
    duration = f"{raw_tail.numerator}/{raw_tail.denominator}/TB"
    expression = f"if(eq(N\\,{tail_index})\\,{duration}\\,DURATION)"
    return ["-bsf:a", f"setts=pts=PTS:dts=DTS:duration={expression}", "-use_editlist", "1"], priming


class AudioEdits(NamedTuple):
    movie_scale: int
    media_scale: int
    offset: int
    layout: struct.Struct
    rows: tuple


def mp4_read(file, position, size, end):
    require(position + size <= end, "truncated MP4 box")
    file.seek(position)
    data = file.read(size)
    require(len(data) == size, "truncated MP4 box")
    return data


def mp4_boxes(file, bounds):
    position, end = bounds
    while position < end:
        size, tag = struct.unpack(">I4s", mp4_read(file, position, 8, end))
        header = 8
        if size == 1:
            (size,) = struct.unpack(">Q", mp4_read(file, position + 8, 8, end))
            header = 16
        elif size == 0:
            size = end - position
        require(header <= size <= end - position, "invalid MP4 box size")
        yield tag, (position + header, position + size)
        position += size


def mp4_child(file, bounds, name, required=True):
    matches = [child for tag, child in mp4_boxes(file, bounds) if tag == name]
    require(len(matches) == 1 or (not required and not matches), f"expected one MP4 {name.decode()} box")
    return matches[0] if matches else None


def mp4_timescale(file, bounds):
    start, end = bounds
    version = mp4_read(file, start, 1, end)[0]
    require(version in (0, 1), "unsupported MP4 clock version")
    offset = 12 if version == 0 else 20
    (scale,) = struct.unpack(">I", mp4_read(file, start + offset, 4, end))
    require(scale > 0, "invalid MP4 timescale")
    return scale


def read_audio_edits(file):
    movie = mp4_child(file, (0, file.seek(0, 2)), b"moov")
    audio = []
    for tag, track in mp4_boxes(file, movie):
        if tag != b"trak":
            continue
        media = mp4_child(file, track, b"mdia")
        handler, end = mp4_child(file, media, b"hdlr")
        if mp4_read(file, handler + 8, 4, end) == b"soun":
            audio.append((track, media))
    require(len(audio) == 1, "expected one MP4 audio track")
    track, media = audio[0]
    edits = mp4_child(file, track, b"edts", required=False)
    if edits is None:
        return None
    start, end = mp4_child(file, edits, b"elst")
    version_flags, count = struct.unpack(">II", mp4_read(file, start, 8, end))
    require(version_flags in (0, 1 << 24), "unsupported MP4 audio edit version or flags")
    layout = struct.Struct(">Iihh" if version_flags == 0 else ">Qqhh")
    offset = start + 8
    require(end - offset == count * layout.size, "invalid MP4 audio edit size")
    require(count in (0, 1, 2), "unsupported MP4 audio edit count")
    if count < 2:
        return None
    rows = tuple(layout.iter_unpack(mp4_read(file, offset, 2 * layout.size, end)))
    movie_scale = mp4_timescale(file, mp4_child(file, movie, b"mvhd"))
    media_scale = mp4_timescale(file, mp4_child(file, media, b"mdhd"))
    return AudioEdits(movie_scale, media_scale, offset, layout, rows)


def restore_aac_priming_edit(source, candidate, priming):
    with source.open("rb") as file:
        original = read_audio_edits(file)
    if original is None:
        return
    (empty, empty_time, empty_rate, empty_fraction), (active, start, rate, fraction) = original.rows
    require(
        empty > 0
        and empty_time == -1
        and active > 0
        and Fraction(start, original.media_scale) == priming
        and (empty_rate, empty_fraction, rate, fraction) == (1, 0, 1, 0),
        "unsupported source AAC priming edits",
    )
    with candidate.open("r+b") as file:
        output = read_audio_edits(file)
        require(output is not None, "expected two muxed AAC priming edits")
        new_empty = Fraction(empty * output.movie_scale, original.movie_scale)
        new_active = Fraction(active * output.movie_scale, original.movie_scale)
        new_start = priming * output.media_scale
        shift = priming * output.movie_scale
        require(
            all(value.denominator == 1 for value in (new_empty, new_active, new_start, shift)),
            "AAC priming edits cannot be represented exactly in output ticks",
        )
        restored = ((int(new_empty), -1, 1, 0), (int(new_active), int(new_start), 1, 0))
        if output.rows == restored:
            return
        muxed = ((int(new_empty - shift), -1, 1, 0), (int(new_active + shift), 0, 1, 0))
        require(new_empty > shift and output.rows == muxed, "unexpected muxed AAC priming edits")
        # The two rows keep their size and total duration; chunk offsets and track headers stay valid.
        try:
            data = b"".join(output.layout.pack(*row) for row in restored)
        except struct.error as error:
            raise ContractError("AAC priming edits exceed the output field size") from error
        file.seek(output.offset)
        require(file.write(data) == len(data), "incomplete AAC edit write")


def verify(source, candidate, *, source_raw_audio=None):
    src_v, src_a, src_pts, src_vend = read_clip(source, (1280, 720))
    dst_v, dst_a, dst_pts, dst_vend = read_clip(candidate, (1920, 1080))
    fps = frame_rate(src_v)
    require(frame_rate(dst_v) == fps, "video frame rate changed")
    video_tick = max(stream_tick(src_v, "video"), stream_tick(dst_v, "video"))
    require(len(src_pts) == len(dst_pts), "presented video frame count changed")
    for index, (left, right) in enumerate(zip(src_pts, dst_pts, strict=True)):
        near(right - dst_pts[0], left - src_pts[0], video_tick, f"relative video PTS at frame {index}")
    for field in ("sample_rate", "channels", "channel_layout", "extradata_hash"):
        require(src_a.get(field) == dst_a.get(field), f"AAC {field} changed")

    src_packets, src_payloads, src_samples, src_pcm = audio_identity(source)
    dst_packets, dst_payloads, dst_samples, dst_pcm = audio_identity(candidate)
    require(src_payloads == dst_payloads, "AAC packet payload, count, order, or trim metadata changed")
    require((src_samples, src_pcm) == (dst_samples, dst_pcm), "decoded stereo PCM changed")

    src_tick = stream_tick(src_a, "audio")
    dst_tick = stream_tick(dst_a, "audio")
    audio_tick = max(src_tick, dst_tick)
    av_tick = audio_tick + video_tick
    require(av_tick <= SYNC_LIMIT, "combined time_base too coarse for 1 ms A/V verification")
    for index, (left, right) in enumerate(zip(src_packets, dst_packets, strict=True)):
        for field in ("pts", "dts"):
            near(
                int(right[field]) * dst_tick - dst_pts[0],
                int(left[field]) * src_tick - src_pts[0],
                av_tick,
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
    near(dst_start - dst_pts[0], src_start - src_pts[0], av_tick, "A/V start offset")
    near(dst_end - dst_vend, src_end - src_vend, av_tick, "A/V end offset")
    if source_raw_audio is None:
        source_raw_audio = aac_timing(source, ignore_edits=True)
    require(aac_timing(candidate, ignore_edits=True) == source_raw_audio, "raw AAC timing changed after remux")
    return {
        "video_frames": len(dst_pts),
        "fps": int(fps) if fps.denominator == 1 else float(fps),
        "relative_video_pts_seconds": [str(pts - dst_pts[0]) for pts in dst_pts],
        "audio_packets": len(dst_packets),
        "audio_pcm_samples_per_channel": dst_samples,
        "audio_pcm_s16le_sha256": dst_pcm,
        "output_av_start_offset_seconds": str(dst_start - dst_pts[0]),
        "output_av_end_offset_seconds": str(dst_end - dst_vend),
    }


def preserve_candidate(candidate, failure_dir):
    failure_dir.mkdir(mode=0o700)
    saved = failure_dir / "candidate.mp4"
    try:
        shutil.copyfile(candidate, saved)
    except OSError as error:
        try:
            saved.unlink(missing_ok=True)
            failure_dir.rmdir()
        except OSError as cleanup_error:
            raise OSError(f"{error}; failure-directory cleanup: {cleanup_error}") from error
        raise


def upscale(source, output, failure_dir=None):
    require(output.suffix.lower() == ".mp4", "output must use .mp4")
    require(not output.exists() and not output.is_symlink(), "output already exists")
    video, audio, _, _ = read_clip(source, (1280, 720))
    time_base = stream_tick(video, "video")
    sample_rate = positive_clock(audio.get("sample_rate"), "AAC sample rate")
    require(sample_rate.denominator == 1, "AAC sample rate must be an integer")
    source_raw_audio = aac_timing(source, ignore_edits=True)
    audio_options, priming_samples = aac_tail_options(source, source_raw_audio)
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
            str(sample_rate),
            "-avoid_negative_ts",
            "disabled",
            str(candidate),
        )
        try:
            if priming_samples:
                restore_aac_priming_edit(source, candidate, Fraction(priming_samples, sample_rate))
            report = verify(source, candidate, source_raw_audio=source_raw_audio)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            if failure_dir is not None:
                try:
                    preserve_candidate(candidate, failure_dir)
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
    if args.verify_only and args.failure_dir is not None:
        parser.error("--failure-dir requires transcoding and cannot be used with --verify-only")
    try:
        report = (
            verify(args.source, args.output)
            if args.verify_only
            else upscale(args.source, args.output, args.failure_dir)
        )
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        parser.exit(1, f"stage3-phase0: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
