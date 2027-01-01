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

import errno
import importlib.util
import json
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

TOOL_ROOT = Path(__file__).resolve().parents[2] / "tools" / "media_validation"
SOURCE = Path("source.mp4")
CANDIDATE = Path("candidate.mp4")


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, TOOL_ROOT / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_timeline = load_tool("check_timeline")
inspect_tail = load_tool("inspect_tail")
stage3_phase0 = load_tool("stage3_phase0")


@pytest.fixture
def media(monkeypatch):
    def configure(*, fps="24", video_scale=12288, sample_rate=48000):
        period = Fraction(video_scale) / Fraction(fps)
        assert period.denominator == 1
        frames = [{"best_effort_timestamp": index * int(period)} for index in range(24)]
        probes = {}
        for path, width, height in ((SOURCE, 1280, 720), (CANDIDATE, 1920, 1080)):
            video = {
                "codec_type": "video",
                "width": width,
                "height": height,
                "time_base": f"1/{video_scale}",
                "r_frame_rate": fps,
                "start_pts": 0,
                "duration_ts": len(frames) * int(period),
            }
            audio = {
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "time_base": f"1/{sample_rate}",
                "sample_rate": str(sample_rate),
                "extradata_hash": "sha256:aac",
                "start_pts": 0,
                "duration_ts": sample_rate,
            }
            packet = {"data_hash": "sha256:packet", "size": "8", "flags": "K_", "pts": 0, "dts": 0, "duration": 1024}
            probes[path] = {
                "format": {"format_name": "mov,mp4"},
                "streams": [video, audio],
                "frames": [frame.copy() for frame in frames],
                "packets": [packet.copy()],
                "raw_packets": [packet.copy()],
            }

        def probe(clip, *args):
            info = probes.get(clip, probes[CANDIDATE])
            if "-show_frames" in args:
                return {"frames": info["frames"]}
            if "-show_packets" in args:
                raw = "-ignore_editlist" in args and args[args.index("-ignore_editlist") + 1] == "1"
                return {"streams": info["streams"][1:], "packets": info["raw_packets" if raw else "packets"]}
            return info

        monkeypatch.setattr(stage3_phase0, "probe", probe)
        monkeypatch.setattr(stage3_phase0, "ffmpeg", lambda *_args: b"\x00\x00\x00\x00")
        return probes

    return configure


@pytest.mark.parametrize(("fps", "frame_scale"), [("24", 12288), ("25", 12800), ("25/2", 12800)])
def test_verify_preserves_supported_cfr_and_44100_audio(media, fps, frame_scale):
    media(fps=fps, video_scale=frame_scale, sample_rate=44100)
    report = stage3_phase0.verify(SOURCE, CANDIDATE)
    assert Fraction(report["fps"]) == Fraction(fps)
    assert report["video_frames"] == 24
    assert Fraction(report["relative_video_pts_seconds"][-1]) == 23 / Fraction(fps)


@pytest.mark.parametrize(
    ("stream", "tick", "message"),
    [
        (0, "1/24", "time_base too coarse"),
        (1, "0/1", "time_base must be positive"),
        (1, "0/0", "invalid audio time_base"),
        (1, None, "invalid audio time_base"),
    ],
)
def test_verify_rejects_degenerate_or_coarse_stream_clocks(media, stream, tick, message):
    probes = media()
    probes[CANDIDATE]["streams"][stream]["time_base"] = tick
    with pytest.raises(stage3_phase0.ContractError, match=message):
        stage3_phase0.verify(SOURCE, CANDIDATE)


@pytest.mark.parametrize("clock", [24, 12288])
def test_verify_rejects_one_frame_pts_gap(media, clock):
    probes = media(video_scale=clock)
    frame_step = clock // 24
    for frame in probes[CANDIDATE]["frames"][12:]:
        frame["best_effort_timestamp"] += frame_step
    probes[CANDIDATE]["streams"][0]["duration_ts"] += frame_step
    with pytest.raises(stage3_phase0.ContractError, match="time_base too coarse|video timestamp at frame 12"):
        stage3_phase0.verify(SOURCE, CANDIDATE)


@pytest.mark.parametrize(("clock", "message"), [(24, "time_base too coarse"), (12288, "A/V end offset")])
def test_verify_rejects_21ms_aac_end_offset(media, clock, message):
    probes = media(video_scale=clock)
    probes[CANDIDATE]["streams"][1]["duration_ts"] += 1008
    with pytest.raises(stage3_phase0.ContractError, match=message):
        stage3_phase0.verify(SOURCE, CANDIDATE)


def test_verify_only_rejects_raw_tail_change_with_unchanged_playback(media, monkeypatch, capsys):
    probes = media()
    probes[SOURCE]["raw_packets"][0]["duration"] = 16
    monkeypatch.setattr(sys, "argv", ["stage3_phase0", str(SOURCE), str(CANDIDATE), "--verify-only"])
    with pytest.raises(SystemExit) as error:
        stage3_phase0.main()
    assert error.value.code == 1
    assert "raw AAC timing changed" in capsys.readouterr().err


def test_aac_tail_mapping_allows_first_packet_priming_only(media):
    probes = media(sample_rate=44100)
    clip = probes[SOURCE]
    raw = clip["raw_packets"]
    raw.append({**raw[0], "data_hash": "sha256:tail", "pts": 1024, "dts": 1024, "duration": 16})
    played = clip["packets"]
    played[0].update(flags="KD", side_data_list=[{"side_data_type": "Skip Samples", "skip_samples": 1024}])
    played.append({**raw[1], "duration": 1024})
    raw_audio = stage3_phase0.aac_timing(SOURCE, ignore_edits=True)
    options, priming = stage3_phase0.aac_tail_options(SOURCE, raw_audio)
    assert "-bsf:a" in options
    assert priming == 1024
    played[1]["data_hash"] = "sha256:changed"
    with pytest.raises(stage3_phase0.ContractError, match="unsupported AAC edit mapping"):
        stage3_phase0.aac_tail_options(SOURCE, raw_audio)


def edit_fixture(rows, *, version=0, movie_scale=44100):
    def box(tag, data):
        return struct.pack(">I4s", len(data) + 8, tag) + data

    def track(kind, edits):
        handler = box(b"hdlr", b"\x00" * 8 + kind)
        clock = box(b"mdhd", b"\x00" * 12 + struct.pack(">I", 44100))
        return box(b"trak", box(b"mdia", clock + handler) + box(b"edts", edits))

    layout = struct.Struct(">Iihh" if version == 0 else ">Qqhh")
    elst = box(b"elst", struct.pack(">II", version << 24, len(rows)) + b"".join(layout.pack(*row) for row in rows))
    mvhd = box(b"mvhd", b"\x00" * 12 + struct.pack(">I", movie_scale))
    return box(b"mdat", b"opaque encoded samples") + box(b"moov", mvhd + track(b"vide", elst) + track(b"soun", elst))


@pytest.mark.parametrize("extra_edit", [False, True])
def test_upscale_checks_audio_edits_before_verification(media, monkeypatch, tmp_path, extra_edit):
    probes = media(fps="25", video_scale=12800, sample_rate=44100)
    clip = probes[SOURCE]
    raw = clip["raw_packets"]
    raw.append({**raw[0], "data_hash": "sha256:tail", "pts": 1024, "dts": 1024, "duration": 4})
    played = clip["packets"]
    played[0].update(flags="KD", side_data_list=[{"side_data_type": "Skip Samples", "skip_samples": 1024}])
    played.append({**raw[1], "duration": 1024})
    source = tmp_path / "source.mp4"
    probes[source] = clip
    original = ((1536, -1, 1, 0), (88068, 1024, 1, 0))
    muxed = ((512, -1, 1, 0), (89092, 0, 1, 0))
    rows = (*original, (1, 1050, 1, 0)) if extra_edit else original
    source.write_bytes(edit_fixture(rows, version=1))
    initial = edit_fixture(muxed)
    offset = initial.rindex(b"elst") + 12
    expected = initial[:offset] + b"".join(struct.pack(">Iihh", *row) for row in original) + initial[offset + 24 :]

    def ffmpeg(*args):
        assert args[args.index("-c:a") + 1] == "copy"
        assert ",1/11025/TB," in args[args.index("-bsf:a") + 1].replace("\\", "")
        Path(args[-1]).write_bytes(initial)

    def verify(input_path, candidate, *, source_raw_audio):
        assert input_path == source
        assert source_raw_audio[1][-1] == Fraction(4, 44100)
        assert candidate.read_bytes() == expected
        return {"verified": True}

    monkeypatch.setattr(stage3_phase0, "ffmpeg", ffmpeg)
    monkeypatch.setattr(stage3_phase0, "verify", verify)
    target = tmp_path / "output.mp4"
    if extra_edit:
        rejected = tmp_path / "rejected"
        with pytest.raises(stage3_phase0.ContractError, match="unsupported MP4 audio edit count"):
            stage3_phase0.upscale(source, target, rejected)
        assert (rejected / "candidate.mp4").read_bytes() == initial
        assert not target.exists()
    else:
        assert stage3_phase0.upscale(source, target) == {"verified": True}
        assert target.read_bytes() == expected


@pytest.mark.parametrize(
    ("rows", "movie_scale", "message"),
    [
        (((512, -1, 1, 0), (89091, 0, 1, 0)), 44100, "unexpected muxed AAC priming edits"),
        (((512, -1, 1, 0), (89092, 0, 1, 0)), 1000, "cannot be represented exactly"),
        (((89092, 0, 1, 0),), 44100, "expected two muxed AAC priming edits"),
    ],
)
def test_unmatched_audio_edits_leave_muxed_candidate_intact(tmp_path, rows, movie_scale, message):
    source = tmp_path / "source.mp4"
    candidate = tmp_path / "candidate.mp4"
    source.write_bytes(edit_fixture(((1536, -1, 1, 0), (88068, 1024, 1, 0))))
    untouched = edit_fixture(rows, movie_scale=movie_scale)
    candidate.write_bytes(untouched)
    with pytest.raises(stage3_phase0.ContractError, match=message):
        stage3_phase0.restore_aac_priming_edit(source, candidate, Fraction(1024, 44100))
    assert candidate.read_bytes() == untouched


def test_single_audio_edit_keeps_original_mux_path(tmp_path):
    source = tmp_path / "source.mp4"
    candidate = tmp_path / "candidate.mp4"
    untouched = edit_fixture(((88068, 1024, 1, 0),))
    source.write_bytes(untouched)
    candidate.write_bytes(untouched)
    stage3_phase0.restore_aac_priming_edit(source, candidate, Fraction(1024, 44100))
    assert candidate.read_bytes() == untouched


def test_upscale_uses_44100_movie_timescale_and_atomic_publish(media, monkeypatch, tmp_path):
    media(fps="25", video_scale=12800, sample_rate=44100)
    commands = []

    def ffmpeg(*args):
        if args[-1] == "-":
            return b"\x00\x00\x00\x00"
        commands.append(args)
        Path(args[-1]).write_bytes(b"mock mux")
        return b""

    monkeypatch.setattr(stage3_phase0, "ffmpeg", ffmpeg)
    target = tmp_path / "output.mp4"
    assert stage3_phase0.upscale(SOURCE, target)["fps"] == 25
    assert commands[0][commands[0].index("-movie_timescale") + 1] == "44100"
    assert target.read_bytes() == b"mock mux"


def test_rejected_upscale_is_copied_across_filesystems(media, monkeypatch, tmp_path):
    probes = media()
    probes[CANDIDATE]["streams"][1]["duration_ts"] += 1008

    def ffmpeg(*args):
        if args[-1] == "-":
            return b"\x00\x00\x00\x00"
        Path(args[-1]).write_bytes(b"rejected mux")
        return b""

    def fail_hardlink(path, source):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(stage3_phase0, "ffmpeg", ffmpeg)
    monkeypatch.setattr(Path, "hardlink_to", fail_hardlink)
    target = tmp_path / "output.mp4"
    failure = tmp_path / "failed"
    with pytest.raises(stage3_phase0.ContractError, match="A/V end offset"):
        stage3_phase0.upscale(SOURCE, target, failure)
    assert (failure / "candidate.mp4").read_bytes() == b"rejected mux"
    assert not target.exists()
    assert not list(tmp_path.glob(".stage3-*"))


def test_failed_capture_cleans_up_its_own_partial_copy(monkeypatch, tmp_path):
    def failed_copy(source, target):
        target.write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "no space left")

    monkeypatch.setattr(stage3_phase0.shutil, "copyfile", failed_copy)
    failure = tmp_path / "failed"
    with pytest.raises(OSError, match="no space left"):
        stage3_phase0.preserve_candidate(SOURCE, failure)
    assert not failure.exists()


def test_verify_only_refuses_failure_directory(monkeypatch, capsys):
    argv = ["stage3_phase0", "in.mp4", "out.mp4", "--verify-only", "--failure-dir", "failed"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        stage3_phase0.main()
    assert error.value.code == 2
    assert "--failure-dir" in capsys.readouterr().err


def test_broken_symlink_refused_before_probe(tmp_path):
    target = tmp_path / "output.mp4"
    target.symlink_to(tmp_path / "missing")
    with pytest.raises(stage3_phase0.ContractError, match="output already exists"):
        stage3_phase0.upscale(SOURCE, target)


@pytest.mark.parametrize(("failure", "diagnostic"), [("empty", "exited with status 7"), ("timeout", "timed out")])
def test_command_failure_keeps_diagnostic(monkeypatch, failure, diagnostic):
    def run(args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        return subprocess.CompletedProcess(args, returncode=7, stdout=b"", stderr=b"")

    monkeypatch.setattr(stage3_phase0.subprocess, "run", run)
    with pytest.raises(stage3_phase0.ContractError, match=diagnostic):
        stage3_phase0.command(["ffprobe"])


def test_edit_rows_use_audio_index_and_compare_exact_seconds():
    source = "time scale = 48000\ntrack[1].edit_count = 1\nduration=4800 time=960 rate=1.000000\n"
    candidate = "time scale = 44100\ntrack[0].edit_count = 1\nduration=4410 time=882 rate=1.000000\n"
    source_edits = check_timeline.read_audio_edits(source, 1, Fraction(1, 48000))
    candidate_edits = check_timeline.read_audio_edits(candidate, 0, Fraction(1, 44100))
    source_rows, _ = source_edits
    check_timeline.compare_audio_edits(source_edits, candidate_edits)
    assert source_rows == [(Fraction(1, 10), Fraction(1, 50), Fraction(1))]


def test_edit_duration_allows_mux_rounding_and_rejects_tail_expansion():
    source = ([(Fraction(1001, 1000), None, Fraction(1))], Fraction(1, 1000))
    rounded = ([(Fraction(44144, 44100), None, Fraction(1))], Fraction(1, 44100))
    expanded = ([(Fraction(45070, 44100), None, Fraction(1))], Fraction(1, 44100))
    check_timeline.compare_audio_edits(source, rounded)
    with pytest.raises(ValueError, match="audio edit list changed"):
        check_timeline.compare_audio_edits(source, expanded)


@pytest.mark.parametrize(("missing", "expected"), [("stream", "audio stream"), ("frames", "audio frames")])
def test_inspector_keeps_summary_for_incomplete_candidate(monkeypatch, tmp_path, missing, expected):
    source, candidate = (tmp_path / name for name in ("source.mp4", "candidate.mp4"))
    source.write_bytes(b"source")
    candidate.write_bytes(b"candidate")
    audio = {"codec_type": "audio", "time_base": "1/48000", "sample_rate": 48000, "index": 1}
    video = {"codec_type": "video", "time_base": "1/12288"}

    def ffprobe(_clip, _out, _mode, *args, **_kwargs):
        if "-show_frames" in args:
            return {"frames": [] if "a:0" in args else [{"pts": 0}]}
        return {"streams": [video] if missing == "stream" else [video, audio]}

    actual = inspect_tail.probe_clip
    monkeypatch.setattr(inspect_tail, "ffprobe", ffprobe)
    monkeypatch.setattr(
        inspect_tail, "probe_clip", lambda clip, *args: {"status": "ok"} if clip == source else actual(clip, *args)
    )
    evidence = tmp_path / "evidence"
    monkeypatch.setattr(sys, "argv", ["inspect_tail", str(source), str(candidate), str(evidence)])
    with pytest.raises(SystemExit) as error:
        inspect_tail.main()
    assert error.value.code == 1
    report = json.loads((evidence / "summary.json").read_text())
    assert report["source"]["edit-list-applied"]["status"] == "ok"
    for mode in ("edit-list-applied", "edit-list-ignored"):
        assert report["candidate"][mode]["status"] == "incomplete"
        assert expected in report["candidate"][mode]["reason"]
