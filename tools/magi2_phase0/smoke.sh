#!/usr/bin/env bash
set -euo pipefail

recipe="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/stage3_phase0.py"
out="${1:?provide a new output directory}"
python_bin="${PYTHON:-python3}"
mkdir -- "$out"

encode() {
    ffmpeg -v error -nostdin -filter_threads 2 -filter_complex_threads 2 "$@"
}

if [[ $# -ge 2 ]]; then
    cp -- "$2" "$out/input.mp4"
else
    # A moving test pattern and short diagnostic pulses on two channels.
    tone='aevalsrc=0.2*sin(2*PI*440*t)*lt(mod(t\,0.25)\,0.02)|0.2*sin(2*PI*660*t)*lt(mod(t\,0.25)\,0.02):s=48000:d=0.875'
    encode -f lavfi -i 'testsrc2=size=1280x720:rate=24:duration=1' \
        -itsoffset 0.125 -f lavfi -i "$tone" -map 0:v:0 -map 1:a:0 \
        -c:v libx264 -threads:v 2 -preset ultrafast -pix_fmt yuv420p \
        -c:a aac -movie_timescale 48000 -avoid_negative_ts disabled "$out/input.mp4"
fi
"$python_bin" "$recipe" "$out/input.mp4" "$out/upscaled.mp4" \
    --failure-dir "$out/failure" > "$out/valid.json"

"$python_bin" - "$out/valid.json" <<'PY'
import json
from fractions import Fraction
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
if report["video_frames"] != 24 or report["relative_video_pts_seconds"][-1] != "23/24":
    raise SystemExit("unexpected fixture frame count or PTS")
if Fraction(report["output_av_start_offset_seconds"]) <= 0 or report["audio_packets"] <= 0:
    raise SystemExit("fixture must exercise an intentionally positive audio start offset")
PY

if [[ $# -eq 3 ]]; then
    "$python_bin" "$3" "$out/input.mp4" "$out/upscaled.mp4" "$out/timeline"
fi

reject() {
    local name="$1"
    local diagnostics="$2"
    if "$python_bin" "$recipe" "$out/input.mp4" "$out/$name.mp4" --verify-only \
        > "$out/$name.stdout" 2> "$out/$name.stderr"; then
        printf 'unexpected acceptance: %s\n' "$name" >&2
        return 1
    fi
    grep -Eq "$diagnostics" "$out/$name.stderr"
    printf 'expected rejection: %s\n' "$name"
}

encode -i "$out/upscaled.mp4" -map 0:v:0 -c copy "$out/no-audio.mp4"
reject no-audio 'expected one video and one audio stream'

encode -copyts -i "$out/upscaled.mp4" -map 0:v:0 -map 0:a:0 -c:v copy \
    -c:a aac -b:a 64k -movie_timescale 48000 "$out/reencoded-audio.mp4"
reject reencoded-audio 'AAC packet payload|AAC extradata_hash|decoded stereo PCM'

encode -copyts -i "$out/upscaled.mp4" -itsoffset 0.125 -i "$out/upscaled.mp4" \
    -map 0:v:0 -map 1:a:0 -c copy -movie_timescale 48000 -avoid_negative_ts disabled \
    "$out/delayed-audio.mp4"
reject delayed-audio 'AAC packet [0-9]+ (pts|dts)|A/V start offset'

encode -i "$out/upscaled.mp4" -map 0:v:0 -map 0:a:0 -c copy -frames:v 23 \
    "$out/missing-frame.mp4"
reject missing-frame 'presented video frame count changed|video end'

encode -i "$out/upscaled.mp4" -map 0:v:0 -map 0:a:0 -c:a copy \
    -vf "setpts='if(gte(N,12),PTS+0.125/TB,PTS)'" -fps_mode passthrough \
    -c:v libx264 -threads:v 2 -preset ultrafast "$out/pts-gap.mp4"
reject pts-gap 'video timestamp at frame'
