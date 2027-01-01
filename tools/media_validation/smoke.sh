#!/usr/bin/env bash
set -euo pipefail

recipe="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/stage3_phase0.py"
if (( $# < 1 || $# > 3 )); then
    printf 'usage: %s OUTPUT_DIR [SYNTHETIC_INPUT [TIMELINE_CHECKER]]\n' "$0" >&2
    exit 2
fi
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

if [[ -n "${3:-}" ]]; then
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

raw_tail="$("$python_bin" - "$out/upscaled.mp4" <<'PY'
import json
import subprocess
import sys
from fractions import Fraction

info = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-of", "json", "-ignore_editlist", "1", "-select_streams", "a:0",
    "-show_streams", "-show_packets", sys.argv[1],
]))
if Fraction(info["streams"][0]["time_base"]) != Fraction(1, 48000):
    raise SystemExit("AAC expansion control requires a 48 kHz synthetic clip")
packets = info["packets"]
print(len(packets) - 1, int(packets[-1]["duration"]) + 1008)
PY
)"
read -r last_audio_packet extended_tail <<< "$raw_tail"
encode -copyts -i "$out/upscaled.mp4" -map 0:v:0 -map 0:a:0 -c copy \
    -bsf:a "setts=pts=PTS:dts=DTS:duration=if(eq(N\\,$last_audio_packet)\\,$extended_tail\\,DURATION)" \
    -movie_timescale 48000 -use_editlist 1 -avoid_negative_ts disabled "$out/expanded-aac-tail.mp4"
"$python_bin" - "$out/upscaled.mp4" "$out/expanded-aac-tail.mp4" <<'PY'
import json
import subprocess
import sys
from fractions import Fraction

def end_offset(path):
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_streams", path,
    ]))["streams"]
    ends = {
        s["codec_type"]: (int(s["start_pts"]) + int(s["duration_ts"])) * Fraction(s["time_base"])
        for s in streams
    }
    return ends["audio"] - ends["video"]

if end_offset(sys.argv[2]) - end_offset(sys.argv[1]) != Fraction(21, 1000):
    raise SystemExit("invalid AAC expansion control: expected a 21 ms A/V end-offset change")
PY
reject expanded-aac-tail 'AAC packet [0-9]+ duration|A/V end offset|raw AAC timing changed'

mkdir -- "$out/capture-bin"
cat > "$out/capture-bin/ffmpeg" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
case "${!#}" in
    */.stage3-*/candidate.mp4) cp -- "$REJECTED_FIXTURE" "${!#}" ;;
    *) exec "$REAL_FFMPEG" "$@" ;;
esac
SH
chmod u+x -- "$out/capture-bin/ffmpeg"
# Inject the known-bad muxed file at the encoder boundary to exercise failure retention.
if REAL_FFMPEG="$(command -v ffmpeg)" REJECTED_FIXTURE="$out/expanded-aac-tail.mp4" \
    PATH="$out/capture-bin:$PATH" "$python_bin" "$recipe" "$out/input.mp4" "$out/rejected-output.mp4" \
    --failure-dir "$out/rejected-candidate" > "$out/failure-capture.stdout" 2> "$out/failure-capture.stderr"; then
    printf 'unexpected success of failure capture control\n' >&2
    exit 1
fi
grep -Eq 'AAC packet [0-9]+ duration|A/V end offset|raw AAC timing changed' "$out/failure-capture.stderr"
test ! -e "$out/rejected-output.mp4"
cmp -- "$out/expanded-aac-tail.mp4" "$out/rejected-candidate/candidate.mp4"
