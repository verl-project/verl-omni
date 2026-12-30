# MAGI-2 Stage 3 Phase 0 media recipe

This standalone CPU recipe establishes the media baseline for [Stage 3](https://github.com/verl-project/verl-omni/issues/1238). It uses FFmpeg bicubic scaling from 1280×720 to 1920×1080 and streams the input AAC audio into the resulting MP4. It checks a short 24 fps clip with square pixels, one video stream and one stereo AAC stream.

Use Python 3.10 or later and matching FFmpeg and ffprobe builds. FFmpeg needs `libx264` and the `setts` bitstream filter. The synthetic smoke also needs the AAC encoder and the `testsrc2` and `aevalsrc` input filters. The fixed fixture was qualified with FFmpeg and ffprobe 6.1.1-3ubuntu5.

## Scale and verify a clip

From the repository root, use an existing output directory and a new filename.

```sh
python3 tools/magi2_phase0/stage3_phase0.py input-720p.mp4 output-1080p.mp4
python3 tools/magi2_phase0/stage3_phase0.py input-720p.mp4 candidate-1080p.mp4 --verify-only
```

The recipe checks dimensions, frame count, frame timestamps, AAC packet identity, decoded stereo PCM, and the audio/video start and end offsets. The output path is created after verification passes. To retain a rejected muxed candidate for diagnosis, pass `--failure-dir` with a new private directory.

For the fixed regression clip, the source MP4 gives its final AAC packet a 16-tick duration at 48 kHz. The default demuxer exposes a 1,024-tick duration for the same packet. Copying that duration into the new container extended its audio edit list by 21 ms and was rejected by the original verifier. The recipe restores the source packet duration when the raw and edited input packet timelines can be paired. It preserves packet payloads, other packet durations and the original timestamp checks.

## Run the synthetic checks

```sh
tool=tools/magi2_phase0
work="$(mktemp -d)"
bash "$tool/smoke.sh" "$work/smoke"
```

The smoke generates a one-second moving pattern and stereo diagnostic pulses. It checks the 24-frame positive and five rejected controls covering missing audio, re-encoded audio, delayed audio, a missing video frame, and a video PTS gap. It records the result and diagnostics under the new work directory.

For the fixed fixture on the qualified FFmpeg build, the following replay checks the source AAC tail and edit-list entries before proceeding to the five controls.

```sh
bash "$tool/smoke.sh" "$work/exact" "$work/smoke/input.mp4" "$tool/check_timeline.py"
```

The exact check binds the 43 AAC packets, the 16-tick tail, the 4,976-tick empty edit, the 43,024-tick media edit, the 1.000 s edit-list endpoint, and the expected PCM digest. It retains the demuxer trace with and without edit-list processing.

The 24 fps contract comes from this synthetic clip. Qualification on a decoded MAGI-2 sample and a named learned upscaler is a follow-up. The media checks cover the saved timeline and AAC passthrough.
