# MAGI-2 Stage 3 Phase 0 media recipe

This standalone CPU recipe establishes the media baseline for [Stage 3](https://github.com/verl-project/verl-omni/issues/1238). It uses FFmpeg bicubic scaling from 1280×720 to 1920×1080 and streams the input AAC audio into the resulting MP4. It accepts 2–750 presented frames at a constant 12.5, 24 or 25 fps, with square pixels, one video stream and one stereo AAC stream.

Use Python 3.10 or later and matching FFmpeg and ffprobe builds. FFmpeg needs `libx264` and the `setts` bitstream filter. The synthetic smoke also needs the AAC encoder and the `testsrc2` and `aevalsrc` input filters. The fixed fixture was qualified with FFmpeg and ffprobe 6.1.1-3ubuntu5.

## Scale and verify a clip

From the repository root, use an existing output directory and a new filename.

```sh
python3 tools/media_validation/stage3_phase0.py input-720p.mp4 output-1080p.mp4
python3 tools/media_validation/stage3_phase0.py input-720p.mp4 candidate-1080p.mp4 --verify-only
```

The recipe checks dimensions, frame count, frame timestamps, AAC packet identity, decoded stereo PCM, and the audio/video start and end offsets. Both commands verify the raw AAC timing as well as playback with the edit list applied. The audio and video clocks must support a combined timing tolerance of at most 1 ms. The video track uses an integer timescale, and remuxing derives the MP4 movie timescale from the input AAC sample rate.

The output path is created after verification passes. To retain a rejected muxed candidate for diagnosis, pass `--failure-dir` with a new private directory when transcoding. That directory may be on a separate filesystem.

For the fixed regression clip, the source MP4 gives its final AAC packet a 16-tick duration at 48 kHz. The default demuxer exposes a 1,024-tick duration for the same packet. Copying that duration into the new container extended its audio edit list by 21 ms and was rejected by the original verifier. The recipe restores the source packet duration when the raw and edited input packet timelines can be paired. It preserves packet payloads, other packet durations and the original timestamp checks.

When FFmpeg presents a shortened raw AAC tail as a longer packet and the source has first-packet priming, a leading empty edit followed by a unit-rate media edit can also be preserved. The recipe restores the two entries only if the output ticks represent them exactly and the muxer moved exactly the priming duration from the empty edit into the media edit. The encoded AAC packets remain stream-copied.

## Run the synthetic checks

```sh
tool=tools/media_validation
work="$(mktemp -d)"
bash "$tool/smoke.sh" "$work/smoke"
```

The smoke generates a one-second 24 fps moving pattern and stereo diagnostic pulses. Its negative controls cover missing audio, re-encoded audio, delayed audio, a missing video frame, a video PTS gap, and an expanded AAC tail. It also checks that the rejected muxed file is copied to the diagnostic directory. The report and diagnostic artifacts go under the new work directory.

To compare raw AAC timing and edit lists as part of the smoke, pass the fixture and checker explicitly.

```sh
bash "$tool/smoke.sh" "$work/exact" "$work/smoke/input.mp4" "$tool/check_timeline.py"
```

The checker compares the source and candidate audio edit rows, raw AAC tail, effective track offsets, packet counts, and PCM digests. It reads the audio stream index and time bases separately for each file. A changed movie timescale permits at most one destination movie tick of edit-boundary rounding, capped at 1 ms. The collector records why it could not complete a view, such as a missing audio stream.

The smoke uses a synthetic fixture. A decoded MAGI-2 sample and a named learned upscaler remain to be qualified.
