# Duplex episode tools

Standalone CPU tools for the streaming-duplex training stack. They run from
the repository root with the training environment installed; none needs a
GPU.

| Tool | What it does |
| --- | --- |
| `build_episodes.py` | Mines a two-track conversation corpus into the episode parquet `DuplexEpisodeDataset` reads, stamping every episode with the session's audio framing. |

## Build the episode parquet

Write a JSONL manifest with one dialogue per line. Times are seconds into
each track; `user_audio` must already be the user channel as a mono file.

One physical JSONL line per dialogue (the example wraps only for display):

```json
{"dialogue_id": "dt-0001", "data_source": "my-corpus", "user_audio": "/data/my-corpus/user/dt-0001.wav", "user_words": [{"text": "hello", "start_s": 0.5, "end_s": 1.0}, {"text": "there", "start_s": 1.0, "end_s": 1.5}, {"text": "look", "start_s": 1.5, "end_s": 2.0}, {"text": "at", "start_s": 2.0, "end_s": 2.6}, {"text": "this", "start_s": 3.4, "end_s": 4.0}, {"text": "diagram", "start_s": 4.0, "end_s": 4.4}, {"text": "yeah", "start_s": 6.0, "end_s": 6.5}, {"text": "I", "start_s": 6.5, "end_s": 7.0}, {"text": "see", "start_s": 7.0, "end_s": 7.5}, {"text": "it", "start_s": 7.5, "end_s": 8.0}], "model_words": [{"text": "sure", "start_s": 6.5, "end_s": 7.5}]}
```

The example mines under the default thresholds: a 0.8 s intra-utterance pause
(the 2.6 s -> 3.4 s silence), a floor-taking turn where the first utterance
ends at 4.4 s, and an interruption when the second utterance overlaps the
model's speech.

Then mine it:

```bash
python tools/duplex/build_episodes.py \
    --manifest manifest.jsonl \
    --output episodes.parquet \
    --sample-rate-hz 16000 \
    --unit-samples 16000 \
    --tail-silence-s 2.0
```

`--sample-rate-hz` and `--unit-samples` are required and must equal what the
model's rollout adapter declares (`duplex_sample_rate_hz` /
`duplex_unit_samples`): the duplex agent loop validates every episode's
framing against the adapter and refuses a mismatch. `--tail-silence-s`
(default `2.0`) is the silence fed after the user's audio before the episode
closes. `data_source` is required on every dialogue; the dataset prefixes its
per-axis tag with it (`<corpus>-duplex-<axis>`) so validation metrics split
per axis.

The output is two parquets beside `--output`, `<stem>_train.parquet` and
`<stem>_val.parquet`, split by dialogue on `crc32(dialogue_id)` (stable
across processes; `--val-fraction`, default `0.05`). `--per-axis-cap auto`
(default) balances pause / turn / interruption to the smallest axis inside
each split. Mining thresholds (`--min-pause-s`, `--max-pause-s`,
`--min-interrupt-s`, `--inject-delay-s`, `--interruption-lead-s`) and
`--max-episodes` / `--seed` are optional. The command prints a JSON summary
of both splits and exits non-zero when the manifest mines nothing.

Select the dataset from the run config:

```bash
data.custom_cls.path=verl_omni/utils/duplex/episode_dataset.py
data.custom_cls.name=DuplexEpisodeDataset
```

The dataset refuses a parquet whose rows lack the framing fields or a
`data_source`; rebuild it with this tool.

