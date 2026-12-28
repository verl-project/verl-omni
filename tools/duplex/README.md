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

```json
{"dialogue_id": "dt-0001",
 "data_source": "my-corpus",
 "user_audio": "/data/my-corpus/user/dt-0001.wav",
 "user_words": [{"text": "hello", "start_s": 0.52, "end_s": 0.91}],
 "model_words": [{"text": "hi", "start_s": 1.20, "end_s": 1.45}]}
```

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

