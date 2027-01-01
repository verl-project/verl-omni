# Duplex episode tools

Standalone tools for the streaming-duplex training stack. They run from the
repository root with the training environment installed; `build_episodes.py`
and `fdb_metrics.py` need no GPU, the two gates do.

| Tool | What it does |
| --- | --- |
| `build_episodes.py` | Mines a two-track conversation corpus into the episode parquet `DuplexEpisodeDataset` reads, stamping every episode with the session's audio framing. |
| `calibration_audit.py` | Entry gate: rolls the unmodified checkpoint over the mined event set and audits each axis's normalized reward against a mid band. |
| `m0_parity_check.py` | Entry gate: replays fixed episodes through the trainer-side model and compares the actor's log-probabilities with the engine's captured ones. |
| `fdb_metrics.py` | Evaluation: Full-Duplex-Bench v1 rule metrics over a dumped replay file. |
| `deploy_config.py` | The gates' shared plumbing: the single-stage duplex deploy config, the standalone engine and session driver. Not a CLI. |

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

## The two gates

Both gates roll real duplex sessions through the same `DuplexStrategy` driver
the trainer uses, against a standalone `DuplexOmni` engine they boot
themselves, and both exit non-zero when their gate fails. They take the same
model, episode and engine arguments:

```bash
--model <checkpoint>            # the unmodified starting checkpoint
--episodes <parquet>            # from build_episodes.py
--pipeline-name <key>           # the rollout adapter's registry key, e.g. minicpmo_4_5_duplex
[--output <report.json>]        # default: duplex_calibration.json / duplex_m0_parity.json
[--deploy-config <path>]        # default: next to --output, <stem>.deploy.yaml
[--tensor-parallel-size 1] [--gpu-memory-utilization 0.6]
[--stage-init-timeout 1800]     # env VERL_OMNI_DUPLEX_STAGE_INIT_TIMEOUT overrides it
[--temperature 0.7] [--top-p P] [--top-k K]
```

`--pipeline-name` is the `engine_kwargs.vllm_omni.pipeline_name` a recipe
sets; the gates resolve the adapter through the registry (`verl_omni.pipelines`
registers every model's adapter on import), so a gate never names a model. The
sampling flags must match the training recipe's regime: the audit measures the
base policy as the trainer will sample it (`--top-p` / `--top-k` unset keep the
engine plugin's defaults).

### Calibration audit

Before any gradient step, the base policy's per-axis reward must sit in a mid
band: an axis that floors means the event construction or the reward band is
misaligned with the checkpoint; one that saturates leaves the group no
variance to learn from. The audit rolls the first `--num-episodes` (default
48) episodes, scores each with the rule reward, and audits every axis's
`(mean − min) / (max − min)` against `[--min-mean-ratio, --max-mean-ratio]`
(defaults `0.30` / `0.80`; the rule rewards live in `[−1, 0]`). An axis with
fewer than 8 episodes, or an empty rollout, fails closed.

```bash
python tools/duplex/calibration_audit.py \
    --model /path/to/checkpoint --episodes episodes_train.parquet \
    --pipeline-name minicpmo_4_5_duplex --output calibration.json \
    --temperature 1.2 --top-p 1.0 --top-k 100
```

Pass the training recipe's sampling regime (`temperature 1.2 / top_p 1.0 /
top_k 100` for the shipped recipe; the defaults are the validation regime,
`0.7` and the engine's `top_p`/`top_k`): the audit measures the policy the
first training step will sample from.

The report carries, per axis, `num_samples`, `mean`, `normalized_mean`,
`passed` and — on a failure — the breached side in `reason`, plus
`overall_pass`. Exit 0 when every axis passes, 1 otherwise. Episodes whose
scored window an engine-injected silent unit landed in (pacing-corrupted;
in training the loop drops them onto a degenerate output) are audited with
their real replay, unflagged — the audit measures the policy, not the drop.

### M0 parity check

The trainer must score the same sequence the engine ran. The check rolls
fixed episodes under per-episode seeds (each twice, so `deterministic` is
verified), replays every capture through the trainer-side model forward and
compares each sampled action's captured log-probability with the two-stage
joint recomputed on the actor logits. It passes when, on every episode:

- the stable decision-token joint (`listen` / `speak` / `turn_eos`) stays
  within `--max-abs-nats` (default `0.05`) and its mean within
  `--mean-abs-nats` (default `0.01`), with at least one decision row;
- every forced or re-emitted action maps to mask 0 (`mask_taxonomy_ok`);
- with `--require-barge-in`, at least one `truncated_interruption` episode was
  checked (`--max-episodes`, default 64, bounds the search);
- with `--raw-logits-dir <dir>`, every dumped engine row's untempered KL
  against the actor stays under `--max-kl-nats` (default `0.01`); the strict
  tier is off without a dump; with `--raw-logits-dir` given, a dump that is
  missing or still empty after the rolls fails the gate, and `--require-kl`
  additionally refuses to roll when no dump directory is given.

`chunk_eos` (`log p0`) and text-token residuals are reported
(`chunk_eos_max_abs_delta`, `text_max_abs_delta`) and do not gate; so is the
per-unit streaming-vs-offline audio-embedding gap (`audio_embedding_parity`).
`--episode-ids a,b,c` rolls that set instead of the first `--num-episodes`.

```bash
python tools/duplex/m0_parity_check.py \
    --model /path/to/checkpoint --episodes episodes_train.parquet \
    --pipeline-name minicpmo_4_5_duplex --require-barge-in
```

The strict-KL flags are optional and need an engine build that emits raw-logit dumps (into
`VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR`):

```bash
python tools/duplex/m0_parity_check.py \
    --model /path/to/checkpoint --episodes episodes_train.parquet \
    --pipeline-name minicpmo_4_5_duplex --raw-logits-dir /path/to/raw_logits --require-kl
```

This is the MiniCPM-o 4.5 reference's gate: the trainer-side forward, the
two-stage measure and the embedding diagnostic are that model's own; the
engine side is registry-driven.

## Full-Duplex-Bench rule metrics

Set `VERL_OMNI_DUPLEX_REPLAY_DUMP_DIR=<dir>` on a training run and the agent
loop appends each trainable episode's replay payload to `<dir>/duplex_replay.jsonl` —
failed, pacing-corrupted and degenerate episodes return before the dump, so the
counts and rates below exclude them and are not a complete evaluation population.
Offline, over one or more dumps:

```bash
python tools/duplex/fdb_metrics.py <dir>/duplex_replay.jsonl [...]
```

One JSON block per dump: `fdb/pause_violation_rate`, `fdb/turn_taking_rate`,
`fdb/turn_latency_s_median`, `fdb/yield_rate`, `fdb/yield_latency_s_median`
and the per-axis episode counts (`fdb/*_episodes`); a rate over no episodes
is omitted. Latencies are medians over the episodes that took the turn /
yielded; an episode that never did counts against the rate, not the median.
