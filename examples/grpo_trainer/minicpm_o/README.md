# MiniCPM-o 4.5 streaming duplex GRPO (LoRA, 4×H800 colocated)

Last updated: 12/28/2026.

Streaming full-duplex GRPO over replayed two-track event episodes. See
[the duplex GRPO doc](../../../docs/algo/duplex_grpo.md) for the full design
and [the duplex adaptation guide](../../../docs/contributing/integrating_a_duplex_model.md)
for how the pieces fit a second model; this README covers running it.

## What trains

- **Episodes are real duplex sessions.** Each sample opens a vLLM-Omni session
  with `action_capture: true` and a per-episode seed, feeds the user track at
  the native 1 s cadence, and closes before the weight sync; the engine seals
  the exact sampling-distribution log-probability of every action.
- **Axes**: `pause` (stay silent through the user's intra-utterance silence),
  `turn` (take the floor promptly after the user's utterance ends), and
  `interruption` (yield promptly after the user's interrupting speech
  *begins* — the clip is injected relative to the policy's own speak onset,
  and a policy that was not speaking when it begins, or never spoke, takes
  the floor score; the harness never cancels model output).
- **Loss**: GRPO (`adv_estimator=grpo`, group = `rollout.n=8` episodes per
  segment, `train_batch_size=32`) in its Dr.GRPO form: group advantage
  `R − mean(R)` without std division and a constant token denominator
  (`loss_agg_mode=seq-mean-token-sum-norm`, `loss_scale_factor=128`). The
  policy gradient rides `<|listen|>` / `<|speak|>` / `<|turn_eos|>` /
  `<|chunk_eos|>`; the validity mask is 1 on sampled actions and 0 on
  forced/re-emitted ones; the KL term (β 0.04, `low_var_kl`) sees the full
  response. LoRA r=32 with frozen audio/vision towers.
- **Rewards**: CPU rule rewards on the audio clock (embedding count / 10 per
  second), not the engine's emission timestamps
  (`verl_omni/utils/reward_score/duplex_turn_taking.py`). The scorer also
  emits the trip-wire columns and a per-episode `duplex_episode_failed` flag
  (`verl_omni/utils/duplex/telemetry.py`, `TRIP_WIRE_DEFAULTS`), plus
  `duplex_pacing_corrupted` whenever an engine-injected silent unit landed
  inside the scored window; the trainer aggregates them per step. The agent
  loop drops a pacing-corrupted episode (mask 0, out of its group's baseline);
  the advantage is gated per token to the units overlapping the scored event.

## Prerequisites

1. **A vLLM-Omni build with the duplex action-capture surface** — verl-omni's
   pinned revision provides it (`vllm_omni.protocol.duplex.action_records`
   and `DuplexOmni.collect_action_records`). The rollout fails loudly at
   session open when the installed engine lacks it.
2. **Mined episode parquet** — see
   [the data section of the doc](../../../docs/algo/duplex_grpo.md#data). Build
   it on CPU before any training:

   ```bash
   python tools/duplex/build_episodes.py --manifest manifest.jsonl \
       --output duplex_episodes.parquet \
       --sample-rate-hz 16000 --unit-samples 16000 --tail-silence-s 2.0
   ```

   The three framing flags must equal the adapter's declarations (16 kHz, 1 s
   units). Defaults: 5 % of dialogues held out by `crc32(dialogue_id)` (a
   stable, per-dialogue split), axes balanced to ≈1:1:1 inside each split
   (`--per-axis-cap auto`), pauses mined from 0.6–1.8 s same-speaker
   silences, interrupting clips ≥ 1.5 s. Each row sets `commit=true`.

## Run

From the repository root (every command in this README runs there):

```bash
export MODEL_PATH=/path/to/MiniCPM-o-4_5
export TRAIN_FILE=/path/to/duplex_episodes_train.parquet
export VAL_FILE=/path/to/duplex_episodes_val.parquet
bash examples/grpo_trainer/minicpm_o/duplex_grpo/run_minicpmo_4_5_duplex_grpo_lora_v1.sh
```

Defaults: 4×H800, colocated sync trainer, rollout TP=2, batch 32 segments ×
8 episodes, 160 steps, 16 agent workers at 4 duplex sessions each (the
strategy sizes the engine's session cap to their product, 64). Override any
of them through the environment (`NUM_GPUS`, `NUM_AGENT_WORKERS`,
`DUPLEX_MAX_SESSIONS_PER_WORKER`, `TOTAL_TRAINING_STEPS`, `OUTPUT_DIR`, …)
or trailing Hydra overrides, which the recipe forwards after its own.
Sizing note: a 3–5 s segment contains only ~3–5 listen/speak decisions at the
model's 1 Hz cadence, hence the larger group.

## Evaluation

- Per-axis reward means and the trip-wire columns from the scorer, aggregated
  per training step (the `duplex_episode_failed` share is the degeneracy
  alarm; `reward/duplex_pacing_corrupted` is the pacing drop rate).
- Exit criteria (English duplex non-regression): every axis's val `R_norm`
  moves by at least −0.03 with one axis improving, the trip-wire columns stay
  inside their bands, `actor/kl_loss` stays bounded per step, and a 10–20
  episode transcript spot-check of the dumped replays finds no silence
  collapse or repetitive speech.

## Validation status

CPU-tested at contract level (`tests/utils/duplex/`, `tests/pipelines/`; the
layout's engine mirrors are locked against the pinned vLLM-Omni); the GPU e2e
smoke (`tests/special_e2e/run_minicpmo_duplex_grpo_smoke.sh`, two steps on a
tiny random checkpoint) runs in the `ci-e2e-omni` group. On 4×H800 three
140–160-step runs (460 steps, two seeds, two KL coefficients) completed with
zero engine errors at 105–108 s/step, so the recipe default of 160 steps is
about 5 h. At the default (`kl_loss_coef=0.04`), n=4 validation of step 160
over the 180-episode split gives pause 0.948 / turn 0.786 / interruption
0.969 (base 0.356 / 0.714 / 0.435), turn `took_floor` 0.975, turn replies 88%
of the base length, and 91% of interruptions yielded within 1 s of the clip
(4% finished before it); at `kl_loss_coef=0.02` the turn `took_floor` falls to
0.85 by step 160 on one seed and the turn replies to 69% of the base length by
step 140 on another. `kl_loss_coef=0.04` is validated on one seed. The engine
keeps a sampled listen during user speech. Turn speech scores 0 from 0.3 s to
1 s after the turn end, ramps to −1 at 1 s before it, and falls to −1 at 3 s
after it; never speaking scores −1. Speech on the interruption's onset unit is
scored as a yield. This is PoC scope: capability verification, not SOTA.

### Known gaps

- **Sampling regime.** The recipe samples rollouts at `temperature=1.2 /
  top_p=1.0 / top_k=100`. The validated runs predate the engine commit that
  forwards `top_p` / `top_k` to the sampler, so they effectively sampled at
  the engine's then-hard-coded 0.8 / 20. The current engine honours the
  recipe; the 160-step numbers above were measured under the older regime.
  Re-validate before comparing against them, or pin `top_p=0.8 / top_k=20`
  to reproduce it.
- **Entry gates.** Before a long run, pass the calibration audit
  (`tools/duplex/calibration_audit.py`) and the M0 parity check
  (`tools/duplex/m0_parity_check.py`) over your checkpoints; usage lives in
  `tools/duplex/README.md`.
- **Closed loop.** The user track is replayed, not reactive.
