# Streaming duplex GRPO (MiniCPM-o 4.5)

Last updated: 12/28/2026.

Streaming **full-duplex GRPO** over real duplex sessions: the trainer side of
vLLM-Omni's duplex action capture, consuming every action's log-probability
under the exact distribution the runtime sampled. Goal: capability
verification at PoC scale (one 4×H800 node) — time-aligned trajectory
capture, actor/rollout log-probability parity on streaming actions,
event-driven loss masking, temporal rule rewards, and weight sync between
duplex rollout batches. How to adapt a second duplex model is the
[duplex adaptation guide](../contributing/integrating_a_duplex_model.md).

## Why a duplex rollout is different

A full-duplex model listens and speaks concurrently; turn-taking, pause
retention, and barge-in yielding are the model's own per-second decisions. A
duplex episode therefore cannot be a prompt/response pair: it is a **session**
whose input track is fed at the native cadence while the policy decides per
unit (`<|listen|>` to stay silent; a spoken unit emits its content tokens and
the boundary `<|chunk_eos|>`). Training on those decisions needs three things
the turn-based paths do not have:

1. **Capture** — the engine records every action with the log-probability of
   the model's agreed pre-truncation policy measure, the joint training
   recomputes (for MiniCPM-o: the `chunk_eos` boundary against the raw
   logits' softmax, otherwise a content token from the forbidden-masked,
   temperature-scaled logits at the row's temperature — no repetition penalty
   or top-k/top-p applies, and pre-truncation values are not the filtered
   draws' probabilities), the forcing
   taxonomy (`sampled` / `forced` / `reemit`), input-chunk origins
   (`client` / engine-injected silence), and the derived per-response seed.
   Each record set also carries a scope-level `model` extension (namespaced
   producer provenance, merged across the scope) and, on engines that emit
   it, a `model_actions` column with one namespaced entry per action. The
   replaced draw of a forced action (the mid-turn listen rewrite) rides its
   own entry as `minicpmo_duplex.sampled_token` on such engines, and the
   scope-level extension on engines that do not emit it.
2. **Replay** — the trainer rebuilds the engine's unit-window sequence
   token-for-token and re-derives the audio embeddings from the fed PCM, so
   the actor conditions on exactly what the policy saw.
3. **Sessions, not generates** — the rollout server drives
   `DuplexOmni` sessions (open → paced appends → per-response record draining
   → close), and weight sync is fenced while sessions hold appended data.

## Architecture

```
dataset (mined episodes) ──▶ omni_duplex_agent ──▶ rollout server (DuplexOmni)
                                  │                       │  sessions + capture
                                  │  record sets (wire)   ▼
                                  │               DuplexStrategy.run_duplex_episode
                                  ▼
                     DuplexTrajectory ──▶ adapter.build_duplex_replay (layout + unit mels)
                                  │              │
                                  │              ├──▶ AgentLoopOutput + extra_fields["duplex_replay"]
                                  │              │        (actor: explicit audio_bounds media branch)
                                  │              └──▶ rule rewards / telemetry
```

| Piece | Where | Notes |
| --- | --- | --- |
| Wire contract of `DuplexActionRecordSet` | `verl_omni/utils/duplex/records.py` | The engine's record classes, imported; trainer-owned validation of the record **sets** the engine's unit-level ingest never sees |
| Trajectory assembly | `.../duplex/trajectory.py` | Scopes in order; validity mask (`sampled`→1, `forced`/`reemit`→0); unit decision timeline; the pacing and deadline predicates |
| Replay payload | `.../duplex/replay_payload.py` | The wire form of one episode's replay (`duplex_replay` under `extra_fields`) |
| Unit-window replay | `.../duplex/replay.py` | Model-agnostic collation over a `DuplexReplayLayout`: `<unit>` + the unit's audio placeholders + its action tokens + `</unit>` per record; engine silent units replay as digital silence |
| Episode dataset | `.../duplex/episode_dataset.py` | Parquet episode specs → fed PCM chunks; the spec is the source of truth for framing |
| Event mining | `.../duplex/mining.py` | pause / turn / interruption from word-level timestamps |
| Rule rewards | `verl_omni/utils/reward_score/duplex_turn_taking.py` | Per-axis, timestamp-only, tuned bands: the pause axis scores `−(share of the window the policy spoke through)`, each speaking unit counting the overlap of its audio with the window; the turn axis measures the delay after the user's turn end (full credit from 0.3 s to 1 s, −1 past 3 s). Speech earlier than 0.3 s after the turn end is a graded floor-take: the penalty grows with its depth and reaches −1 at 1 s before the end, so a barge-in 1 s or more before the turn end, or never speaking, scores −1. The engine keeps a sampled listen on a unit marked user speech and ends the turn, so that speech is the policy's barge-in; the rollout opens every session with `allow_speech_interruption: true`, the engine's speech-gated opt-in, and serving a trained checkpoint with the same turn-taking enables the same flag. The interruption axis measures from the interrupting speech onset (full credit within 1 s, −1 past 3 s). Speaking on the onset unit counts as interrupted; a policy that never spoke, or first speaks strictly after the onset, takes −1. Emits the trip-wire columns, `duplex_pause_spoken_share`, `duplex_pause_ungraded` (the pause window overlaps no unit), `duplex_turn_barge_in`, `duplex_pacing_corrupted`, and the per-episode `duplex_episode_failed` flag |
| Trip-wire definitions | `.../duplex/telemetry.py` | The shared threshold set (`TRIP_WIRE_DEFAULTS`), the reward bands, and the timing definitions every consumer calls — `speak_ratio`, `silence_share`, `duplicate_ngram_share`, the onset-anchored `interruption_yield_latency` |
| Model layout | `verl_omni/pipelines/minicpm/duplex_layout.py` | `MiniCPMODuplexLayout`: framing tokens, the session context, the audio geometry, the bundled reference clip, the forbidden set and the streaming mel front end — every model fact the replay consumes |
| Two-stage measure | `.../minicpm/duplex_policy_measure.py` | The engine's pre-truncation joint on trainer logits |
| Rollout adapter | `.../minicpm/duplex_rollout_adapter.py` | `pipeline_mode="duplex"`; `minicpmo_4_5_duplex`; declares the framing to the agent loop and builds the replay |
| Training mixin | `.../minicpm/duplex_training.py` | The explicit-bounds media merge and the `adapt_model_outputs` two-stage hook |
| Session driver | `verl_omni/workers/rollout/vllm/duplex_strategy.py` | Cadence submits next to the engine; per-response draining; close before weight sync; reports the fed-chunk indices bracketing the interrupting speech |
| Agent loop | `verl_omni/agent_loop/omni_duplex_agent_loop.py` | `omni_duplex_agent`; one Ray call per episode; re-anchors interruption episodes onto the unit clock and drops pacing-corrupted episodes (mask 0, out of the group baseline) |
| Advantage gates | `verl_omni/trainer/omni/advantage_gates.py` | `OmniPPOTrainer._compute_advantage` applies two generic agent-loop columns after verl's scoring: `advantage_mask` (per-token policy-gradient gate, the replay's `pg_mask`) and `advantage_exclude` (a dropped episode leaves its GRPO group's baseline and takes advantage 0); reports `advantage/gated_token_share` and `advantage/excluded_sample_share` |
| Episode build | `tools/duplex/build_episodes.py` | Mines a transcripts manifest into the framing-stamped parquet |
| Entry gates | `tools/duplex/calibration_audit.py`, `tools/duplex/m0_parity_check.py` | Standalone: the base policy's per-axis reward sits in a mid band (M1); the actor's log-probabilities match the engine's captured ones on fixed episodes (M0) |
| Evaluation | `tools/duplex/fdb_metrics.py` | Full-Duplex-Bench v1 rule metrics over the env-gated replay dump |
| Recipe | `examples/grpo_trainer/minicpm_o/duplex_grpo/` (README one level up) | GRPO LoRA, 4×H800 colocated |

### The replay layout

The engine's duplex data plane feeds, per unit, `<unit>` + ten bare
audio-embedding placeholders, samples the unit's action tokens (one per
decode step — a spoken unit carries its content tokens and the boundary
`<|chunk_eos|>`), and closes the unit with `</unit>` when the next opens.
The capture ledger folds a unit's decode steps into one record, so the
replay builds exactly one `<unit>` block per ingested unit
(engine-injected silence included) — intra-unit tokens and the re-emitted
terminator never add one. The trainer replay mirrors that layout exactly —
the standard processor rendering (`<|audio_start|> … <|audio_end|>` marker
spans) is a *different* sequence, so duplex batches carry **explicit
`audio_bounds`** from the replay instead of marker-derived ones
(`MiniCPMThinkerAdapter.prepare_model_inputs` takes the duplex branch when
the batch carries the `duplex_replay` payloads; packed batches re-base the
bounds on the position-id resets). The prompt is the session's
system-context prefix; the response is the interleaved unit-window sequence
with mask 1 only at sampled action positions. The payload also carries
**`pg_mask`**, the policy-gradient gate over the response. The window is the
unit's audio interval, reconstructed from its embedding count at the
model's embeddings-per-second — not the engine emission clock, which
compresses when a replica drains queued appends back to back. On pause and
interruption episodes, units whose audio ended before the scored event's
start (`pause_window_s[0]` / `interrupt_speech_onset_s`) are 0, and on pause
episodes so are the units that start after the window closes. A unit whose
audio overlaps the window keeps its decision tokens even when the window
opens inside it; the pause reward measures the same overlap. By default
(`duplex_pg_tokens=control`) only the layout's decision tokens —
`<|listen|>`, `<|speak|>`, `<|turn_eos|>` and `<|chunk_eos|>` — carry the
gradient; `all` restores every sampled action token. A pause window that
overlaps no unit leaves every token gated and is reported as
`duplex_pause_ungraded`. Turn episodes are not window-gated — an early
floor-take is scored on that axis and sits before the turn end.
`duplex_clock_skew` (audio span ÷ emission span) is a monitor. Only the
advantage takes the gate; the KL term rides the full `response_mask`.
`time_s` on each unit stays the emission clock. `duplex_pacing_corrupted`
reads the injected unit's audio-clock start, the same clock as the window.
Unit mels are re-derived through the streaming processor and encoded through
the streaming Whisper encoder with the KV history carried across the
episode's units, exactly as the engine does; the reference block goes
through the offline encoder on both sides.

### Log-probability semantics

One measure on both sides — the two-stage policy's pre-truncation joint:

- **Captured logprobs** ride the replay payload (`extra_fields["duplex_replay"]`)
  as the parity/audit channel. They are the two-stage policy's
  pre-truncation joint, not a plain softmax: `log P(chunk_eos)` on the raw
  softmax for a boundary hit, and `log(1 − P) + log_softmax(mask(z) / T)[a]`
  for a content token, with the forbidden set `tts_pad + bad_token_ids +
  chunk_eos` masked out of stage 2.
- **Training logprobs** — `old_log_probs` (the ratio and the reference KL),
  the update forward's `log_probs`, and `ref_log_prob` — are recomputed by
  verl's actor forwards over the replayed sequence (`loss_mode=vanilla`, no
  `rollout_correction.bypass_mode`) under that same joint
  (`verl_omni/pipelines/minicpm/duplex_policy_measure.py`), at every
  response position the mask keeps: forbidden set masked out of stage 2,
  boundary rows `log P(chunk_eos)` on the raw softmax, content rows
  `log(1 − P) + log_softmax(mask(z) / T)[a]`, greedy rows at `T = 1`.
  Positions with mask 0 keep verl's full-vocabulary value. The gradient
  follows the measure: the stage-2 term has exactly zero gradient on the
  forbidden logits, the stage-0 term depends on every logit (it is a raw
  softmax) and moves the content logits only through their aggregate mass
  `1 − P` — the relative log-odds among content tokens come from stage 2
  alone. The dispatch is the `adapt_model_outputs` hook on
  `OmniFSDPEngine`; the MiniCPM-o duplex mixin is its only exerciser, and
  every other adapter takes verl's output unchanged. The rollout never
  exports its captured values as a log-probability column, so verl's
  `rollout_log_probs` channel stays empty and rollout-correction has nothing
  to engage on.

The objective is Dr.GRPO-style: the group advantage is `R − mean(R)` over the
`rollout.n=8` episodes of a segment without the std division (binary,
1 Hz-quantized rewards produce near-tied groups whose std-normalized
advantages are amplified by √G), the per-token losses aggregate under a
constant denominator (`loss_agg_mode=seq-mean-token-sum-norm` with
`loss_scale_factor=128`, sized to the realized response), and the KL term
(`low_var_kl`, β 0.04) rides the full response mask against the starting
checkpoint. A pacing-corrupted (dropped) episode leaves the baseline: each
group's mean runs over its clean episodes only (the clean rows are rescored
through verl's GRPO estimator on that sub-batch) and the dropped episode's
advantage is 0. The per-token `pg_mask` gate scales the advantage after that.

### Choosing the KL coefficient

The KL coefficient is the only knob that keeps the policy from buying
pause-axis reward with silence on the other two axes. `β = 0.01` drifts into
silence and breaks `took_floor`; `β = 0.05` caps the pause gain. The earlier
default `β = 0.02` converges fastest but drifts the same way one horizon
later: on one seed the turn `took_floor` falls from 0.96 at step 140 to 0.85
at step 160 (the same nine turn episodes stay silent in every validation
draw), and a second seed reaches the drift by step 140 (`took_floor` 0.92,
turn replies 69% of the base length, 15% of interruptions answered by
finishing before the clip — a policy that stops before the clip arrives
scores a yield latency of 0, which the reward cannot tell from yielding).
`β = 0.04` keeps `took_floor` at or above 0.95 through step 160 at 88% of
the base turn length, with 91% of interruptions yielded within 1 s of the
clip and 4% finished before it, for a turn `R_norm` about 0.04–0.08 lower
and a residual 2% barge-in. The default is therefore `β = 0.04` over the
full 160 steps; the stronger anchor converges more slowly (at step 140 its
interruption `R_norm` is still 0.75), so the horizon is not shortened.

Evaluation boundaries, stated as measured: n=4 validation means (720
rollouts per policy) over the 180-episode split; `β = 0.04` is validated on
one seed, `β = 0.02` on two; the LLM-as-judge comparison (Qwen3.8-27B,
blind pairwise) covers the spoken axes only, since silence is optimal on
pause; the Thinker→Talker audio check is a non-streaming compatibility
sanity check through the stock chat path (alignment WER 0.000 vs 0.009 for
the base), not a test of the duplex-layout hidden states; general spoken QA
(VoiceBench OpenBookQA + MMSU, 955 items) is preserved within ±1 point.

## Data

Single PoC corpus: `kyutai/DailyTalkContiguous` (stereo two-track,
word-level timestamps). Mining (pure timestamp arithmetic, CPU):

- **pause** — same-speaker silences of 0.6–1.8 s (window: 2 s lead + tail);
- **turn** — the tail of each user utterance ≥ 1 s (3 s lead, 2 s tail);
- **interruption** — a user utterance ≥ 1.5 s that overlaps a model utterance,
  and whose window opens on the previous user utterance (3 s before that
  utterance ends) so the policy hears a completed turn before the clip. A
  first utterance has no predecessor and is not mined. The dataset feeds that
  lead-in, drops the corpus gap, then keeps feeding silence at the cadence
  until the policy speaks, and injects the clip 0.6 s after that onset. The
  engine emits the floor-take only after that unit's audio is appended. The
  live end anchor is the end of the clip's last speech chunk. On DailyTalk the
  lead-in requirement leaves 80 interruption episodes in val, so evaluation
  scores the whole split. The *live* overlap can still differ across the group.

Episodes are bounded (≤ 8 s mined windows; the session horizon caps the
tail). At the model's 1 Hz decision cadence a 3–5 s segment holds ~3–5
decisions, hence `rollout.n=8` groups at `train_batch_size=32` (256
episodes/step).

Build the parquet on CPU, before any training:

```bash
python tools/duplex/build_episodes.py --manifest manifest.jsonl \
    --output duplex_episodes.parquet \
    --sample-rate-hz 16000 --unit-samples 16000 --tail-silence-s 2.0
```

The manifest is one JSON line per dialogue (`dialogue_id`, `data_source`, the
user track's mono `user_audio`, `user_words`, `model_words`). The three
framing flags stamp every episode with the session's audio clock: the stream
rate and the unit's PCM samples must equal the rollout adapter's
declarations. Defaults: the val split holds 5 % of dialogues by
`crc32(dialogue_id)` (stable, by dialogue so none straddles the split) and
`--per-axis-cap auto` caps every axis to the smallest one inside each split,
so train and val are both ≈1:1:1. The pause band is `--min-pause-s 0.6` to
`--max-pause-s 1.8`, the interrupting clip at least `--min-interrupt-s 1.5`,
and every row carries its `commit=true`: the dataset reads it and the driver
commits only when it is true. A lead-in that would start before the track is
clamped to 0, and event anchors stay relative to that clamped window.

Then run the two entry gates (`tools/duplex/README.md`), each against the
unmodified starting checkpoint over the mined parquet: the calibration audit
requires every axis's normalized mean reward inside `[0.30, 0.80]` — a
floored axis means the event construction or reward band is misaligned with
the checkpoint, a saturated one leaves the group no variance — and the M0
parity check replays fixed episodes (a barge-in included) through the
trainer-side model and requires the listen/speak/turn-eos joint within
0.05 nats of the capture — `chunk_eos` and text-token residuals are
reported but diagnostic only, they do not gate (the strict tier adds the
full-vocabulary KL over an engine raw-logit dump). Re-run both after a
vLLM-Omni pin bump: the dense replay reconstructs what the engine
conditioned on, which an engine change can move.

## Validation

1. **In-loop trip-wires**: the rule scorer emits `duplex_speak_ratio`,
   `duplex_silence_share`, and `duplex_duplicate_ngram_share` per episode
   plus `duplex_episode_failed` = 1 when any `telemetry.TRIP_WIRE_DEFAULTS`
   threshold breaches (duplicate 3-gram share ≤ 0.4, silence share inside
   0.2–0.9, speak ratio inside 0.05–0.8 — rule-reward degeneracy is the
   documented failure mode of duplex RL). The trainer aggregates every
   numeric reward-extra column per step (means with NaN-skip; `inf` latencies
   surface as `<key>_never_share`). The same loop drops an episode whose
   scored window an engine-injected silent unit landed in (pacing corrupted)
   onto a mask-0 output flagged `duplex_pacing_corrupted` = 1 — the per-step
   mean is the drop rate — out of its group's baseline with advantage 0
   (`advantage/excluded_sample_share`, `advantage/gated_token_share`). A
   drive that fails before any response exists returns the same mask-0 shape
   with one placeholder token and reward −1.
2. **Exit criteria** (English duplex non-regression against the base
   checkpoint): every axis's validation normalized mean reward (`R_norm`,
   the per-axis mean over its band on the val episodes) moves by
   `Δ R_norm ≥ −0.03` with at least one axis improving; the trip-wire
   columns stay inside their bands; the per-step policy KL on the action
   tokens (verl's `actor/kl_loss`) stays bounded; and a 10–20-episode
   transcript spot-check of dumped replays after the run finds no silence
   collapse or repetitive speech.
3. **GPU smoke**: `tests/special_e2e/run_minicpmo_duplex_grpo_smoke.sh` runs
   the recipe for two steps on a tiny random checkpoint over synthetic
   episodes and asserts the step count and the reward, advantage and KL
   columns on the train log; it rides the `ci-e2e-omni` group.

On 4×H800 with the stage-0 fixes (the runner table sized to the session
capacity, parked sessions releasing their slots, CUDA graphs inside the
actor's memory budget) three full runs — 160 steps at `β = 0.02`, 140 steps
at `β = 0.02` on a second seed, 160 steps at `β = 0.04` — completed 460
steps with zero engine errors, zero capture re-drives and zero failed-twice
groups at 105–108 s/step, so the recipe default of 160 steps is about 5 h
plus about 1.5 min per validation pass. These runs predate the engine commit that forwards
`top_p` / `top_k` to the sampler, so they effectively sampled at the engine's then-hard-coded
`top_p=0.8 / top_k=20`; the recipe now pins `top_p=1.0 / top_k=100`. Re-validate before
comparing against these numbers, or pin `top_p=0.8 / top_k=20` to reproduce them. Override `TOTAL_TRAINING_STEPS` per
launch. Use the balanced parquet (`--per-axis-cap auto`).

An earlier two-step run's calibration (pause 0.367, turn 0.098,
interruption 0.000) used a turn score that saturated at −1 for any speech
before the turn end and an interruption score that saturated when the first
speak fell on the onset unit; both are graded now.

The rollout strategy sizes `duplex_session.max_sessions` to
`engine_kwargs.vllm_omni.duplex_session.max_sessions_per_worker` times
`rollout.agent.num_workers` (the recipe sets 4 × 16 = 64), so a burst of
opens is not refused while earlier sessions are still closing.
`VERL_OMNI_DUPLEX_MAX_SESSIONS` remains the cap the standalone deploy
writer (`tools/duplex/deploy_config.py`) uses. The reward manager is verl's registered `naive`
(`reward.reward_manager.source=register`). An interruption episode waits for
the first speak for at most its feed plus tail. The generated deploy raises
the per-session output budget above the realtime default, so a long spoken
episode is not closed for backpressure.

CPU tests cover the whole contract surface (`tests/utils/duplex/`, the
strategy / agent-loop / adapter / layout suites, and the standalone tools
under `tests/tools/duplex/`); the MiniCPM-o layout's
engine mirrors — the default instructions, the audio-token arithmetic, the
forbidden-set composition — are locked against the installed vLLM-Omni.

## Weight sync and the vLLM-Omni pin

Every session the driver opens is closed before the episode returns, so the
engine's weight-sync fence is a backstop, not the mechanism. The engine
surface this consumes ships with verl-omni's pinned vLLM-Omni: on an engine
without action capture the session open is refused (`action_capture_unsupported`)
and the loop surfaces the error.

## Scope and future work

PoC scope: audio-only episodes, replay (no closed-loop user), rule rewards,
GRPO. Future work on the same trajectory contract: duplex DPO, streaming
duplex OPD, LLM-judge rewards, backchannel axis, vision-in-episodes,
long-lived sessions across weight sync, scale-up corpora.
