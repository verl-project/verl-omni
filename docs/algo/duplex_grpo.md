# Streaming duplex GRPO (MiniCPM-o 4.5)

Last updated: 12/04/2026.

Streaming **full-duplex GRPO** over real duplex sessions — the trainer side of
[RFC #905](https://github.com/verl-project/verl-omni/issues/905), consuming
the duplex action-capture and policy log-probability surface of
[vllm-omni #10627](https://github.com/vllm-project/vllm-omni/pull/10627).
Goal: capability verification at PoC scale (one 4×H800 node) — time-aligned
trajectory capture, actor/rollout log-probability parity on streaming
actions, event-driven loss masking, temporal rule rewards, and weight sync
between duplex rollout batches.

## Why a duplex rollout is different

A full-duplex model listens and speaks concurrently; turn-taking, pause
retention, and barge-in yielding are the model's own per-second decisions. A
duplex episode therefore cannot be a prompt/response pair: it is a **session**
whose input track is fed at the native 1 s cadence while the policy decides
per 1 s unit (`<|listen|>` to stay silent; a spoken unit emits its content
tokens and the boundary `<|chunk_eos|>`). Training on those decisions needs three things the turn-based
paths do not have:

1. **Capture** — the engine records every action with the log-probability of
   the *exact distribution the runtime sampled* (post forbidden-token mask,
   repetition penalty, and temperature/top-k/top-p truncation), the forcing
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
                     DuplexTrajectory ──▶ replay (unit windows + mel features)
                                  │              │
                                  │              ├──▶ AgentLoopOutput + extra_fields["duplex_replay"]
                                  │              │        (actor: explicit audio_bounds media branch)
                                  │              └──▶ rule rewards / telemetry / FDB metrics
```

| Piece | Where | Notes |
| --- | --- | --- |
| Wire mirror of `DuplexActionRecordSet` | `verl_omni/utils/dataset/duplex/records.py` | Strict validation; contract-tested against upstream when the capture surface is installed |
| Trajectory assembly | `.../duplex/trajectory.py` | Scopes in order; validity mask (`sampled`→1, `forced`/`reemit`→0); unit decision timeline |
| Unit-window replay | `.../duplex/replay.py` | `<unit>` + 10 bare audio placeholders + the unit's action tokens + `</unit>` per record (one record per 1 s unit); engine silent units replay as 1 s of digital silence; mel via the processor's `process_audio_streaming` |
| Event mining | `.../duplex/mining.py` | pause / turn / interruption from word-level timestamps |
| Rule rewards | `verl_omni/utils/reward_score/duplex_turn_taking.py` | Per-axis, timestamp-only, tuned bands: the pause axis scores `−(share of the window the policy spoke through)`, each speaking unit counting the overlap of its 1 s audio with the window; the turn axis measures the delay after the user's turn end (full credit from 0.3 s to 1 s, −1 past 3 s). Speech earlier than 0.3 s after the turn end is a graded floor-take: the penalty grows with its depth and reaches −1 at 1 s before the end, so a barge-in 1 s or more before the turn end, or never speaking, scores −1. The engine keeps a sampled listen on a unit marked user speech and ends the turn, so that speech is the policy's barge-in; the rollout opens every session with `allow_speech_interruption: true`, the engine's speech-gated opt-in ([vllm-omni #11672](https://github.com/vllm-project/vllm-omni/pull/11672)), and serving a trained checkpoint with the same turn-taking enables the same flag. The interruption axis measures from the interrupting speech onset (full credit within 1 s, −1 past 3 s). Speaking on the onset unit counts as interrupted; a policy that never spoke, or first speaks strictly after the onset, takes −1. Emits the trip-wire columns, `duplex_pause_spoken_share`, `duplex_pause_ungraded` (the pause window overlaps no unit), `duplex_turn_barge_in`, `duplex_pacing_corrupted`, and the per-episode `duplex_episode_failed` flag |
| Trip-wire definitions | `.../duplex/telemetry.py` | The shared threshold set (`TRIP_WIRE_DEFAULTS`), the reward bands, and the timing definitions every consumer calls — `speak_ratio`, `silence_share`, `duplicate_ngram_share`, the onset-anchored `interruption_yield_latency`, and the pacing predicate `pacing_corrupted` (an engine-injected silent unit inside the scored window); the scorer, the FDB metrics and the agent loop share them |
| Calibration gate | `.../duplex/calibration.py` + `scripts/duplex_calibration_audit.py` | Two-sided mid-band entry gate before any gradient: each axis's normalized mean must land in [0.30, 0.80] of the axis band |
| FDB-v1 rule metrics | `.../duplex/fdb_metrics.py` | static-protocol timing metrics over dumped replays; the pause violation stays unit-start based (FDB-v1), unlike the overlap-based reward and gate |
| Rollout bridge | `verl_omni/pipelines/minicpm/duplex_rollout_adapter.py` | `pipeline_mode="duplex"`; `minicpmo_4_5_duplex` |
| Session driver | `verl_omni/workers/rollout/vllm_rollout/vllm_omni_duplex_strategy.py` | 1 s-cadence submits next to the engine; per-response draining; close before weight sync; reports the fed-chunk indices bracketing the interrupting speech |
| Agent loop | `verl_omni/agent_loop/omni_duplex_agent_loop.py` | `omni_duplex_agent`; one Ray call per episode; re-anchors interruption episodes onto the unit clock and drops pacing-corrupted episodes (mask 0, out of the group baseline) |
| Advantage gates | `verl_omni/trainer/omni/advantage_gates.py` | `OmniPPOTrainer._compute_advantage` applies two generic agent-loop columns after verl's scoring: `advantage_mask` (per-token policy-gradient gate, the replay's `pg_mask`) and `advantage_exclude` (a dropped episode leaves its GRPO group's baseline and takes advantage 0); reports `advantage/gated_token_share` and `advantage/excluded_sample_share` |
| Recipe | `examples/grpo_trainer/minicpm_o/duplex_grpo/` | GRPO LoRA, 4×H800 colocated |

### The replay layout

The engine's duplex data plane feeds, per unit, `<unit>` + ten bare
audio-embedding placeholders, samples the unit's action tokens (one per
decode step — a spoken unit carries its content tokens and the boundary
`<|chunk_eos|>`), and closes the unit with `</unit>` when the next opens.
The capture ledger folds a unit's decode steps into one record, so the
replay builds exactly one `<unit>` block per ingested 1 s unit
(engine-injected silence included) — intra-unit tokens and the re-emitted
terminator never add one. The trainer replay mirrors
that layout exactly — the standard processor rendering (`<|audio_start|> …
<|audio_end|>` marker spans) is a *different* sequence, so duplex batches
carry **explicit `audio_bounds`** from the replay instead of marker-derived
ones (`MiniCPMThinkerAdapter.prepare_model_inputs` takes the duplex branch
when the batch carries `extra_fields["duplex_replay"]`; packed batches re-base
the bounds on the position-id resets). The prompt is the session's
system-context prefix; the response is the interleaved unit-window sequence
with mask 1 only at sampled action positions. The payload also carries
**`pg_mask`**, the policy-gradient gate over the response. The window is the
unit's audio interval, reconstructed from its embedding count at 10 embeddings
per second — not the engine emission clock, which compresses when a replica
drains queued appends back to back. On pause and interruption episodes, units
whose audio ended before the scored event's start (`pause_window_s[0]` /
`interrupt_speech_onset_s`) are 0, and on pause episodes so are the units that
start after the window closes. A unit whose audio overlaps the window keeps its
decision tokens even when the window opens inside it; the pause reward measures
the same overlap. By default (`duplex_pg_tokens=control`) only `<|listen|>`,
`<|speak|>`, `<|turn_eos|>` and `<|chunk_eos|>` carry the gradient; `all`
restores every sampled action token. A pause window that overlaps no unit leaves
every token gated and is reported as `duplex_pause_ungraded`. Turn episodes are
not window-gated — an early floor-take is scored on that axis and sits before
the turn end. `duplex_clock_skew` (audio span ÷ emission span) is a monitor.
Only the advantage takes the gate; the KL term rides the full `response_mask`.
`time_s` on each unit stays the emission clock. `duplex_pacing_corrupted`
reads the injected unit's audio-clock start, the same clock as the window.
Unit mels are re-derived through
the streaming processor and encoded through the streaming Whisper encoder
with the KV history carried across the episode's units, exactly as the engine
does; the reference block goes through the offline encoder on both sides.

### Log-probability semantics

One measure on both sides — the two-stage policy's pre-truncation joint:

- **Captured logprobs** ride the replay payload (`extra_fields["duplex_replay"]`)
  as the parity/audit channel: the M0 entry gate compares them against the
  same joint evaluated on the actor logits (`scripts/duplex_m0_parity_check.py`).
  They are the two-stage policy's pre-truncation joint, not a plain softmax:
  `log P(chunk_eos)` on the raw softmax for a boundary hit, and
  `log(1 − P) + log_softmax(mask(z) / T)[a]` for a content token, with the
  forbidden set `tts_pad + bad_token_ids + chunk_eos` masked out of stage 2.
- **Training logprobs** — `old_log_probs` (the ratio and the reference KL),
  the update forward's `log_probs`, and `ref_log_prob` — are recomputed by
  verl's actor forwards over the replayed sequence (`loss_mode=vanilla`, no
  `rollout_correction.bypass_mode`) under that same joint
  (`verl_omni/utils/dataset/duplex/policy_measure.py`), at every response
  position the mask keeps: forbidden set masked out of stage 2, boundary rows
  `log P(chunk_eos)` on the raw softmax, content rows
  `log(1 − P) + log_softmax(mask(z) / T)[a]`, greedy rows at `T = 1`. Positions
  with mask 0 keep verl's full-vocabulary value. The gradient follows the
  measure: the stage-2 term has exactly zero gradient on the forbidden logits,
  the stage-0 term depends on every logit (it is a raw softmax) and moves the
  content logits only through their aggregate mass `1 − P` — the relative
  log-odds among content tokens come from stage 2 alone. The dispatch is the
  `prepare_model_outputs` hook on `OmniFSDPEngine`; this pipeline is its only
  exerciser, and every other adapter takes verl's output unchanged. The
  rollout never exports its captured values as a log-probability column, so
  verl's `rollout_log_probs` channel stays empty and rollout-correction has
  nothing to engage on.

The objective is Dr.GRPO-style: the group advantage is `R − mean(R)` over the
`rollout.n=8` episodes of a segment without the std division (binary,
1 Hz-quantized rewards produce near-tied groups whose std-normalized
advantages are amplified by √G), the per-token losses aggregate under
a constant denominator (`loss_agg_mode=seq-mean-token-sum-norm` with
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

### Weight-sync fencing

Every session the driver opens is closed before the episode returns, so the
engine's fence (`weight_sync_sessions_open` on `start_weight_update` /
`add_lora` while sessions with appended data are open) is a backstop, not the
mechanism. Pre-warmed sessions may stay open (open performs no forward).

## Data

Single PoC corpus: `kyutai/DailyTalkContiguous` (stereo two-track,
word-level timestamps). Mining (pure timestamp arithmetic, CPU):

- **pause** — same-speaker silences of 0.6–1.8 s (window: 2 s lead + tail);
- **turn** — the tail of each user utterance ≥ 1 s (3 s lead, 2 s tail);
- **interruption** — a user utterance ≥ 1.5 s that overlaps a model utterance,
  and whose window opens on the previous user utterance (3 s before that
  utterance ends) so the policy hears a completed turn before the clip. A
  first utterance has no predecessor and is not mined. The dataset feeds that
  lead-in, drops the corpus gap, then keeps feeding silence at the 1 s cadence
  until the policy speaks, and injects the clip 0.6 s after that onset. The
  engine emits the floor-take only after that unit's audio is appended. The
  live end anchor is the end of the clip's last speech chunk. On DailyTalk the
  lead-in requirement leaves 80 interruption episodes in val, so evaluation
  scores the whole split. The *live* overlap can still differ across the group.

Episodes are bounded (≤ 8 s mined windows; the session horizon caps the
tail). At the model's 1 Hz decision cadence a 3–5 s segment holds ~3–5
decisions, hence `rollout.n=8` groups at `train_batch_size=32` (256 episodes/step).

Build the parquet on CPU, before any training:

```bash
python scripts/duplex_build_episodes.py --manifest manifest.jsonl \
    --output duplex_episodes.parquet
```

The manifest is one JSON line per dialogue (`dialogue_id`, the user track's
mono `user_audio`, `user_words`, `model_words`). Defaults: the val split
holds 5 % of dialogues by `crc32(dialogue_id)` — stable across processes,
by dialogue so none straddles the split — and `--per-axis-cap auto` then
caps every axis to the smallest one inside each split, so train and val are
both ≈1:1:1 across pause / turn / interruption (`0` keeps the natural,
turn-heavy mix; an integer caps during mining). The pause band is
`--min-pause-s 0.6` to `--max-pause-s 1.8`, the interrupting clip at least
`--min-interrupt-s 1.5`, and every row carries its `dialogue_id` and
`commit=true`. This checkpoint does not open a response on its own; the
dataset reads `commit` and the driver commits only when it is true. A
lead-in that would start before the track is clamped to 0, and event
anchors stay relative to that clamped window.

## Entry gates and validation

1. **Calibration** (`scripts/duplex_calibration_audit.py`): the unmodified
   checkpoint's per-axis normalized mean reward must land inside the mid band
   — at least 0.30 and at most 0.80 of the axis band (`--max-mean-ratio` for
   the ceiling) — before any gradient step. A floored axis means the event
   construction or reward band is misaligned with the checkpoint; a
   saturated one leaves its groups almost no variance to learn from.
2. **M0 parity** (`scripts/duplex_m0_parity_check.py`): same-seed episodes
   replay deterministically; the captured pre-truncation joint matches the
   same joint evaluated on the actor logits — |delta| ≤ 0.05 nats and
   mean |delta| ≤ 0.01 nats on `<|listen|>`, `<|speak|>`, and `<|turn_eos|>`.
   `<|chunk_eos|>` is raw `log p0`; bf16 logit jitter of a few tenths moves
   it past 0.05 nats while the full-vocabulary KL stays under 0.01, so its
   max is reported and the optional `--raw-logits-dir` tier gates every row.
   The text-token max is reported and does not gate — including a
   `truncated_interruption` episode; the replay embeds the checkpoint's
   reference-audio block; every forced class maps to mask 0.
3. **In-loop trip-wires**: the rule scorer emits `duplex_speak_ratio`,
   `duplex_silence_share`, and `duplex_duplicate_ngram_share` per episode
   (the shared telemetry definitions) plus `duplex_episode_failed` = 1 when
   any pre-registered threshold breaches (`telemetry.TRIP_WIRE_DEFAULTS`:
   duplicate 3-gram share ≤ 0.4, silence share inside 0.2–0.9, speak ratio
   inside 0.05–0.8; rule-reward degeneracy is the documented failure mode of
   duplex RL). The trainer aggregates every numeric reward-extra column per
   step — means with NaN-skip, and `inf` latencies surface as
   `<key>_never_share` — so a breach is visible (and the failed-share
   rises) instead of silently averaged away. The same loop drops an episode
   whose scored window an engine-injected silent unit landed in (pacing
   corrupted: the driver missed the 1 s deadline and the runtime's silence
   clock injected a unit) onto a mask-0 output flagged
   `duplex_pacing_corrupted` = 1, while clean episodes report 0, so the
   trainer's per-step mean `reward/duplex_pacing_corrupted` is the drop
   rate; the dropped episode leaves its group's baseline and takes advantage
   0 (`advantage/excluded_sample_share` reports the excluded share,
   `advantage/gated_token_share` the share of response-masked positions the
   pause/interruption gate zeroed). A drive that fails before any response
   exists returns that same mask-0 shape with one placeholder token and
   reward −1, so the reward write is not an empty-tensor index.
4. **FDB-v1 rule metrics** over dumped replays
   (`python -m verl_omni.utils.dataset.duplex.fdb_metrics dump.jsonl`).
5. **Exit criteria** (English duplex non-regression against the base
   checkpoint): every axis's validation normalized mean reward (`R_norm`, the
   calibration audit's `normalized_mean` on the val episodes) moves by
   `Δ R_norm ≥ −0.03` with at least one axis improving; the trip-wire columns
   stay inside their bands; the per-step policy KL on the action tokens
   (verl's `actor/kl_loss`) stays bounded; and a 10–20-episode transcript
   spot-check of dumped replays after the run finds no silence collapse or
   repetitive speech.

On 4×H800 with the stage-0 fixes (the runner table sized to the session
capacity, parked sessions releasing their slots, CUDA graphs inside the
actor's memory budget) three full runs — 160 steps at `β = 0.02`, 140 steps
at `β = 0.02` on a second seed, 160 steps at `β = 0.04` — completed 460
steps with zero engine errors, zero capture re-drives and zero failed-twice
groups at 105–108 s/step, so the recipe default of 160 steps is about 5 h
plus about 1.5 min per validation pass. Override `TOTAL_TRAINING_STEPS` per
launch. Use the balanced parquet (`--per-axis-cap auto`).

An earlier two-step run's calibration (pause 0.367, turn 0.098,
interruption 0.000 on 146 balanced val episodes) used a turn score that
saturated at −1 for any speech before the turn end, and an interruption
score that saturated when the first speak fell on the onset unit. The engine now keeps a
sampled listen during user speech, so speech before the turn end is the
policy's barge-in, graded by its depth. Speech on the onset unit is an
interruption whose yield latency is scored. The M0
tolerances stay max |Δ| ≤ 0.05 nats and mean ≤ 0.01 on the decision tokens.
The gate scripts
build an engine with `enable_prefix_caching=false` and score through the
same media normalization as training.

The rollout strategy sets `duplex_session.max_sessions` to four times
`rollout.agent.num_workers`, so a burst of opens is not refused while earlier
sessions are still closing. `VERL_OMNI_DUPLEX_MAX_SESSIONS`
remains the cap the standalone deploy writer uses. The reward manager is
verl's registered `naive` (`reward.reward_manager.source=register`).
An interruption episode waits for the first speak for at most its feed
plus tail. The generated deploy raises the per-session output budget above the
realtime default, so a long spoken episode is not closed for backpressure.

CPU tests cover the whole contract surface
(`tests/utils/dataset/duplex/`, the strategy / agent-loop / adapter suites);
the wire mirror is cross-checked against the installed upstream capture
implementation whenever it is available (`test_contract_on_cpu.py` skips at
the pin — see [#919](https://github.com/verl-project/verl-omni/issues/919)).

## Compatibility and the vLLM-Omni pin

The engine surface this consumes ships in vllm-omni #10627, and the speech-gated listen yield it relies on is the engine's `allow_speech_interruption` opt-in ([vllm-omni #11672](https://github.com/vllm-project/vllm-omni/pull/11672)); on an engine without it the opt-in key is ignored and a sampled listen during user speech is rewritten to speak. verl-omni's
pinned vLLM-Omni revision stays turn-based; every duplex path imports the
capture surface lazily and fails loudly (with the required revision named)
when it is missing, so pinned installs keep working for everything else. The
pin bump itself is deliberately out of scope here — issue
[#919](https://github.com/verl-project/verl-omni/issues/919) owns it.

## Scope and future work

PoC scope: audio-only episodes, replay (no closed-loop user), rule rewards,
GRPO. Future work on the same trajectory contract: duplex DPO, streaming
duplex OPD (#566), LLM-judge rewards, backchannel axis, vision-in-episodes,
long-lived sessions across weight sync, scale-up corpora.
