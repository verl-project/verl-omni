# How to Add a New Duplex Model

Last updated: 12/28/2026.

This guide walks through adding a streaming **duplex** model — one that
listens and speaks concurrently and decides per audio unit whether to keep
listening or to speak — to verl-omni's session-driven RL training. It uses
MiniCPM-o 4.5 as the **running example**, the first duplex model in tree;
see [the duplex GRPO doc](../algo/duplex_grpo.md) for the algorithm and
[the omni model guide](integrating_an_omni_model.md) for the turn-based path
every duplex model's training adapter also follows. All adapter code lives
under [`verl_omni/pipelines/`](../../verl_omni/pipelines); the model-agnostic
pieces under [`verl_omni/utils/duplex/`](../../verl_omni/utils/duplex) and
the shared agent loop / rollout strategy are **not** touched by a model PR.

The order below is deliberate: a model is trainable only once its vLLM-Omni
plugin emits action capture, and the trainer-side pieces are only worth
writing after that. MiniCPM-o 4.5 is the only plugin that emits capture
today.

## 1. Understand what a duplex model must provide

A duplex training run needs four things from the model, in this order:

1. **A vLLM-Omni duplex plugin** registered on the pipeline
   (`PipelineConfig.duplex_plugin`); verl-omni adds no engine class.
2. **Action capture** from that plugin: every decode step's sampled token,
   its log-probability under the *exact* distribution sampled, the forcing
   taxonomy (`sampled` / `forced` / `reemit`) and the input unit's origin
   (`client` / engine-injected silence). Without it there is no trajectory.
3. **A trainer-side forward** of the policy stage over the replayed
   unit-window sequence — the same tokenizer, context template and audio
   tower path the engine ran, so replayed log-probabilities are the recorded
   ones up to numerics.
4. **Framing** the trainer can declare: the stream's sample rate, the PCM
   samples of one engine unit, the audio-embedding clock, and the tokens
   that open a unit, hold an audio embedding and choose the duplex action.

Decide how your model decomposes and which of these it already has:

- **Control tokens or not.** MiniCPM-o 4.5 samples an explicit decision per
  unit (`<|listen|>` / `<|speak|>` / `<|turn_eos|>` / `<|chunk_eos|>`), so the
  policy gradient can ride those tokens alone (`duplex_pg_tokens=control`). A
  model whose turn decision is implicit in its content stream has no such
  set: run it with `duplex_pg_tokens=all` and leave `silence_token_ids()` empty.
- **Cadence.** The engine has no native unit: each plugin declares its own
  `chunk_period_ms` (MiniCPM-o 4.5 1000 ms at 16 kHz; Haru 134 ms at 24 kHz;
  Nemotron-VoiceChat and PersonaPlex 80 ms). verl-omni reads the cadence from
  the adapter's declarations and the episode spec — no shared constant
  assumes a unit's length.
- **Always-audio or clocked input.** MiniCPM-o 4.5 consumes one unit of
  audio per decision; a model that runs without audio injects the
  interruption clip by clock. The driver already feeds `lead_in_chunks`,
  then the clip after the speak onset, so this is the plugin's property.

## 2. The engine side comes first

Capture emission is per-plugin opt-in in vLLM-Omni: a plugin advertises
`supports_action_capture=True` in its capabilities, names the stages whose
deliveries carry payloads in `action_capture_stage_ids()`, and publishes one
payload per decode step through `build_unit_payload`
(`vllm_omni/protocol/duplex/action_records.py`). Every other plugin refuses
`open_session(action_capture=True)` with `action_capture_unsupported`, and
the loop surfaces that refusal as the error it is — a model PR cannot work
around it. **A second duplex model starts with an upstream capture PR**, and
the engine must record each step's log-probability under the model's agreed
pre-truncation policy measure — the joint training recomputes. A staged
sampler captures the joint of exactly the stages its training measure
evaluates, in the same order; MiniCPM-o draws its `chunk_eos` boundary
against the raw logits' softmax and otherwise a content token from the
forbidden-masked, temperature-scaled softmax
(`verl_omni/pipelines/minicpm/duplex_policy_measure.py`), with no repetition
penalty or top-k/top-p entering the recorded quantity. A single-stage plugin
need not adopt that two-stage shape — it records its own pre-truncation
measure. Once top-k/top-p is enabled, the pre-truncation probabilities are
deliberately not the filtered draws' probabilities; only the shared
pre-truncation definition keeps capture and recomputation comparable.

Realistic next models at the current pin: **Haru** (134 ms frames, 24 kHz,
a silence-continuation decision the trainer can treat as a silence token, a
single duplex stage) and **Nemotron-VoiceChat / PersonaPlex** (80 ms frames,
a native turn policy, no control tokens in the MiniCPM sense: `pg_tokens=all`,
bands set to the cadence) — each behind its capture PR. Fish Realtime's turn
decision is an external greedy classifier, not the policy's; not a candidate.

The rest of this guide is the trainer side, written once the plugin emits
capture. It lives in `verl_omni/pipelines/<model>/` plus `verl_omni/models/`,
the recipe, docs and tests.

## 3. Implement the layout

The layout is the one object that knows the model's engine facts; the
model-agnostic collation (`verl_omni/utils/duplex/replay.py`,
`build_replay`) asks it for everything and the agent loop never sees a
model literal. Implement `DuplexReplayLayout`
(`verl_omni/utils/duplex/replay.py`) as a class in
`verl_omni/pipelines/<model>/duplex_layout.py`, built from the checkpoint's
processor or tokenizer. MiniCPM-o's is `MiniCPMODuplexLayout`
([`duplex_layout.py`](../../verl_omni/pipelines/minicpm/duplex_layout.py)).

Members the collation consumes:

- **Framing token ids** — `unit_token_id`, `unit_end_token_id`,
  `audio_placeholder_token_id`: resolve them from the tokenizer at
  construction and fail closed (`RecordSetError`) on a token without a
  single id — an unresolved token silently builds a mismatched context.
- **`unit_samples`, `sample_rate_hz`, `audio_embeddings_per_second`** — the
  session's audio clock. `build_replay` checks every fed chunk's duration
  against its embedding count on these and reconstructs each unit's
  audio-clock interval from them; the agent loop validates the episode
  spec's `sample_rate_hz` / `unit_samples` against the adapter's
  declarations, which must agree with these.
- **`audio_tokens_for_samples(sample_count)`** — the engine's pooling
  arithmetic from PCM samples to audio embeddings; mirror the engine's own
  function and lock the mirror with an engine-contract test.
- **`context_layout(instructions, *, ref_audio_rows)`** — the session's
  context as the engine encodes it: the system text, then — when the
  session embeds a reference clip — the audio markers with one unit
  placeholder per embedding row. The layout owns the default it substitutes
  for a falsy `instructions` and **must substitute exactly what the engine
  does**: the session receives the same `instructions` the replay lays in
  (through `duplex_session_config`), the engine applies its own default to a
  falsy text, and a replay that substituted a different one would shift every
  policy-gradient position silently. MiniCPM-o's default,
  `"Streaming Omni Conversation."`, is locked against the engine's
  `session_context_texts`.
- **`decision_token_ids()`** — the tokens that choose the duplex action
  (`pg_tokens=control`); **`silence_token_ids()`** — the tokens whose
  decision keeps a unit silent, or an empty set for a model without one
  (the trajectory then falls back to scope membership for `speaking`).
- **`resolve_default_ref_audio(model_path)`** — the model-bundled clip a
  session embeds, as the engine resolves it (asset path, channel averaging,
  resampling to the stream rate), or `None` for a reference-less model. When
  the engine refuses a session without the asset, raise here too.

Beyond the protocol, MiniCPM-o's layout carries two model facts the training
side needs: **`forbidden_token_ids(tokenizer)`** — the sampler's native
forbidden set, mirrored from the engine's composition — and
**`extract_unit_mels(processor, replay)`** — the mel front end the engine's
per-session processor copy runs, so the actor's tower consumes the features
the engine produced. Put whichever your model needs on the layout; keep them
out of the shared modules.

## 4. Implement the rollout adapter

Subclass `OmniRolloutPipelineBase` and register a **distinct**
`model_type` — vLLM-Omni resolves a pipeline by that name, so the
turn-based registration stays untouched. MiniCPM-o's
([`duplex_rollout_adapter.py`](../../verl_omni/pipelines/minicpm/duplex_rollout_adapter.py))
subclasses the turn-based `MiniCPMORolloutAdapter` and clones the engine's
native stage with its duplex runtime intact:

```python
@OmniRolloutPipelineBase.register("minicpmo_4_5_duplex")
class MiniCPMODuplexRolloutAdapter(MiniCPMORolloutAdapter):
    duplex_rollout_supported = True
    duplex_sample_rate_hz = MiniCPMODuplexLayout.sample_rate_hz
    duplex_unit_samples = MiniCPMODuplexLayout.unit_samples
    duplex_audio_embeddings_per_second = MiniCPMODuplexLayout.audio_embeddings_per_second
```

The duplex interface (`verl_omni/pipelines/model_base.py`):

- **`duplex_rollout_supported = True`** — the agent loop refuses an adapter
  without it.
- **The four framing declarations** — `duplex_sample_rate_hz`,
  `duplex_unit_samples`, `duplex_audio_embeddings_per_second` and the
  `duplex_audio_tokens_for_samples(sample_count)` classmethod. The loop
  refuses an adapter that leaves any undeclared; delegate them to the layout
  so there is one home per value.
- **`build_duplex_replay(trajectory, *, processor, instructions, model_path,
  pg_tokens)`** — the layout plus `build_replay`, then the mel features
  attached (`unit_mels` / `unit_mel_lens`). `model_path` is the actor
  checkpoint the engine resolved the bundled reference clip from.
- **`duplex_session_config(model_path, instructions)`** — the `open_session`
  fields the adapter owns. The driver owns `action_capture`, `seed`,
  `temperature` and `extra_body.auto_response`; everything else the adapter
  returns — `modalities` included — rides through to admission, except a
  non-`None` run-spec `top_p` or `top_k`, which replaces the adapter's value
  before admission; a nested `extra_body` merges key-wise, so plugin keys
  survive. Omit `modalities` to
  let the deployment's default output modalities apply; a text-only duplex
  deployment (a single Thinker stage) names `["text"]`, and passes the
  reference clip explicitly as `ref_audio` (a WAV data URL) when the replay
  context embeds it. Pass `instructions` through when the plugin builds its
  system prompt from the session instructions, as MiniCPM-o's does: the loop
  refuses a row whose non-empty instructions the config does not pass on,
  because the replay would score a context the session never ran. MiniCPM-o
  returns `{"modalities": ["text"], "ref_audio": <the bundled
  assets/HT_ref_audio.wav as a WAV data URL>, "extra_body":
  {"allow_speech_interruption": True}, "instructions": ...}`.
  `allow_speech_interruption` is the engine's speech-gated opt-in that keeps a
  sampled listen during user speech a listen, so speech before the user's turn
  end is the policy's own barge-in and scores as one.
- **`deploy_config_overrides(pipeline_mode)`** — the deploy-config fields the
  mode needs: `session_mode: duplex`, the model runner that publishes
  capture (`model_runner: v2` for MiniCPM-o), and the `duplex_session`
  output budget. The session cap is the strategy's to size from
  `engine_kwargs.vllm_omni.duplex_session.max_sessions_per_worker` ×
  `rollout.agent.num_workers`; the adapter's value is the fallback.
- **`postprocess_agent_loop_output`** — map the replay onto verl's policy
  sequence: the prompt becomes the session context, the response the
  unit-window sequence, `response_mask` marks the sampled actions, and the
  replay payload rides `extra_fields["duplex_replay"]` (without PCM — the
  mel features and bounds are what training consumes). An empty response
  takes one masked token so the reward write has a slot. Keep the
  engine-captured log-probabilities **out** of `response_logprobs`: verl
  would engage rollout correction against the trainer-recomputed values.

Override the parent's mode check once (`_check_mode` on MiniCPM-o) so the
inherited `policy_stage_id`, `weight_sync_stage_ids` and `rollout_flags`
resolve for the duplex mode and refuse every other.

## 5. Implement the training side

The training adapter is the model's existing `OmniModelBase` Thinker
adapter (see the [omni model guide](integrating_an_omni_model.md)) plus a
duplex mixin — MiniCPM-o's is
[`duplex_training.py`](../../verl_omni/pipelines/minicpm/duplex_training.py),
mixed in ahead of `OmniModelBase`:

- **`prepare_model_inputs`** takes a duplex branch when the micro-batch
  carries replay payloads (`replay_payloads_from_batch`,
  `verl_omni/utils/duplex/replay_payload.py`). The engine's duplex layout
  uses bare audio placeholders without `<|audio_start|>` markers, so the
  bounds cannot be re-derived from ids: the branch merges each sample's
  mel clips and explicit `audio_bounds` (re-based on the packed offsets for
  a packed batch) and stamps `audio_clip_kinds` — `"reference"` for the
  offline-encoded reference block, `"unit"` for the streaming-encoded unit
  clips — which the audio-tower patch routes on. A degenerate zero-unit
  payload (the loop's failure-tolerance output) contributes empty
  containers instead of failing the micro-batch.
- **`adapt_model_outputs`** (optional) replaces verl's per-position
  log-softmax when the policy's training measure differs from it. The FSDP
  engine calls it after verl's own output preparation on every actor
  forward — `old_log_probs`, the update `log_probs` and `ref_log_prob` —
  with the raw model output. MiniCPM-o's two-stage sampler (a boundary draw
  on the raw logits, then a content draw with the forbidden set masked)
  scores each masked response position under the engine's joint
  (`duplex_policy_measure.py`); the base's default is the identity. The
  override must keep mask-0 positions and `entropy` as verl computed them,
  and refuse the layouts it cannot score (MiniCPM-o: Ulysses sequence
  parallelism and the fused log-prob kernels, which do not materialize the
  full logits on one rank).

If the audio tower runs differently in streaming mode (a KV history carried
across a row's units, a first-chunk pre-roll), the model's transformers
patches under `verl_omni/models/` carry that path, gated on the duplex marker
the media branch writes so the offline path is unchanged without it. Lock
that with a test.

## 6. Meet the dataset contract

Episodes are parquet rows of mined event specs, not prompts. The dataset
(`verl_omni/utils/duplex/episode_dataset.py`,
`data.custom_cls.path=verl_omni/utils/duplex/episode_dataset.py`,
`data.custom_cls.name=DuplexEpisodeDataset`) reads the spec
(`DuplexEpisodeSpec`, `verl_omni/utils/duplex/mining.py`) and emits the
chunks the driver feeds, with speech hints and the framing fields.

- **Framing is stamped at build time.** `tools/duplex/build_episodes.py`
  takes `--sample-rate-hz`, `--unit-samples` and `--tail-silence-s`; the
  first two **must equal the adapter's declarations** or the loop refuses
  the episode before any session opens. The dataset refuses an unstamped
  row.
- **Axes** are `pause` (a `pause_window_s`), `turn` (a `user_turn_end_s`)
  and `interruption` (`interrupt_speech_onset_s` / `interrupt_speech_end_s`
  plus the clip span and `inject_delay_s`); times are episode-relative.
  The interruption axis feeds a lead-in utterance, then silence until the
  policy speaks, then the clip.
- **`commit=true`** lets the driver commit on the last speech chunk;
  `duplex_seed` seeds the session; `data_source` is the corpus tag (the
  dataset appends the axis). `instructions` is optional on the row: when
  present it reaches the session through `duplex_session_config` and the
  replay through the layout, so both carry the same text; leave it absent
  for the model's default.
- Optional per-row knobs: `tail_silence_s` (2.0 s, rounded to whole
  units), `inject_delay_s` (0.6), `tail_horizon_s` (8.0),
  `speak_wait_horizon_s` (30.0).

## 7. Wire rewards and set the bands

The rule scorer `compute_score_duplex_turn_taking`
(`verl_omni/utils/reward_score/duplex_turn_taking.py`) reads timing only —
the replay's unit timeline against the event anchors — and emits the
per-axis score plus the trip-wire columns. Its bands
(`verl_omni/utils/duplex/telemetry.py`: the turn's full-credit window, the
yield deadline, the pause window) are **overridable per recipe** and were
tuned at MiniCPM-o's 1 s cadence. **Set them to your model's cadence**: a
134 ms or 80 ms unit resolves latency far finer than 1 s, and a band that
credits "within one unit" at 1 s would credit 13 units at Haru's frame rate.
The reward manager is verl's registered `naive`; the scorer is selected by
`reward.custom_reward_function.path` / `.name`.

## 8. Write the run script

The recipe is plain Hydra overrides on `verl_omni.trainer.main_omni`
([`run_minicpmo_4_5_duplex_grpo_lora_v1.sh`](../../examples/grpo_trainer/minicpm_o/duplex_grpo/run_minicpmo_4_5_duplex_grpo_lora_v1.sh)).
The keys every duplex run sets, beyond the model's own:

```bash
data.custom_cls.path=verl_omni/utils/duplex/episode_dataset.py \
data.custom_cls.name=DuplexEpisodeDataset \
actor_rollout_ref.model.use_remove_padding=true \
actor_rollout_ref.rollout.agent.default_agent_loop=omni_duplex_agent \
+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=duplex \
+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=<model_type> \
+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_mode=duplex \
+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_pg_tokens=control \
+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.duplex_session.max_sessions_per_worker=4 \
reward.reward_manager.source=register \
reward.reward_manager.name=naive \
reward.custom_reward_function.path=verl_omni/utils/reward_score/duplex_turn_taking.py \
reward.custom_reward_function.name=compute_score_duplex_turn_taking
```

- `output_mode=duplex` routes the rollout through `DuplexStrategy` and the
  `DuplexOmni` client; `pipeline_name` / `pipeline_mode` resolve the
  adapter.
- `duplex_pg_tokens=control` (or `all`) is the policy-gradient token mode.
- `max_sessions_per_worker` sizes the engine's session cap to the rollout
  wave (`× rollout.agent.num_workers`); a cold duplex stage's
  `stage_init_timeout` is usually far above the engine default.
- `use_remove_padding=true` — the packed layout verl's FSDP engine ships;
  the MiniCPM-o measure reads the packed logits and refuses Ulysses sequence
  parallelism and the fused log-prob kernels. `calculate_log_probs=false` —
  old log-probs come from the actor's own forward, never a captured channel.
- `data.max_prompt_length` must hold the session context (the system text
  plus the reference block's placeholders), and `max_model_len` /
  `max_num_batched_tokens` the engine's duplex KV window; a too-small value
  truncates or refuses silently.

## 9. Common pitfalls

- **A default the engine does not share.** Every text the replay puts in
  the context must equal what the engine opened the session with. Lock the
  context template, default instructions, audio-token arithmetic and
  forbidden set against the pinned vLLM-Omni in a test that imports the
  engine module — the pin is the contract.
- **Emission clock vs audio clock.** Rewards and the policy-gradient window
  read the unit's audio interval (embeddings ÷ embeddings per second), not
  the engine's emission timestamps, which compress when a replica drains
  queued appends. Keep that in the collation; never read `time_s` for a
  score.
- **Captured vs recomputed log-probabilities.** At fixed weights, context
  and temperature they agree up to numerical tolerance: the trainer-side hook
  recomputes the same joint the capture recorded (`duplex_training.py`), and
  the M0 parity check fails a replay that breaks the agreement. Keep them in
  separate channels regardless — the capture is the audit channel and must
  never feed rollout correction; training always recomputes.
- **Pacing corruption on a slow box.** When the driver misses a unit's
  cadence deadline the engine injects a silent unit; inside a scored window
  that episode is dropped (mask 0, `duplex_pacing_corrupted` = 1, out of its
  group's baseline). Bound the share in smoke assertions, never forbid it.
- **Engine-side prerequisites surface as session errors.** A plugin without
  capture refuses `action_capture=True`; a checkpoint without its reference
  asset is refused for audio output. Read the message before suspecting the
  adapter.

## 10. Integration checklist

- [ ] The model's vLLM-Omni plugin emits action capture (`supports_action_capture`,
      `action_capture_stage_ids`, `build_unit_payload`) — or the upstream PR
      is in flight (§2).
- [ ] Layout implemented and built from the processor; engine mirrors locked
      by engine-contract tests (§3).
- [ ] Rollout adapter registered on its own `model_type`, declaring the four
      framing members, `build_duplex_replay`, `duplex_session_config`,
      `deploy_config_overrides` and `postprocess_agent_loop_output` (§4).
- [ ] Training adapter's duplex media branch and, if the measure differs,
      `adapt_model_outputs`; the offline path unchanged (§5).
- [ ] Episode parquet built with the adapter's framing; rows validate; the
      reward bands set to the cadence (§6, §7).
- [ ] Recipe forwards caller overrides, sizes the session cap through
      `max_sessions_per_worker`, and a stub-trainer CPU test locks its keys (§8).
- [ ] Adapter-boundary CPU tests under `tests/<module>/test_*_on_cpu.py`
      ([testing guide](testing_guide.md)); no core file touched
      (`verl_omni/trainer/`, `verl_omni/workers/`, `verl_omni/agent_loop/`,
      `verl_omni/utils/duplex/`) — a generic gap there is its own PR first.
- [ ] A GPU e2e smoke wired into the omni smoke group and its selector
      patterns ([GPU smoke tests](gpu_smoke_tests.md)).
- [ ] Algo doc and README under the recipe; `docs/index.md` toctree entry.
