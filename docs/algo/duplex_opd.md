# Streaming duplex OPD (MiniCPM-o 4.5)

Last updated: 12/01/2026.

Streaming **full-duplex on-policy distillation** — the teacher-scoring and loss layer of the duplex
on-policy-distillation design, built on the duplex GRPO stack
([`duplex_grpo.md`](duplex_grpo.md)):
the same duplex sessions, action capture, and unit-window replay, but the
update learns from a **frozen teacher** that scores the student's own actions
on the same causal timeline instead of a task reward.

## What changes from duplex GRPO

GRPO computes advantages from the rule reward and applies the policy gradient
to decision tokens. OPD replaces the reward signal: a frozen teacher scores
every **sampled** action of the student's replayed episode, and verl's sampled
reverse-KL loss (`distillation.distillation_loss`) updates the student toward
the teacher on those actions. Everything the rollout records — the forcing
taxonomy, the event windows, the replay construction — is reused unchanged;
the OPD layer only adds the teacher and re-routes the loss.

| Piece | Where | Notes |
| --- | --- | --- |
| Training-side teacher | `verl_omni/workers/engine_workers.py` (`build_omni_teacher_training_config`, the `# 2.6` branch of `init_model`) | A frozen `teacher`-role `TrainingWorker` on the distillation resource pool: the student's model layout (pipeline, dense layout, tokenizer/processor) with the teacher checkpoint, no LoRA/MTP. Scores through `infer_batch`, so the MiniCPM pipeline hooks apply — the teacher's own audio tower encodes the replay's mel clips and `prepare_model_outputs` converts its logits with the two-stage transform |
| Teacher dispatch | `ActorRolloutRefWorker.compute_teacher_logprobs` | `make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher")`; the worker never computes loss or entropy |
| Trainer wiring | `verl_omni/trainer/omni/ray_omni_trainer.py` (`_setup`, `_init_duplex_teacher_workers`, `_compute_duplex_teacher_logprobs`, `_update_actor`) | Suppresses verl's engine teacher manager, spawns the teacher worker group on the `teacher_pool`, scores the batch before the actor update, and republishes the teacher forward's `log_probs` as the `teacher_logprobs` / `teacher_ids` columns verl's distillation loss reads |
| Agent-loop guard | `verl_omni/agent_loop/duplex_opd_agent_loop.py` | `DuplexOPDAgentLoopManagerTQ` / `DuplexOPDAgentLoopWorker`: never requests an engine teacher score. The `_compute_teacher_logprobs` hook is a deliberate no-op — the trainer-side scoring fills the `teacher_logprobs` columns — while the `_NoEngineTeacherManager` stub installed behind it fails closed if any other path reaches for an engine teacher |
| Recipe | `examples/opd_trainer/minicpm_o/run_duplex_opd_lora.sh` | The duplex GRPO recipe's rollout stack plus the `distillation.*` group and the duplex-OPD agent-loop manager |

## Why the teacher scores training-side

Duplex actions are drawn from the engine's **two-stage joint**: first the
`<|chunk_eos|>` boundary probability from the raw softmax, then — when the
chunk continues — the content token from the softmax over the vocabulary
masked by the forbidden set (codec padding, bad tokens, the boundary itself)
at the sampling temperature. The engine-side teacher loop that serves simplex
OPD reads `prompt_logprobs`, the plain full-vocabulary log-probability of one
token; it cannot reproduce the masked, renormalized measure. A teacher scored
that way and a student scored two-stage would be two different distributions
compared as if they were one — mixing processed and raw
probabilities without a declared correction.

The training-side teacher avoids the mismatch by construction: it replays the
episode through the same pipeline hooks, so its log-probabilities are measured
under the same two-stage convention as the student's. This is also why the
talker simplex OPD recipe ships with `distillation.enabled=false` — its
engine-side teacher cannot score codec tokens yet — while the duplex path
does not need engine support at all.

Causality is preserved by replay: the teacher's forward
consumes exactly the sequence the student produced — the session context, the
unit windows with their audio, and the student's actions — never a future
input, a future transcript, or a replacement conversation. No student KV
cache is shared with the teacher; the teacher keeps its own model, encoder,
and state.

## The loss

The recipe sets the objective:

```yaml
distillation:
  enabled: true
  distillation_loss:
    loss_mode: kl
    use_policy_gradient: true
    use_task_rewards: false
    policy_loss_mode: vanilla
```

`loss_mode: kl` is verl's sampled reverse-KL estimator over
`teacher_logprobs`; `use_policy_gradient: true` feeds the per-token
distillation losses into the policy loss as (negative) advantages with
current/old log-probability ratios — the on-policy distillation objective.
The mask is the replay's `response_mask`: 1 exactly at **sampled** action
tokens, 0 at forced, re-emitted, structural (`<unit>`, placeholders,
`</unit>`), and padding positions — so the teacher trains the student only on
actions the policy actually chose, and a sampled `<|listen|>` with empty text
stays trainable. The CPU rule rewards still run and log; with
`use_task_rewards: false` they do not enter the update.

Both `teacher_logprobs` and `teacher_ids` cover the full prompt+response
sequence (the convention verl's engine-side teacher path established); the
loss slices the response part itself. The trainer fails closed on a
non-finite teacher score at a sampled position, and on any shape disagreement
between the teacher columns and the batch (§7: mismatches fail closed, never
train).

## Session lifecycle

Unchanged from duplex GRPO: one bounded session runs under one student policy
version, and weights sync only after the batch's sessions close. The teacher
scores after collection (§4 allows this; it never stalls the live output
clock) — one forward per training step, before the actor update.

## Verification

- **CPU contracts** (synthetic replay payloads, no GPU):
  `tests/workers/test_duplex_teacher_on_cpu.py` — teacher config derivation
  (teacher path, LoRA/MTP dropped, dense layout inherited, ref-shaped engine
  knobs applied) and the worker's duplex-agent-loop gating;
  `tests/trainer/omni/test_duplex_opd_trainer_on_cpu.py` — the trainer's
  duplex-OPD gate, the no-engine-client contract, and the teacher-column
  republish (alignment, fail-closed checks).
- **GPU E2E**: run the recipe (below) on the duplex GRPO stack — requires the
  vLLM-Omni build with the action-capture surface (vllm-omni #10627), exactly
  like the GRPO recipe. An identical teacher/student checkpoint is the
  numerical consistency smoke test: the first-step distillation loss must sit
  at ≈0 (it is a KL between the same distribution measured twice), and any
  material offset means the replay or the measure is misaligned.

```bash
STUDENT_MODEL="$HOME/models/MiniCPM-o-4_5-student" \
TEACHER_MODEL="$HOME/models/MiniCPM-o-4_5" \
TRAIN_FILE=... VAL_FILE=... \
bash examples/opd_trainer/minicpm_o/run_duplex_opd_lora.sh
```

The teacher adds `TEACHER_GPUS` (default 4) GPUs on the same node; the student
keeps the GRPO recipe's four. Keep one PPO epoch, `rollout.n=1`, and
`temperature=1.0` to start (§7); the teacher must share the student's
tokenizer, special-token ids, and codec vocabulary (§8).
