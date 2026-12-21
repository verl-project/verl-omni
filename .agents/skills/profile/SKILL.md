---
name: profile
description: "Route a verl-omni profiling request to the right tool, recipe, and processes for the trainer actually being run — legacy diffusion (main_diffusion), diffusion V1 sync / colocate_async / separate_async (main_diffusion_v1), or Omni PPO V1 (main_omni). Use when asked to profile training or rollout, choose between nsys / npu / torch.profiler / torch_memory, decide which role and ranks to profile, or predict where trace artifacts will land."
---

# Profile a run

`docs/perf/profiler.md` owns the config surface (`global_profiler` + per-role
`actor_rollout_ref.{actor,ref,rollout}.profiler`, `reward.reward_model.rollout.profiler`),
the seven recipes, and the lightweight-footprint recipe. Open it — do not work
from a remembered procedure. This skill adds what the guide leaves implicit:
which trainer and mode you are profiling, which process owns the phase, and
which combinations are validated versus unverified.

## Step 0 — Identify the entrypoint and trainer mode first

Read them off the launcher before choosing anything: the `python -m
verl_omni.trainer.*` line plus its `trainer.use_v1=` and
`trainer.v1.trainer_mode=` overrides. `trainer.use_v1` defaults to `true` in
`diffusion_trainer.yaml`, so `main_diffusion_v1` runs V1 unless the launcher
sets `trainer.use_v1=False` explicitly — only that opt-out selects the legacy
trainer and its rules. Decide from the composed value, not from whether an
override is present. Recipes and caveats are mode-specific; transferring one
from another mode by memory is the top source of empty captures and wrong
support claims.

| Entrypoint | Selected by | Step-based profiling support |
| --- | --- | --- |
| `main_diffusion` (legacy) | `main_diffusion` called directly, or `main_diffusion_v1` with an explicit `trainer.use_v1=False` — it falls back to the legacy trainer | All tools: `nsys` (incl. controller step-scoped capture), `torch`, `torch_memory`, `npu` |
| `main_diffusion_v1` | `trainer.use_v1=True` (the default); mode `trainer.v1.trainer_mode` = `sync` / `colocate_async` / `separate_async` | `torch`, `npu`, and `nsys` validated — `nsys` step-scopes the worker ranks; the controller report spans the whole run; `torch_memory` unverified. In `colocate_async` the rollout window ends at the actor handoff; read `profiler.md` before planning a capture |
| `main_omni` (PPO V1) | every omni run except offline DPO (`algorithm.sample_source=offline` + `algorithm.trainer_type=direct_preference`) | `npu` documented (recipe 7); other tools come from upstream verl's PPO V1 — check `profiler.md` and the upstream guides before claiming them |

Label every plan item **validated / unverified / unsupported**, and re-check
`profiler.md` before claiming support — the matrix moves often (#641, #852,
#839). A combination neither this table nor the guide states is
**unverified**, not supported.

Mode constraints enforced at config load (fail-fast, not warnings):

- Diffusion V1 rejects controller-side `capture-range=cudaProfilerApi` when
  nsys steps are configured; worker-side capture settings are unaffected.
- Diffusion V1 rejects rollout profiling combined with
  `global_profiler.profile_continuous_steps=True`; actor-only continuous
  windows remain allowed.

Not enforced anywhere, so check it by hand: rollout and reward server
profiling needs its `tool_config.<tool>.discrete=True` (`torch` or `npu`). With
`False` the server's profiling gate stays off, start/stop are silently skipped,
and no server trace is written.

## Step 1 — Pick the tool by the question

| The question you are answering | Tool | Where it is documented |
| --- | --- | --- |
| Where does the step's wall-clock go? (phase overlap, Python control flow, rank straggler) | `nsys` | recipes 4 (legacy: step-scoped controller + workers; diffusion V1: step-scoped workers, whole-run controller report), 4a (legacy only) |
| Which ops/kernels dominate, and CPU vs CUDA / NPU? | `torch` / `npu` | recipes 1, 2 / recipe 7 |
| What is holding GPU memory / who OOMs? | `torch_memory` | recipe 3 |
| Is config B more compute-efficient than A? | MFU (no profiler) | `docs/perf/diffusion_mfu.md` — read `perf/mfu/actor`, **relative** only |
| Live dashboards across replicas / TransferQueue during a long run? | RL-Insight | `docs/start/rl_insight.md` |

A profiler answers "where is the time/memory in this step". MFU answers "how
efficient is this config vs another on the same setup" — it is a metric, not a
trace, and it over-estimates LoRA (it counts the full DiT forward+backward).

## Step 2 — Profile a few lightweight steps, never a full run

A full FlowGRPO step trace is hundreds of MB and slow to open. Every `examples/`
recipe forwards `"$@"` to its trainer config (`diffusion_trainer` or
`omni_trainer`) and Hydra resolves duplicates last-wins, so **append** footprint
overrides instead of editing the script — shrink `rollout.n`,
`pipeline.num_inference_steps`, resolution, and batch (see the guide's
lightweight recipe).

One step is the floor; pin these so nothing skips it:

```bash
trainer.total_training_steps=1 trainer.save_freq=-1 trainer.test_freq=-1 \
trainer.resume_mode=disable global_profiler.steps=[1]
```

Prefer a short run that records only interior steps, after warmup. For
continuous captures an interior step is the steady-state sample (the first
carries profiler startup, the last closes the window). For diffusion V1 `sync`
the ready-made lightweight launcher is
`examples/flowgrpo_trainer/sd35/profile_sd35_medium_ocr_lora_v1.sh` (runs 5
steps, records only steps 3–4 after warmup).

Keep `save_freq` / `test_freq` / `resume_mode` pinned in every case: the last
step force-triggers save/validation when `save_freq`/`test_freq` > 0, and a
leftover checkpoint auto-resumes past the profiled step, so profiling silently
never runs.

## Step 3 — Enable the profiler on the process that owns the phase

Each phase runs in a different process; enabling the wrong `*.profiler` yields
an empty trace. Trainer steps drive start/stop for every role below.

| Phase | Config key | Artifacts land in |
| --- | --- | --- |
| actor train / backward | `actor_rollout_ref.actor.profiler` | `{save_path}` |
| ref log-prob | `actor_rollout_ref.ref.profiler` — with LoRA, `actor_rollout_ref.actor.profiler`: the reference is the actor without the adapter, so the phase runs on the actor group | `{save_path}` |
| generation | `actor_rollout_ref.rollout.profiler` | `{save_path}/agent_loop_rollout_replica_{replica_rank}` |
| reward scoring | `reward.reward_model.rollout.profiler` | `{save_path}/reward_model/agent_loop_rollout_replica_{replica_rank}` |

`nsys` is the exception: Ray writes `*.nsys-rep` under
`/tmp/ray/session_latest/logs/nsight/` on each node (fixed by Ray) — only
`torch` / `torch_memory` / `npu` honor `global_profiler.save_path`.

These keys already exist in the composed config, so override with plain
`key=value` — a `+key=value` append fails with "An item is already at ...".

`*.rollout.profiler.ranks` are global ranks within the rollout workers, not
replica IDs or device IDs. Replica world size is `W = TP * DP * PP * SP`, with
`SP = ulysses_degree * ring_degree` for diffusion rollout (1 for omni and by
default): rank `r` selects replica `r // W`, and that replica index — not the
global rank you selected — names the `agent_loop_rollout_replica_*` directory.
In diffusion V1 `separate_async` the standalone replicas follow the `H` hybrid
(colocated) replicas, so their ranks start at `H * W`. Derive `H` from the
launcher as actor GPUs ÷ `W` (`trainer.nnodes * trainer.n_gpus_per_node / W`
under the default pool) and put that number in the capture plan before
selecting ranks. Concurrent NPU collectors must sit on physically disjoint
devices — check actual placement, not just rank numbers.

## Routing examples

- **Diffusion V1 `sync`, PyTorch, actor + rollout** — recipes 1 + 5 (the
  options apply to V1 launchers unchanged), or the SD3.5 lightweight launcher
  above. Rollout profiling forces `profile_continuous_steps=False`. Actor and
  rollout are separate worker groups; check **both** artifact sets for
  CPU/CUDA events — a clean training exit alone does not prove a trace was
  collected.
- **Diffusion V1 `separate_async`, NPU** — recipe 7 with the same overrides;
  the standalone rollout replicas are separate processes on dedicated GPUs, so
  pick actor and rollout ranks on disjoint devices. `global_profiler.steps`
  are trainer time windows, not the policy version of replay-buffered samples
  — correlate by ranks and trace content only (fully-async profiling is an
  open RFC, #712).
- **Omni PPO V1, NPU, colocated actor + rollout** — recipe 7 with an omni
  launcher (e.g.
  `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh`).
- **nsys timelines** — recipe 4: legacy diffusion step-scopes both the
  controller and the workers; diffusion V1 step-scopes the worker ranks only.
  The V1 controller still writes a report, but for the whole TaskRunner
  lifetime, because controller `capture-range` is rejected — keep it for the
  timeline, just do not expect step boundaries in it. Recipe 4a's aligned
  controller window is legacy-only. Omni requests go to upstream verl's PPO V1
  guides, not these diffusion recipes.

## Capture plan — the handoff

Before launching, state the plan in one block: **question → tool →
entrypoint/mode → role config keys + ranks → expected artifact paths →
validated/unverified status and limitations**. Resolve any unknown field
against the launcher or `profiler.md` first — an unknown field at planning
time becomes an empty trace at collection time.

## Gotchas (each has bitten a real run)

- **`nsys` output path**: fixed by Ray (see Step 3), not `save_path`.
- **Report hygiene**: reports may embed env vars such as `HF_TOKEN` unless
  `discard-environment` is set — scrub before sharing.
- **Do not hand-roll** `torch.profiler` / timers inside adapter or pipeline
  code. Workers are wrapped with `verl.utils.profiler.DistProfiler` and
  driven around each profiled step; an ad-hoc timer is fine for a throwaway
  local check but must never reach a PR.

## Further reading

- `docs/perf/profiler.md` — authoritative config surface and recipes. It has no matrix of its own: the per-trainer support matrix is Step 0 above, re-checked against the guide's per-recipe validation notes (recipe 4 carries the diffusion V1 statement).
- `docs/perf/diffusion_mfu.md` — MFU reporting and adding an estimator.
- `docs/start/rl_insight.md` — online observability dashboards.

<!--
MAINTAINER GUIDE — this file must stay a mode-aware router. Recheck the
support matrix whenever entrypoints, trainer modes, or profiler validation
status change (e.g. #712 for async profiling), and keep the
recipes, commands, and config reference in docs/perf/profiler.md — link, do
not copy.
-->
