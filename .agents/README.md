# `.agents/` — Agent rules & skills for verl-omni

Repo-local guidance for AI-assisted contributions, complementing the mandatory
contribution policy in [`AGENTS.md`](../AGENTS.md) / [`CLAUDE.md`](../CLAUDE.md).

Check enforcement claims against the current hook scripts, config and call sites.
Distinguish automated gates from review conventions; a passing hook covers only
its configured scope. External templates are references, not additional policies.

## Division of labour

- **[`docs/contributing/`](../docs/contributing/) is authoritative for procedures.**
  Integration guides, testing procedures and the pitfalls reference live there.
  Link to them instead of maintaining another copy here.
  When you add a new guide there, also list it in
  [`CONTRIBUTING.md`](../CONTRIBUTING.md).
- **`skills/`** are **routers and deltas**: they classify the task, name the guide
  that owns it, and add only what the guide does not cover. Invoked as `/<skill>` or
  auto-loaded by description.
- **`rules/`** carry **contracts and invariants**: the signature a manager calls,
  what a pre-commit hook actually greps for, which filename suffix CI selects. They
  load automatically for files matching their `paths:` frontmatter.

A fact belongs in exactly one place. When a guide and a file here would say the same
thing, the guide wins and the file links to it.

## `rules/`

| Rule                              | Applies to                                                    | Key point |
| --------------------------------- | ------------------------------------------------------------- | --------- |
| [code-style](rules/code-style.md) | everywhere                                                    | automated scope versus conventions; runtime boundaries, shell recipes, contextual reuse and performance |
| [trainer](rules/trainer.md)     | `verl_omni/trainer/**`, `verl_omni/workers/**`, `verl_omni/agent_loop/**` | the shared core is model- and algorithm-agnostic; extend via registries, not trainer forks |
| [pipelines](rules/pipelines.md)   | `verl_omni/pipelines/**`                                      | dispatch is by registry key and registration is an import side effect; training adapters are never instantiated |
| [reward](rules/reward.md)         | `verl_omni/utils/reward_score/**`, `verl_omni/reward_loop/**` | scorers are selected by config, not by the `data_source` dispatcher; managers call by keyword |
| [config](rules/config.md)         | `verl_omni/trainer/config/**`, `verl_omni/workers/config/**`  | inherit verl's `BaseConfig`, declare `_mutable_fields`, regenerate the YAMLs |
| [testing](rules/testing.md)       | `tests/**`, `test_*.py`                                       | `validate-structure` placement gate, `VO007` `_on_cpu` suffix, and CPU test signal/runtime invariants |

## `skills/`

| Skill                                                | Use for                                                        |
| ---------------------------------------------------- | -------------------------------------------------------------- |
| [code-quality](skills/code-quality/SKILL.md)         | mandatory comment cleanup before every PR commit; carries the `Comment-Cleanup: done` trailer |
| [commit-and-pr](skills/commit-and-pr/SKILL.md)       | commit trailers, `[{modules}] {type}:` titles, duplicate-work checks, AI-assistance disclosure |
| [add-pipeline](skills/add-pipeline/SKILL.md)         | routing a model / algorithm integration to the right guide under `docs/contributing/` |
| [add-reward-score](skills/add-reward-score/SKILL.md) | a new reward scorer plus the config overrides that select it    |
| [run-cpu-tests](skills/run-cpu-tests/SKILL.md)       | CPU CI deltas over `testing_guide.md`, in-process Hydra/mock idioms, and `--durations` checks |
| [code-review](skills/code-review/SKILL.md)           | report-only self-review and review of others: necessity-first, verl-omni correctness checks, compact posted findings |
| [profile](skills/profile/SKILL.md)                  | select a profiler and capture the relevant processes/workload |
| [perf-tuning](skills/perf-tuning/SKILL.md)          | measured, regression-safe workflow for speeding up a Python/PyTorch hot path |
| [rl-insight-tune](skills/rl-insight-tune/SKILL.md)   | tune verl-omni configuration using RL-Insight metrics and timelines |
| [train-infer-consistency](skills/train-infer-consistency/SKILL.md) | rollout / actor consistency collection and analysis using MindStudio skills |
| [experiment-campaign](skills/experiment-campaign/SKILL.md) | bounded optimisation sessions: PRELUDE→ENABLEMENT→FRAMEWORK→KERNEL→SWEEP→CLOSE, keep/revert on re-measured evidence, append-only round log, recipe KB |

`commit-and-pr` holds the authoritative module list; other files link to it rather
than duplicating it.

## Other agent tools

The files live here. `.claude/` and `.codex/` are symlinks to the `skills/` and
`rules/` directories in this one, so each tool finds the same content at the path it
looks for:

```
.claude/skills -> ../.agents/skills      .codex/skills -> ../.agents/skills
.claude/rules  -> ../.agents/rules       .codex/rules  -> ../.agents/rules
```

Whole directories, not per-file links — a skill added under `.agents/` shows up in
both without anyone remembering to link it. Add content only here; `CLAUDE.md` →
`AGENTS.md` is the same arrangement one level up.

## Maintaining these files

- Verify before you edit. Read the enforcement script, count the occurrences, read
  the source — a convention with zero occurrences in the tree is not a convention.
- Prefer a command over a snapshotted number, so the file cannot silently go stale.
- Each skill ends with a `MAINTAINER GUIDE` comment naming what invalidates it.
- Editing agent instructions is itself governed by
  [`docs/contributing/editing-agent-instructions.md`](../docs/contributing/editing-agent-instructions.md).
