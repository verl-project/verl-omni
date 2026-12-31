---
name: code-review
description: "Review a verl-omni change before submission, or review someone else's PR. Use for self-review and for AI-assisted review of others. Report-only: necessity-first, with verl-omni wire, media, distributed, and weight-sync checks. Never edits files."
---

# Code review

Review the **whole** change, not only its latest commit. Keep the report
proportional to the diff; a small fix does not need a technical essay.

Report-only — do **not** edit, commit, or push as part of reviewing. Once the
contributor makes fixes, load [commit-and-pr](../commit-and-pr/SKILL.md) for the
commit/PR conventions and [run-cpu-tests](../run-cpu-tests/SKILL.md) for tests.

This skill covers two jobs:

- **Self-review:** the contributor's own branch, before opening or updating a PR.
- **Review of others:** someone else's pull request.

## 1. Isolate the working tree

Self-review inspects the current branch, including `git diff --cached` and
`git diff` for uncommitted work.

When reviewing someone else's PR, never switch, create, rebase, or dirty the
current branch. Pass the PR number: `gh pr diff <N>` and
`gh pr view <N> --comments`. Default `gh pr diff` / `gh pr view` follow the
current branch, and `gh pr view` without `--comments` omits comment and review
bodies. `--comments` still omits inline review-thread comments; fetch those with
`gh api --paginate repos/<owner>/<repo>/pulls/<N>/comments`. For repo-wide context, use a
throwaway detached worktree at the fetched head (`pull/<N>/head`). Remove that
worktree when the review ends.

## 2. Establish scope

Identify the intended base and its remote; a stacked PR may not target `main`.
Record the exact base and head SHAs, then inspect the whole three-dot diff.

Self-review:

```bash
git remote -v
git fetch <base-remote> <base-branch>
git rev-parse <base-ref> HEAD
git diff <base-ref>...HEAD
```

Review of others, from the detached worktree or with `gh`, never from the
current branch `HEAD`:

```bash
gh pr view <N> --json title,body,baseRefName,baseRefOid,headRefOid
gh pr diff <N>
gh pr view <N> --comments
gh api --paginate repos/<owner>/<repo>/pulls/<N>/comments
```

Do not replace this with a last-commit review. A two-dot comparison against newer
`main` includes main-only changes; check the merge base before calling those
regressions. Use individual commits for history, not to omit parts of the final
diff. Re-check affected evidence if the reviewed head changes.

Read the full conversation each round, including issue comments, review bodies,
and inline review-thread comments. Do not infer status from the head timestamp:
feedback newer than the head commit may be retracted or answered without a
new commit. Check summaries against the source.

## 3. Read the applicable rules

`AGENTS.md` is the top-level contract. Read the current guides, not a remembered
copy. Formatting and project-specific conventions belong to these sources:

| Area | Guide |
| --- | --- |
| code style, runtime boundaries, shell recipes | `.agents/rules/code-style.md` |
| config dataclasses / generated YAML | `.agents/rules/config.md` |
| diffusion pipelines / adapters | `.agents/rules/pipelines.md`, `docs/contributing/integrating_a_diffusion_model.md` |
| diffusion algorithm | [add-pipeline](../add-pipeline/SKILL.md) selects the policy-gradient or direct-preference guide |
| reward scorers | `.agents/rules/reward.md` |
| tests | `.agents/rules/testing.md`, `docs/contributing/testing_guide.md` |
| recurring traps | `docs/contributing/common_pitfalls.md` |
| CI / GPU smoke | `docs/contributing/ci_cd.md`, `docs/contributing/gpu_smoke_tests.md` |
| GitHub discussion | `docs/community/ai-collaboration.md` |

## 4. Review in necessity-first order

Inspect changed lines **and their execution context**. Flag in this order. A
user-named focus adds an axis; it does not replace the order.

1. **Necessity.** For every addition ask why it exists. Hooks, protections,
   abstractions, and defensive checks must justify themselves. Default: delete it.
2. **Scope.** One goal per change. Work beyond it drops or splits to its own PR.
3. **Silent fallbacks.** Catch-and-continue, version-compat branches, silent
   downgrades, and untracked fallbacks: drop them and fix formally.
4. **Reuse.** Prefer extending existing infra over a parallel mechanism.
5. **Correctness.** Tensor shape/dtype/device, gradients, wire compatibility,
   concurrency, resource lifetime, plus the project checks below.
6. **Tests and evidence.** A test ships only for a non-trivial change with a
   distinct failure mode. Choose the layer from the testing guide: L1 CPU, L2
   GPU smoke, L3 numerical comparison, L4 real-weight convergence.
7. **Readability and docs.** Flag names that hide intent, and docs that drift
   from the code contract.
8. **Style last.** Formatter, typing, and naming nits stay low priority.

Mark an issue **blocking** or **non-blocking** from its impact. Missing critical
validation can block; a naming preference usually cannot. Do not invent findings
to avoid saying the code is sound, or impose source-line limits, blanket bans on
framework hooks, or formatter-only nits.

Project-specific checks:

- **Wire compatibility:** for protocol-preserving refactors, keep valid
  `prompt_token_ids`, `multi_modal_data` and `extra_fields` intact end to end.
  Unsupported or conflicting fields must not disappear silently.
- **Media contracts:** use `DiffusionIOSpec` / `media_kind` rather than guessing
  modality from `ndim` or a dimension equal to three.
- **Distributed paths:** verify actual replica/rank allocation, sample ordering
  and loss normalization, not just a parsed config or a printed parallel degree.
- **Weight sync:** trace export, name/shape/scaling conversion, binding and use.
  A tensor count or active adapter ID alone cannot prove value-correct binding.
- **Surgical scope:** flag unrelated cleanup and orphaned code caused by this
  change; do not demand refactoring pre-existing debt unrelated to the goal.
- **Module-level constants and state:** check whether new module-level bindings
  genuinely need module scope or widen `__all__` without real consumers, whether
  state belongs on an instance/config/caller with an explicit cache bound and
  event-loop lifecycle, and avoid demanding inlining for legitimate
  compiled patterns, multiline templates, or hot-path allocations (see
  `.agents/rules/code-style.md`).
- **Performance:** host/device synchronization, allocation, hot-loop overhead,
  and measured workload equivalence. Timing claims identify the baseline,
  workload, hardware, warmup, and samples.
- **Pins and gates:** check `.github/*_pin.txt` before blaming the patch for an
  import failure. Read each automated gate's actual scope. "Engine initialized"
  is not a completed GPU e2e.

Verify every finding against the tree, call paths, tests, and cited refs. Do not
trust the PR story. Resolve cited issues, PRs, and commits and check that they
cover the claim. Do not infer AI authorship from code style.

## 5. Self-review report

Keep a proportional four-part report:

- **Purpose:** the problem, the mechanism, and why the change is needed. Trace
  callers and consumers. Check whether an existing implementation already solves
  it.
- **Quality and correctness:** findings from the order above, each with
  severity, `path:line`, triggering path, impact, and a concrete fix.
- **Goal completeness:** unmet requirements, unsupported configurations,
  prerequisite PRs, and changed defaults. An intentional limitation must not be
  presented as implemented support.
- **Validation:** separate what you ran from author-reported evidence. Give the
  exact command and result, or **not run**. Associate logs with the tested
  SHA/config. CPU tests, GPU trainer completion, performance, and convergence
  are different claims.

On a private self-review report, tag findings **[verified]**, **[likely]**, or
**[unchecked]**. Keep unchecked items as coverage gaps, not confirmed defects.

End with **READY / NEEDS CHANGES**, blocking actions, and residual risks. READY
means no blockers for the stated scope, not proof of untested GPU behavior or
convergence. This verdict is a contributor self-check, not a GitHub review
state. If there are no findings, say what supports that conclusion.

## 6. Posted review of someone else's PR

Keep the posted review compact. Each finding is `path:line`, an imperative ask,
and at most one supporting fact. Verify silently; do not decorate posted
findings with `[verified]` tags.

Register follows the poster's role. A non-committer posts suggestions: findings,
evidence, and fix directions, with no merge-gating verdict. CI admission and
merge verdicts belong to committers.

A re-review accounts for every previously posted finding: fixed, still open, or
retracted with evidence, in terms the author can resolve.

Do not infer AI authorship from style. Never check off human review on someone
else's behalf.

## 7. Final cite and wording pass

Before handing over or posting a review, re-read every finding at its cite.
Check that each `path:line` matches the tree, that no word overstates the code,
that links resolve, and that the posted shape holds. This pass checks words
only: no new findings and no re-scoring. Fix or retract mismatches before
handover.

## 8. Handoff, not automatic publication

Iterate after the contributor fixes findings. Keep review notes out of the code
diff. Suggest updating the PR description when scope or evidence changes.

Publishing follows `AGENTS.md` and `docs/community/ai-collaboration.md`: draft
review comments and replies for the user, and post only what they asked for and
approved word for word. An AI-assisted review posted from a human account must
clearly disclose that it was AI-assisted. Name the tool or model only when
verified. A concise recommended example is `AI-assisted review — <tool>`.

When asked to suggest reviewers, use `docs/community/governance.md` for ownership
and `.github/CODEOWNERS` for path routing (last matching rule wins). Suggest at
most two relevant owners; do not automatically tag them.

<!--
MAINTAINER GUIDE — Keep rule details in .agents/rules/ and procedures in docs/.
Recheck this rubric when review permissions, wire contracts or CI gates change.
-->
