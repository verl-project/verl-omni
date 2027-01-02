### What does this PR do?

> Add **concise** overview of what this PR aims to achieve or accomplish. Reference related GitHub issues and PRs that help with the review.

> PR title format (checked automatically by CI): `[{modules}] {type}: {description}` (prepend `[BREAKING]` for breaking API/config/CLI changes, or `[N/N]` for stacked PRs; e.g. `[BREAKING][diffusion, fsdp] feat: new rollout scheduler`). Allowed `{modules}`: `fsdp`, `vllm_omni`, `rollout`, `trainer`, `ci`, `training_utils`, `recipe`, `ray`, `worker`, `single_controller`, `misc`, `perf`, `model`, `algo`, `env`, `tool`, `ckpt`, `doc`, `data`, `cfg`, `reward`, `diffusion`, `omni`, `tests`, `docker`. Allowed `{type}`: `feat`, `fix`, `refactor`, `chore`, `test`.

> Keep every `###` section and every checklist item of this template in the description: the PR format check rejects a description that drops one, and once the PR is ready for review it rejects unchecked boxes and unfilled `...` placeholders. Write `N/A` where a non-checklist section does not apply, and append notes after a checklist item or as indented sub-bullets.

### Test

> List the test commands you ran and their results. Add CPU unit tests as `tests/<module>/test_*_on_cpu.py` (auto-collected by CI; do not edit `.github/workflows/`); add a GPU/NPU smoke test only when a reviewer asks, since every registered script spends accelerator time on each smoke run. If the change touches `verl_omni/trainer/`, `verl_omni/workers/` or `verl_omni/agent_loop/`, name the models and algorithms that exercise it.

> Attach figures with `gh pr comment <pr> --body-file <notes.md> --attach '<figure.png#Alt text>'` (GitHub CLI 2.99 or newer; a `![alt](./figure.png)` reference in the notes is rewritten to the hosted asset, and `gh pr edit --attach` attaches to the description) or by dragging them into the web UI. Never commit images, videos or arrays (the lint rejects them). A curve, a chart or a before/after grid is strongly preferred over plain text.

> Fill in the sub-bullets below that match this PR and delete the other sub-bullets; keep **Known gaps** whenever something is missing. The `###` sections themselves stay.

- **Algorithm or model integration** (a new model, algorithm, or the recipe that proves one): a reward curve on GPU/NPU showing convergence over a long run (hardware and step count in the heading), a baseline-vs-this-PR table, a precision or agreement check, and before/after samples when the output is media. A convergence curve is required before review; if the run does not exist yet, say so under **Known gaps** and the review waits for it.
- **Performance** (`perf` in the title): matched baseline vs candidate on the affected stage and the end-to-end step, on a named accelerator; a numerical comparison against the baseline; a chart over a table over prose.
- **Bug fix**: the root cause and how it was identified; a regression test that fails on the base and passes here, or the exact repro; a chart of the failing behavior before and after when one exists.
- **Refactor, reward scorer, data processing, docs, CI, tests, pin bump**: the check that proves the change did what it claims and nothing else — the test suite or checker regression that covers it with its counts, the doc build, the scorer's outputs on named samples, the parity check that shows a refactor changed no number — and its result.
- **Known gaps** (any kind): what the evidence does not yet show — for example, the convergence run exists only as a short smoke — so the reviewer knows before reading.

### API and Usage Example

> Demonstrate how the API changes if any, and provide usage example(s) if possible.

```python
# Add code snippet or script demonstrating how to use this
```

### Design & Code Changes

> Demonstrate the high-level design if this PR is complex, and list the specific changes.

### Checklist

> [!IMPORTANT]
> Read the [Contribute Guide](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md). Keep every item below and check every box before marking this PR ready for review (append notes inline or as indented sub-bullets; do not delete or rewrite items).

- [ ] Search for similar PRs. Paste at least one query link here: ...
- [ ] Apply [pre-commit checks](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md#code-linting-and-formatting).
  - Run `pre-commit install && pre-commit run --all-files --show-diff-on-failure --color=always`, or note any skipped hook under `### Test`.
- [ ] Confirm a human submitter reviewed every changed line and takes responsibility for this PR.
- [ ] State whether AI assistance was used, which tool, and what it did: ...
- [ ] Disclose AI-assisted comments, replies, and reviews clearly; human-written posts stay unmarked.
  - See the [AI collaboration](https://github.com/verl-project/verl-omni/blob/main/docs/community/ai-collaboration.md) guide.
