### What does this PR do?

> Add **concise** overview of what this PR aims to achieve or accomplish. Reference related GitHub issues and PRs that help with the review.

> Keep every `###` section of this template in the description: the PR format check rejects a description that drops one. Write `N/A` where a section does not apply.

### Checklist Before Starting

- [ ] Search for similar PRs. Paste at least one query link here: ...
- [ ] Format the PR title as `[{modules}] {type}: {description}` (This will be checked by the CI)
  - `{modules}` include `fsdp`, `vllm_omni`, `rollout`, `trainer`, `ci`, `training_utils`, `recipe`, `ray`, `worker`, `single_controller`, `misc`, `perf`, `model`, `algo`, `env`, `tool`, `ckpt`, `doc`, `data`, `cfg`, `reward`, `diffusion`, `omni`, `tests`, `docker`
  - If this PR involves multiple modules, separate them with `,` like `[diffusion, doc]`
  - `{type}` is in `feat`, `fix`, `refactor`, `chore`, `test`
  - If this PR breaks any API (CLI arguments, config, function signature, etc.), add `[BREAKING]` to the beginning of the title.
  - Example: `[BREAKING][diffusion, fsdp] feat: new rollout scheduler`

### Test

> List the test commands you ran and their results. If the change touches `verl_omni/trainer/`, `verl_omni/workers/` or `verl_omni/agent_loop/`, name the models and algorithms that exercise it.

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

### Checklist Before Submitting

> [!IMPORTANT]
> Please check all the following items before requesting a review, otherwise the reviewer might deprioritize this PR for review.

- [ ] Read the [Contribute Guide](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md).
- [ ] Apply [pre-commit checks](https://github.com/verl-project/verl-omni/blob/main/CONTRIBUTING.md#code-linting-and-formatting): `pre-commit install && pre-commit run --all-files --show-diff-on-failure --color=always`
- [ ] Add / Update the documentation.
- [ ] Add unit test(s) to [the CI workflow](https://github.com/verl-project/verl-omni/tree/main/.github/workflows) to cover the code. A GPU/NPU smoke test is not required with an integration: add one when a reviewer asks, since every registered script spends accelerator time on each smoke run. If tests are not feasible, explain why: ...
- [ ] State whether AI assistance was used, which tool, and what it did.
- [ ] Disclose AI-assisted comments, replies, and reviews clearly. Human-written posts stay unmarked. See the [AI collaboration](https://github.com/verl-project/verl-omni/blob/main/docs/community/ai-collaboration.md) guide.
