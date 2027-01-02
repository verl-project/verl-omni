# PR Lint Checks

Last updated: 01/02/2027.

Apply `ready-for-ci` or any targeted GPU/NPU smoke label (`ci-core`, `ci-e2e-*`,
`ci-npu*`) to run the `Lint` reusable workflow (`.github/workflows/pr-lint.yml`)
as the unconditional first stage of `.github/workflows/pr-ci.yml` (single-use;
`drop-ci-labels.yml` removes labels containing `ci` on push).
`pr-ci.yml` gates `pr_lint` directly from live PR labels before dispatching
matching `cpu_unit_tests` and before allocating GPU or NPU smoke runners. The workflow runs every hook in `.pre-commit-config.yaml`
except `autogen-trainer-cfg`, which needs the training stack installed and runs in `pre-commit.yml`
instead (`grep -o 'pre-commit run [a-z-]*' .github/workflows/pr-lint.yml` prints the list),
CI-policy enforcement (`check_ci_policy.py`), and the checker regression suites listed under
"Running Locally".

The CI-policy check fails a PR that changes both protected checks (`.github/workflows/`,
`.github/actions/`, `tests/special_sanity/`, lint configuration) and implementation
(`verl_omni/`, `examples/`). Brand-new `check_*.py` and `test_*.py` files under
`tests/special_sanity/` are not protected checks, so they may ride with implementation changes.
Two PR kinds are exempt, provided their Ruff, mypy and pytest configuration stay unchanged: a pin
bump, and a PR whose title type is `refactor` (the workflow passes the PR title to the check;
after retitling a PR to `refactor`, re-apply `ready-for-ci` to re-run `pr_lint`.
A local run without `PR_TITLE` set applies no refactor exemption).
A pin bump is a PR that touches a dependency pin (`.github/*_pin.txt`, the dependency tables of
`pyproject.toml`, where a new or removed optional-dependency extra or dependency group does not count
but a change inside an entry present in both revisions does — `docker/Dockerfile.*`,
`uv.lock`, or a `requirements*.txt` at the root, under `docker/` or under `tests/`). The scope rules
`VO023` and `VO025` to `VO029` apply the same two exemptions without the lint-configuration restriction.

The `code-quality commit check` job runs inside `pr-lint.yml` whenever `pr_lint`
runs under `pr-ci.yml`. Review the changes going into each commit with
the [code-quality skill](../../.agents/skills/code-quality/SKILL.md) and add the
`Comment-Cleanup: done` trailer to its commit message after review. The job
verifies the trailer in every commit unique to the PR branch. A two-parent
merge is exempt when its second parent is the PR base or an ancestor of that
base, its first parent is not, and the commit tree matches a conflict-free
merge of those parents. That commit only joins upstream history. The trailer
is a self-reported declaration.

The `check_pr_format` workflow (`check-pr-format.yml`) runs `check_pr_title.py` and then
`check_pr_description.py` on every open pull request on open, push, reopen, edit, or draft-state change
(`ready_for_review`, `converted_to_draft`).
It runs on `pull_request_target` from the base branch with a read-only token and
executes no pull request code, so fork pull requests get the verdict without the maintainer approval a
`pull_request` run needs.
A description fails when it lacks any section heading of the template, spelled as the template spells it,
when the overview still holds only the template's placeholder, or when any template checklist item is dropped
or rewritten. Every template section and checklist item stays in the description; write `N/A` where a
non-checklist section does not apply, and append notes after a checklist item or as indented sub-bullets.
Draft pull requests may leave checklist boxes unchecked and `: ...` placeholders unfilled until ready for
review; once ready, every checkbox in the template's checklist sections (including any indented
sub-checkboxes) must be checked (`[x]`) and every `: ...` placeholder (such as the similar-PR query link and
AI-assistance statement) must be filled in. Truthfulness and accuracy of those declarations remain enforced
in review.

## Running Locally

```bash
# Check staged changes (reads the Git index without importing or running code)
uvx pre-commit run check-pr-lint

# Check comment cleanup trailers against the PR's target branch
uv run --no-project python tests/special_sanity/check_comment_cleanup.py upstream/main HEAD

# Run checker regression suites
uv run --no-project --python 3.12 --with pytest --with pyyaml --with ruff==0.12.2 pytest -q \
  tests/special_sanity/test_ci_policy.py tests/special_sanity/test_pr_lint.py \
  tests/special_sanity/test_ast_rules.py tests/special_sanity/test_comments.py \
  tests/special_sanity/test_example_recipes.py tests/special_sanity/test_comment_cleanup.py \
  tests/special_sanity/test_check_pr_description.py tests/special_sanity/test_check_docs_time_info.py \
  tests/special_sanity/test_type_coverage_check.py tests/special_sanity/test_workflow_label_gates.py \
  tests/special_sanity/test_drop_ci_labels.py tests/special_sanity/test_pr_ci_plan.py
```

## Rule Catalog

The checkers live under `tests/special_sanity/` (`check_pr_lint.py`,
`check_ast_rules.py`, `check_comments.py`, `check_example_recipes.py`,
`check_module_globals.py`, `check_ci_policy.py`, `check_pr_description.py`).

### Choosing the PR shape

Each row names the situation, the PR shape the repository expects, and the code or
doc that enforces or defines it; the rules themselves stay in `AGENTS.md`,
`.agents/rules/trainer.md` and the catalog below.

| Situation | Shape | Enforced or defined by |
| --- | --- | --- |
| Dependency pin, with the CI, docker, generated config and code adaptations it needs | one atomic PR | `is_pin_bump`; `AGENTS.md` "A pin bump is one atomic PR" |
| Pure refactor, no behavior change | one PR, type `refactor` | `is_refactor` |
| New engine class, agent loop or trainer | RFC first, then the allowlist change, then the PR that uses it | `VO020`–`VO022` |
| The core lacks a registry entry that fits (loss, advantage estimator, adapter) | the registration, in the algorithm's PR | the registry table in `.agents/rules/trainer.md`; `VO001`, `VO008` |
| The core lacks a worker interface (the two engine worker files) | the generic, default-off interface first; the mechanism and adapter second | `VO023`; `AGENTS.md` "worker interface lands first" |
| The core lacks a pipeline hook and no new core call site is needed | hook, first caller and adapter in one PR (hooks live in `verl_omni/pipelines/`) | `.agents/rules/trainer.md` "never add hooks speculatively"; no core path, so `VO028` is silent |
| A pipeline hook and a new call site in `trainer/`, `workers/` or `agent_loop/` | `[1/2]` the call site and the hook's no-op signature, `[2/2]` the adapter — or one PR when the maintainer waives `VO028` | `VO028` |
| Model or algorithm integration | its `verl_omni/pipelines/<pkg>/` plus recipe, docs and tests | `VO028` |
| Speed-up | `perf` in the title, generic or inside one pipeline; a core change it needs lands first | `VO028`; the template's performance evidence block |
| Change spanning two engine backends | shared engine module or `DiffusionModelBase` hook first; a change that must span backends is a `refactor` PR with an RFC | `VO027` |
| Any PR | one coherent change, at most 5000 changed lines, no committed binary asset | `VO029`, `EX003` |

### Python Architecture & Contract Rules (`VO001`–`VO033`)

| Codes | Scope | Enforced Contract |
| --- | --- | --- |
| `VO001`, `VO008` | Shared trainer, worker, agent loop, and pipeline contract modules | Extend via registries and shared interfaces rather than importing concrete pipelines or dispatching on model-name literals. |
| `VO002` | Rollout workers and adapters | Depend on shared rollout contracts instead of training engine internals. |
| `VO003` | `verl_omni/` | Reuse public APIs across packages and sibling reward scorers; keep private `_` helpers within their owning package (`reward_utils` stays shared). |
| `VO004`, `VO005` | Pipeline helpers and Qwen-Image rollout adapters | Use explicit sampling seeds rather than hashing request IDs; compute padded Qwen-Image RoPE lengths with `txt_seq_lens_from_embeds()`. |
| `VO006`, `VO007`, `VO013`, `VO017` | `tests/` | Check or propagate `pytest.main()` exit status; name CPU tests `test_*_on_cpu.py`; use GPU topology helpers instead of bare `torch.cuda.is_available()` skips; assert behavior directly rather than grepping `verl_omni/` source text. |
| `VO009`, `VO010` | `verl_omni/pipelines/` | Keep training and omni rollout adapters stateless (`@classmethod`/`@staticmethod`); import pipeline packages and registered adapter modules from their `__init__.py` entrypoints. |
| `VO011` | Config dataclasses | Inherit `BaseConfig` (or a subclass), avoid `frozen=True` and `Literal[...]`, provide defaults (or `omegaconf.MISSING`, never `dataclasses.MISSING`), unconditionally call `super().__post_init__()` in subclasses, and export in `__all__`. |
| `VO012`, `VO016` | Reward managers and scorers | Keep HTTP client imports in scorers rather than reward managers; propagate `ArtifactContractError` before broad fallback handlers. |
| `VO014` | `verl_omni/`, `tests/`, `examples/` | Pass local model and data paths via configuration or test fixtures instead of hardcoded `/home/`, `/Users/`, `/user/`, `/nfs/`, `/mnt/`, or `/root/` literals. |
| `VO015`, `VO018` | Public APIs (`__all__`, registered classes, shared pipeline contracts, `compute_score*`) | Require concise contract docstrings (`VO015`) and explicit parameter/return type annotations (`VO018`). |
| `VO019` | Changed `verl_omni/` modules | Remove unused private or unexported top-level functions, wire a caller, or export them in `__all__`. |
| `VO020`, `VO021`, `VO022` | Engine, agent-loop and trainer registration | Algorithm and model PRs extend the existing engine, agent loop and trainer through registered adapters and hooks; a new engine class, agent-loop module or trainer class is an infrastructure change with its own RFC, and joins the allowlist in `check_ast_rules.py` in a prerequisite PR that cites it. `VO020` sees `EngineRegistry.register` anywhere under `verl_omni/`; `VO021` sees every module under `verl_omni/agent_loop/` other than `SHARED_AGENT_LOOP_MODULES` and every `verl_omni/experimental/*agent_loop*.py` other than `EXPERIMENTAL_AGENT_LOOP_EXEMPT_FILES`; `VO022` sees `Trainer` and `TaskRunner` names in the house suffixes (`V<n>`, `Sync`, `ColocateAsync`, `SeparateAsync`) and subclasses of the named trainers, and skips the entry-point task runners in `TRAINER_NAME_EXEMPT_CLASSES` by name only, so a subclass of one still fails. |
| `VO023`, `VO024` | `verl_omni/workers/engine_workers.py`, `omni_engine_workers.py` | An algorithm or model PR does not edit the shared engine worker: a generic, opt-in worker interface lands first in its own PR (`VO023`), and worker code stays free of algorithm names (`VO024`, one finding per reference; the references already on `main` are frozen by the baseline). |
| `VO025`, `VO026` | Shared engine worker diffs | A mostly-moved (re-indentation excluded) or large (over 60 changed lines) worker diff does not travel with other `verl_omni/` changes: it lands in its own PR, separate from the mechanism that uses it. Pin bumps and `refactor` PRs are exempt from `VO023`, `VO025` and `VO026`. |
| `VO027`, `VO028` | PR scope across engines, adapters and the shared core | Backend engines are decoupled: a PR edits at most one of `workers/engine/{fsdp, megatron, veomni}/` (`VO027`, one finding per backend file). A model or algorithm PR edits its adapter package without the shared core — `verl_omni/workers/`, `trainer/`, `agent_loop/`, except YAML and `.py` modules that define no top-level function under `workers/config/` and `trainer/config/`, and the loss and advantage registries `diffusion_algos.py` and `omni_algos.py`; the core change lands first as its own generic, default-off PR (`VO028`, one finding per core file, deletions included). Pin bumps and `refactor` PRs are exempt. |
| `VO029` | Whole diff | A PR changes at most 5000 lines (additions plus deletions over every tracked path, rename-aware; a binary counts nothing): split along the tests, recipe or tooling seam, and keep each `[N/N]` member under the cap. One finding, on the file with the most changed lines. Pin bumps and `refactor` PRs are exempt. |
| `VO030` | `verl_omni/` modules | Avoid import-time `asyncio` synchronization/queue primitives (top-level, class body, immediately invoked lambdas, or function defaults) and runtime-mutated bare module containers (`dict`/`list`/`set` literals, comprehensions, or `collections`/`weakref` containers; only `*_REGISTRY` names are exempt, while pre-existing registry internals and locked reward caches remain grandfathered by incremental diffing). |
| `VO031` | Changed `verl_omni/` modules (and unchanged definers whose last consumer import was removed) | Remove unused private or unexported module-level bindings (plus unused `workers/config/` or `trainer/config/` `__all__` constants and bindings orphaned by removing their last consumer import) with zero own-file and zero AST-verified external references. |
| `VO032` | `verl_omni/{workers,trainer}/config/` modules | Keep config constants out of `__all__` unless an external production module (`verl_omni/`, `examples/`, `scripts/`, or `tools/`) imports them; suggests combined `__all__` removal and inlining when single-scope and not reassigned at module scope. |
| `VO033` | `verl_omni/` modules | Inline single-scope constants in `verl_omni/{workers,trainer}/config/`, and private or explicitly unexported single-use scalar constants (including single-use function defaults; excluding long multiline text templates, lookup tables, reassigned bindings, and externally referenced symbols) or single-element membership constants (`_ENGINES = {"engine"}` used only with `in`/`not in`). |
| `VO034`, `VO035` | `verl_omni/` module paths | A shared helper lives in a `verl_omni/utils/<domain>/` package and a helper one subsystem uses next to its owner, never as a module at the `utils/` root (`VO034`); a module under a top-level package outside `TOP_LEVEL_PACKAGES` is a new package, an infrastructure change that adds the name in `check_ast_rules.py` first (`VO035`). |

### Isolated Ruff Rules

`check_pr_lint.py` also runs Ruff with isolated settings and `--ignore-noqa` so
PR-local config cannot silence checks:

- **Production (`verl_omni/`)**: catches unused/redefined names, complexity > 15
  (`C901`), silent exception suppression (`S110`, `S112`, `E722`, `B012`),
  mutable defaults (`B006`), loop-variable capture (`B023`), invalid `__all__`
  exports, unchecked `subprocess.run` (`PLW1510`), unawaited/discarded async
  tasks (`RUF006`), `open()` without context managers (`SIM115`), `eval`/`shell=True`
  (`S307`, `S602`), `breakpoint()` (`T100`), commented-out code (`ERA001`), and
  new `global` statements across `verl_omni/` (`PLW0603`).
- **Tests (`tests/`)**: enforces `T100` and `PT015` (use `pytest.fail()` for
  intentional failures) alongside repository Ruff checks.

### Comment, Docstring & Documentation Rules (`CM001`–`CM005`)

These rules also apply to Python files under `scripts/` and `tools/`.

- `CM001`–`CM003`: reject edit/step narration, decorative banners, and echo
  comments that merely restate the next line of code.
- `CM004`: reject boilerplate headers (`Necessity:`/`Motivation:`), filler
  phrases, and trivial private docstrings that only repeat the signature.
- `CM005`: reject PR, RFC, and issue tracker references in comments, docstrings,
  shell recipes, and documentation; make code and docs self-explanatory.

### Example Recipe Rules (`EX001`–`EX009`)

- `EX001`, `EX005`, `EX002`: require valid `bash -n` syntax, LF endings, no
  trailing spaces after `\` continuations, `#!/usr/bin/env bash` with `set -e`
  and `set -o pipefail`, and trailing double-quoted `"$@"` override forwarding
  in `run_*.sh`.
- `EX003`, `EX004`, `EX006`: disallow committed binary assets anywhere in
  the tree — images, video, audio, arrays, weights, archives, PDFs, office
  files, or any file Git classifies as binary — with `docs/assets/` as the
  only allowlist (attach evidence with `gh pr comment --attach` or in the web
  UI instead; the rule sees every path, runs before the pin-bump and
  `refactor` exemptions, and ignores deletions); `README_*.md` variants,
  `dataprocess/`, duplicate nested directories, and `.venv/bin/python`.
- `EX007`, `EX008`, `EX009`: catch orphaned/duplicate Hydra overrides, hardcoded
  secrets/device lists/Ascend `source` paths/private IPs/`cd /...`/host-wide
  `pkill`/`pip install`, and require accelerator variant scripts (`_npu`, `_mlu`,
  `_amd`, `_rocm`) to delegate to an existing sibling GPU recipe.

## Baseline & Testing Scope

`check_pr_lint.py` compares the PR head against the merge base so legacy issues
remain quiet while newly introduced findings fail. Static rules complement, and
do not replace, behavioral tests: validate boundary contracts in L1 CPU tests
and numerical/rollout parity in L2 smoke tests (see
[Testing Guide](testing_guide.md)).
