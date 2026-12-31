# Testing Guide

Last updated: 12/31/2026.

This guide explains the test hierarchy for `verl_omni`, starting with L1 CPU tests and leaving room for higher layers such as L2 GPU smoke tests.

## Table of Contents

- [Test Hierarchy](#test-hierarchy)
- [Choosing a Layer](#choosing-a-layer)
- [L1 CPU Tests](#l1-cpu-tests)
  - [Scope](#scope)
  - [File Naming](#file-naming)
  - [Placement](#placement)
  - [CI-Test Tier](#ci-test-tier)
  - [Coverage](#coverage)
  - [Test Quality and Runtime Budget](#test-quality-and-runtime-budget)
  - [Local Commands](#local-commands)
  - [Adding a New L1 Test](#adding-a-new-l1-test)
- [Higher Layers](#higher-layers)

## Test Hierarchy

The project uses a layered testing model. Lower layers should be cheaper, faster, and more deterministic. Choose the lowest layer that can catch the regression.

| Layer | Purpose | Typical Environment |
| --- | --- | --- |
| L1 | CPU-only unit and lightweight integration tests | GitHub-hosted CPU runner |
| L2 | GPU smoke tests for tiny end-to-end paths | GPU runner with tiny-random models |
| L3 | Backend or numerical comparison tests | GPU runner with fixed seeds |
| L4 | Real model and dataset validation | Scheduled or manually triggered jobs |

## Choosing a Layer

| Question | Layer |
| --- | --- |
| Does it run fully on CPU and validate API, config, data, reward, adapter, or utility behavior? | L1 |
| Does it require GPU and run a tiny-random model for one or two end-to-end training steps? | L2 |
| Does it compare numerical metrics or performance across backends for short fixed-seed runs? | L3 |
| Does it use real model weights and real datasets to validate convergence curves? | L4 |


## L1 CPU Tests

L1 is the current primary CI test layer. Use it for lightweight CPU coverage that can run quickly and deterministically on every pull request.

### Scope

Use L1 for lightweight coverage of:

- Config validation, override precedence, and Hydra composition.
- Dataset parsing, tensor conversion, collation helpers, and data-source metadata.
- Reward-score functions and reward managers that run without model inference.
- Loss functions, advantage computation, registries, and metric utilities.
- Pipeline or adapter boundary behavior that can be tested with mocks.

Do not use L1 for GPU kernels, Ray clusters, rollout engines, real checkpoints, or full trainer smoke scripts. Put those in L2 or above. Only three L1 files use local Ray workers. One checks reward actor cancellation and restart. The second checks how the V1 actor mesh distributes batch shards. The third checks TransferQueue checkpoint recovery on a real Ray cluster. They run in one step on three `--dist loadfile` workers, so each file keeps a fresh process.

No test is skipped in CI. Any `skipif`, `importorskip`, `pytest.skip` or `xfail` in the unit job fails it via `tests/special_sanity/check_test_budget.py`, which enforces a skip ceiling of zero. A test that needs an optional dependency gets that dependency declared in `pyproject.toml` and installed by the workflow; a test that cannot run on CPU belongs to the GPU or NPU tier, not behind a skip guard. Tests that need a stack only the GPU image ships (boogu-image) live beside the CPU tests without the `*_on_cpu` suffix and run in the GPU component lane (`run_gpu_smoke_core.sh` test 11). Megatron-gated tests are not in the suite until a CI tier installs Megatron-Core.

### File Naming

L1 tests must end with `_on_cpu.py`. The CPU workflow writes a temporary `pytest.ini` that sets:

```ini
[pytest]
python_files = *_on_cpu.py
```

### Placement

Place tests under the top-level module they cover. For example:

- `verl_omni/trainer/...` -> `tests/trainer/...`
- `verl_omni/workers/...` -> `tests/workers/...`
- `verl_omni/utils/...` -> `tests/utils/...`
- `verl_omni/pipelines/...` -> `tests/pipelines/...`
- `verl_omni/reward_loop/...` -> `tests/reward_loop/...`

Special workflow folders such as `tests/special_e2e/`, `tests/special_sanity/`,
`tests/nightly/` (L3), and `tests/convergence/` (L4 runners) are reserved for
non-L1 jobs. Gate helpers under those trees may still have `*_on_cpu.py`
coverage next to them; the CPU workflow picks up every `*_on_cpu.py` file
except those under `tests/special_sanity/`, which the sanity job owns.

### CI-Test Tier

A test whose subject is CI infrastructure itself — workflow YAML, smoke
selectors, smoke launcher and wrapper scripts under `tests/special_e2e/`,
`tests/npu_smoke/**` helpers, `.github/*_pin.txt` pins, Dockerfiles,
tiny-random builder cache/publish behavior — does not belong next to the
product code it watches, even though it runs on CPU and may keep the
`*_on_cpu.py` suffix. Place it in `tests/special_sanity/`: the unit job
ignores that directory and the sanity job runs it. A test that merely uses
a pin file, a builder, or a smoke script as a fixture for product behavior
stays beside the product tests, and so does a test of an `examples/`
recipe: a file under `tests/special_sanity/` is a protected check, so a
recipe change that had to update its launcher test there could not land in
one pull request. The unit job fails on any skipped test and on a CI-test import
outside the tier via `tests/special_sanity/check_test_budget.py`
([ci_cd.md](ci_cd.md)).

### Coverage

L1 reports line and branch coverage for `verl_omni`. The workflow produces:

- A terminal `term-missing` report in the job log.
- `coverage.xml` for tooling and artifact download.
- `pytest-coverage.txt` for the GitHub summary and artifact download.

Use coverage to spot untested public API surfaces, not to justify low-signal tests (see [Test Quality and Runtime Budget](#test-quality-and-runtime-budget)).

Diff coverage thresholds should be introduced only after the baseline and exception policy are agreed by maintainers. Until then, contributors should use the report to inspect their changed modules.

### Test Quality and Runtime Budget

CPU tests run on matching PRs and pushes (see [ci_cd.md](ci_cd.md) for label, branch, and path triggers), so keep each test high-signal and fast:

- **Public contracts and key branches only:** Test observable behavior, invariants, and meaningful branches that would catch a real regression. Do not add tests for plain dataclass default values, exhaustive per-field invalid-type or boundary matrices (e.g., repeating `None`/`""`/`0`/`-1` across every field), mock-to-mock glue assertions that only verify mock wiring, or high-dimensional Cartesian-product `@pytest.mark.parametrize` grids (use representative combinations or pairwise cases instead).
- **Per-test latency budget:** Target **< 0.5 s** per CPU test case. Any test exceeding **3 s** should be refactored (smaller inputs, shared fixture, or in-process call) or carry an explicit justification in the test and PR. `--timeout=300` is a hang kill-switch, not a per-test budget; inspect `--durations` before opening a PR.
- **In-process over cold-start subprocesses:** Do not spawn cold-start Python or real trainer subprocesses (`subprocess`, `Popen`, `bash`) in `*_on_cpu.py` to validate configs or recipes — compose configs in-process with Hydra `compose`. For shell recipes, fast `bash -n` checks or a lightweight stub-trainer `bash` run that captures `argv` and hands overrides to in-process Hydra `compose` are preferred over invoking the real Python trainer. Never stack `@pytest.mark.parametrize` on top of cold-start subprocesses; reserve rare non-parametrized cold-start subprocesses strictly for genuine CLI entrypoints or process/import-isolation checks.
- **Reuse files and lightweight fixtures:** Extend an existing `tests/<module>/test_*_on_cpu.py` and share lightweight or tiny-model fixtures (module-scoped when read-only) instead of creating duplicate test files or rebuilding synthetic models for small changes.

### Local Commands

To run only L1-style tests locally:

```bash
printf '[pytest]\npython_files = *_on_cpu.py\n' > pytest.ini
pytest -s -x --asyncio-mode=auto -n auto --dist loadfile --durations=50 --timeout=300 \
  --cov=verl_omni --cov-report=term-missing --cov-report=xml:coverage.xml \
  --ignore=tests/models/test_flash_attention_3_graph_break_on_cpu.py \
  --ignore=tests/reward_loop/test_cpu_native_reward_ray_on_cpu.py \
  --ignore=tests/special_distributed/test_v1_actor_dispatch_on_cpu.py \
  --ignore=tests/trainer/diffusion/test_v1_checkpoint_recovery_ray_on_cpu.py \
  --ignore=tests/special_sanity tests/
```

`-n auto --dist loadfile` mirrors CI: `pytest-xdist` (from the `dev` extra) runs
one worker per CPU core and keeps each test file inside a single worker, so
file-local shared state behaves as in the sequential run. `--timeout=300` kills a
hung test before the job ceiling does. Ray state is process-global, so CI
excludes the three Ray files from the parallel run and runs them in one step
with three `--dist loadfile` workers — one fresh pytest process per file:

```bash
python -m pytest -s -x --asyncio-mode=auto --timeout=300 -n 3 --dist loadfile \
  tests/reward_loop/test_cpu_native_reward_ray_on_cpu.py \
  tests/special_distributed/test_v1_actor_dispatch_on_cpu.py \
  tests/trainer/diffusion/test_v1_checkpoint_recovery_ray_on_cpu.py
```

To run a single new L1 test file while iterating:

```bash
pytest -s -x --asyncio-mode=auto tests/path/to/test_file_on_cpu.py
```

Delete the temporary `pytest.ini` if it is not part of your intended change.

### Adding a New L1 Test

1. Confirm the behavior runs on CPU and fits [Test Quality and Runtime Budget](#test-quality-and-runtime-budget).
2. Extend an existing `tests/<module>/test_*_on_cpu.py` covering the same surface; otherwise create `tests/<module>/test_<behavior>_on_cpu.py`.
3. Reuse shared lightweight/tiny fixtures (module-scoped when read-only) and mock model loading and external services.
4. Run the L1 command above (and check `--durations` on touched files) before opening a PR.

## Higher Layers

This guide defines L1 in detail because L1 is the main pull-request test layer.
L3–L4 stay outside the fast PR loop until ownership, trigger rules, baseline
policy, runner capacity, and artifact retention are stable.

| Layer | Placement | What it proves |
| --- | --- | --- |
| L2 | `tests/special_e2e/`, `tests/gpu_smoke/` | Tiny-random GPU paths complete without crash/OOM |
| L3 | `tests/nightly/` | Fixed-seed short-window dump + perf vs a reviewed baseline |
| L4 | `tests/convergence/` | Real weights + real data; train-infer gap ≤ 1e-4, finite grad, val-reward floor (perf recorded, not gated) |

Do not put real-checkpoint 100-step recipes in L2, and do not use L3 tensor
`atol` dumps as the L4 pass/fail signal.

For triggers, hardware, run commands, and runnable L3 nightly cases, see
`ci_cd.md`. Which tests a new model integration owes on each device, and
when an accelerator smoke is warranted, see
[testing_a_new_model.md](testing_a_new_model.md).

When adding a new layer section, include:

1. Scope and examples.
2. Required environment.
3. File naming or folder conventions.
4. CI workflow trigger rules.
5. Local or manual run commands.
