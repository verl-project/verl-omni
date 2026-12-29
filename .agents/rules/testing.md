---
paths:
  - tests/**
  - '**/*_test.py'
  - '**/test_*.py'
---

# Testing Rules

`docs/contributing/testing_guide.md` is authoritative for scope, naming, placement,
coverage, quality/runtime standards, and local commands. Step-by-step idioms:
[run-cpu-tests](../skills/run-cpu-tests/SKILL.md). The first two sections below are
automated gates; the third lists review-enforced CPU test invariants.

## Placement and CPU-test naming are commit gates

`validate-structure` fails the commit unless every `test*.py` sits in
`tests/<module>/`, where `<module>` is a first-level directory of `verl_omni/`
(the hook discovers them automatically — `agent_loop`, `models`, `pipelines`,
`reward_loop`, `trainer`, `utils`, `workers`, `experimental`, `tools`,
`model_merger`, `version`, and later additions) or
one of `special_{e2e,sanity,standalone,distributed}`. A test at the `tests/` root
fails.

Nested directories are fine (`tests/utils/reward_score/`). `check-pr-lint` additionally
enforces `test_*_on_cpu.py` naming for CPU tests (`VO007`), topology helpers instead of
bare `torch.cuda.is_available()` skips (`VO013`), exit-status propagation for
`pytest.main()` (`VO006`), and behavioral assertions instead of asserting substrings on
`verl_omni/` source text (`VO017`).

## GPU tests are gated by scripts, not by `skipif`

`tests/gpu_smoke/` and `tests/npu_smoke/` hold **no pytest files** — shell
scripts that invoke GPU tests living in the ordinary module directories
(`tests/workers/test_diffusers_fsdp_engine.py`, …) plus non-pytest argparse
helpers (`tests/gpu_smoke/select_gpu_smoke_groups.py`, `check_gpu_smoke_log.py`),
because `validate-structure` forbids `test_*.py` under those directories. No file gates on bare
`skipif(not torch.cuda.is_available())` — GPU-dependent tests skip via helpers
(e.g. `enabled_gpu_count()` from `tests/utils/gpu_test_topology.py`). Keep GPU tests beside the CPU tests and let
the filename keep them out of the CPU job.

## CPU test signal and runtime invariants (review conventions)

Authoritative policy:
[`docs/contributing/testing_guide.md#test-quality-and-runtime-budget`](../../docs/contributing/testing_guide.md#test-quality-and-runtime-budget).
These are not yet automated hooks, so enforce them when writing or editing `*_on_cpu.py`:

- **Contracts over boilerplate:** Test public contracts and meaningful branches only.
  Do not test plain dataclass default values, exhaustive per-field invalid-type/boundary
  matrices (`None`/`""`/`0`/`-1`), mock-to-mock glue assertions, or high-dimensional
  Cartesian `@pytest.mark.parametrize` grids (use representative or pairwise cases).
- **Latency red line:** Target **< 0.5 s** per CPU test case; refactor or explicitly
  justify any case **> 3 s** (`--timeout=300` is a hang kill-switch, not a budget).
- **No cold-start subprocess sprawl:** Do not use `subprocess`/`Popen`/`bash` in
  `*_on_cpu.py` to cold-start Python for config or recipe checks — validate in-process
  with Hydra `compose`. Never stack `@pytest.mark.parametrize` on subprocess cold
  starts; reserve rare non-parametrized subprocesses strictly for genuine CLI
  entrypoints or import-isolation checks.
- **Reuse before creating:** Extend existing `tests/<module>/test_*_on_cpu.py` files
  and share lightweight/tiny fixtures (module-scoped when read-only) instead of
  creating duplicate test files or rebuilding synthetic models for small changes.
