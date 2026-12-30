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
`skipif(not torch.cuda.is_available())` — a GPU test fails fast instead of
skipping. New GPU tests take an autouse fixture over `enabled_gpu_count()`
from `tests/utils/gpu_test_topology.py`, so importing the module for its
helpers never fails on another device; older ones check the count in other
ways. Keep GPU tests beside the CPU tests and let
the filename keep them out of the CPU job.

## CPU test quality and runtime budget (review conventions)

These are review conventions rather than automated hooks; apply them whenever
writing or editing `*_on_cpu.py`. Follow the authoritative policy and runtime
thresholds in
[`docs/contributing/testing_guide.md#test-quality-and-runtime-budget`](../../docs/contributing/testing_guide.md#test-quality-and-runtime-budget)
— contract-focused assertions without boilerplate or Cartesian matrices, the
per-test latency budget, in-process Hydra composition without parametrized
subprocess cold starts, and reusing existing `*_on_cpu.py` files and fixtures.
